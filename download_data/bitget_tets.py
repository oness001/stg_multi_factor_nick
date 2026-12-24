# -*- coding: utf-8 -*-
"""
Bitget TradFi XAUUSD 买卖价轮询采集
=====================================
流程：
  1. 关闭已有 Chrome 进程
  2. 启动带 CDP 调试端口的 Chrome，并打开目标页
  3. 等待 CDP 端口就绪 + 目标页面加载
  4. 通过 Playwright 连接 CDP，轮询读取 bid/ask，写入 CSV（可选 JSONL）

用法：
  uv run python bitget_tets.py [--interval 0.5] [--jsonl]
"""

import argparse
import asyncio
import csv
import json
import signal
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.async_api import Page, async_playwright

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
USER_DATA_DIR = r"D:\chrome-cdp-profile"
CDP_PORT = 9222

# 注意：Bitget 会把 XAUUSD.s 重定向到小写的 xauusd（去掉 .s），
# 所以关键词用不带 .s 的归一化形式，避免匹配失败。
TARGET_URL = "https://www.bitget.com/zh-CN/tradfi/XAUUSD.s"
TARGET_KEYWORD = "tradfi/xauusd"

DEFAULT_CDP_URL = f"http://127.0.0.1:{CDP_PORT}"
DEFAULT_OUT_DIR = Path(r"D:\stg_multi_factor_nick\download_data\quotes")


# ---------------------------------------------------------------------------
# 第一部分：CDP Chrome 启动
# ---------------------------------------------------------------------------
def kill_existing_chrome() -> None:
    print("1. 正在关闭已有的 Chrome 进程...")
    subprocess.run(
        ["taskkill", "/F", "/IM", "chrome.exe", "/T"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2)


def launch_cdp_chrome() -> None:
    print(f"2. 正在启动 CDP Chrome (端口 {CDP_PORT})...")
    args = [
        CHROME_PATH,
        f"--remote-debugging-port={CDP_PORT}",
        f"--user-data-dir={USER_DATA_DIR}",
        TARGET_URL,
    ]
    subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.DETACHED_PROCESS
        | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def wait_for_cdp_and_page(timeout: int = 30) -> bool:
    print("3. 正在等待 CDP 端口和目标页面就绪...")
    list_url = f"http://127.0.0.1:{CDP_PORT}/json/list"
    deadline = time.time() + timeout
    last_urls: list[str] = []
    kw = TARGET_KEYWORD.lower()

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(list_url, timeout=2) as resp:
                tabs = json.loads(resp.read().decode("utf-8"))
                last_urls = [
                    tab.get("url", "") for tab in tabs if tab.get("type") == "page"
                ]

                for url in last_urls:
                    if kw in url.lower():
                        print(f"\n[成功] CDP 已就绪，检测到目标页面:\n  {url}")
                        print("\n现在开始轮询采集...\n")
                        return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass

        time.sleep(1)

    print(f"\n[超时] {timeout} 秒内未检测到目标标签页。")
    print(f"当前 9222 端口看到的页面 URL 列表: {last_urls}")
    return False


# ---------------------------------------------------------------------------
# 第二部分：Playwright 采集
# ---------------------------------------------------------------------------
def _normalize_url(u: str) -> str:
    """归一化 URL：转小写并去掉 .s 后缀，便于跨重定向匹配。"""
    u = (u or "").lower()
    if u.endswith(".s"):
        u = u[:-2]
    return u


async def find_xau_page(
    browser: Any,
    url_keyword: str = TARGET_KEYWORD,
    timeout: float = 15.0,
) -> Page:
    """
    在已连接的浏览器上下文中定位目标交易页。
    带轮询重试 + URL 归一化匹配（忽略大小写和 .s 后缀）。
    """
    deadline = asyncio.get_event_loop().time() + timeout
    kw = _normalize_url(url_keyword)
    seen_urls: list[str] = []

    while asyncio.get_event_loop().time() < deadline:
        for ctx in browser.contexts:
            for pg in ctx.pages:
                url = (pg.url or "").lower()
                seen_urls.append(url)
                if kw in _normalize_url(url):
                    try:
                        await pg.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                    return pg
        await asyncio.sleep(0.5)

    unique_urls = list(dict.fromkeys(seen_urls))
    raise RuntimeError(
        f"未找到包含 '{url_keyword}' 的标签页。\n"
        f"当前可见的页面URL(去重): {unique_urls}\n"
        f"请确认CDP Chrome中Bitget页面已完全加载。"
    )


async def read_quote(page: Page) -> dict[str, Any]:
    """
    从页面提取买卖报价。
    优先匹配交易面板中的“买入/卖出”价格；若 DOM 结构调整，则回退到文本正则。
    """
    return await page.evaluate(
        """() => {
            const parseNum = (s) => {
                if (!s) return null;
                const m = String(s).replace(/,/g, '').match(/\\d+(?:\\.\\d+)?/);
                return m ? Number(m[0]) : null;
            };

            let ask = null;
            let bid = null;

            // 1. 尝试定位包含“买入/卖出”字样的卡片或按钮容器
            const candidates = Array.from(document.querySelectorAll('button, div, span'));
            for (const el of candidates) {
                const txt = (el.innerText || '').trim();
                if (!txt || txt.length > 80) continue;
                const norm = txt.replace(/\\n+/g, ' ');
                if (ask === null && /^买入\\s*[0-9,]+(\\.[0-9]+)?$/.test(norm)) {
                    ask = parseNum(norm);
                }
                if (bid === null && /^卖出\\s*[0-9,]+(\\.[0-9]+)?$/.test(norm)) {
                    bid = parseNum(norm);
                }
                if (ask !== null && bid !== null) break;
            }

            // 2. 回退：从整页文本提取
            if (ask === null || bid === null) {
                const bodyText = document.body ? (document.body.innerText || '') : '';
                const askMatch = bodyText.match(/买入[^0-9]{0,12}([0-9,]+(?:\\.[0-9]+)?)/);
                const bidMatch = bodyText.match(/卖出[^0-9]{0,12}([0-9,]+(?:\\.[0-9]+)?)/);
                if (ask === null && askMatch) ask = parseNum(askMatch[1]);
                if (bid === null && bidMatch) bid = parseNum(bidMatch[1]);
            }

            return { ask, bid, url: location.href };
        }"""
    )


async def poll_loop(
    cdp_url: str,
    interval: float,
    out_dir: Path,
    write_jsonl: bool,
    stop_event: asyncio.Event,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    day_str = datetime.now().strftime("%Y%m%d")
    csv_path = out_dir / f"xauusd_s_quotes_{day_str}.csv"
    jsonl_path = out_dir / f"xauusd_s_quotes_{day_str}.jsonl"

    need_header = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if need_header:
        csv_writer.writerow(["ts_epoch", "ts_iso_utc", "bid", "ask", "spread", "url"])
        csv_file.flush()

    jsonl_file = jsonl_path.open("a", encoding="utf-8") if write_jsonl else None

    last_pair: tuple[float, float] | None = None
    last_error_ts = 0.0

    try:
        async with async_playwright() as p:
            browser = await p.chromium.connect_over_cdp(cdp_url)
            page = await find_xau_page(browser)
            print(f"[INFO] 已连接 CDP: {cdp_url} | 目标页: {page.url}")
            print(f"[INFO] 输出 CSV: {csv_path} | 采样间隔: {interval}s")
            print(f"[INFO] 按 Ctrl+C 停止\n")

            while not stop_event.is_set():
                t0 = time.monotonic()
                try:
                    q = await read_quote(page)
                    bid = q.get("bid")
                    ask = q.get("ask")

                    if isinstance(bid, (int, float)) and isinstance(ask, (int, float)):
                        pair = (float(bid), float(ask))
                        if pair != last_pair:
                            last_pair = pair
                            spread = round(pair[1] - pair[0], 4)
                            now = datetime.now(timezone.utc)
                            ts_epoch = round(time.time(), 3)
                            ts_iso = now.isoformat(timespec="milliseconds")

                            row = [ts_epoch, ts_iso, pair[0], pair[1], spread, q.get("url", "")]
                            csv_writer.writerow(row)
                            csv_file.flush()

                            if jsonl_file is not None:
                                jsonl_file.write(
                                    json.dumps(
                                        {
                                            "ts_epoch": ts_epoch,
                                            "ts_iso_utc": ts_iso,
                                            "bid": pair[0],
                                            "ask": pair[1],
                                            "spread": spread,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                jsonl_file.flush()

                            print(f"{ts_iso}  bid={pair[0]:.2f}  ask={pair[1]:.2f}  spread={spread:.2f}")
                    else:
                        now_m = time.monotonic()
                        if now_m - last_error_ts > 5.0:
                            last_error_ts = now_m
                            print(f"[WARN] 未解析到有效 bid/ask，页面 URL={q.get('url','')}")
                except Exception as exc:
                    now_m = time.monotonic()
                    if now_m - last_error_ts > 5.0:
                        last_error_ts = now_m
                        print(f"[WARN] 读取异常: {exc}")

                elapsed = time.monotonic() - t0
                sleep_for = max(0.0, interval - elapsed)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)
                except asyncio.TimeoutError:
                    pass
    finally:
        csv_file.close()
        if jsonl_file is not None:
            jsonl_file.close()
        print("[INFO] 已安全关闭文件句柄并退出。")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bitget TradFi XAUUSD.s 买卖价轮询采集")
    parser.add_argument("--cdp-url", default=DEFAULT_CDP_URL, help="Chrome CDP 地址")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="轮询间隔（秒），建议 >= 0.25，默认 0.5",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument("--jsonl", action="store_true", help="同时输出 JSONL 文件")
    parser.add_argument(
        "--skip-launch",
        action="store_true",
        help="跳过关闭/启动 Chrome 步骤，直接连接现有 CDP（便于调试）",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # --- 第一步：启动 CDP Chrome（除非显式跳过） ---
    if not args.skip_launch:
        kill_existing_chrome()
        launch_cdp_chrome()
        ok = wait_for_cdp_and_page(timeout=30)
        if not ok:
            print("[ERROR] CDP 页面未就绪，终止。")
            return

    # --- 第二步：开始轮询 ---
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows 事件循环不支持 add_signal_handler，依赖 KeyboardInterrupt
            pass

    try:
        await poll_loop(
            cdp_url=args.cdp_url,
            interval=max(0.1, args.interval),
            out_dir=args.out_dir,
            write_jsonl=args.jsonl,
            stop_event=stop_event,
        )
    except KeyboardInterrupt:
        stop_event.set()
        print("\n[INFO] 收到中断信号，正在退出...")


if __name__ == "__main__":
    asyncio.run(main())