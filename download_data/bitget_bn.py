# -*- coding: utf-8 -*-
"""
Bitget XAUUSD.s + Binance XAUT_USD1 实时盘口 → SQLite

表结构 (表名 quotes)：
  id            INTEGER PRIMARY KEY AUTOINCREMENT
  ts_ms         INTEGER   毫秒时间戳 (Unix epoch ms, UTC)
  binance_ask   REAL
  binance_bid   REAL
  bitget_ask    REAL
  bitget_bid    REAL

库文件按天拆分：<db_dir>/xau_quotes_YYYYMMDD.db
跨天自动切库；每 5 条提交一次；退出时 commit。

用法：
  uv run python bitget_binance_sqlite.py
  uv run python bitget_binance_sqlite.py --skip-launch
  uv run python bitget_binance_sqlite.py --interval 0.25 --db-dir D:/data/quotes
"""
import argparse
import asyncio
import json
import signal
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.async_api import Page, async_playwright

# ---------- 配置 ----------
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
USER_DATA_DIR = r"D:\chrome-cdp-profile"
CDP_PORT = 9222

BITGET_URL = "https://www.bitget.com/zh-CN/tradfi/XAUUSD.s"
BITGET_KEYWORD = "tradfi/xauusd"

BINANCE_URL = "https://www.binance.com/zh-CN/trade/XAUT_U?_from=markets&type=spot"
BINANCE_KEYWORD = "xaut_u"

DEFAULT_CDP_URL = f"http://127.0.0.1:{CDP_PORT}"
DEFAULT_DB_DIR = Path(r"D:\stg_multi_factor_nick\download_data\quotes")


# ---------- SQLite ----------
class QuoteDB:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        # WAL 提升并发写性能，synchronous=NORMAL 兼顾安全与速度
        self.conn.execute("PRAGMA journal_mode=WAL")
        # self.conn.execute("PRAGMA journal_mode=DELETE")

        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS quotes (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms         INTEGER NOT NULL,
                binance_ask   REAL,
                binance_bid   REAL,
                bitget_ask    REAL,
                bitget_bid    REAL
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_ts_ms ON quotes(ts_ms)")
        self.conn.commit()
        self._pending = 0

    def insert(self, ts_ms: int,
               bn_ask: Any, bn_bid: Any,
               bg_ask: Any, bg_bid: Any) -> None:
        self.conn.execute(
            "INSERT INTO quotes (ts_ms, binance_ask, binance_bid, bitget_ask, bitget_bid) "
            "VALUES (?, ?, ?, ?, ?)",
            (ts_ms, bn_ask, bn_bid, bg_ask, bg_bid),
        )
        self._pending += 1
        if self._pending >= 5:
            self.conn.commit()
            self._pending = 0

    def commit(self) -> None:
        if self._pending:
            self.conn.commit()
            self._pending = 0

    def close(self) -> None:
        self.commit()
        self.conn.close()


class DailyDB:
    """按天分文件，跨天自动切库。"""
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self._day: str | None = None
        self._db: QuoteDB | None = None

    def _ensure(self) -> QuoteDB:
        today = datetime.now().strftime("%Y%m%d")
        if self._day != today or self._db is None:
            if self._db is not None:
                self._db.close()
            path = self.base_dir / f"xau_quotes_{today}.db"
            self._db = QuoteDB(path)
            self._day = today
            print(f"[DB] 打开数据库: {path}")
        return self._db

    def insert(self, *args) -> None:
        self._ensure().insert(*args)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


# ---------- Chrome 启动 ----------
def kill_existing_chrome() -> None:
    print("[1/3] 关闭已有 Chrome ...")
    subprocess.run(["taskkill", "/F", "/IM", "chrome.exe", "/T"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def launch_cdp_chrome() -> None:
    print(f"[2/3] 启动 CDP Chrome (端口 {CDP_PORT})，打开两个交易页 ...")
    args = [
        CHROME_PATH,
        f"--remote-debugging-port={CDP_PORT}",
        f"--user-data-dir={USER_DATA_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
        BITGET_URL,
        BINANCE_URL,
    ]
    subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def wait_for_both_pages(timeout: int = 45) -> bool:
    print(f"[3/3] 等待两个页面加载（最长 {timeout}s）...")
    list_url = f"http://127.0.0.1:{CDP_PORT}/json/list"
    deadline = time.time() + timeout
    last_state = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(list_url, timeout=2) as resp:
                tabs = json.loads(resp.read().decode("utf-8"))
                urls = [t.get("url", "").lower() for t in tabs if t.get("type") == "page"]
                has_bitget = any(BITGET_KEYWORD in u for u in urls)
                has_binance = any(BINANCE_KEYWORD in u for u in urls)
                state = (has_bitget, has_binance)
                if state != last_state:
                    print(f"    Bitget: {'OK' if has_bitget else '...'}   "
                          f"Binance: {'OK' if has_binance else '...'}")
                    last_state = state
                if has_bitget and has_binance:
                    print("[OK] 两个页面都已就绪\n")
                    return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(1)
    print("[ERROR] 超时，未同时检测到两个页面")
    return False


# ---------- 页面定位 ----------
async def find_page(browser: Any, keyword: str, timeout: float = 15.0) -> Page:
    deadline = asyncio.get_event_loop().time() + timeout
    kw = keyword.lower()
    seen: list[str] = []
    while asyncio.get_event_loop().time() < deadline:
        for ctx in browser.contexts:
            for pg in ctx.pages:
                u = (pg.url or "").lower()
                seen.append(u)
                if kw in u:
                    try:
                        await pg.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                    return pg
        await asyncio.sleep(0.5)
    raise RuntimeError(f"未找到页面 '{keyword}'。可见: {list(dict.fromkeys(seen))}")


# ---------- 数据提取 ----------
async def read_bitget(page: Page) -> dict[str, Any]:
    return await page.evaluate("""() => {
        const parseNum = (s) => {
            if (!s) return null;
            const m = String(s).replace(/,/g, '').match(/\\d+(?:\\.\\d+)?/);
            return m ? Number(m[0]) : null;
        };
        let ask = null, bid = null;
        const els = Array.from(document.querySelectorAll('button, div, span'));
        for (const el of els) {
            const txt = (el.innerText || '').trim();
            if (!txt || txt.length > 120) continue;
            const norm = txt.replace(/\\n+/g, ' ');
            if (ask === null && /^买入\\s*[0-9,]+/.test(norm)) ask = parseNum(norm);
            if (bid === null && /^卖出\\s*[0-9,]+/.test(norm)) bid = parseNum(norm);
            if (ask !== null && bid !== null) break;
        }
        if (ask === null || bid === null) {
            const body = document.body ? document.body.innerText : '';
            const am = body.match(/买入[^0-9]{0,12}([0-9,]+(?:\\.[0-9]+)?)/);
            const bm = body.match(/卖出[^0-9]{0,12}([0-9,]+(?:\\.[0-9]+)?)/);
            if (ask === null && am) ask = parseNum(am[1]);
            if (bid === null && bm) bid = parseNum(bm[1]);
        }
        return { ask, bid, url: location.href };
    }""")


async def read_binance(page: Page) -> dict[str, Any]:
    return await page.evaluate("""() => {
        const parseNum = (el) => {
            if (!el) return null;
            const text = (el.innerText || el.textContent || '').trim();
            const cleaned = text.replace(/,/g, '');
            const m = cleaned.match(/[0-9]+(?:\\.[0-9]+)?/);
            return m ? Number(m[0]) : null;
        };
        const root = document.querySelector('#spotOrderbook') || document.body;
        const askEls = Array.from(root.querySelectorAll('.ask-light'));
        const bidEls = Array.from(root.querySelectorAll('.bid-light'));

        // 卖一 = 最低卖价；买一 = 最高买价
        let ask_p = null;
        for (const el of askEls) {
            const p = parseNum(el);
            if (p !== null && (ask_p === null || p < ask_p)) ask_p = p;
        }
        let bid_p = null;
        for (const el of bidEls) {
            const p = parseNum(el);
            if (p !== null && (bid_p === null || p > bid_p)) bid_p = p;
        }
        return {
            ask_price: ask_p, bid_price: bid_p, url: location.href,
        };
    }""")


# ---------- 轮询主循环 ----------
async def poll_loop(cdp_url: str, interval: float, db_dir: Path,
                    stop_event: asyncio.Event) -> None:
    daily_db = DailyDB(db_dir)
    try:
        async with async_playwright() as p:
            browser = await p.chromium.connect_over_cdp(cdp_url)
            print("[INFO] Playwright 已连接 CDP")

            bitget_page = await find_page(browser, BITGET_KEYWORD)
            binance_page = await find_page(browser, BINANCE_KEYWORD)
            print(f"[INFO] Bitget  : {bitget_page.url}")
            print(f"[INFO] Binance : {binance_page.url}")
            print(f"[INFO] 轮询间隔 {interval}s，Ctrl+C 停止\n")

            n = 0
            last_err = 0.0
            while not stop_event.is_set():
                t0 = time.monotonic()
                n += 1
                try:
                    bg = await read_bitget(bitget_page)
                    bn = await read_binance(binance_page)

                    bg_b, bg_a = bg.get("bid"), bg.get("ask")
                    bn_b, bn_a = bn.get("bid_price"), bn.get("ask_price")
                    ts_ms = int(time.time() * 1000)

                    # 写入 SQLite（列顺序：ts_ms, binance_ask, binance_bid, bitget_ask, bitget_bid）
                    daily_db.insert(ts_ms, bn_a, bn_b, bg_a, bg_b)

                    # 打印
                    ts_str = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc) \
                                    .strftime("%H:%M:%S.%f")[:-3]
                    def f(v): return f"{v:.2f}" if isinstance(v, (int, float)) else "  -  "
                    bg_sp = (bg_a - bg_b) if isinstance(bg_a, (int, float)) and isinstance(bg_b, (int, float)) else None
                    bn_sp = (bn_a - bn_b) if isinstance(bn_a, (int, float)) and isinstance(bn_b, (int, float)) else None
                    print(f"[{ts_str}] ts_ms={ts_ms}  #{n}")
                    print(f"  Bitget  | bid {f(bg_b)}  ask {f(bg_a)}  spread {f(bg_sp)}")
                    print(f"  Binance | bid {f(bn_b)}  ask {f(bn_a)}  spread {f(bn_sp)}")
                    if bg_sp is not None and bn_sp is not None:
                        print(f"  Δ(BG-BN) | bid {(bg_b - bn_b):+.4f}  ask {(bg_a - bn_a):+.4f}")
                    print()
                except Exception as exc:
                    now_m = time.monotonic()
                    if now_m - last_err > 5.0:
                        last_err = now_m
                        print(f"[WARN] #{n} {exc}")

                elapsed = time.monotonic() - t0
                sleep_for = max(0.0, interval - elapsed)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)
                except asyncio.TimeoutError:
                    pass
    finally:
        daily_db.close()
        print("[INFO] 已关闭数据库并退出")


# ---------- 入口 ----------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bitget+Binance 盘口 → SQLite")
    p.add_argument("--cdp-url", default=DEFAULT_CDP_URL)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR,
                   help="SQLite 输出目录")
    p.add_argument("--skip-launch", action="store_true",
                   help="跳过杀/启 Chrome，直接连现有 CDP")
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    if not args.skip_launch:
        kill_existing_chrome()
        launch_cdp_chrome()
        if not wait_for_both_pages(timeout=45):
            return

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await poll_loop(args.cdp_url, max(0.1, args.interval),
                        args.db_dir, stop_event)
    except KeyboardInterrupt:
        stop_event.set()
        print("\n[INFO] 收到 Ctrl+C，退出")


if __name__ == "__main__":
    asyncio.run(main())