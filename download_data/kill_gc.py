# /// script
# dependencies = ["aiohttp"]
# ///
# -*- coding: utf-8 -*-
"""
从 SQLite 读取双平台盘口 → Web 实时展示 buy_close / sell_close

容量 10000 条，满后滑动；上下各留 15% 空白；右侧留 20% 给当前值标注。

用法：
  uv run real_close_dashboard.py
  uv run real_close_dashboard.py --db D:/path/to/xau_quotes_20261223.db --port 9000
"""
import argparse
import asyncio
import json
import sqlite3
from collections import deque
from pathlib import Path

from aiohttp import web

DEFAULT_DB = Path(r"D:\stg_multi_factor_nick\download_data\quotes")
CAPACITY = 10000  # 容量，前后端一致


# ---------- DB 读取 ----------
def find_db_file(db_path: Path) -> Path | None:
    if db_path.is_file():
        return db_path
    if db_path.is_dir():
        files = sorted(db_path.glob("xau_quotes_*.db"))
        return files[-1] if files else None
    return None


class DBPoller:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn: sqlite3.Connection | None = None
        self.conn_file: Path | None = None
        self.last_id = 0

    def _get_conn(self, f: Path) -> sqlite3.Connection:
        if self.conn is None or self.conn_file != f:
            if self.conn is not None:
                self.conn.close()
            self.conn = sqlite3.connect(str(f), timeout=5)
            self.conn.row_factory = sqlite3.Row
            self.conn_file = f
        return self.conn

    def _compute(self, row: dict) -> dict | None:
        bg_a, bg_b = row["bitget_ask"], row["bitget_bid"]
        bn_a, bn_b = row["binance_ask"], row["binance_bid"]
        if None in (bg_a, bg_b, bn_a, bn_b):
            return None
        return {
            "ts": row["ts_ms"],
            "buy_close": round(bg_a - bn_b, 4),
            "sell_close": round(bg_b - bn_a, 4),
        }

    def warmup(self, history_n: int = CAPACITY) -> list[dict]:
        f = find_db_file(self.db_path)
        if f is None:
            return []
        conn = self._get_conn(f)
        try:
            rows = conn.execute(
                "SELECT id, ts_ms, binance_ask, binance_bid, bitget_ask, bitget_bid "
                "FROM quotes ORDER BY id DESC LIMIT ?",
                (history_n,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        rows = list(reversed(rows))
        if not rows:
            return []
        ticks = [t for r in rows if (t := self._compute(dict(r))) is not None]
        self.last_id = rows[-1]["id"]
        return ticks

    def poll_once(self) -> list[dict]:
        f = find_db_file(self.db_path)
        if f is None:
            return []
        if self.conn_file != f:
            self.last_id = 0
        conn = self._get_conn(f)
        try:
            rows = conn.execute(
                "SELECT id, ts_ms, binance_ask, binance_bid, bitget_ask, bitget_bid "
                "FROM quotes WHERE id > ? ORDER BY id LIMIT 500",
                (self.last_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        if not rows:
            return []
        self.last_id = rows[-1]["id"]
        return [t for r in rows if (t := self._compute(dict(r))) is not None]


# ---------- 状态 & SSE ----------
class State:
    def __init__(self):
        self.history: deque[dict] = deque(maxlen=CAPACITY)
        self.subscribers: set[asyncio.Queue] = set()

    def push_silent(self, tick: dict) -> None:
        self.history.append(tick)

    def push(self, tick: dict) -> None:
        self.history.append(tick)
        for q in list(self.subscribers):
            try:
                q.put_nowait(tick)
            except asyncio.QueueFull:
                pass

    async def subscribe(self):
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subscribers.add(q)
        try:
            while True:
                yield await q.get()
        finally:
            self.subscribers.discard(q)


async def poll_task(poller: DBPoller, state: State, interval: float) -> None:
    ticks = await asyncio.to_thread(poller.warmup)
    for t in ticks:
        state.push_silent(t)
    print(f"[db] 文件: {poller.conn_file}")
    print(f"[db] 预热 {len(ticks)} 条")

    while True:
        try:
            new_ticks = await asyncio.to_thread(poller.poll_once)
            for t in new_ticks:
                state.push(t)
        except Exception as exc:
            print(f"[db] 错误: {exc}")
        await asyncio.sleep(interval)


# ---------- HTTP ----------
async def handle_index(request: web.Request) -> web.Response:
    return web.Response(text=HTML_PAGE, content_type="text/html")


async def handle_stream(request: web.Request) -> web.StreamResponse:
    resp = web.StreamResponse(
        status=200, reason="OK",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await resp.prepare(request)

    snapshot = list(state.history)
    last_ts = snapshot[-1]["ts"] if snapshot else -1

    try:
        # 历史分批推送（200/批），避免逐条 write 卡顿
        BATCH = 200
        for i in range(0, len(snapshot), BATCH):
            batch = snapshot[i:i + BATCH]
            payload = json.dumps(batch, ensure_ascii=False)
            await resp.write(
                f"event: batch\ndata: {payload}\n\n".encode("utf-8")
            )

        # 增量推送
        async for tick in state.subscribe():
            if tick["ts"] <= last_ts:
                continue
            last_ts = tick["ts"]
            await resp.write(
                f"data: {json.dumps(tick, ensure_ascii=False)}\n\n".encode("utf-8")
            )
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return resp


# ---------- HTML ----------
HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XAU buy_close / sell_close</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0d1117; color: #e6edf3; margin: 0; padding: 20px;
  }
  h1 { font-size: 16px; margin: 0 0 6px 0; }
  #status { color: #8b949e; font-size: 12px; margin-bottom: 12px; }

  .topbar {
    display: flex; gap: 32px; align-items: flex-end;
    margin-bottom: 12px; max-width: 1200px;
  }
  .cur-item { display: flex; flex-direction: column; }
  .cur-label { color: #8b949e; font-size: 12px; margin-bottom: 4px; }
  .cur-value {
    font-size: 36px; font-weight: 700;
    font-variant-numeric: tabular-nums; line-height: 1;
  }
  .cur-value.buy  { color: #3fb950; }
  .cur-value.sell { color: #f85149; }
  .meta { color: #8b949e; font-size: 12px; margin-left: auto; text-align: right; }

  .legend {
    display: flex; gap: 20px; font-size: 12px; color: #8b949e;
    margin-bottom: 10px; max-width: 1200px;
  }
  .legend span.dot {
    display: inline-block; width: 10px; height: 10px;
    border-radius: 50%; margin-right: 6px; vertical-align: middle;
  }
  .dot.buy  { background: #3fb950; }
  .dot.sell { background: #f85149; }

  .chart-wrap {
    max-width: 1200px; background: #0d1117;
    border: 1px solid #30363d; border-radius: 8px; padding: 8px;
  }
  canvas { width: 100%; height: 520px; display: block; }
</style>
</head>
<body>
<h1>XAU buy_close / sell_close</h1>
<div id="status">连接中...</div>

<div class="topbar">
  <div class="cur-item">
    <div class="cur-label">buy_close = BG_ask − BN_bid</div>
    <div id="cur_buy" class="cur-value buy">-</div>
  </div>
  <div class="cur-item">
    <div class="cur-label">sell_close = BG_bid − BN_ask</div>
    <div id="cur_sell" class="cur-value sell">-</div>
  </div>
  <div class="meta">
    <div id="meta_count">0 / 10000</div>
    <div id="meta_time"></div>
  </div>
</div>

<div class="legend">
  <span><span class="dot buy"></span>buy_close</span>
  <span><span class="dot sell"></span>sell_close</span>
</div>

<div class="chart-wrap">
  <canvas id="chart"></canvas>
</div>

<script>
const CAPACITY = 10000;
const points = [];
const $ = id => document.getElementById(id);
const fmt = v => (typeof v === 'number') ? v.toFixed(4) : '-';

function pushPoint(tick) {
  if (points.length && points[points.length - 1].ts >= tick.ts) return;
  points.push(tick);
  while (points.length > CAPACITY) points.shift();
}

let rafPending = false;
function scheduleDraw() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => {
    rafPending = false;
    drawChart();
  });
}

function render(tick) {
  pushPoint(tick);
  const last = points[points.length - 1];
  if (last) {
    $('cur_buy').textContent  = fmt(last.buy_close);
    $('cur_sell').textContent = fmt(last.sell_close);
    $('meta_count').textContent = points.length + ' / ' + CAPACITY;
    const d = new Date(last.ts);
    const ms = String(d.getMilliseconds()).padStart(3, '0');
    $('meta_time').textContent =
      '最后更新 ' + d.toLocaleTimeString() + '.' + ms;
    $('status').textContent = 'ts_ms = ' + last.ts;
  }
  scheduleDraw();
}

function drawChart() {
  const canvas = $('chart');
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
    canvas.width = W * dpr;
    canvas.height = H * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  if (points.length < 2) return;

  const padL = 74, padR = 16, padT = 18, padB = 44;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  // 数据绘制区：左侧 80%，右侧 20% 预留
  const dataW = plotW * 0.8;

  // ---- y 轴：数据范围上下各留 15% 空白 ----
  let dataMin = Infinity, dataMax = -Infinity;
  for (const p of points) {
    if (typeof p.buy_close === 'number') {
      if (p.buy_close < dataMin) dataMin = p.buy_close;
      if (p.buy_close > dataMax) dataMax = p.buy_close;
    }
    if (typeof p.sell_close === 'number') {
      if (p.sell_close < dataMin) dataMin = p.sell_close;
      if (p.sell_close > dataMax) dataMax = p.sell_close;
    }
  }
  if (!isFinite(dataMin) || !isFinite(dataMax)) return;
  let dataRange = dataMax - dataMin;
  if (dataRange <= 0) dataRange = Math.max(Math.abs(dataMax), 1) * 0.005;

  // 数据映射到 plotH 的中间 70%，上下各留 15%
  const dataTop    = padT + plotH * 0.15;
  const dataBottom = padT + plotH * 0.85;
  const dataHeight = dataBottom - dataTop;  // = plotH * 0.7

  const y = v => dataBottom - ((v - dataMin) / dataRange) * dataHeight;

  // x 映射：固定按 CAPACITY 分布，满 10000 后才开始滑动
  const x = i => padL + (i / (CAPACITY - 1)) * dataW;

  // ---- 网格 + 轴线 ----
  ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.lineWidth = 1;

  // Y 轴标签与水平网格
  const nH = 6;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= nH; i++) {
    const py = padT + (plotH * i) / nH;
    // 反推 y 轴值
    const v = dataMin + ((dataBottom - py) / dataHeight) * dataRange;

    ctx.strokeStyle = '#21262d';
    ctx.beginPath();
    ctx.moveTo(padL, py);
    ctx.lineTo(W - padR, py);
    ctx.stroke();

    ctx.fillStyle = '#8b949e';
    ctx.fillText(v.toFixed(4), padL - 8, py);
  }

  // Y 轴实线
  ctx.strokeStyle = '#484f58';
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.stroke();

  // X 轴实线
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(W - padR, padT + plotH);
  ctx.stroke();

  // 右侧 20% 分界竖线（虚线，提示数据区到此为止）
  ctx.strokeStyle = '#21262d';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padL + dataW, padT);
  ctx.lineTo(padL + dataW, padT + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  // 零线
  if (dataMin < 0 && dataMax > 0) {
    const py0 = y(0);
    if (py0 >= padT && py0 <= padT + plotH) {
      ctx.strokeStyle = '#6e7681';
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(padL, py0);
      ctx.lineTo(W - padR, py0);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // ---- 时间轴标签 + 垂直网格 ----
  const visibleWidth = (Math.min(points.length, CAPACITY) / CAPACITY) * dataW;
  const maxLabels = Math.max(2, Math.floor(visibleWidth / 90));
  const nT = Math.min(6, maxLabels, points.length - 1);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= nT; i++) {
    const idx = Math.round((i / nT) * (points.length - 1));
    const px = x(idx);
    const t = new Date(points[idx].ts);
    const label = String(t.getHours()).padStart(2, '0') + ':' +
                  String(t.getMinutes()).padStart(2, '0') + ':' +
                  String(t.getSeconds()).padStart(2, '0');

    ctx.strokeStyle = '#21262d';
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = '#8b949e';
    ctx.fillText(label, px, padT + plotH + 8);
  }

  // ---- 两条线 ----
  const drawLine = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < points.length; i++) {
      const v = points[i][key];
      if (typeof v !== 'number') continue;
      const px = x(i);
      const py = y(v);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  };
  drawLine('buy_close', '#3fb950');
  drawLine('sell_close', '#f85149');

  // ---- 末端圆点 + 右侧 20% 数值标注 ----
  const drawEnd = (key, color, yOffset) => {
    for (let i = points.length - 1; i >= 0; i--) {
      if (typeof points[i][key] === 'number') {
        const px = x(i);
        const py = y(points[i][key]);

        // 末端圆点
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fill();

        // 从圆点向右引一条细线到 20% 预留区
        const labelX = padL + dataW + 10;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(px + 4, py);
        ctx.lineTo(labelX - 4, py);
        ctx.stroke();
        ctx.setLineDash([]);

        // 数值
        ctx.fillStyle = color;
        ctx.font = 'bold 12px -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(points[i][key].toFixed(4), labelX, py + yOffset);
        break;
      }
    }
  };
  drawEnd('buy_close', '#3fb950', -9);
  drawEnd('sell_close', '#f85149', 9);
}

window.addEventListener('resize', scheduleDraw);

const es = new EventSource('/stream');

es.addEventListener('batch', e => {
  try {
    const batch = JSON.parse(e.data);
    for (const tick of batch) pushPoint(tick);
    scheduleDraw();
  } catch (err) { console.error(err); }
});

es.onmessage = e => {
  try { render(JSON.parse(e.data)); } catch (err) { console.error(err); }
};

es.onerror = () => { $('status').textContent = '连接断开，自动重连中...'; };
</script>
</body>
</html>
"""
HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XAU buy_close / sell_close</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/uplot@1.6.24/dist/uPlot.min.css">
<script src="https://cdn.jsdelivr.net/npm/uplot@1.6.24/dist/uPlot.iife.min.js"></script>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0d1117; color: #e6edf3; margin: 0; padding: 20px;
  }
  h1 { font-size: 16px; margin: 0 0 6px 0; }
  #status { color: #8b949e; font-size: 12px; margin-bottom: 12px; }
  .topbar {
    display: flex; gap: 32px; align-items: flex-end;
    margin-bottom: 12px; max-width: 1200px;
  }
  .cur-item { display: flex; flex-direction: column; }
  .cur-label { color: #8b949e; font-size: 12px; margin-bottom: 4px; }
  .cur-value {
    font-size: 36px; font-weight: 700;
    font-variant-numeric: tabular-nums; line-height: 1;
  }
  .cur-value.buy  { color: #3fb950; }
  .cur-value.sell { color: #f85149; }
  .meta { color: #8b949e; font-size: 12px; margin-left: auto; text-align: right; }
  .chart-wrap {
    max-width: 1200px; background: #0d1117;
    border: 1px solid #30363d; border-radius: 8px; padding: 8px;
  }
</style>
</head>
<body>
<h1>XAU buy_close / sell_close</h1>
<div id="status">等待数据...</div>

<div class="topbar">
  <div class="cur-item">
    <div class="cur-label">buy_close = BG_ask − BN_bid</div>
    <div id="cur_buy" class="cur-value buy">-</div>
  </div>
  <div class="cur-item">
    <div class="cur-label">sell_close = BG_bid − BN_ask</div>
    <div id="cur_sell" class="cur-value sell">-</div>
  </div>
  <div class="meta">
    <div id="meta_count">0 / 10000</div>
    <div id="meta_time"></div>
    <div style="margin-top:4px;color:#6e7681;">滚轮缩放时间轴 · 双击重置</div>
  </div>
</div>

<div class="chart-wrap">
  <div id="chart"></div>
</div>

<script>
const CAPACITY = 10000;
const $ = id => document.getElementById(id);

// ---------- 列式数据：x 必须是【秒】 ----------
const tsArr = [];      // 秒（Unix epoch / 1000）
const buyArr = [];     // buy_close
const sellArr = [];    // sell_close

let u = null;
let userZoomed = false;

// ---------- 滚轮只缩 X，不碰 Y ----------
function xOnlyWheelZoom(factor) {
  return {
    hooks: {
      ready: [instance => {
        instance.over.addEventListener('wheel', e => {
          e.preventDefault();
          const sx = instance.scales.x;
          if (sx.min == null || sx.max == null) return;

          const rect = instance.over.getBoundingClientRect();
          if (rect.width <= 0) return;

          const cx = e.clientX - rect.left;
          const ratio = Math.max(0, Math.min(1, cx / rect.width));
          const span = sx.max - sx.min;
          if (span <= 0) return;

          const anchor = sx.min + span * ratio;
          const dir = e.deltaY > 0 ? 1 : -1;           // 向下滚放大，向上滚缩小
          const newSpan = span * (dir > 0 ? factor : 1 / factor);

          // 防止缩到 0 或无限放大
          if (newSpan < 1e-6) return;

          const newMin = anchor - (anchor - sx.min) * (newSpan / span);
          const newMax = newMin + newSpan;

          userZoomed = true;
          instance.setScale('x', { min: newMin, max: newMax });
          // 不调用 setScale('y', ...)，Y 保持当前范围
        }, { passive: false });
      }],
    },
  };
}

// ---------- 建图（延迟到有数据） ----------
function ensureChart() {
  if (u || tsArr.length === 0) return;
  if (typeof uPlot === 'undefined') {
    $('status').textContent = 'uPlot 脚本加载失败，请检查 CDN 或改为本地文件';
    return;
  }

  const el = $('chart');
  const width = el.clientWidth || 1180;

  const opts = {
    width,
    height: 520,
    scales: {
      x: { time: true },          // x = 秒，uPlot 自动转成本地时间刻度
      y: { auto: true },          // 初始由数据算范围；后续 setData(false) 时不会重算
    },
    series: [
      { label: 'time' },
      { label: 'buy_close',  stroke: '#3fb950', width: 1.5 },
      { label: 'sell_close', stroke: '#f85149', width: 1.5 },
    ],
    axes: [
      { stroke: '#8b949e', grid: { stroke: '#21262d' } },
      { stroke: '#8b949e', grid: { stroke: '#21262d' } },
    ],
    cursor: {
      drag: { x: true, y: false, setScale: false },
    },
    plugins: [xOnlyWheelZoom(0.75)],
  };

  u = new uPlot(opts, [tsArr, buyArr, sellArr], el);

  // 双击重置缩放，回到自动跟随
  el.addEventListener('dblclick', () => {
    userZoomed = false;
    if (u) u.setData([tsArr, buyArr, sellArr], true);
  });
}

// ---------- 数据入队 ----------
function pushTick(tick) {
  const sec = tick.ts / 1000;
  if (tsArr.length && tsArr[tsArr.length - 1] >= sec) return;
  tsArr.push(sec);
  buyArr.push(tick.buy_close);
  sellArr.push(tick.sell_close);

  while (tsArr.length > CAPACITY) {
    tsArr.shift(); buyArr.shift(); sellArr.shift();
  }
}

// ---------- 刷新图表 ----------
function flushChart() {
  if (!u) { ensureChart(); return; }

  // 未缩放：resetScales=true，自动跟随最新全量范围
  // 已缩放：resetScales=false + redraw，保持用户视图
  if (!userZoomed) {
    u.setData([tsArr, buyArr, sellArr], true);
  } else {
    u.setData([tsArr, buyArr, sellArr], false);
    u.redraw();
  }
}

function updateHeader() {
  const last = tsArr.length - 1;
  if (last < 0) return;
  $('cur_buy').textContent  = buyArr[last].toFixed(4);
  $('cur_sell').textContent = sellArr[last].toFixed(4);
  $('meta_count').textContent = tsArr.length + ' / ' + CAPACITY;
  const ms = Math.round(tsArr[last] * 1000);
  const d = new Date(ms);
  const mss = String(d.getMilliseconds()).padStart(3, '0');
  $('meta_time').textContent = '最后更新 ' + d.toLocaleTimeString() + '.' + mss;
  $('status').textContent = 'ts_ms = ' + ms;
}

// ---------- SSE ----------
const es = new EventSource('/stream');

es.addEventListener('batch', e => {
  try {
    const batch = JSON.parse(e.data);
    for (const tick of batch) pushTick(tick);
    flushChart();
    updateHeader();
  } catch (err) { console.error(err); }
});

es.onmessage = e => {
  try {
    const tick = JSON.parse(e.data);
    pushTick(tick);
    flushChart();
    updateHeader();
  } catch (err) { console.error(err); }
};

es.onerror = () => { $('status').textContent = '连接断开，自动重连中...'; };

window.addEventListener('resize', () => {
  if (!u) return;
  const el = $('chart');
  u.setSize({ width: el.clientWidth || 1180, height: 520 });
});
</script>
</body>
</html>
"""


# ---------- 入口 ----------
state = State()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XAU buy_close / sell_close Web 监控")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--poll", type=float, default=0.3)
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    poller = DBPoller(args.db)

    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/stream", handle_stream)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    print(f"[web] 打开浏览器访问: http://{args.host}:{args.port}")
    print(f"[web] 数据源: {args.db}  | 容量 {CAPACITY}  | poll={args.poll}s\n")

    try:
        await poll_task(poller, state, max(0.1, args.poll))
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[INFO] 已退出")