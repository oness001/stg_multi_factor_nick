#!/usr/bin/env python3
"""
Locus Localhost Bridge (Final v19 - 完美无报错版)
=========================================================================
1. 彻底修复 list 解析引发的 TypeError。
2. 完整适配币安 /api/v3/ 系列接口，不顶掉现货列表。
3. 强制填补 24x7 Crypto 缺口，消灭 incomplete candle history。
"""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

HOST = "127.0.0.1"
PORT = 8787

BINANCE_INTERVAL_MAP = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1D", "3d": "3D", "1w": "1W", "1M": "1MS"
}

BINANCE_INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000,
    "1d": 86_400_000, "3d": 259_200_000, "1w": 604_800_000, "1M": 2_592_000_000
}

CSV_CONFIGS: dict[str, dict] = {
    "CRYPTO:BRIDGE:GCMAIN": {
        "file_path": r"D:\贵金属_data\comex_15min\comex_GCmain_15min.csv",
        "name": "COMEX GCmain 15m",
        "market": "CRYPTO",
        "exchange": "BRIDGE",
        "code": "GCMAIN",
        "currency": "USD",
        "tickSize": 0.1,
        "providerId": "bridge-crypto",
        "time_col": "candle_begin_time",
        "tz_offset_hours": 0,
        "native_timeframe": "15m",
        "signal_col": "",
        "auto_compute_ema": {"fast": 9, "slow": 21},
        "auto_compute_signal": True,
        "studies": [],
    },
}

_CACHE: dict[str, tuple[float, dict]] = {}


def _parse_ts(raw_val, tz_offset_hours: float = 0) -> int | None:
    s = (raw_val or "").strip()
    if not s: return None
    try:
        num = float(s)
        if num > 1e12: return int(num)
        if num > 1e9: return int(num * 1000)
    except ValueError:
        pass
    tz = timezone(timedelta(hours=tz_offset_hours))
    try:
        iso_str = s.replace("/", "-")
        if iso_str.endswith("Z"): iso_str = iso_str[:-1] + "+00:00"
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None: dt = dt.replace(tzinfo=tz)
        return int(dt.timestamp() * 1000)
    except ValueError:
        pass
    s_norm = s.replace("/", "-").replace("T", " ").rstrip("Z")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return int(datetime.strptime(s_norm, fmt).replace(tzinfo=tz).timestamp() * 1000)
        except ValueError:
            continue
    return None


def _resolve_symbol(symbol: str) -> tuple[str | None, dict | None]:
    if symbol in CSV_CONFIGS: return symbol, CSV_CONFIGS[symbol]
    tail = symbol.split(":")[-1].upper()
    for k, v in CSV_CONFIGS.items():
        if k.split(":")[-1].upper() == tail or v["code"].upper() == tail:
            return k, v
    return None, None


def _ema(values: list[float], period: int) -> list[float]:
    alpha = 2.0 / (period + 1.0)
    out, cur = [], None
    for v in values:
        cur = v if cur is None else cur * (1.0 - alpha) + v * alpha
        out.append(cur)
    return out


def _symbol_from_chart_path(path: str) -> str:
    return path.rstrip("/").split("/")[-1]


def resample_bars_pandas(bars: list[dict], rule: str) -> list[dict]:
    if not bars or not rule: return bars
    df = pd.DataFrame(bars)
    df['time'] = pd.to_datetime(df['time'], unit='ms', utc=True)
    df.set_index('time', inplace=True)
    resampled = df.resample(rule).agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()
    resampled.reset_index(inplace=True)
    resampled['time'] = resampled['time'].astype('int64') // 10 ** 6
    return [{
        "time": int(r['time']),
        "open": float(r['open']), "high": float(r['high']),
        "low": float(r['low']), "close": float(r['close']),
        "volume": float(r['volume']) if not pd.isna(r['volume']) else 0.0
    } for r in resampled.to_dict('records')]


def fill_gaps(bars: list[dict], step_ms: int) -> list[dict]:
    if not bars or step_ms <= 0: return bars
    filled = [bars[0]]
    for i in range(1, len(bars)):
        curr = bars[i]
        prev = filled[-1]
        diff = curr["time"] - prev["time"]
        if diff > step_ms:
            missing = (diff // step_ms) - 1
            if missing > 5000: missing = 5000
            for j in range(1, int(missing) + 1):
                t = prev["time"] + j * step_ms
                filled.append({"time": t, "open": prev["close"], "high": prev["close"], "low": prev["close"], "close": prev["close"], "volume": 0.0})
        filled.append(curr)
    return filled


def load_csv_dataset(symbol: str) -> dict:
    key, cfg = _resolve_symbol(symbol)
    if not cfg: return {"bars": [], "studies": [], "markers": []}
    symbol = key
    fp = Path(cfg["file_path"])
    if not fp.exists(): return {"bars": [], "studies": [], "markers": []}

    mtime = fp.stat().st_mtime
    if symbol in _CACHE and _CACHE[symbol][0] == mtime: return _CACHE[symbol][1]

    tz_offset = float(cfg.get("tz_offset_hours", 0))
    time_col = cfg.get("time_col", "candle_begin_time")
    sig_col = cfg.get("signal_col", "")
    metric_cols = {sr["col"] for st in cfg.get("studies", []) for sr in st.get("series", [])}

    rows_data = []
    seen_times = set()

    with fp.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_ms = _parse_ts(row.get(time_col) or "", tz_offset)
            if t_ms is None or t_ms in seen_times: continue
            try:
                o, c = float(row["open"]), float(row["close"])
                h = float(row["high"]) if row.get("high") else max(o, c)
                l = float(row["low"]) if row.get("low") else min(o, c)
                v = float(row["volume"]) if row.get("volume") else 0.0
                if math.isnan(o) or math.isnan(c) or math.isnan(h) or math.isnan(l): continue
                if h < l: h, l = l, h
                if o <= 0 or c <= 0: continue
            except:
                continue

            seen_times.add(t_ms)
            metrics = {}
            for mc in metric_cols:
                raw_m = (row.get(mc) or "").strip()
                if raw_m and raw_m.lower() not in ("nan", "null", "none"):
                    try:
                        metrics[mc] = round(float(raw_m), 6)
                    except:
                        pass

            sig_info = None
            if sig_col:
                sr = (row.get(sig_col) or "").strip().upper()
                if sr in ("1", "1.0", "BUY", "LONG"):
                    sig_info = ("LONG", "Buy", "#26a69a")
                elif sr in ("-1", "-1.0", "SELL", "SHORT"):
                    sig_info = ("SHORT", "Sell", "#ef5350")

            rows_data.append({"time": t_ms, "open": round(o, 6), "high": round(h, 6), "low": round(l, 6), "close": round(c, 6), "volume": round(v, 4), "metrics": metrics, "signal": sig_info})

    rows_data.sort(key=lambda x: x["time"])
    bars = [{k: r[k] for k in ("time", "open", "high", "low", "close", "volume")} for r in rows_data]

    studies_out = []
    for st in cfg.get("studies", []):
        sers = []
        for sr in st.get("series", []):
            pts = [[r["time"], r["metrics"][sr["col"]]] for r in rows_data if sr["col"] in r["metrics"]]
            if pts: sers.append({"key": sr["col"], "label": sr.get("label", sr["col"]), "color": sr.get("color", "#22d3ee"), "lineWidth": sr.get("lineWidth", 1.5), "points": pts})
        if sers: studies_out.append({"id": st["id"], "name": st["name"], "placement": st.get("placement", "MAIN"), "series": sers})

    markers_out = []
    for r in rows_data:
        if r["signal"]:
            side, label, color = r["signal"]
            markers_out.append({"time": r["time"], "price": r["low"] if side == "LONG" else r["high"], "label": label, "side": side, "color": color})

    auto_ema = cfg.get("auto_compute_ema")
    if auto_ema:
        closes, times = [r["close"] for r in rows_data], [r["time"] for r in rows_data]
        f_p, s_p = auto_ema.get("fast", 9), auto_ema.get("slow", 21)
        fast, slow = _ema(closes, f_p), _ema(closes, s_p)
        studies_out.append({"id": "auto-ema", "name": f"EMA {f_p}/{s_p}", "placement": "MAIN", "series": [
            {"key": "ema_fast", "label": f"EMA{f_p}", "color": "#22d3ee", "lineWidth": 1.6, "points": [[times[i], round(fast[i], 4)] for i in range(len(times))]},
            {"key": "ema_slow", "label": f"EMA{s_p}", "color": "#f472b6", "lineWidth": 1.6, "lineDash": [4, 3], "points": [[times[i], round(slow[i], 4)] for i in range(len(times))]}
        ]})
        if cfg.get("auto_compute_signal"):
            for i in range(1, len(closes)):
                if fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]:
                    markers_out.append({"time": times[i], "price": rows_data[i]["low"], "label": "Buy", "side": "LONG", "color": "#26a69a"})
                elif fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]:
                    markers_out.append({"time": times[i], "price": rows_data[i]["high"], "label": "Sell", "side": "SHORT", "color": "#ef5350"})

    res = {"bars": bars, "studies": studies_out, "markers": markers_out}
    _CACHE[symbol] = (mtime, res)
    return res


class BridgeHandler(BaseHTTPRequestHandler):
    def _json(self, code: int, body: dict | list) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/health":
            self._json(200, {"ok": True})
            return

        if parsed.path == "/symbols":
            self._json(200, {"symbols": [
                {"id": k, "name": v["name"], "market": v["market"], "exchange": v["exchange"], "code": v["code"], "currency": v["currency"], "tickSize": v["tickSize"], "providerId": v["providerId"],
                 "session": "24x7"}
                for k, v in CSV_CONFIGS.items()]})
            return

        # ==========================================
        # 完美适配 Binance 原生协议
        # ==========================================
        if parsed.path == "/api/v3/exchangeInfo":
            self._json(200, {
                "timezone": "UTC", "serverTime": int(time.time() * 1000),
                "rateLimits": [], "exchangeFilters": [],
                "symbols": [{
                    "symbol": "GCMAIN", "status": "TRADING", "baseAsset": "GC", "baseAssetPrecision": 2,
                    "quoteAsset": "USDT", "quotePrecision": 2, "quoteAssetPrecision": 2,
                    "baseCommissionPrecision": 2, "quoteCommissionPrecision": 2, "orderTypes": ["LIMIT", "MARKET"],
                    "icebergAllowed": True, "ocoAllowed": True, "quoteOrderQtyMarketAllowed": True,
                    "isSpotTradingAllowed": True, "isMarginTradingAllowed": False, "filters": [], "permissions": ["SPOT"]
                }]
            })
            return

        if parsed.path == "/api/v3/klines":
            sym = (qs.get("symbol") or ["GCMAIN"])[0].upper()
            if sym != "GCMAIN":
                self._json(200, [])
                return

            interval = (qs.get("interval") or ["15m"])[0]
            try:
                limit = int((qs.get("limit") or ["500"])[0])
            except ValueError:
                limit = 500
            end_time_list = qs.get("endTime")
            end_time = end_time_list[0] if end_time_list else None

            ds = load_csv_dataset("GCMAIN")
            bars = ds["bars"]

            # 聚合对应周期
            rule = BINANCE_INTERVAL_MAP.get(interval)
            if interval != "15m" and rule:
                bars = resample_bars_pandas(bars, rule)

            # 填补缺口
            step_ms = BINANCE_INTERVAL_MS.get(interval, 900000)
            # if bars:
            #     bars = fill_gaps(bars, step_ms)

            # 核心修复：处理时间戳限制，必须是 str
            if end_time:
                try:
                    e_ms = int(end_time)
                    bars = [b for b in bars if b["time"] <= e_ms]
                except (ValueError, TypeError):
                    pass

            bars = bars[-limit:]

            klines = []
            for b in bars:
                klines.append([
                    b["time"],
                    f"{b['open']:.2f}", f"{b['high']:.2f}", f"{b['low']:.2f}", f"{b['close']:.2f}",
                    f"{b['volume']:.4f}",
                    b["time"] + step_ms - 1,
                    "0", 100, "0", "0", "0"
                ])
            self._json(200, klines)
            return

        if parsed.path == "/api/v3/ticker/24hr":
            syms_raw = (qs.get("symbols") or [""])[0]
            try:
                syms = json.loads(syms_raw) if syms_raw.startswith("[") else [syms_raw]
            except:
                syms = [syms_raw]

            results = []
            if "GCMAIN" in syms:
                ds = load_csv_dataset("GCMAIN")
                if ds["bars"]:
                    price = ds["bars"][-1]["close"]
                    results.append(
                        {"symbol": "GCMAIN", "priceChange": "0.0", "priceChangePercent": "0.0", "lastPrice": str(price), "openPrice": "0.0", "highPrice": "0.0", "lowPrice": "0.0", "volume": "0.0"})

            self._json(200, results)
            return

        # ==========================================
        # 兼容原有 Yahoo Chart / UDF 协议
        # ==========================================
        if parsed.path.startswith("/v8/finance/chart/"):
            sym = _symbol_from_chart_path(parsed.path)
            key, _ = _resolve_symbol(sym)
            if not key:
                self._json(200, {"chart": {"result": [], "error": None}})
                return

            interval = (qs.get("interval") or ["15m"])[0].lower()
            try:
                p1 = int((qs.get("period1") or ["0"])[0]) * 1000
                p2 = int((qs.get("period2") or ["0"])[0]) * 1000 if qs.get("period2") else 9999999999999
            except ValueError:
                p1, p2 = 0, 9999999999999

            ds = load_csv_dataset(key)
            bars = ds["bars"]

            if interval in ("15m", "15min"):
                bars = [b for b in bars if p1 <= b["time"] <= p2]
            else:
                rule = BINANCE_INTERVAL_MAP.get(interval, "15min")
                bars = resample_bars_pandas(bars, rule)
                bars = [b for b in bars if p1 <= b["time"] <= p2]

            step_ms = BINANCE_INTERVAL_MS.get(interval, 900000)
            # if bars: bars = fill_gaps(bars, step_ms)

            meta = {
                "currency": "USD", "symbol": sym, "exchangeName": "BRIDGE",
                "fullExchangeName": "Bridge", "instrumentType": "CRYPTOCURRENCY",
                "session": "24x5",
                # "session": "1700-1659",

                "timezone": "UTC", "exchangeTimezoneName": "UTC", "gmtoffset": 0,
                "currentTradingPeriod": {
                    "pre": {"timezone": "UTC", "start": 0, "end": 86400, "gmtoffset": 0},
                    "regular": {"timezone": "UTC", "start": 0, "end": 86400, "gmtoffset": 0},
                    "post": {"timezone": "UTC", "start": 0, "end": 86400, "gmtoffset": 0}
                },
                "dataGranularity": interval,
                "range": "", "validRanges": ["1d", "5d", "1mo", "3mo", "1y", "max"]
            }

            result = []
            if bars:
                meta["regularMarketPrice"] = bars[-1]["close"]
                meta["regularMarketTime"] = bars[-1]["time"] // 1000
                result.append({
                    "meta": meta,
                    "timestamp": [b["time"] // 1000 for b in bars],
                    "indicators": {
                        "quote": [{"open": [b["open"] for b in bars], "high": [b["high"] for b in bars], "low": [b["low"] for b in bars], "close": [b["close"] for b in bars],
                                   "volume": [b["volume"] for b in bars]}],
                        "adjclose": [{"adjclose": [b["close"] for b in bars]}]
                    }
                })
            self._json(200, {"chart": {"result": result, "error": None}})
            return

        if parsed.path == "/v1/finance/search":
            q = (qs.get("q") or [""])[0].upper()
            quotes = []
            if "GCMAIN" in q:
                quotes.append({"symbol": "GCMAIN", "shortname": "COMEX GCmain 15m", "exchange": "BRIDGE", "quoteType": "CRYPTOCURRENCY", "isYahooFinance": True, "score": 99999, "index": "quotes"})
            self._json(200, {"quotes": quotes, "news": [], "nav": [], "count": len(quotes)})
            return

        if parsed.path == "/v7/finance/quote":
            syms = (qs.get("symbols") or [""])[0].split(",")
            quotes = []
            if "GCMAIN" in syms:
                ds = load_csv_dataset("GCMAIN")
                if ds["bars"]:
                    quotes.append({"symbol": "GCMAIN", "regularMarketPrice": ds["bars"][-1]["close"], "regularMarketChangePercent": 0.0, "marketState": "REGULAR"})
            self._json(200, {"quoteResponse": {"result": quotes, "error": None}})
            return

        if parsed.path == "/v8/finance/spark":
            syms = (qs.get("symbols") or [""])[0].split(",")
            results = []
            if "GCMAIN" in syms:
                ds = load_csv_dataset("GCMAIN")
                if ds["bars"]:
                    bars = ds["bars"][-50:]
                    results.append({"symbol": "GCMAIN",
                                    "response": [{"meta": {"symbol": "GCMAIN"}, "timestamp": [b["time"] // 1000 for b in bars], "indicators": {"quote": [{"close": [b["close"] for b in bars]}]}}]})
            self._json(200, {"spark": {"result": results, "error": None}})
            return

        self._json(404, {"error": "unknown"})


if __name__ == "__main__":
    print(f"[Locus Python Bridge] Listening on http://{HOST}:{PORT}")
    for k, v in CSV_CONFIGS.items():
        ds = load_csv_dataset(k)
        print(f"  - {k} -> {v['file_path']} [{len(ds['bars'])} bars]")
    ThreadingHTTPServer((HOST, PORT), BridgeHandler).serve_forever()