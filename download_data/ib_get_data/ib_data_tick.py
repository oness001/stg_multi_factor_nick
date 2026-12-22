#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IB GC2702 / GC2704 L1 盘口监控，实时合成跨期价差并写入 SQLite。

配置全部在脚本顶部，直接运行：
    python ib_data_tick.py

逻辑：
1. 任一腿 ticker 更新时，读取两腿当前最新快照；
2. 校验价格、bid<ask、bidSize/askSize>0、volume、两腿时间差；
3. 任一条件不满足直接跳过，等下一次更新；
4. 满足条件后按 WRITE_INTERVAL_MS 节流写入 SQLite。
"""

import asyncio
import math
import sqlite3
import time
from datetime import datetime, timezone
from typing import Optional

from ib_async import IB, Future


# =========================
# 配置区：直接改这里
# =========================
HOST = "127.0.0.1"
PORT = 7497                 # TWS paper=7497, TWS live=7496; Gateway paper=4002, live=4001
CLIENT_ID = 1

NEAR_MONTH = "202702"       # GC2702
FAR_MONTH = "202704"        # GC2704
EXCHANGE = "COMEX"
CURRENCY = "USD"

DB_PATH = "gc_spread.sqlite"
TABLE_NAME = "gc_spread_l1"

WRITE_INTERVAL_MS = 500     # 落库最小间隔；代码强制 >=300ms
MAX_SKEW_MS = 30_000        # 两腿行情时间差上限：60 秒

MARKET_DATA_TYPE = 4        # 1=实时, 2=冻结, 3=延迟, 4=延迟冻结
REQUIRE_VOLUME = True       # 是否要求 volume 有效；延迟数据没有 volume 时可改 False
MIN_VOLUME = 0.0            # volume 下限；要求成交量 >0 可改成 1.0
REQUIRE_QUOTE_TIME = True   # 是否要求 Ticker.time 可用；True 时缺失就跳过
QUIET = False               # True 不打印成功行


# =========================
# 工具函数
# =========================
def to_float(x) -> Optional[float]:
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return v


def valid_price(x) -> bool:
    v = to_float(x)
    return v is not None and v > 0


def valid_size(x) -> bool:
    v = to_float(x)
    return v is not None and v >= 0


def valid_volume(x) -> bool:
    v = to_float(x)
    return v is not None and v >= MIN_VOLUME


def to_ms(dt) -> Optional[int]:
    """Ticker.time -> 毫秒时间戳；不可用返回 None。"""
    if not isinstance(dt, datetime):
        return None
    if dt.year < 2000:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def quote_ms(ticker, recv_ms: Optional[float]) -> Optional[int]:
    """
    优先使用 Ticker.time 作为行情时间；
    如果 REQUIRE_QUOTE_TIME=True 且 time 不可用，返回 None（跳过）；
    否则用本地接收时间兜底。
    """
    ms = to_ms(getattr(ticker, "time", None))
    if ms is not None:
        return ms
    if REQUIRE_QUOTE_TIME:
        return None
    if recv_ms is None:
        return None
    return int(recv_ms)


# =========================
# SQLite
# =========================
class SpreadDatabase:
    def __init__(self, path: str, table: str):
        self.table = table
        self.conn = sqlite3.connect(path, timeout=10)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self._create_table()

    def _create_table(self):
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                ts_local TEXT NOT NULL,
                ts_epoch_ms INTEGER NOT NULL,

                near_symbol TEXT,
                far_symbol TEXT,

                near_bid REAL,
                near_ask REAL,
                near_bid_size REAL,
                near_ask_size REAL,
                near_volume REAL,
                near_last_size REAL,

                far_bid REAL,
                far_ask REAL,
                far_bid_size REAL,
                far_ask_size REAL,
                far_volume REAL,
                far_last_size REAL,

                buy_close REAL,
                sell_close REAL,
                buy_value REAL,
                sell_value REAL,

                near_time_ms INTEGER,
                far_time_ms INTEGER,
                skew_ms INTEGER
            )
            """
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.table}_ts "
            f"ON {self.table}(ts_epoch_ms)"
        )
        self.conn.commit()

    def insert(self, row: dict):
        columns = [
            "ts_local", "ts_epoch_ms",
            "near_symbol", "far_symbol",
            "near_bid", "near_ask", "near_bid_size", "near_ask_size",
            "near_volume", "near_last_size",
            "far_bid", "far_ask", "far_bid_size", "far_ask_size",
            "far_volume", "far_last_size",
            "buy_close", "sell_close", "buy_value", "sell_value",
            "near_time_ms", "far_time_ms", "skew_ms",
        ]
        placeholders = ",".join("?" for _ in columns)
        sql = (
            f"INSERT INTO {self.table} ({','.join(columns)}) "
            f"VALUES ({placeholders})"
        )
        self.conn.execute(sql, tuple(row[c] for c in columns))
        self.conn.commit()

    def close(self):
        try:
            self.conn.commit()
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass


# =========================
# 监控与校验
# =========================
class SpreadMonitor:
    def __init__(self, ib: IB, near_contract: Future, far_contract: Future, db: SpreadDatabase):
        self.ib = ib
        self.near = near_contract
        self.far = far_contract
        self.db = db

        self.interval_ms = max(int(WRITE_INTERVAL_MS), 300)
        self.last_write_mono_ms = 0.0

        self.t_near = None
        self.t_far = None

        self.near_recv_ms = None
        self.far_recv_ms = None

    def start(self):
        self.t_near = self.ib.reqMktData(self.near, "", False, False)
        self.t_far = self.ib.reqMktData(self.far, "", False, False)

        self.t_near.updateEvent += self._on_update
        self.t_far.updateEvent += self._on_update

    def _on_update(self, ticker):
        now_ms = time.time() * 1000.0
        if ticker is self.t_near:
            self.near_recv_ms = now_ms
        elif ticker is self.t_far:
            self.far_recv_ms = now_ms

        self.snapshot_and_write()

    def snapshot_and_write(self):
        now_mono_ms = time.monotonic() * 1000.0
        if now_mono_ms - self.last_write_mono_ms < self.interval_ms:
            return

        t1, t2 = self.t_near, self.t_far
        if t1 is None or t2 is None:
            return

        # 1) 价格有效
        if not (
            valid_price(getattr(t1, "bid", None))
            and valid_price(getattr(t1, "ask", None))
            and valid_price(getattr(t2, "bid", None))
            and valid_price(getattr(t2, "ask", None))
        ):
            return

        near_bid = float(t1.bid)
        near_ask = float(t1.ask)
        far_bid = float(t2.bid)
        far_ask = float(t2.ask)

        # 2) 盘口不能倒挂/锁价
        if not (near_bid < near_ask and far_bid < far_ask):
            return

        # 3) 盘口深度必须 > 0
        near_bid_size = to_float(getattr(t1, "bidSize", None))
        near_ask_size = to_float(getattr(t1, "askSize", None))
        far_bid_size = to_float(getattr(t2, "bidSize", None))
        far_ask_size = to_float(getattr(t2, "askSize", None))

        sizes = (near_bid_size, near_ask_size, far_bid_size, far_ask_size)
        if any(x is None or x <= 0 for x in sizes):
            return

        # 4) 成交量校验
        near_volume = to_float(getattr(t1, "volume", None))
        far_volume = to_float(getattr(t2, "volume", None))

        if near_volume is not None and near_volume < MIN_VOLUME:
            near_volume = None
        if far_volume is not None and far_volume < MIN_VOLUME:
            far_volume = None

        if REQUIRE_VOLUME and (near_volume is None or far_volume is None):
            return

        # 5) 两腿行情时间差
        near_ms = quote_ms(t1, self.near_recv_ms)
        far_ms = quote_ms(t2, self.far_recv_ms)
        if near_ms is None or far_ms is None:
            return

        skew_ms = abs(int(near_ms) - int(far_ms))
        if skew_ms > MAX_SKEW_MS:
            return

        # 6) 合成价差与可成交量
        buy_close = near_ask - far_bid      # 买近月、卖远月
        sell_close = near_bid - far_ask     # 卖近月、买远月

        buy_value = min(near_ask_size, far_bid_size)
        sell_value = min(near_bid_size, far_ask_size)

        # lastSize 仅记录，不作为必须校验
        near_last_size = to_float(getattr(t1, "lastSize", None))
        far_last_size = to_float(getattr(t2, "lastSize", None))
        if near_last_size is not None and near_last_size < 0:
            near_last_size = None
        if far_last_size is not None and far_last_size < 0:
            far_last_size = None

        now = datetime.now().astimezone()
        row = {
            "ts_local": now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "ts_epoch_ms": int(now.timestamp() * 1000),

            "near_symbol": self.near.localSymbol,
            "far_symbol": self.far.localSymbol,

            "near_bid": near_bid,
            "near_ask": near_ask,
            "near_bid_size": near_bid_size,
            "near_ask_size": near_ask_size,
            "near_volume": near_volume,
            "near_last_size": near_last_size,

            "far_bid": far_bid,
            "far_ask": far_ask,
            "far_bid_size": far_bid_size,
            "far_ask_size": far_ask_size,
            "far_volume": far_volume,
            "far_last_size": far_last_size,

            "buy_close": buy_close,
            "sell_close": sell_close,
            "buy_value": buy_value,
            "sell_value": sell_value,

            "near_time_ms": int(near_ms),
            "far_time_ms": int(far_ms),
            "skew_ms": int(skew_ms),
        }

        self.db.insert(row)
        self.last_write_mono_ms = now_mono_ms

        if not QUIET:
            print(
                f"{row['ts_local']} skew={skew_ms}ms | "
                f"N {near_bid:.1f}/{near_ask:.1f} "
                f"({near_bid_size:.0f}/{near_ask_size:.0f}) vol={near_volume} | "
                f"F {far_bid:.1f}/{far_ask:.1f} "
                f"({far_bid_size:.0f}/{far_ask_size:.0f}) vol={far_volume} | "
                f"BUY_CLOSE={buy_close:.2f} SELL_CLOSE={sell_close:.2f} | "
                f"VALUE B={buy_value:.0f} S={sell_value:.0f}",
                flush=True,
            )

    def close(self):
        for t in (self.t_near, self.t_far):
            if t is not None:
                try:
                    t.updateEvent -= self._on_update
                except Exception:
                    pass

        for c in (self.near, self.far):
            try:
                self.ib.cancelMktData(c)
            except Exception:
                pass


# =========================
# 主程序
# =========================
async def main():
    ib = IB()

    def on_error(reqId, errorCode, errorString, contract):
        if errorCode in (354, 10167, 10168):
            print(f"[IB {errorCode}] 行情权限/延迟数据提示: {errorString}", flush=True)
        else:
            print(f"[IB {errorCode}] {errorString}", flush=True)

    ib.errorEvent += on_error

    await ib.connectAsync(HOST, PORT, clientId=CLIENT_ID, timeout=10)
    ib.reqMarketDataType(MARKET_DATA_TYPE)

    near = Future(
        symbol="GC",
        lastTradeDateOrContractMonth=NEAR_MONTH,
        exchange=EXCHANGE,
        currency=CURRENCY,
    )
    far = Future(
        symbol="GC",
        lastTradeDateOrContractMonth=FAR_MONTH,
        exchange=EXCHANGE,
        currency=CURRENCY,
    )

    qualified = await ib.qualifyContractsAsync(near, far)
    if len(qualified) < 2 or qualified[0] is None or qualified[1] is None:
        raise RuntimeError("合约 qualify 失败，请检查月份、交易所和行情权限")

    near, far = qualified[0], qualified[1]

    print(f"Near: {near.localSymbol} conId={near.conId}", flush=True)
    print(f"Far : {far.localSymbol} conId={far.conId}", flush=True)
    print(f"DB  : {DB_PATH} / table={TABLE_NAME}", flush=True)
    print(f"Interval: {max(WRITE_INTERVAL_MS, 300)} ms", flush=True)
    print(f"Max skew: {MAX_SKEW_MS} ms", flush=True)
    print(f"Require volume: {REQUIRE_VOLUME}", flush=True)
    print(f"Require quote time: {REQUIRE_QUOTE_TIME}", flush=True)

    db = SpreadDatabase(DB_PATH, TABLE_NAME)
    monitor = SpreadMonitor(ib, near, far, db)
    monitor.start()

    try:
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.close()
        db.close()
        ib.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass