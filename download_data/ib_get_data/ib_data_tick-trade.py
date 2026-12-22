#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IB GC2702 / GC2704 L1 盘口监控 + 跨期价差模拟交易，写入 SQLite。

交易规则：
1. buy_close < -30：先市价卖 04，成交后买 02，开 1 组；最多 5 组。
2. sell_close > -28.1：先市价买 04，成交后卖 02，平 1 组；一组一组平。
3. 全部市价单（对手价），每次 1 手。
"""

import asyncio
import math
import sqlite3
import time
from datetime import datetime, timezone
from typing import Optional

from ib_async import IB, Future, MarketOrder


# =========================
# 配置区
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

WRITE_INTERVAL_MS = 250
MAX_SKEW_MS = 30_000

MARKET_DATA_TYPE = 4        # 1=实时, 2=冻结, 3=延迟, 4=延迟冻结
REQUIRE_VOLUME = True
MIN_VOLUME = 0.0
REQUIRE_QUOTE_TIME = True
QUIET = False

# =========================
# 交易配置
# =========================
ENABLE_TRADING = True             # 先确认是模拟账号再保持 True
BUY_OPEN_THRESHOLD = -30.1        # buy_close < -30 开仓
SELL_CLOSE_THRESHOLD = -27.9      # sell_close > -28.1 平仓
MAX_GROUPS = 5                    # 最多 5 组
TRADE_QTY = 1                     # 每次 1 手
TRADE_COOLDOWN_MS = 1000           # 每组完成后冷却，再接受下一次信号
LEG_TIMEOUT_SEC = 4.0             # 单腿市价单等待成交超时
MAX_RETRIES = 5                   # 市价单重试次数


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


def to_ms(dt) -> Optional[int]:
    if not isinstance(dt, datetime):
        return None
    if dt.year < 2000:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def quote_ms(ticker, recv_ms: Optional[float]) -> Optional[int]:
    ms = to_ms(getattr(ticker, "time", None))
    if ms is not None:
        return ms
    if REQUIRE_QUOTE_TIME:
        return None
    if recv_ms is None:
        return None
    return int(recv_ms)


def trade_filled_qty(trade) -> float:
    v = getattr(trade.orderStatus, "filled", None)
    if v is None:
        return 0.0
    try:
        v = float(v)
    except Exception:
        return 0.0
    return v if math.isfinite(v) else 0.0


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
# 交易执行
# =========================
class SpreadTrader:
    def __init__(self, ib: IB, near: Future, far: Future):
        self.ib = ib
        self.near = near
        self.far = far
        self.spread_pos = 0

    def sync_position_from_ib(self):
        near_pos = 0
        far_pos = 0
        positions = []
        try:
            positions = self.ib.positions()
        except Exception as e:
            print(f"[TRADE][WARN] 读取持仓失败: {e}", flush=True)

        for p in positions:
            cid = getattr(p.contract, "conId", None)
            if cid == self.near.conId:
                near_pos = int(round(p.position))
            elif cid == self.far.conId:
                far_pos = int(round(p.position))

        if near_pos < 0 or far_pos > 0:
            print(
                f"[TRADE][WARN] 检测到非策略方向持仓 near={near_pos}, far={far_pos}，"
                f"策略只处理 多02/空04，spread_pos 置 0",
                flush=True,
            )
            self.spread_pos = 0
        else:
            self.spread_pos = max(0, min(near_pos, -far_pos))
            if near_pos != -far_pos:
                print(
                    f"[TRADE][WARN] 两腿持仓不一致 near={near_pos}, far={far_pos}，"
                    f"按已配对 {self.spread_pos} 组处理",
                    flush=True,
                )

        print(
            f"[TRADE] 启动同步持仓: near={near_pos}, far={far_pos}, "
            f"spread_pos={self.spread_pos}",
            flush=True,
        )

    async def _execute_market_leg(self, contract, action: str, qty: int, label: str) -> bool:
        for attempt in range(1, MAX_RETRIES + 1):
            order = MarketOrder(action, qty)
            # 关键修复：显式指定有效时间，避免 IB Error 10052
            order.tif = "DAY"
            order.outsideRth = True
            order.transmit = True

            trade = self.ib.placeOrder(contract, order)
            deadline = time.monotonic() + LEG_TIMEOUT_SEC

            while time.monotonic() < deadline:
                filled = trade_filled_qty(trade)
                status = trade.orderStatus.status

                if filled >= qty or status == "Filled":
                    print(
                        f"[TRADE] {label} 成交: {action} {qty}手 "
                        f"status={status} filled={filled}",
                        flush=True,
                    )
                    return True

                if trade.isDone() and filled < qty:
                    break

                await asyncio.sleep(0.05)

            filled = trade_filled_qty(trade)
            status = trade.orderStatus.status
            if filled >= qty or status == "Filled":
                print(
                    f"[TRADE] {label} 成交: {action} {qty}手 "
                    f"status={status} filled={filled}",
                    flush=True,
                )
                return True

            # 订单已终结（Cancelled/Inactive 等）时不再撤单，避免 Error 10147
            if not trade.isDone():
                try:
                    self.ib.cancelOrder(order)
                except Exception:
                    pass
                await asyncio.sleep(0.2)

            filled = trade_filled_qty(trade)
            if filled >= qty or trade.orderStatus.status == "Filled":
                print(
                    f"[TRADE] {label} 撤单前已成交: {action} {qty}手 filled={filled}",
                    flush=True,
                )
                return True

            print(
                f"[TRADE][WARN] {label} {action} 第{attempt}次未成交 "
                f"(status={status}, filled={filled})，重试市价单",
                flush=True,
            )

        return False

    async def open_one_group(self) -> bool:
        if self.spread_pos >= MAX_GROUPS:
            return False

        print(
            f"[TRADE] 触发开仓：先卖 {self.far.localSymbol} {TRADE_QTY}手 -> "
            f"再买 {self.near.localSymbol} {TRADE_QTY}手 "
            f"(当前 spread_pos={self.spread_pos})",
            flush=True,
        )

        ok_far = await self._execute_market_leg(
            self.far, "SELL", TRADE_QTY, f"开仓卖 {self.far.localSymbol}"
        )
        if not ok_far:
            print(
                f"[TRADE][ERROR] 开仓失败：远月 {self.far.localSymbol} 未成交，"
                f"不发送近月腿",
                flush=True,
            )
            return False

        ok_near = await self._execute_market_leg(
            self.near, "BUY", TRADE_QTY, f"开仓买 {self.near.localSymbol}"
        )
        if not ok_near:
            print(
                f"[TRADE][CRITICAL] 裸腿风险：远月 {self.far.localSymbol} 已卖，"
                f"近月 {self.near.localSymbol} 未成交",
                flush=True,
            )
            return False

        self.spread_pos += 1
        print(
            f"[TRADE] 开仓完成，spread_pos={self.spread_pos}/{MAX_GROUPS}",
            flush=True,
        )
        return True

    async def close_one_group(self) -> bool:
        if self.spread_pos <= 0:
            return False

        print(
            f"[TRADE] 触发平仓：先买 {self.far.localSymbol} {TRADE_QTY}手 -> "
            f"再卖 {self.near.localSymbol} {TRADE_QTY}手 "
            f"(当前 spread_pos={self.spread_pos})",
            flush=True,
        )

        ok_far = await self._execute_market_leg(
            self.far, "BUY", TRADE_QTY, f"平仓买 {self.far.localSymbol}"
        )
        if not ok_far:
            print(
                f"[TRADE][ERROR] 平仓失败：远月 {self.far.localSymbol} 未成交，"
                f"不发送近月腿",
                flush=True,
            )
            return False

        ok_near = await self._execute_market_leg(
            self.near, "SELL", TRADE_QTY, f"平仓卖 {self.near.localSymbol}"
        )
        if not ok_near:
            print(
                f"[TRADE][CRITICAL] 裸腿风险：远月 {self.far.localSymbol} 已买，"
                f"近月 {self.near.localSymbol} 未成交",
                flush=True,
            )
            return False

        self.spread_pos -= 1
        print(
            f"[TRADE] 平仓完成，spread_pos={self.spread_pos}/{MAX_GROUPS}",
            flush=True,
        )
        return True


# =========================
# 行情监控
# =========================
class SpreadMonitor:
    def __init__(
        self,
        ib: IB,
        near_contract: Future,
        far_contract: Future,
        db: SpreadDatabase,
        trader: SpreadTrader,
    ):
        self.ib = ib
        self.near = near_contract
        self.far = far_contract
        self.db = db
        self.trader = trader

        self.interval_ms = max(int(WRITE_INTERVAL_MS), 300)
        self.last_write_mono_ms = 0.0

        self.t_near = None
        self.t_far = None
        self.near_recv_ms = None
        self.far_recv_ms = None

        self._busy = False
        self._task = None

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

    async def _run_open_task(self):
        try:
            await self.trader.open_one_group()
        except Exception as e:
            print(f"[TRADE][ERROR] 开仓任务异常: {e}", flush=True)
        finally:
            await asyncio.sleep(TRADE_COOLDOWN_MS / 1000.0)
            self._busy = False

    async def _run_close_task(self):
        try:
            await self.trader.close_one_group()
        except Exception as e:
            print(f"[TRADE][ERROR] 平仓任务异常: {e}", flush=True)
        finally:
            await asyncio.sleep(TRADE_COOLDOWN_MS / 1000.0)
            self._busy = False

    def snapshot_and_write(self):
        now_mono_ms = time.monotonic() * 1000.0
        if now_mono_ms - self.last_write_mono_ms < self.interval_ms:
            return

        t1, t2 = self.t_near, self.t_far
        if t1 is None or t2 is None:
            return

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

        if not (near_bid < near_ask and far_bid < far_ask):
            return

        near_bid_size = to_float(getattr(t1, "bidSize", None))
        near_ask_size = to_float(getattr(t1, "askSize", None))
        far_bid_size = to_float(getattr(t2, "bidSize", None))
        far_ask_size = to_float(getattr(t2, "askSize", None))

        sizes = (near_bid_size, near_ask_size, far_bid_size, far_ask_size)
        if any(x is None or x <= 0 for x in sizes):
            return

        near_volume = to_float(getattr(t1, "volume", None))
        far_volume = to_float(getattr(t2, "volume", None))

        if near_volume is not None and near_volume < MIN_VOLUME:
            near_volume = None
        if far_volume is not None and far_volume < MIN_VOLUME:
            far_volume = None

        if REQUIRE_VOLUME and (near_volume is None or far_volume is None):
            return

        near_ms = quote_ms(t1, self.near_recv_ms)
        far_ms = quote_ms(t2, self.far_recv_ms)
        if near_ms is None or far_ms is None:
            return

        skew_ms = abs(int(near_ms) - int(far_ms))
        if skew_ms > MAX_SKEW_MS:
            return

        buy_close = near_ask - far_bid
        sell_close = near_bid - far_ask

        buy_value = min(near_ask_size, far_bid_size)
        sell_value = min(near_bid_size, far_ask_size)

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
                f"VALUE B={buy_value:.0f} S={sell_value:.0f} | "
                f"POS={self.trader.spread_pos}",
                flush=True,
            )

        # 触发交易检查：串行执行，每次只处理一组
        if ENABLE_TRADING and not self._busy:
            pos = self.trader.spread_pos

            if pos < MAX_GROUPS and buy_close < BUY_OPEN_THRESHOLD:
                self._busy = True
                self._task = asyncio.create_task(self._run_open_task())

            elif pos > 0 and sell_close > SELL_CLOSE_THRESHOLD:
                self._busy = True
                self._task = asyncio.create_task(self._run_close_task())

    def close(self):
        if self._task is not None and not self._task.done():
            self._task.cancel()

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
    print(f"Trading enabled: {ENABLE_TRADING}", flush=True)
    print(
        f"Open: buy_close < {BUY_OPEN_THRESHOLD} | "
        f"Close: sell_close > {SELL_CLOSE_THRESHOLD} | "
        f"MaxGroups: {MAX_GROUPS}",
        flush=True,
    )

    db = SpreadDatabase(DB_PATH, TABLE_NAME)
    trader = SpreadTrader(ib, near, far)
    trader.sync_position_from_ib()

    monitor = SpreadMonitor(ib, near, far, db, trader)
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