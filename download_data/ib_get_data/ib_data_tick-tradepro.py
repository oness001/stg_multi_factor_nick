#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IB GC 近远月 L1 盘口监控 + 跨期价差双向交易 + SQLite 落库。

价差约定与 IB 原生一致：价差 = 远月 - 近月
- sell_close = far_bid - near_ask   （卖出价差：卖远月 / 买近月）
- buy_close  = far_ask - near_bid   （买入价差：买远月 / 卖近月）

交易规则：
- sell_close / combo_bid > SELL_THRESHOLD：持续卖出价差（先平多，再开空），最多 -MAX_GROUPS
- buy_close  / combo_ask < BUY_THRESHOLD ：持续买入价差（先平空，空仓后开多），最多 +MAX_GROUPS

spread_pos:
- > 0 : 多头价差（买远月 / 卖近月）
- < 0 : 空头价差（卖远月 / 买近月）
- 范围 [-MAX_GROUPS, +MAX_GROUPS]
"""

import asyncio
import math
import sqlite3
import time
from datetime import datetime, timezone
from typing import Optional, Dict

from ib_async import IB, Future, MarketOrder, Bag, ComboLeg, TagValue


# =========================
# 配置区
# =========================
HOST = "127.0.0.1"
PORT = 7497                 # TWS paper=7497, live=7496; Gateway paper=4002, live=4001
CLIENT_ID = 1

NEAR_MONTH = "202702"       # GC2702
FAR_MONTH = "202704"        # GC2704
EXCHANGE = "COMEX"
EXCHANGE_bag = "SMART"      # NonGuaranteed 组合单必须走 SMART
CURRENCY = "USD"

DB_PATH = "gc_spread.sqlite"
TABLE_NAME = "gc_spread_l1"
TRADE_TABLE = "gc_spread_trades"

WRITE_INTERVAL_MS = 250
MAX_SKEW_MS = 10_000

MARKET_DATA_TYPE = 4        # 1=实时, 2=冻结, 3=延迟, 4=延迟冻结
REQUIRE_VOLUME = True
MIN_VOLUME = 0.0
REQUIRE_QUOTE_TIME = True
QUIET = False

# =========================
# 交易配置（IB 口径：远月 - 近月）
# =========================
ENABLE_TRADING = True
USE_COMBO_ORDER = True
COMBO_NON_GUARANTEED = True

# True: 用 IB 原生组合盘口 combo_bid/combo_ask 触发交易
# False: 用单腿合成 sell_close/buy_close 触发交易
USE_NATIVE_DATA = True

SELL_THRESHOLD = 30      # 卖出价差 / 做空（卖远月 / 买近月）
BUY_THRESHOLD = 28.6      # 买入价差 / 平空并开多（买远月 / 卖近月）

MAX_GROUPS = 5              # 净持仓范围 [-5, +5]
TRADE_QTY = 1
TRADE_COOLDOWN_MS = 500
LEG_TIMEOUT_SEC = 5.0
MAX_RETRIES = 5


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


def trade_avg_price(trade) -> Optional[float]:
    v = getattr(trade.orderStatus, "avgFillPrice", None)
    if v is not None:
        fv = to_float(v)
        if fv is not None:
            return fv
    fills = getattr(trade, "fills", None) or []
    prices = []
    for f in fills:
        p = to_float(getattr(getattr(f, "execution", None), "price", None))
        if p is not None:
            prices.append(p)
    if prices:
        return sum(prices) / len(prices)
    return None


def fill_commission(fill) -> Optional[float]:
    cr = getattr(fill, "commissionReport", None)
    if cr is None:
        return None

    v = getattr(cr, "commissionAndFees", None)
    if v is None:
        d = getattr(cr, "__dict__", None) or {}
        v = d.get("commission")

    if v is None:
        return None
    return to_float(v)


def fmt_num(v, fmt=".2f") -> str:
    return "None" if v is None else format(v, fmt)


# =========================
# SQLite
# =========================
class SpreadDatabase:
    def __init__(self, path: str, table: str, trade_table: str):
        self.table = table
        self.trade_table = trade_table
        self.conn = sqlite3.connect(path, timeout=10)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self._create_tables()
        self._migrate_tables()

    def _create_tables(self):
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
                skew_ms INTEGER,
                combo_bid REAL,
                combo_ask REAL,
                combo_last REAL,
                combo_bid_size REAL,
                combo_ask_size REAL
            )
            """
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.table}_ts "
            f"ON {self.table}(ts_epoch_ms)"
        )

        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.trade_table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_local TEXT NOT NULL,
                ts_epoch_ms INTEGER NOT NULL,
                mode TEXT,
                side TEXT,
                status TEXT,
                qty REAL,
                near_symbol TEXT,
                far_symbol TEXT,
                near_action TEXT,
                far_action TEXT,
                near_fill_price REAL,
                far_fill_price REAL,
                combo_fill_price REAL,
                near_commission REAL,
                far_commission REAL,
                total_commission REAL,
                spread_pos_after INTEGER,
                note TEXT
            )
            """
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.trade_table}_ts "
            f"ON {self.trade_table}(ts_epoch_ms)"
        )
        self.conn.commit()

    def _table_columns(self, table: str):
        cur = self.conn.execute(f"PRAGMA table_info({table})")
        return {row[1] for row in cur.fetchall()}

    def _migrate_tables(self):
        cols = self._table_columns(self.table)
        for col, typ in (
            ("combo_bid", "REAL"),
            ("combo_ask", "REAL"),
            ("combo_last", "REAL"),
            ("combo_bid_size", "REAL"),
            ("combo_ask_size", "REAL"),
        ):
            if col not in cols:
                self.conn.execute(
                    f"ALTER TABLE {self.table} ADD COLUMN {col} {typ}"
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
            "combo_bid", "combo_ask", "combo_last",
            "combo_bid_size", "combo_ask_size",
        ]
        placeholders = ",".join("?" for _ in columns)
        sql = (
            f"INSERT INTO {self.table} ({','.join(columns)}) "
            f"VALUES ({placeholders})"
        )
        self.conn.execute(sql, tuple(row.get(c) for c in columns))
        self.conn.commit()

    def insert_trade(self, row: dict):
        columns = [
            "ts_local", "ts_epoch_ms",
            "mode", "side", "status", "qty",
            "near_symbol", "far_symbol",
            "near_action", "far_action",
            "near_fill_price", "far_fill_price", "combo_fill_price",
            "near_commission", "far_commission", "total_commission",
            "spread_pos_after", "note",
        ]
        placeholders = ",".join("?" for _ in columns)
        sql = (
            f"INSERT INTO {self.trade_table} ({','.join(columns)}) "
            f"VALUES ({placeholders})"
        )
        self.conn.execute(sql, tuple(row.get(c) for c in columns))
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
    def __init__(
        self,
        ib: IB,
        near: Future,
        far: Future,
        db: SpreadDatabase,
        comm_cache: Dict[str, float],
    ):
        self.ib = ib
        self.near = near
        self.far = far
        self.db = db
        self.comm_cache = comm_cache
        # >0 多头价差（买远月/卖近月）；<0 空头价差（卖远月/买近月）
        self.spread_pos = 0

    def sync_position_from_ib(self):
        near_pos = 0
        far_pos = 0
        try:
            positions = self.ib.positions()
        except Exception as e:
            print(f"[TRADE][WARN] 读取持仓失败: {e}", flush=True)
            positions = []

        for p in positions:
            cid = getattr(p.contract, "conId", None)
            if cid == self.near.conId:
                near_pos = int(round(p.position))
            elif cid == self.far.conId:
                far_pos = int(round(p.position))

        if far_pos > 0 and near_pos < 0:
            self.spread_pos = min(far_pos, -near_pos)
            if far_pos != -near_pos:
                print(
                    f"[TRADE][WARN] 两腿多头价差持仓不配对 far={far_pos}, near={near_pos}，"
                    f"按 {self.spread_pos} 组处理",
                    flush=True,
                )
        elif far_pos < 0 and near_pos > 0:
            self.spread_pos = -min(-far_pos, near_pos)
            if -far_pos != near_pos:
                print(
                    f"[TRADE][WARN] 两腿空头价差持仓不配对 far={far_pos}, near={near_pos}，"
                    f"按 {self.spread_pos} 组处理",
                    flush=True,
                )
        elif far_pos == 0 and near_pos == 0:
            self.spread_pos = 0
        else:
            print(
                f"[TRADE][WARN] 检测到裸腿或异常持仓 far={far_pos}, near={near_pos}，"
                f"spread_pos 置 0",
                flush=True,
            )
            self.spread_pos = 0

        print(
            f"[TRADE] 启动同步持仓: far={far_pos}, near={near_pos}, "
            f"spread_pos={self.spread_pos} "
            f"({self.pos_label(self.spread_pos)})",
            flush=True,
        )

    @staticmethod
    def pos_label(pos: int) -> str:
        if pos > 0:
            return f"多头价差 {pos}"
        if pos < 0:
            return f"空头价差 {-pos}"
        return "空仓"

    async def _wait_commissions(self, trade, timeout=0.8) -> float:
        deadline = time.monotonic() + timeout
        total = 0.0
        while time.monotonic() < deadline:
            total = 0.0
            found_any = False
            fills = getattr(trade, "fills", None) or []
            for f in fills:
                c = fill_commission(f)
                if c is not None and c > 0:
                    total += c
                    found_any = True
                else:
                    exec_id = getattr(getattr(f, "execution", None), "execId", None)
                    if exec_id and exec_id in self.comm_cache:
                        total += self.comm_cache[exec_id]
                        found_any = True
            if found_any and total > 0:
                return total
            await asyncio.sleep(0.05)
        return total

    def _log_trade(
        self,
        mode: str,
        side: str,
        status: str,
        near_action: str,
        far_action: str,
        near_fill: Optional[float],
        far_fill: Optional[float],
        combo_fill: Optional[float],
        near_comm: Optional[float],
        far_comm: Optional[float],
        total_comm: Optional[float],
        note: str = "",
    ):
        now = datetime.now().astimezone()
        self.db.insert_trade(
            {
                "ts_local": now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "ts_epoch_ms": int(now.timestamp() * 1000),
                "mode": mode,
                "side": side,
                "status": status,
                "qty": TRADE_QTY,
                "near_symbol": self.near.localSymbol,
                "far_symbol": self.far.localSymbol,
                "near_action": near_action,
                "far_action": far_action,
                "near_fill_price": near_fill,
                "far_fill_price": far_fill,
                "combo_fill_price": combo_fill,
                "near_commission": near_comm,
                "far_commission": far_comm,
                "total_commission": total_comm,
                "spread_pos_after": self.spread_pos,
                "note": note,
            }
        )

    def _build_combo(self) -> Bag:
        leg_far = ComboLeg(
            conId=self.far.conId,
            ratio=1,
            action="BUY",
            exchange=EXCHANGE,
            openClose=0,
        )
        leg_near = ComboLeg(
            conId=self.near.conId,
            ratio=1,
            action="SELL",
            exchange=EXCHANGE,
            openClose=0,
        )

        return Bag(
            symbol="GC",
            exchange=EXCHANGE_bag,
            currency=CURRENCY,
            comboLegs=[leg_far, leg_near],
        )

    async def _execute_combo(self, order_action: str, side_label: str) -> bool:
        combo = self._build_combo()

        if order_action == "BUY":
            far_action, near_action = "BUY", "SELL"
        else:
            far_action, near_action = "SELL", "BUY"

        for attempt in range(1, MAX_RETRIES + 1):
            order = MarketOrder(order_action, TRADE_QTY)
            order.tif = "DAY"
            order.transmit = True
            if COMBO_NON_GUARANTEED:
                order.smartComboRoutingParams = [TagValue("NonGuaranteed", "1")]

            trade = self.ib.placeOrder(combo, order)
            deadline = time.monotonic() + LEG_TIMEOUT_SEC

            while time.monotonic() < deadline:
                filled = trade_filled_qty(trade)
                status = trade.orderStatus.status
                if filled >= TRADE_QTY or status == "Filled":
                    break
                if status in ("Cancelled", "ApiCancelled", "Inactive") and filled < TRADE_QTY:
                    break
                await asyncio.sleep(0.05)

            filled = trade_filled_qty(trade)
            status = trade.orderStatus.status

            if not (filled >= TRADE_QTY or status == "Filled"):
                if status not in ("Cancelled", "ApiCancelled", "Inactive", "Filled"):
                    try:
                        self.ib.cancelOrder(order)
                    except Exception:
                        pass
                    await asyncio.sleep(0.2)

                filled = trade_filled_qty(trade)
                status = trade.orderStatus.status

            if filled >= TRADE_QTY or status == "Filled":
                await asyncio.sleep(0.15)

                near_fill = far_fill = None
                near_comm = far_comm = None

                for f in getattr(trade, "fills", None) or []:
                    cid = getattr(f.contract, "conId", None)
                    p = to_float(getattr(f.execution, "price", None))
                    c = fill_commission(f)

                    if cid == self.near.conId:
                        if p is not None:
                            near_fill = p
                        if c is not None:
                            near_comm = c
                    elif cid == self.far.conId:
                        if p is not None:
                            far_fill = p
                        if c is not None:
                            far_comm = c

                combo_fill = None
                avg_px = trade_avg_price(trade)

                if near_fill is not None and far_fill is not None:
                    combo_fill = far_fill - near_fill
                elif avg_px is not None:
                    combo_fill = abs(avg_px)

                total_comm = await self._wait_commissions(trade)
                if total_comm > 0:
                    if near_comm is None and far_comm is None:
                        near_comm = total_comm / 2
                        far_comm = total_comm / 2
                else:
                    total_comm = (near_comm or 0.0) + (far_comm or 0.0)

                print(
                    f"[TRADE] COMBO {side_label} 成交: "
                    f"far={far_fill} near={near_fill} "
                    f"spread={combo_fill} comm={total_comm}",
                    flush=True,
                )

                self._log_trade(
                    mode="COMBO",
                    side=side_label,
                    status="FILLED",
                    near_action=near_action,
                    far_action=far_action,
                    near_fill=near_fill,
                    far_fill=far_fill,
                    combo_fill=combo_fill,
                    near_comm=near_comm,
                    far_comm=far_comm,
                    total_comm=total_comm if total_comm > 0 else None,
                    note=f"filled={filled} avg={avg_px}",
                )
                return True

            print(
                f"[TRADE][WARN] COMBO {side_label} 第{attempt}次未成交 "
                f"(status={status}, filled={filled})，重试",
                flush=True,
            )

        self._log_trade(
            mode="COMBO",
            side=side_label,
            status="FAILED",
            near_action=near_action,
            far_action=far_action,
            near_fill=None,
            far_fill=None,
            combo_fill=None,
            near_comm=None,
            far_comm=None,
            total_comm=None,
            note="combo max retries exhausted",
        )
        return False

    async def _execute_single_leg(
        self, contract, action: str, qty: int, label: str
    ) -> tuple[bool, Optional[float], Optional[float]]:
        for attempt in range(1, MAX_RETRIES + 1):
            order = MarketOrder(action, qty)
            order.tif = "DAY"
            order.transmit = True

            trade = self.ib.placeOrder(contract, order)
            deadline = time.monotonic() + LEG_TIMEOUT_SEC

            while time.monotonic() < deadline:
                filled = trade_filled_qty(trade)
                status = trade.orderStatus.status
                if filled >= qty or status == "Filled":
                    break
                if status in ("Cancelled", "ApiCancelled", "Inactive") and filled < qty:
                    break
                await asyncio.sleep(0.05)

            filled = trade_filled_qty(trade)
            status = trade.orderStatus.status

            if not (filled >= qty or status == "Filled"):
                if status not in ("Cancelled", "ApiCancelled", "Inactive", "Filled"):
                    try:
                        self.ib.cancelOrder(order)
                    except Exception:
                        pass
                    await asyncio.sleep(0.2)

                filled = trade_filled_qty(trade)
                status = trade.orderStatus.status

            if filled >= qty or status == "Filled":
                px = trade_avg_price(trade)
                comm = await self._wait_commissions(trade)
                print(
                    f"[TRADE] {label} 成交: {action} {qty}手 "
                    f"price={px} comm={comm}",
                    flush=True,
                )
                return True, px, comm

            print(
                f"[TRADE][WARN] {label} {action} 第{attempt}次未成交 "
                f"(status={status}, filled={filled})，重试",
                flush=True,
            )

        return False, None, None

    async def execute_spread(self, order_action: str, side_label: str) -> bool:
        if order_action == "BUY":
            if self.spread_pos >= MAX_GROUPS:
                return False
            far_action, near_action = "BUY", "SELL"
            delta = +1
        else:
            if self.spread_pos <= -MAX_GROUPS:
                return False
            far_action, near_action = "SELL", "BUY"
            delta = -1

        if order_action == "BUY":
            action_desc = "平空" if self.spread_pos < 0 else "开多"
        else:
            action_desc = "平多" if self.spread_pos > 0 else "开空"

        print(
            f"[TRADE] 触发 {side_label} ({action_desc}) 当前 spread_pos={self.spread_pos} "
            f"mode={'COMBO' if USE_COMBO_ORDER else 'LEG_SEQ'}",
            flush=True,
        )

        if USE_COMBO_ORDER:
            ok = await self._execute_combo(order_action, side_label)
            if ok:
                self.spread_pos += delta
                print(
                    f"[TRADE] {action_desc} 完成，spread_pos={self.spread_pos}/{MAX_GROUPS} "
                    f"({self.pos_label(self.spread_pos)})",
                    flush=True,
                )
            return ok

        ok_far, far_px, far_comm = await self._execute_single_leg(
            self.far, far_action, TRADE_QTY, f"{side_label} 远月 {far_action}"
        )
        if not ok_far:
            self._log_trade(
                "LEG_SEQ", side_label, "FAILED",
                near_action, far_action,
                None, None, None, None, None, None,
                note="far leg failed",
            )
            return False

        ok_near, near_px, near_comm = await self._execute_single_leg(
            self.near, near_action, TRADE_QTY, f"{side_label} 近月 {near_action}"
        )
        if not ok_near:
            self._log_trade(
                "LEG_SEQ", side_label, "FAILED",
                near_action, far_action,
                None, far_px, None, None, far_comm, far_comm,
                note="near leg failed - naked far leg",
            )
            return False

        combo_px = (far_px - near_px) if (far_px is not None and near_px is not None) else None
        total_comm = (near_comm or 0.0) + (far_comm or 0.0)
        self.spread_pos += delta
        self._log_trade(
            "LEG_SEQ", side_label, "FILLED",
            near_action, far_action,
            near_px, far_px, combo_px,
            near_comm, far_comm, total_comm if total_comm > 0 else None,
            note=f"spread_pos={self.spread_pos}",
        )
        print(
            f"[TRADE] {action_desc} 完成，spread_pos={self.spread_pos}/{MAX_GROUPS} "
            f"({self.pos_label(self.spread_pos)})",
            flush=True,
        )
        return True

    async def sell_spread(self) -> bool:
        return await self.execute_spread("SELL", "SELL_SPREAD")

    async def buy_spread(self) -> bool:
        return await self.execute_spread("BUY", "BUY_SPREAD")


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
        self.t_combo = None
        self.combo = None

        self.near_recv_ms = None
        self.far_recv_ms = None

        self._busy = False
        self._task = None

    def start(self):
        self.t_near = self.ib.reqMktData(self.near, "", False, False)
        self.t_far = self.ib.reqMktData(self.far, "", False, False)
        self.t_near.updateEvent += self._on_update
        self.t_far.updateEvent += self._on_update

        leg_far = ComboLeg(
            conId=self.far.conId,
            ratio=1,
            action="BUY",
            exchange=EXCHANGE,
            openClose=0,
        )
        leg_near = ComboLeg(
            conId=self.near.conId,
            ratio=1,
            action="SELL",
            exchange=EXCHANGE,
            openClose=0,
        )
        self.combo = Bag(
            symbol="GC",
            exchange=EXCHANGE_bag,
            currency=CURRENCY,
            comboLegs=[leg_far, leg_near],
        )
        try:
            self.t_combo = self.ib.reqMktData(self.combo, "", False, False)
        except Exception as e:
            print(f"[WARN] 订阅原生组合行情失败: {e}", flush=True)
            self.t_combo = None

    def _on_update(self, ticker):
        now_ms = time.time() * 1000.0
        if ticker is self.t_near:
            self.near_recv_ms = now_ms
        elif ticker is self.t_far:
            self.far_recv_ms = now_ms
        self.snapshot_and_write()

    async def _run_sell_task(self):
        try:
            await self.trader.sell_spread()
        except Exception as e:
            print(f"[TRADE][ERROR] 卖出价差任务异常: {e}", flush=True)
        finally:
            await asyncio.sleep(TRADE_COOLDOWN_MS / 1000.0)
            self._busy = False

    async def _run_buy_task(self):
        try:
            await self.trader.buy_spread()
        except Exception as e:
            print(f"[TRADE][ERROR] 买入价差任务异常: {e}", flush=True)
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

        # 单腿合成价差
        sell_close = far_bid - near_ask
        buy_close = far_ask - near_bid

        sell_value = min(far_bid_size, near_ask_size)
        buy_value = min(far_ask_size, near_bid_size)

        near_last_size = to_float(getattr(t1, "lastSize", None))
        far_last_size = to_float(getattr(t2, "lastSize", None))
        if near_last_size is not None and near_last_size < 0:
            near_last_size = None
        if far_last_size is not None and far_last_size < 0:
            far_last_size = None

        combo_bid = combo_ask = combo_last = None
        combo_bid_size = combo_ask_size = None
        if self.t_combo is not None:
            combo_bid = to_float(getattr(self.t_combo, "bid", None))
            combo_ask = to_float(getattr(self.t_combo, "ask", None))
            combo_last = to_float(getattr(self.t_combo, "last", None))
            combo_bid_size = to_float(getattr(self.t_combo, "bidSize", None))
            combo_ask_size = to_float(getattr(self.t_combo, "askSize", None))

            if combo_bid_size is not None and combo_bid_size < 0:
                combo_bid_size = None
            if combo_ask_size is not None and combo_ask_size < 0:
                combo_ask_size = None

        # 选择触发源
        if USE_NATIVE_DATA:
            trigger_sell = combo_bid
            trigger_buy = combo_ask
            trigger_source = "NATIVE"
        else:
            trigger_sell = sell_close
            trigger_buy = buy_close
            trigger_source = "SYNTH"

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
            "combo_bid": combo_bid,
            "combo_ask": combo_ask,
            "combo_last": combo_last,
            "combo_bid_size": combo_bid_size,
            "combo_ask_size": combo_ask_size,
        }

        self.db.insert(row)
        self.last_write_mono_ms = now_mono_ms

        if not QUIET:
            print(
                f"{row['ts_local']} skew={skew_ms}ms | "
                f"SYNTH SELL={sell_close:.2f}x{sell_value:.0f} "
                f"BUY={buy_close:.2f}x{buy_value:.0f} | "
                f"NATIVE BID={fmt_num(combo_bid)}x{fmt_num(combo_bid_size, '.0f')} "
                f"ASK={fmt_num(combo_ask)}x{fmt_num(combo_ask_size, '.0f')} "
                f"LAST={fmt_num(combo_last)} | "
                f"TRIG={trigger_source} "
                f"S={fmt_num(trigger_sell)} B={fmt_num(trigger_buy)} | "
                f"POS={self.trader.spread_pos} ({self.trader.pos_label(self.trader.spread_pos)})",
                flush=True,
            )

        if ENABLE_TRADING and not self._busy:
            pos = self.trader.spread_pos

            sell_ok = trigger_sell is not None and trigger_sell > SELL_THRESHOLD
            buy_ok = trigger_buy is not None and trigger_buy < BUY_THRESHOLD

            # 上轨：持续卖出价差（平多 -> 开空），目标 -MAX_GROUPS
            if pos > -MAX_GROUPS and sell_ok:
                self._busy = True
                self._task = asyncio.create_task(self._run_sell_task())

            # 下轨：持续买入价差（平空 -> 空仓后开多），目标 +MAX_GROUPS
            elif pos < MAX_GROUPS and buy_ok:
                self._busy = True
                self._task = asyncio.create_task(self._run_buy_task())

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
        if self.combo is not None:
            try:
                self.ib.cancelMktData(self.combo)
            except Exception:
                pass


# =========================
# 主程序
# =========================
async def main():
    ib = IB()
    comm_cache: Dict[str, float] = {}

    def on_error(reqId, errorCode, errorString, contract):
        if errorCode in (2109, 354, 10167, 10168):
            print(f"[IB {errorCode}] 提示: {errorString}", flush=True)
        else:
            print(f"[IB {errorCode}] {errorString}", flush=True)

    def on_commission(*args):
        report = None
        for a in args:
            if hasattr(a, "execId") and (
                hasattr(a, "commissionAndFees") or "commission" in (getattr(a, "__dict__", {}) or {})
            ):
                report = a
                break
        if report is None:
            return

        exec_id = getattr(report, "execId", None)
        comm = getattr(report, "commissionAndFees", None)
        if comm is None:
            d = getattr(report, "__dict__", None) or {}
            comm = d.get("commission")

        if exec_id and comm is not None:
            try:
                comm_cache[exec_id] = float(comm)
            except Exception:
                pass

    ib.errorEvent += on_error
    ib.commissionReportEvent += on_commission

    await ib.connectAsync(HOST, PORT, clientId=CLIENT_ID, timeout=10)
    ib.reqMarketDataType(MARKET_DATA_TYPE)

    try:
        await ib.reqPositionsAsync()
    except Exception as e:
        print(f"[TRADE][WARN] reqPositionsAsync 失败: {e}", flush=True)
    await asyncio.sleep(0.5)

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
        raise RuntimeError("合约 qualify 失败")

    near, far = qualified[0], qualified[1]

    print(f"Near: {near.localSymbol} conId={near.conId}", flush=True)
    print(f"Far : {far.localSymbol} conId={far.conId}", flush=True)
    print(f"DB  : {DB_PATH} / tables={TABLE_NAME}, {TRADE_TABLE}", flush=True)
    print(f"Spread convention: FAR - NEAR (IB native)", flush=True)
    print(f"Mode: {'COMBO' if USE_COMBO_ORDER else 'LEG_SEQ'}", flush=True)
    print(f"Trigger source: {'NATIVE' if USE_NATIVE_DATA else 'SYNTH'}", flush=True)
    print(f"Trading enabled: {ENABLE_TRADING}", flush=True)
    print(
        f"Sell spread > {SELL_THRESHOLD} | "
        f"Buy spread < {BUY_THRESHOLD} | "
        f"Range: [{-MAX_GROUPS}, +{MAX_GROUPS}]",
        flush=True,
    )

    db = SpreadDatabase(DB_PATH, TABLE_NAME, TRADE_TABLE)
    trader = SpreadTrader(ib, near, far, db, comm_cache)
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