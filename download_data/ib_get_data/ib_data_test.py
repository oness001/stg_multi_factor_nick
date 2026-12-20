from ib_async import IB, Future
import pandas as pd
import os
from datetime import timedelta

# ─── 配置 ─────────────────────────────────────────────────
IB_HOST   = "127.0.0.1"
IB_PORT   = 7497
CLIENT_ID = 2

LEG_S_SYMBOL = "GCZ6"
LEG_M_SYMBOL = "GCG7"
EXCHANGE     = "COMEX"
CURRENCY     = "USD"

START_DATE   = "2026-07-01"
END_DATE     = "2026-12-01"   # ← 新增：结束时间（含）
BAR_SIZE     = "1 min"
SEG_DURATION = "5 D"
ROLL_WIN     = 5

RAW_DIR  = r"D:\贵金属_data\comex_1min\raw"
OUT_PATH = r"D:\贵金属_data\comex_1min\IB_GC1204_1min_bs.csv"

os.makedirs(RAW_DIR, exist_ok=True)

def raw_path(symbol: str) -> str:
    return os.path.join(RAW_DIR, f"raw_{symbol}_1min.csv")

# ─── 缓存读写 ─────────────────────────────────────────────
def load_raw(symbol: str) -> pd.DataFrame:
    p = raw_path(symbol)
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df

def save_raw_append(symbol: str, df: pd.DataFrame) -> None:
    p = raw_path(symbol)
    write_header = not os.path.exists(p)
    df.to_csv(p, mode="a", header=write_header, index=False)

# ─── 连接 ─────────────────────────────────────────────────
ib = IB()
ib.connect(IB_HOST, IB_PORT, clientId=CLIENT_ID)

def make_contract(local_symbol: str) -> Future:
    c = Future(localSymbol=local_symbol,
               exchange=EXCHANGE, currency=CURRENCY)
    ib.qualifyContracts(c)
    return c

leg_s = make_contract(LEG_S_SYMBOL)
leg_m = make_contract(LEG_M_SYMBOL)

if not leg_s or not leg_m:
    print("合约确认失败，请检查 localSymbol、TWS 登录状态、COMEX 数据订阅。")
    ib.disconnect()
    raise SystemExit

# ─── 增量拉取（支持 [start_date, end_date] 区间）──────────
def fetch_bars_incremental(contract, start_date: str, end_date: str) -> pd.DataFrame:
    symbol   = contract.localSymbol
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts   = pd.Timestamp(end_date,   tz="UTC")

    existing = load_raw(symbol)
    if not existing.empty:
        earliest_existing = existing["date"].min()
        latest_existing   = existing["date"].max()
        print(f"  {symbol}: 已有缓存 {len(existing)} 行，最早 {earliest_existing}，最晚 {latest_existing}")
        if earliest_existing <= start_ts and latest_existing >= end_ts:
            print(f"  {symbol}: 缓存已覆盖 [{start_date}, {end_date}]，跳过拉取")
            return existing[(existing["date"] >= start_ts) & (existing["date"] <= end_ts)].reset_index(drop=True)
        # 决定第一次请求的 endDateTime
        if latest_existing < end_ts:
            # 后端不足：从 end_ts 往前拉
            end_dt = end_ts.strftime("%Y%m%d-%H:%M:%S")
        else:
            # 后端已覆盖，前端不足：从已有最早时间往前拉
            end_dt = (earliest_existing - timedelta(seconds=1)).strftime("%Y%m%d-%H:%M:%S")
    else:
        end_dt = end_ts.strftime("%Y%m%d-%H:%M:%S")

    last_earliest = None
    while True:
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_dt,
            durationStr=SEG_DURATION,
            barSizeSetting=BAR_SIZE,
            whatToShow="TRADES",
            useRTH=False,
            formatDate=1,
            timeout=300,
        )
        if not bars:
            print(f"  {symbol}: 某段返回空，停止向前。")
            break

        df_seg = pd.DataFrame(bars)
        df_seg["date"] = pd.to_datetime(df_seg["date"], utc=True)
        df_seg = df_seg[["date", "open", "high", "low", "close", "volume"]]
        df_seg = df_seg[~df_seg["date"].duplicated(keep="first")].sort_values("date")

        earliest = df_seg["date"].min()
        print(f"  {symbol}: 拉到 {len(df_seg)} 行，最早 {earliest}")

        save_raw_append(symbol, df_seg)

        if last_earliest is not None and earliest >= last_earliest:
            print(f"  {symbol}: earliest 未推进，停止。")
            break
        last_earliest = earliest

        if earliest <= start_ts:
            break

        end_dt = (earliest - timedelta(seconds=1)).strftime("%Y%m%d-%H:%M:%S")
        ib.sleep(2)

    df = load_raw(symbol)
    df = df.drop_duplicates(subset="date", keep="first").sort_values("date").reset_index(drop=True)
    # 只保留目标区间
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].reset_index(drop=True)
    return df

# ─── 从本地缓存直接读（本次用这个）────────────────────────
print(f"\n读取本地缓存 {LEG_S_SYMBOL} ...")
df_s = load_raw(LEG_S_SYMBOL)
print(f"  {LEG_S_SYMBOL} 缓存: {len(df_s)} 行")

print(f"\n读取本地缓存 {LEG_M_SYMBOL} ...")
df_m = load_raw(LEG_M_SYMBOL)
print(f"  {LEG_M_SYMBOL} 缓存: {len(df_m)} 行")
START_DATE   = "2026-08-01"
END_DATE     = "2026-11-26"   # ← 新增：结束时间（含）
# ─── 覆盖检查 & 回退拉取 ──────────────────────────────────
start_ts = pd.Timestamp(START_DATE, tz="UTC")
end_ts   = pd.Timestamp(END_DATE,   tz="UTC")

def _cache_covers(df: pd.DataFrame) -> bool:
    if df.empty:
        return False
    return df["date"].min() <= start_ts and df["date"].max() >= end_ts

if not _cache_covers(df_s):
    print(f"\n{LEG_S_SYMBOL} 缓存不足，回退到增量拉取 ...")
    df_s = fetch_bars_incremental(leg_s, START_DATE, END_DATE)
    ib.sleep(2)

if not _cache_covers(df_m):
    print(f"\n{LEG_M_SYMBOL} 缓存不足，回退到增量拉取 ...")
    df_m = fetch_bars_incremental(leg_m, START_DATE, END_DATE)

# ─── 空数据防御 ───────────────────────────────────────────
if df_s.empty or df_m.empty:
    print("\n至少一条腿没有数据，无法计算价差。")
    ib.disconnect()
    raise SystemExit

# ─── 统一整理：排序、去重、按区间过滤 ────────────────────
df_s = df_s.drop_duplicates(subset="date", keep="first").sort_values("date").set_index("date")
df_m = df_m.drop_duplicates(subset="date", keep="first").sort_values("date").set_index("date")

df_s = df_s[(df_s.index >= start_ts) & (df_s.index <= end_ts)]
df_m = df_m[(df_m.index >= start_ts) & (df_m.index <= end_ts)]

print(f"\n过滤后: {LEG_S_SYMBOL}={len(df_s)} 行, {LEG_M_SYMBOL}={len(df_m)} 行")

# ─── 对齐 ─────────────────────────────────────────────────
df = pd.DataFrame({
    "close_s":  df_s["close"],
    "close_m":  df_m["close"],
    "volume_s": df_s["volume"],
    "volume_m": df_m["volume"],
}).dropna()

print(f"对齐后: {len(df)} 行")
if df.empty:
    print("两条腿时间戳没有重叠。")
    ib.disconnect()
    raise SystemExit

# ─── 合成价差 OHLCV ──────────────────────────────────────
df["close"]  = df["close_m"] - df["close_s"]
df["open"]   = df["close"].shift()
df["high"]   = df["close"].rolling(ROLL_WIN).max()
df["low"]    = df["close"].rolling(ROLL_WIN).min()
df["volume"] = df[["volume_m", "volume_s"]].min(axis=1)

df = df.dropna().round(6)

# 输出前去掉 tz
df.index = df.index.tz_localize(None)
df = df.reset_index().rename(columns={"date": "candle_begin_time"})
out = df[["candle_begin_time", "open", "high", "low", "close", "volume"]]
out.to_csv(OUT_PATH, index=False)

print(f"\n已保存: {OUT_PATH}")
print(f"输出行数: {len(out)}")
print(f"时间范围: {out['candle_begin_time'].min()} ~ {out['candle_begin_time'].max()}")
print(f"close 均值={out['close'].mean():.4f} 标准差={out['close'].std():.4f}")

ib.disconnect()