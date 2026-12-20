import requests
import pandas as pd
import time
from datetime import datetime, timezone
import os

# ─── 配置 ─────────────────────────────────────────────
MONTHS = 1
NOW_MS   = int(datetime.now(timezone.utc).timestamp() * 1000)
START_MS = NOW_MS - MONTHS * 30 * 24 * 60 * 60 * 1000

BINANCE_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_URL = "https://api.binance.com/api/v3/klines"

BITGET_URL  = "https://api.bitget.com/api/v3/market/history-candles"

# 两条腿的 symbol 分开配置
BN_SYMBOL = "DOGEUSD1"          # Binance U本位永续
BG_SYMBOL = "DOGEUSDT"          # Bitget USDT-FUTURES 永续

BG_CATEGORY = "USDT-FUTURES"
BG_INTERVAL = "1m"
BN_INTERVAL = "1m"

# 原始缓存目录 + 最终价差输出
RAW_DIR   = r"D:\贵金属_data\crypto_1min\raw"
OUT_PATH  = rf"D:\贵金属_data\crypto_1min\{BG_SYMBOL}_BN_BITGET_1min_bs.csv"

RAW_BN_PATH = os.path.join(RAW_DIR, f"raw_BN_{BN_SYMBOL}_1min.csv")
RAW_BG_PATH = os.path.join(RAW_DIR, f"raw_BG_{BG_SYMBOL}_1min.csv")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}


# ─── Binance 分页 ─────────────────────────────────────
def fetch_binance_1m(symbol, start_ms, end_ms):
    all_rows = []
    cur_end = end_ms
    while True:
        params = {
            "symbol": symbol,
            "interval": BN_INTERVAL,
            "endTime": cur_end,
            "limit": 1500,
        }
        r = requests.get(BINANCE_URL, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        for k in data:
            all_rows.append({
                "ts": int(k[0]),
                "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]),
            })
        earliest = int(data[0][0])
        if earliest <= start_ms:
            break
        cur_end = earliest - 1
        time.sleep(0.15)

    if not all_rows:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows)
    df = df[df["ts"] >= start_ms].drop_duplicates("ts").sort_values("ts")
    df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["datetime", "open", "high", "low", "close", "volume"]]


# ─── Bitget 分页（v3 history-candles，limit 上限 100）──
def fetch_bitget_1m(symbol, start_ms, end_ms):
    all_rows = []
    cur_end = end_ms
    while True:
        params = {
            "category": BG_CATEGORY,
            "symbol": symbol,
            "interval": BG_INTERVAL,
            "endTime": cur_end,
            "limit": 100,
        }
        r = requests.get(BITGET_URL, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        body = r.json()
        if body.get("code") != "00000":
            print(f"Bitget 返回错误: {body.get('msg')}")
            break
        data = body.get("data", [])
        if not data:
            print("Bitget 数据为空，停止翻页。")
            break
        for k in data:
            all_rows.append({
                "ts": int(k[0]),
                "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5]),
            })
        earliest = min(int(k[0]) for k in data)
        if earliest <= start_ms:
            break
        cur_end = earliest - 1
        time.sleep(0.1)

    if not all_rows:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows)
    df = df[df["ts"] >= start_ms].drop_duplicates("ts").sort_values("ts")
    df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["datetime", "open", "high", "low", "close", "volume"]]

#
# # ─── 拉取 Binance ─────────────────────────────────────
# print(f"拉取 Binance {BN_SYMBOL} 最近 {MONTHS} 个月 1m ...")
# bn = fetch_binance_1m(BN_SYMBOL, START_MS, NOW_MS)
# print(f"  Binance: {len(bn)} 行, {bn['datetime'].min()} ~ {bn['datetime'].max()}")
#
# # 单独保存 Binance raw
# bn.to_csv(RAW_BN_PATH, index=False)
# print(f"  已保存 Binance raw: {RAW_BN_PATH}")
#
# # ─── 拉取 Bitget ─────────────────────────────────────
# print(f"拉取 Bitget {BG_SYMBOL} 最近 {MONTHS} 个月 1m ...")
# bg = fetch_bitget_1m(BG_SYMBOL, START_MS, NOW_MS)
# print(f"  Bitget: {len(bg)} 行, {bg['datetime'].min()} ~ {bg['datetime'].max()}")
#
# # 单独保存 Bitget raw（即使为空或部分成功也保留）
# bg.to_csv(RAW_BG_PATH, index=False)
# print(f"  已保存 Bitget raw: {RAW_BG_PATH}")

bg=pd.read_csv(RAW_BG_PATH)
bn=pd.read_csv(RAW_BN_PATH)

if bn.empty or bg.empty:
    raise SystemExit("至少一个交易所数据为空，检查 symbol、网络或参数。两条 raw 文件已保留。")


# ─── 对齐 ─────────────────────────────────────────────
df = pd.DataFrame({
    "close_bn": bn.set_index("datetime")["close"],
    "close_bg": bg.set_index("datetime")["close"],
    "volume_bn": bn.set_index("datetime")["volume"],
    "volume_bg": bg.set_index("datetime")["volume"],
}).dropna()

print(f"\n对齐后: {len(df)} 行")
if df.empty:
    raise SystemExit("两条腿时间戳没有重叠。")


# ─── 合成基差 OHLCV（Binance - Bitget）───────────────
ROLL_WIN = 5

df["close"]  = (df["close_bn"] / df["close_bg"] - 1)
df["close"]  = (df["close_bn"] - df["close_bg"] )
df["open"]   = df["close"].shift()
df["high"]   = df["close"].rolling(ROLL_WIN).max()
df["low"]    = df["close"].rolling(ROLL_WIN).min()
df["volume"] = df[["volume_bg", "volume_bn"]].min(axis=1)

df = df.dropna().round(6)
OUT_PATH  = rf"D:\贵金属_data\crypto_1min\{BG_SYMBOL}_BN_BITGET_1min_spread.csv"

df.index = pd.to_datetime(df.index,utc=True)
df = df.reset_index().rename(columns={"datetime": "candle_begin_time"})
out = df[["candle_begin_time", "open", "high", "low", "close", "volume"]]
out.to_csv(OUT_PATH, index=False)

print(f"\n已保存最终价差: {OUT_PATH}")
print(f"输出行数: {len(out)}")
print(f"时间范围: {out['candle_begin_time'].min()} ~ {out['candle_begin_time'].max()}")
print(f"基差均值={out['close'].mean():.8f} 标准差={out['close'].std():.8f}")
print(out.tail())