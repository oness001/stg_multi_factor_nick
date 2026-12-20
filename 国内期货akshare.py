from datetime import datetime, timedelta, time as dtime
from pathlib import Path
import random
import time

import akshare as ak
import pandas as pd


# 大商所品种代码
DCE_SYMBOLS = [
    "a", "b", "c", "cs", "m", "y", "p",
    "i", "j", "jm",
    "l", "v", "pp", "eg", "rr", "eb", "pg",
    "jd", "fb", "bb", "lh", "lg",
    "bz",
]

# 夜盘至 01:00 的品种（其余夜盘品种 23:00 收盘）
NIGHT_SESSION_TO_1AM = {"i", "j", "jm", "eg", "eb", "pg"}


def _resolve_minute_api():
    """兼容 AKShare 不同版本的新浪分钟接口命名。"""
    for name in ("futures_zh_minute_sina", "futures_zh_min_sina"):
        fn = getattr(ak, name, None)
        if callable(fn):
            return fn
    raise AttributeError(
        "AKShare 中未找到新浪分钟数据接口"
        "（已尝试 futures_zh_minute_sina / futures_zh_min_sina），请升级 akshare。"
    )


_MINUTE_API = _resolve_minute_api()


def is_trading_time(symbol: str, dt: datetime | None = None) -> bool:
    """粗略判断是否处于大商所交易时段（仅用于日志辅助，不阻断流程）。"""
    dt = dt or datetime.now()
    if dt.weekday() >= 5:  # 周六周日
        return False
    t = dt.time()
    # 日盘
    if (dtime(9, 0) <= t <= dtime(10, 15)
            or dtime(10, 30) <= t <= dtime(11, 30)
            or dtime(13, 30) <= t <= dtime(15, 0)):
        return True
    # 夜盘
    if symbol.lower() in NIGHT_SESSION_TO_1AM:
        if dtime(21, 0) <= t <= dtime(23, 59, 59) or dtime(0, 0) <= t <= dtime(1, 0):
            return True
    else:
        if dtime(21, 0) <= t <= dtime(23, 0):
            return True
    return False


def get_dce_minute_1m(symbol: str, period: str = "1") -> pd.DataFrame:
    """
    获取单个品种的分钟级 K 线（新浪数据源，主力连续代码如 M0 / I0）。
    返回空 DataFrame 时会在日志中区分“非交易时段”与“疑似限流/接口异常”。
    """
    sina_symbol = f"{symbol.upper()}0"
    try:
        df = _MINUTE_API(symbol=sina_symbol, period=period)
    except Exception as exc:
        print(f"[{symbol}] 拉取异常: {exc}")
        return pd.DataFrame()

    if df is None or df.empty:
        if not is_trading_time(symbol):
            print(f"[{symbol}] 当前非交易时段，返回为空属正常。")
        else:
            print(f"[{symbol}] 交易时段返回为空，疑似限流或接口异常，请关注。")
        return pd.DataFrame()

    df = df.copy()
    if "datetime" not in df.columns:
        print(f"[{symbol}] 返回数据缺少 datetime 列，实际列名: {list(df.columns)}")
        return pd.DataFrame()

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    df["variety"] = symbol.lower()
    df["sina_symbol"] = sina_symbol
    return df


def save_incremental_parquet(
    df: pd.DataFrame,
    out_dir: Path,
    variety: str,
    lookback_days: int = 365,
) -> None:
    """按品种增量合并并裁剪最近 lookback_days 天的数据，原子写入 Parquet。"""
    if df.empty:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / f"dce_{variety}_1m.parquet"

    df["datetime"] = pd.to_datetime(df["datetime"])
    cutoff = datetime.now() - timedelta(days=lookback_days)
    df = df[df["datetime"] >= cutoff]
    if df.empty:
        return

    if file_path.exists():
        old_df = pd.read_parquet(file_path)
        if "datetime" not in old_df.columns:
            print(f"[{variety}] 旧文件缺少 datetime 列，跳过增量合并以避免数据错乱。")
            return
        old_df["datetime"] = pd.to_datetime(old_df["datetime"])
        merged = pd.concat([old_df, df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["datetime"], keep="last")
        merged = merged.sort_values("datetime")
        merged = merged[merged["datetime"] >= cutoff].reset_index(drop=True)
    else:
        merged = (
            df.drop_duplicates(subset=["datetime"], keep="last")
            .sort_values("datetime")
            .reset_index(drop=True)
        )

    tmp_path = file_path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_path, index=False)
    tmp_path.replace(file_path)

    print(
        f"[{variety}] 已更新 -> {file_path}"
        f"（当前行数: {len(merged)}，最新时间: {merged['datetime'].max()}）"
    )


def main() -> None:
    out_dir = Path("./data/dce_1m")
    total = len(DCE_SYMBOLS)

    for idx, sym in enumerate(DCE_SYMBOLS, start=1):
        df_1m = get_dce_minute_1m(symbol=sym, period="1")
        save_incremental_parquet(df_1m, out_dir=out_dir, variety=sym, lookback_days=365)

        if idx < total:
            time.sleep(2 + random.uniform(0, 1))  # 2~3 秒随机间隔
            if idx % 10 == 0:
                print(f"--- 已完成 {idx}/{total}，暂停 30 秒以降低限流风险 ---")
                time.sleep(30)


if __name__ == "__main__":
    import cmesdata

    data = cmesdata.get_kline(
        exchange="SHFE",  # 交易所代码
        symbol="rb2705",  # 合约代码
        interval="1m",  # 周期：1m, 5m, 1d等
        start_date="2026-12-01",
        end_date="2026-12-10"
    )
    print(data.head())
    # main()

    # 现在转成CSV文件
    # from pathlib import Path
    # import pandas as pd
    #
    # SRC = Path("./data/dce_1m")  # 改成你实际的 parquet 目录
    # DST = Path("./data/dce_1m_csv")  # CSV 输出目录
    # DST.mkdir(parents=True, exist_ok=True)
    #
    # for f in sorted(SRC.glob("*.parquet")):
    #     df = pd.read_parquet(f)
    #     # 时间列统一成字符串，Excel 打开不会变成乱码/数字
    #     if "datetime" in df.columns:
    #         df["datetime"] = pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    #     out = DST / (f.stem + ".csv")
    #     # utf-8-sig 让 Excel 正确识别中文列名（variety/sina_symbol 是英文，但保险起见）
    #     df.to_csv(out, index=False, encoding="utf-8-sig")
    #     print(f"{f.name} -> {out.name}  行数={len(df)}")