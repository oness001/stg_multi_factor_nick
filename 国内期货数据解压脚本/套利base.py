# -*- coding: utf-8 -*-
"""
套利 base —— 第一步: 读取数据文件; 第二步: 关键价格列统计与整体情况

统计对象: buy_price / sell_price / buy1 / sell1 / close(基差表汇总文件)
"""
import numpy as np
import pandas as pd
from pathlib import Path

# ==================== CONFIG ====================
DATA_FILE = Path(r"D:\stg_multi_factor_nick\国内期货数据解压脚本\基差\IF2612_L2_IF2703_L2"
                 r"\汇总_基差_IF2612_L2_IF2703_L2_20261116_20261119.csv")
KEY_COLS = ["buy_price", "sell_price", "buy1", "sell1", "close"]
# ==================================================

if __name__ == "__main__":
    # ==================== 第一步: 读取数据文件 ====================
    df = pd.read_csv(DATA_FILE)
    df["dt"] = pd.to_datetime(df["time"])
    df["date"] = df["dt"].dt.date
    print(f"文件: {DATA_FILE.name}")
    print(f"总行数: {len(df):,}  天数: {df['date'].nunique()}  起止: {df['time'].iloc[0]} ~ {df['time'].iloc[-1]}")
    print(f"每日行数: {df.groupby('date').size().to_dict()}")

    # ==================== 第二步: 关键列统计 ====================
    print("\n==== 五列总体统计 ====")
    desc = df[KEY_COLS].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    desc["缺失"] = df[KEY_COLS].isna().sum().values
    desc["唯一值数"] = df[KEY_COLS].nunique().values
    print(desc.round(3).to_string())

    print("\n==== 每日均值 ====")
    day_stats = df.groupby("date")[KEY_COLS].mean().round(3)
    day_stats["spread(卖-买)"] = (df["sell_price"] - df["buy_price"]).groupby(df["date"]).mean().round(3)
    day_stats["spread1"] = (df["sell1"] - df["buy1"]).groupby(df["date"]).mean().round(3)
    day_stats["买价2档代价"] = (df["buy_price"] - df["buy1"]).groupby(df["date"]).mean().round(3)
    print(day_stats.to_string())

    print("\n==== 衍生观察 ====")
    d = pd.DataFrame({
        "spread(卖-买)": df["sell_price"] - df["buy_price"],      # 双腿2档往返摩擦
        "spread1(1档)": df["sell1"] - df["buy1"],                 # 双腿1档往返摩擦
        "buy2-buy1": df["buy_price"] - df["buy1"],                # 主力下探2档多付
        "close偏离buy": df["close"] - df["buy_price"],            # close 与可执行买价的距离
    })
    print(d.describe(percentiles=[0.5]).round(3).T.to_string())
