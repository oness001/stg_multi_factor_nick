# -*- coding: utf-8 -*-
"""
秒级基差表生成(精简版, 档位可配) —— 主力/次主力 同品种跨期配对

档位可调: DOM_LEVEL / SUB_LEVEL 各自取 1~5, 可任意组合
          (如 主力1档 × 次主力2档: python 生成秒级基差表.py 1 2)

输出 14 列(按序):
  time          秒级时间戳(candle open time, 第 S 行聚合 [S, S+1) 内最后一张快照)
  dom_contract / sub_contract   主力/次主力合约名(标识配对, 换月时变更)
  buy_price     买入基差价格 = 主力卖D档 - 次主力买S档   (买基差: 买主力 & 卖次主力)
  sell_price    卖出基差价格 = 主力买D档 - 次主力卖S档   (卖基差: 卖主力 & 买次主力)
  spread        = sell_price - buy_price (卖减买; 负值越深 = 双腿摩擦成本越大)
  buy1 / sell1 / spread1  双腿均取1档的买/卖基差价及其 spread1(始终生成,
                        配置档位为 1 时与 buy_price/sell_price 相同)
  close         = (buy1 + sell1) / 2        (信号序列)
  open          = 上一行 close(首行取自身 close)
  high / low    = 最近 5 个 close 的最大/最小值(每天前 4 行 NaN; 窗口跨午休)
  dom_bidD / dom_askD          主力 买/卖 D 档
  sub_bidS / sub_askS          次主力 买/卖 S 档
  dom_cum_vol / sub_cum_vol    各自当日累计成交量(手)
  volume        = min(主力秒成交量, 次主力秒成交量)   (秒成交量=段内累计差分, 段首重置)
  buy_vol       min(主力卖D档量, 次主力买S档量)
  sell_vol      min(主力买D档量, 次主力卖S档量)

约定: 基差符号 = 主力 - 次主力; 缺秒在【同一交易时段内】前向填充(不跨午休);
     时段外(含 09:29 竞价)剔除, 首尾各裁 TRIM 边缘秒; 无未来泄露。
用法: 改 CONFIG 后运行; 或命令行覆盖档位: python 本脚本.py [dom_level] [sub_level]
     输出 OUTPUT_ROOT/{主力}_L{D}_{次主力}_L{S}/{日期}_基差_{主力}_L{D}_{次主力}_L{S}.csv
          及同目录 汇总_基差_{主力}_L{D}_{次主力}_L{S}_{起始日}_{结束日}.csv
          (全部日期按时间排序合并, 文件名含起止日期, 每次运行自动刷新)
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# ==================== CONFIG ====================
DATA_ROOT = Path(r"D:\tick_data\CFFEX_解压")
OUTPUT_ROOT = Path(r"D:\tick_data\基差")   # 输出归档根目录

DOM_CONTRACT = "IF2612"      # 主力合约
SUB_CONTRACT = "IF2703"      # 次主力合约

DOM_LEVEL = 2                # 主力使用第几档(1~5)
SUB_LEVEL = 2                # 次主力使用第几档(1~5)

# 交易时段(HH:MM:SS): 股指 09:30-11:30 / 13:00-15:00; 国债 15:15 收盘需自行修改
SESSIONS = [("09:30:00", "11:30:00"), ("13:00:00", "15:00:00")]

TRIM_START_SEC = 0           # 每个时段开头裁掉的秒数
TRIM_END_SEC = 0             # 每个时段结尾裁掉的秒数
# ==================================================

if len(sys.argv) >= 3:       # 命令行覆盖: python 本脚本.py dom_level sub_level
    DOM_LEVEL, SUB_LEVEL = int(sys.argv[1]), int(sys.argv[2])
assert DOM_LEVEL in range(1, 6) and SUB_LEVEL in range(1, 6), "档位必须为 1~5"


def hms_to_sec(hms: str) -> int:
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def sec_to_hms(x: int) -> str:
    return f"{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}"


def load_leg_sec(csv_path: Path, level: int) -> pd.DataFrame:
    """tick → 每秒最后一张快照(取指定档位): resample("1s", label/closed=left)"""
    cols = ["update_time", f"bid{level}", f"ask{level}", f"bid{level}_vol", f"ask{level}_vol", "volume"]
    df = pd.read_csv(csv_path, usecols=cols)
    hhmmss = df["update_time"] // 1000                      # 093000200 → 93000 (HHMMSS)
    sec = (hhmmss // 10000) * 3600 + ((hhmmss % 10000) // 100) * 60 + (hhmmss % 100)
    dt = pd.to_datetime(sec, unit="s")
    s = (df.rename(columns={f"bid{level}": "bid", f"ask{level}": "ask",
                            f"bid{level}_vol": "bid_vol", f"ask{level}_vol": "ask_vol",
                            "volume": "cum_vol"})
           .set_index(dt)[["bid", "ask", "bid_vol", "ask_vol", "cum_vol"]]
           .resample("1s", label="left", closed="left").last())
    s.index = s.index.view("int64") // 10**9                 # 索引 = 午夜起秒数
    return s.dropna(how="all")


def align_leg(grid: pd.Index, leg_s: pd.DataFrame, tag: str) -> pd.DataFrame:
    """单腿 as-of 对齐到时段网格: 段内 ffill(秒索引不连续处分段, 不跨午休)"""
    j = grid.to_frame(index=False).set_index("sec").join(leg_s, how="left")
    seg_id = np.concatenate([[0], np.diff(grid.to_numpy()) != 1]).cumsum()
    f = j.groupby(seg_id).ffill()
    return f.rename(columns={c: f"{tag}_{c}" for c in ["bid", "ask", "bid_vol", "ask_vol", "cum_vol"]})


def main():
    date_dirs = sorted(d for d in DATA_ROOT.iterdir() if d.is_dir())
    print(f"待处理 {len(date_dirs)} 个交易日, 配对: 主力 {DOM_CONTRACT} 第{DOM_LEVEL}档 / "
          f"次主力 {SUB_CONTRACT} 第{SUB_LEVEL}档")

    parts = []
    for start, end in SESSIONS:
        s0 = hms_to_sec(start) + TRIM_START_SEC
        s1 = hms_to_sec(end) - TRIM_END_SEC
        parts.append(np.arange(s0, s1))
    grid = pd.Index(np.concatenate(parts), name="sec")       # [start, end) 各段拼接

    # 套利对 ID 子文件夹 + 日期开头文件名(按时间顺序排列)
    pair_id = f"{DOM_CONTRACT}_L{DOM_LEVEL}_{SUB_CONTRACT}_L{SUB_LEVEL}"
    out_dir = OUTPUT_ROOT / pair_id
    out_dir.mkdir(parents=True, exist_ok=True)

    merged_parts = []        # 同一套利对全部日期累积, 末尾合并成汇总文件

    for day_dir in date_dirs:
        date_tag = day_dir.name
        dom_s = load_leg_sec(day_dir / f"{DOM_CONTRACT}_day.csv", DOM_LEVEL)
        sub_s = load_leg_sec(day_dir / f"{SUB_CONTRACT}_day.csv", SUB_LEVEL)
        df = pd.concat([align_leg(grid, dom_s, "dom"), align_leg(grid, sub_s, "sub")], axis=1)

        # ---- 衍生列(基差 = 主力 - 次主力) ----
        df["buy_price"] = (df["dom_ask"] - df["sub_bid"]).round(4)     # 买基差: 买主力 & 卖次主力
        df["sell_price"] = (df["dom_bid"] - df["sub_ask"]).round(4)    # 卖基差: 卖主力 & 买次主力
        df["buy_vol"] = np.minimum(df["dom_ask_vol"], df["sub_bid_vol"])
        df["sell_vol"] = np.minimum(df["dom_bid_vol"], df["sub_ask_vol"])

        # ---- 双腿1档参考价(始终生成; close 信号序列基于它) ----
        dom_1 = align_leg(grid, dom_s if DOM_LEVEL == 1 else load_leg_sec(day_dir / f"{DOM_CONTRACT}_day.csv", 1), "dom1")
        sub_1 = align_leg(grid, sub_s if SUB_LEVEL == 1 else load_leg_sec(day_dir / f"{SUB_CONTRACT}_day.csv", 1), "sub1")
        buy1 = (dom_1["dom1_ask"] - sub_1["sub1_bid"]).round(4)
        sell1 = (dom_1["dom1_bid"] - sub_1["sub1_ask"]).round(4)

        # ---- 信号用 OHLC(基于双腿1档中间价) ----
        close = ((buy1 + sell1) / 2).round(4)
        open_ = close.shift(1)                              # 上一根 close
        open_.iloc[0] = close.iloc[0]                       # 首根无上一根, 取自身
        high = close.rolling(5).max().round(4)              # 最近 5 个 close 最大(前 4 行 NaN)
        low = close.rolling(5).min().round(4)

        # 每秒成交量(段内累计差分, 段首重置) 及双腿最小值
        seg_starts = np.concatenate([[True], np.diff(grid.to_numpy()) != 1])
        dom_sv = df["dom_cum_vol"].diff().clip(lower=0).fillna(0)
        sub_sv = df["sub_cum_vol"].diff().clip(lower=0).fillna(0)
        dom_sv[seg_starts] = 0
        sub_sv[seg_starts] = 0

        out_df = pd.DataFrame({
            "time": [f"{date_tag[:4]}-{date_tag[4:6]}-{date_tag[6:]} {sec_to_hms(s)}" for s in df.index],
            "dom_contract": DOM_CONTRACT, "sub_contract": SUB_CONTRACT,   # 标识配对合约(换月时变更)
            "buy_price": df["buy_price"],
            "sell_price": df["sell_price"],
            "spread": (df["sell_price"] - df["buy_price"]).round(4),
            "buy1": buy1, "sell1": sell1,
            "spread1": (sell1 - buy1).round(4),
            "close": close, "open": open_, "high": high, "low": low,
            f"dom_bid{DOM_LEVEL}": df["dom_bid"], f"dom_ask{DOM_LEVEL}": df["dom_ask"],
            f"sub_bid{SUB_LEVEL}": df["sub_bid"], f"sub_ask{SUB_LEVEL}": df["sub_ask"],
            "dom_cum_vol": df["dom_cum_vol"], "sub_cum_vol": df["sub_cum_vol"],
            "volume": np.minimum(dom_sv, sub_sv).astype(int),   # min(主力秒成交量, 次主力秒成交量)
            "buy_vol": df["buy_vol"], "sell_vol": df["sell_vol"],
        })

        out = out_dir / f"{date_tag}_基差_{pair_id}.csv"
        out_df.to_csv(out, index=False, encoding="utf-8-sig")
        merged_parts.append(out_df)
        print(f"{date_tag}: {len(out_df)} 行, buy_price 均值 {out_df['buy_price'].mean():.2f}, "
              f"sell_price 均值 {out_df['sell_price'].mean():.2f} → {out}")

    # ---- 汇总: 同一套利对全部日期按时间排序合并(每次运行自动刷新, 文件名含起止日期) ----
    if merged_parts:
        all_df = pd.concat(merged_parts, ignore_index=True)
        d0, d1 = date_dirs[0].name, date_dirs[-1].name
        merged_path = out_dir / f"汇总_基差_{pair_id}_{d0}_{d1}.csv"
        all_df.to_csv(merged_path, index=False, encoding="utf-8-sig")
        print(f"汇总: {len(all_df)} 行({len(merged_parts)} 天, {d0}~{d1}, 已按时间排序) → {merged_path}")


if __name__ == "__main__":
    main()
