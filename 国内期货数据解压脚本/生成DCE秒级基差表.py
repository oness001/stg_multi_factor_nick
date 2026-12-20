# -*- coding: utf-8 -*-
"""
DCE 秒级基差表生成 —— 大商所品种 主力(DOM)×次主力(sub) 跨期配对

与 CFFEX 版(生成秒级基差表.py)的区别:
1. 每天的 DOM/sub 合约从 主力次主力总表.csv 逐日读取(大商所换月频繁, 不能写死)
2. DCE 白盘时段: 09:00-10:15 / 10:30-11:30 / 13:30-15:00
   (本数据源不含夜盘, 已核实 jm/i 日文件中 21/22/23 时零 tick)
3. 输出列带 dom_contract / sub_contract 标识当日配对合约(换月跳空一目了然)

输出: OUTPUT_ROOT/{品种}_L{D}_L{S}/{日期}_基差_{品种}_L{D}_L{S}.csv
     及同目录 汇总_基差_{品种}_L{D}_L{S}_{起始日}_{结束日}.csv
列结构与 CFFEX 版一致(20 列) + dom_contract/sub_contract 两列。
"""
import sys
import importlib
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
base = importlib.import_module("生成秒级基差表")     # 复用 load_leg_sec / align_leg / 时间工具

# ==================== CONFIG ====================
DEC_ROOT = Path(r"D:\tick_data\DEC_解压")            # 每日解压根目录
OUTPUT_ROOT = Path(r"D:\tick_data\基差")

INSTRUMENTS = ["jm", "i"]        # 要生成的品种(代码)
DOM_LEVEL = 2                    # 主力使用第几档(1~5)
SUB_LEVEL = 2                    # 次主力使用第几档(1~5)

SESSIONS = [("09:00:00", "10:15:00"), ("10:30:00", "11:30:00"), ("13:30:00", "15:00:00")]
# ==================================================


def main():
    tab = pd.read_csv(DEC_ROOT / "主力次主力总表.csv", dtype=str)
    day_dirs = sorted(d for d in DEC_ROOT.iterdir() if d.is_dir() and d.name.isdigit())
    print(f"{len(day_dirs)} 个交易日: {day_dirs[0].name}~{day_dirs[-1].name}, 品种 {INSTRUMENTS}, "
          f"档位 主力{DOM_LEVEL}/次主力{SUB_LEVEL}")

    parts = []
    for start, end in SESSIONS:
        parts.append(np.arange(base.hms_to_sec(start), base.hms_to_sec(end)))
    grid = pd.Index(np.concatenate(parts), name="sec")
    seg_starts = np.concatenate([[True], np.diff(grid.to_numpy()) != 1])

    for inst in INSTRUMENTS:
        pair_id = f"{inst}_L{DOM_LEVEL}_L{SUB_LEVEL}"
        out_dir = OUTPUT_ROOT / pair_id
        out_dir.mkdir(parents=True, exist_ok=True)
        merged = []
        pair_seen = {}
        for day_dir in day_dirs:
            r = tab[(tab["日期"] == day_dir.name) & (tab["品种"] == inst)]
            if r.empty:
                print(f"  跳过 {day_dir.name}: 总表无 {inst}")
                continue
            dom_ct, sub_ct = r.iloc[0]["DOM"], r.iloc[0]["sub"]
            pair_seen[(dom_ct, sub_ct)] = pair_seen.get((dom_ct, sub_ct), 0) + 1

            dom_s = base.load_leg_sec(day_dir / f"{dom_ct}_day.csv", DOM_LEVEL)
            sub_s = base.load_leg_sec(day_dir / f"{sub_ct}_day.csv", SUB_LEVEL)
            df = pd.concat([base.align_leg(grid, dom_s, "dom"), base.align_leg(grid, sub_s, "sub")], axis=1)

            # ---- 双腿1档参考价 + OHLC(与 CFFEX 版一致) ----
            dom_1 = base.align_leg(grid, dom_s if DOM_LEVEL == 1 else base.load_leg_sec(day_dir / f"{dom_ct}_day.csv", 1), "dom1")
            sub_1 = base.align_leg(grid, sub_s if SUB_LEVEL == 1 else base.load_leg_sec(day_dir / f"{sub_ct}_day.csv", 1), "sub1")
            buy1 = (dom_1["dom1_ask"] - sub_1["sub1_bid"]).round(4)
            sell1 = (dom_1["dom1_bid"] - sub_1["sub1_ask"]).round(4)
            close = ((buy1 + sell1) / 2).round(4)
            open_ = close.shift(1)
            open_.iloc[0] = close.iloc[0]
            high = close.rolling(5).max().round(4)
            low = close.rolling(5).min().round(4)

            df["buy_price"] = (df["dom_ask"] - df["sub_bid"]).round(4)
            df["sell_price"] = (df["dom_bid"] - df["sub_ask"]).round(4)
            dom_sv = df["dom_cum_vol"].diff().clip(lower=0).fillna(0)
            sub_sv = df["sub_cum_vol"].diff().clip(lower=0).fillna(0)
            dom_sv[seg_starts] = 0
            sub_sv[seg_starts] = 0

            out_df = pd.DataFrame({
                "time": [f"{day_dir.name[:4]}-{day_dir.name[4:6]}-{day_dir.name[6:]} {base.sec_to_hms(s)}" for s in df.index],
                "dom_contract": dom_ct, "sub_contract": sub_ct,
                "buy_price": df["buy_price"], "sell_price": df["sell_price"],
                "spread": (df["sell_price"] - df["buy_price"]).round(4),
                "buy1": buy1, "sell1": sell1, "spread1": (sell1 - buy1).round(4),
                "close": close, "open": open_, "high": high, "low": low,
                f"dom_bid{DOM_LEVEL}": df["dom_bid"], f"dom_ask{DOM_LEVEL}": df["dom_ask"],
                f"sub_bid{SUB_LEVEL}": df["sub_bid"], f"sub_ask{SUB_LEVEL}": df["sub_ask"],
                "dom_cum_vol": df["dom_cum_vol"], "sub_cum_vol": df["sub_cum_vol"],
                "volume": np.minimum(dom_sv, sub_sv).astype(int),
                "buy_vol": np.minimum(df["dom_ask_vol"], df["sub_bid_vol"]),
                "sell_vol": np.minimum(df["dom_bid_vol"], df["sub_ask_vol"]),
            })
            out_df.to_csv(out_dir / f"{day_dir.name}_基差_{pair_id}.csv", index=False, encoding="utf-8-sig")
            merged.append(out_df)

        all_df = pd.concat(merged, ignore_index=True)
        d0, d1 = day_dirs[0].name, day_dirs[-1].name
        all_df.to_csv(out_dir / f"汇总_基差_{pair_id}_{d0}_{d1}.csv", index=False, encoding="utf-8-sig")
        pairs_str = ", ".join(f"{k[0]}×{k[1]}({v}天)" for k, v in pair_seen.items())
        print(f"{inst}: {len(all_df)} 行 → {out_dir}")
        print(f"  逐日配对: {pairs_str}")


if __name__ == "__main__":
    main()
