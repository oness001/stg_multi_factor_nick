#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多通道组合策略对比脚本（内置路径版 · 已修复空过滤器情况）

用法：
    1. 修改下面 CSV_PATH 为你的文件路径
    2. 直接运行本脚本（IDE 点运行 / Jupyter 单元格运行均可）
"""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


# ============================================================
# ★★★ 只改这里：把你的 CSV 路径写死 ★★★
# ============================================================
CSV_PATH = r"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-long_short\ft_pool\过滤结果_GCmain_15min_20260801_20261130.csv"
CSV_PATH = r"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-l_s-test\raw_base_ft\GCmain_15min_20260701_20261130.csv"
# 或 xlsx 也行：CSV_PATH = "过滤结果_GCmain_15min.xlsx"
# ============================================================


CHANNELS = [
    "BB_plus2", "BB_plus1", "BB_pro", "BB",
    "MAMA_plus", "MAMA",
    "QT_pro", "QT",
    "KC",
]

METRIC_COLS = {
    "return": "累计收益率%",
    "sharpe": "sharpe比率",
    "mdd": "最大回撤%",
    "cost": "交易成本占比%",
    "oct": "2026-10-01+累计收益率%",
    "trades": "交易次数",
    "hold": "持仓比率%",
}

SUMMARY_COLUMNS = ["通道", "出现次数", "平均收益%", "平均sharpe",
                   "平均回撤%", "平均成本%", "平均10月%"]


# ========== 解析 ==========
def extract_channels(text):
    tokens = re.split(r"[^A-Za-z0-9_]+", text)
    return [t for t in tokens if t in CHANNELS]


def parse_name(name):
    direction = "unknown"
    if "&long" in name:
        direction = "long"
    elif "&short" in name:
        direction = "short"
    elif "&both" in name:
        direction = "both"

    groups = []
    for p in name.split("&"):
        p = p.strip()
        if p in ("long", "short", "both"):
            continue
        if p.startswith("trailing_stop"):
            continue
        if p.startswith("is_false_signal") or p.startswith("is_true_signal"):
            continue
        chs = extract_channels(p)
        if chs:
            groups.append(chs)

    if len(groups) >= 2:
        filters = groups[0]
        signals = [ch for grp in groups[1:] for ch in grp]
    elif len(groups) == 1:
        filters, signals = [], groups[0]
    else:
        filters, signals = [], []

    return filters, signals, direction


def read_table(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"\n文件不存在：{p.resolve()}\n"
            f"请检查 CSV_PATH 是否写对（Windows 路径要用 r'...' 或双反斜杠）"
        )
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    return pd.read_csv(p, encoding="utf-8-sig")


# ========== 评分 ==========
def composite_score(r):
    try:
        s = r["sharpe"] / 5.0 * 0.40
        s += r["return"] / 15.0 * 0.25
        s += max(0.0, 1.0 - r["mdd"] / 5.0) * 0.20
        s += r["oct"] / 3.0 * 0.15
        return s
    except (TypeError, KeyError, ZeroDivisionError):
        return float("-inf")


def summarize(records, key):
    """按通道统计；rows 为空时也返回带列名的 DataFrame"""
    bucket = defaultdict(list)
    for r in records:
        for ch in r[key]:
            bucket[ch].append(r)

    rows = []
    for ch, rs in bucket.items():
        n = len(rs)
        rows.append({
            "通道": ch,
            "出现次数": n,
            "平均收益%": sum(x["return"] for x in rs) / n,
            "平均sharpe": sum(x["sharpe"] for x in rs) / n,
            "平均回撤%": sum(x["mdd"] for x in rs) / n,
            "平均成本%": sum(x["cost"] for x in rs) / n,
            "平均10月%": sum(x["oct"] for x in rs) / n,
        })

    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if len(df):
        df = df.sort_values("平均sharpe", ascending=False).reset_index(drop=True)
    return df


# ========== 主流程 ==========
def analyze(path):
    print(f"\n读取文件：{Path(path).resolve()}\n")

    df = read_table(path)

    name_col = "策略名称" if "策略名称" in df.columns else df.columns[0]
    if name_col not in df.columns:
        print(f"[ERROR] 找不到策略名称列，现有列：{list(df.columns)}")
        return

    records = []
    for _, row in df.iterrows():
        name = str(row[name_col])
        filters, signals, direction = parse_name(name)
        rec = {
            "name": name,
            "filters": filters,
            "signals": signals,
            "direction": direction,
        }
        for k, col in METRIC_COLS.items():
            rec[k] = pd.to_numeric(row.get(col, float("nan")), errors="coerce")
        rec["score"] = composite_score(rec)
        records.append(rec)

    print(f"共解析 {len(records)} 条策略\n")

    # ---------- 1. 过滤器统计 ----------
    print("=" * 92)
    print("【1】每个通道作为「过滤器」的表现")
    print("=" * 92)
    filt_df = summarize(records, "filters")
    if len(filt_df):
        print(filt_df.tail(10).to_string(index=False, float_format="%.3f"))
    else:
        print("(无过滤器——所有策略都是单通道结构)")

    # ---------- 2. 主信号统计 ----------
    print()
    print("=" * 92)
    print("【2】每个通道作为「主信号」的表现")
    print("=" * 92)
    sig_df = summarize(records, "signals")
    if len(sig_df):
        print(sig_df.tail(10).to_string(index=False, float_format="%.3f"))
    else:
        print("(无主信号——策略名解析异常)")

    # ---------- 3. 策略排名 ----------
    print()
    print("=" * 92)
    print("【3】每条策略综合评分排名（降序）")
    print("=" * 92)
    strat_df = pd.DataFrame([{
        "策略名(截断)": (r["name"][:60] + "...") if len(r["name"]) > 60 else r["name"],
        "收益%": r["return"],
        "sharpe": r["sharpe"],
        "回撤%": r["mdd"],
        "10月%": r["oct"],
        "成本%": r["cost"],
        "score": r["score"],
    } for r in records]).sort_values("score", ascending=False).reset_index(drop=True)
    print(strat_df.tail(10).to_string(index=False, float_format="%.3f"))

    # ---------- 4. 通道对决 ----------
    print()
    print("=" * 92)
    print("【4】通道对决（过滤器 vs 主信号）")
    print("=" * 92)
    filt_ch = set(filt_df["通道"]) if "通道" in filt_df.columns else set()
    sig_ch = set(sig_df["通道"]) if "通道" in sig_df.columns else set()
    all_ch = sorted(filt_ch | sig_ch)

    if not all_ch:
        print("(无通道信息)")
    else:
        duel_rows = []
        for ch in all_ch:
            f = filt_df[filt_df["通道"] == ch] if "通道" in filt_df.columns else filt_df.iloc[0:0]
            s = sig_df[sig_df["通道"] == ch] if "通道" in sig_df.columns else sig_df.iloc[0:0]
            duel_rows.append({
                "通道": ch,
                "过滤次数": int(f["出现次数"].iloc[0]) if len(f) else 0,
                "过滤sharpe": float(f["平均sharpe"].iloc[0]) if len(f) else float("nan"),
                "信号次数": int(s["出现次数"].iloc[0]) if len(s) else 0,
                "信号sharpe": float(s["平均sharpe"].iloc[0]) if len(s) else float("nan"),
            })
        duel_df = pd.DataFrame(duel_rows)
        duel_df = duel_df.sort_values(
            "信号sharpe", ascending=False, na_position="last"
        ).reset_index(drop=True)
        print(duel_df.to_string(index=False, float_format="%.3f", na_rep="-"))

    # ---------- 5. 结论 ----------
    print()
    print("=" * 92)
    print("【5】结论")
    print("=" * 92)

    if len(filt_df):
        bf = filt_df.iloc[0]
        print(f"★ 最优过滤器：{bf['通道']}")
        print(f"   次数 {int(bf['出现次数'])} | sharpe {bf['平均sharpe']:.3f} | "
              f"收益 {bf['平均收益%']:.3f}% | 回撤 {bf['平均回撤%']:.3f}% | "
              f"10月 {bf['平均10月%']:.3f}%")
    else:
        print("★ 最优过滤器：（本批数据全部为单通道结构，无过滤器可评估）")

    if len(sig_df):
        bs = sig_df.iloc[0]
        print(f"\n★ 最优主信号：{bs['通道']}")
        print(f"   次数 {int(bs['出现次数'])} | sharpe {bs['平均sharpe']:.3f} | "
              f"收益 {bs['平均收益%']:.3f}% | 回撤 {bs['平均回撤%']:.3f}% | "
              f"10月 {bs['平均10月%']:.3f}%")

    best = strat_df.iloc[0]
    print(f"\n★ 最优策略：{best['策略名(截断)']}")
    print(f"   收益 {best['收益%']:.3f}% | sharpe {best['sharpe']:.3f} | "
          f"回撤 {best['回撤%']:.3f}% | 10月 {best['10月%']:.3f}% | "
          f"cost {best['成本%']:.3f}% | score {best['score']:.3f}")

    # ---------- 6. 专项对决 ----------
    print()
    print("=" * 92)
    print("【6】专项对决（sharpe 高的胜）")
    print("=" * 92)

    pairs = [
        ("BB", "MAMA"),
        ("BB_pro", "MAMA_plus"),
        ("QT", "QT_pro"),
        ("QT", "MAMA"),
    ]

    has_filt_col = "通道" in filt_df.columns
    has_sig_col = "通道" in sig_df.columns

    for a, b in pairs:
        a_f = filt_df[filt_df["通道"] == a]["平均sharpe"].tolist() if has_filt_col else []
        b_f = filt_df[filt_df["通道"] == b]["平均sharpe"].tolist() if has_filt_col else []
        a_s = sig_df[sig_df["通道"] == a]["平均sharpe"].tolist() if has_sig_col else []
        b_s = sig_df[sig_df["通道"] == b]["平均sharpe"].tolist() if has_sig_col else []

        af = a_f[0] if a_f else float("nan")
        bf = b_f[0] if b_f else float("nan")
        as_ = a_s[0] if a_s else float("nan")
        bs = b_s[0] if b_s else float("nan")

        def fmt(x):
            return f"{x:>6.3f}" if pd.notna(x) else "   -  "

        print(f"  {a:>12} vs {b:<12} | 过滤: {fmt(af)} vs {fmt(bf)}  "
              f"| 信号: {fmt(as_)} vs {fmt(bs)}")

        verdicts = []
        if pd.notna(af) and pd.notna(bf):
            verdicts.append(f"过滤器 {a if af > bf else b}")
        if pd.notna(as_) and pd.notna(bs):
            verdicts.append(f"主信号 {a if as_ > bs else b}")
        if verdicts:
            print(f"  {' ' * 4}→ 胜出：{' / '.join(verdicts)}")
        else:
            print(f"  {' ' * 4}→ 样本不足，无法判定")

    print()
    print("=" * 92)
    print("分析完成")
    print("=" * 92)


if __name__ == "__main__":
    try:
        analyze(CSV_PATH)
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()