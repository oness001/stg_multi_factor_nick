#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多通道组合策略对比脚本（内置路径版 · 支持辅助因子维度）

主要修正：
    1. FUNC_PATTERN / FUNC_SPLIT 支持 right_<factor>_<transform>[_<aux>]_<direction> 格式
    2. 新增【9.5】辅助因子对决
    3. 新增【13】多空均衡指数（核心：量化"好的信号应该多空都适合"）
"""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


# ============================================================
# ★★★ 只改这里：把你的 CSV 路径写死 ★★★
# ============================================================
CSV_PATH = r"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-l_s-test\ft_pool\过滤结果_GCmain_15min_20260701_20261130.csv"


CHANNELS = [
    "BB_plus2", "BB_plus1", "BB_pro", "BB",
    "MAMA_plus", "MAMA",
    "QT_pro", "QT", "KC",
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

FUNC_COLUMNS = ["函数", "因子", "变换", "辅助", "方向", "次数",
                "平均收益%", "平均sharpe", "平均回撤%", "平均10月%",
                "最佳收益%", "最佳sharpe"]

# 匹配 right_<factor>_<transform>[_<aux>]_<direction>
# 例：right_SMI_K_direct_long / right_RVI_K_direct_adx_short / right_STOCH_K_direct_exhaustion_long
FUNC_PATTERN = re.compile(
    r"(right_[A-Za-z0-9_]+?_(?:direct|bzh(?:_pro)?|2madiff|hist)(?:_[a-z]+)?_(?:long|short))"
)
FUNC_SPLIT = re.compile(
    r"^right_(.+?)_(direct|bzh(?:_pro)?|2madiff|hist)(?:_([a-z]+))?_(long|short)$"
)


# ========== 解析 ==========
def extract_channels(text):
    tokens = re.split(r"[^A-Za-z0-9_]+", text)
    return [t for t in tokens if t in CHANNELS]


def extract_funcs(text):
    return FUNC_PATTERN.findall(text)


def split_func(func_name):
    """
    right_RVI_K_direct_adx_short   -> ('RVI_K', 'direct', 'adx', 'short')
    right_SMI_K_direct_long        -> ('SMI_K', 'direct', 'none', 'long')
    right_STOCH_K_bzh_pro_long     -> ('STOCH_K', 'bzh_pro', 'none', 'long')
    """
    m = FUNC_SPLIT.match(func_name)
    if not m:
        return func_name, "?", "none", "?"
    return m.group(1), m.group(2), m.group(3) or "none", m.group(4)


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

    funcs = extract_funcs(name)
    return filters, signals, funcs, direction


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


def summarize_funcs(records):
    bucket = defaultdict(list)
    for r in records:
        for fn in r["funcs"]:
            bucket[fn].append(r)

    rows = []
    for fn, rs in bucket.items():
        n = len(rs)
        best = max(rs, key=lambda x: x.get("score", -float("inf")))
        factor, transform, aux, direction = split_func(fn)
        rows.append({
            "函数": fn,
            "因子": factor,
            "变换": transform,
            "辅助": aux,
            "方向": direction,
            "次数": n,
            "平均收益%": sum(x["return"] for x in rs) / n,
            "平均sharpe": sum(x["sharpe"] for x in rs) / n,
            "平均回撤%": sum(x["mdd"] for x in rs) / n,
            "平均10月%": sum(x["oct"] for x in rs) / n,
            "最佳收益%": best["return"],
            "最佳sharpe": best["sharpe"],
        })

    df = pd.DataFrame(rows, columns=FUNC_COLUMNS)
    if len(df):
        df = df.sort_values("平均sharpe", ascending=False).reset_index(drop=True)
    return df


def summarize_by_component(records, component_idx):
    """component_idx: 0=因子, 1=变换, 2=辅助, 3=方向"""
    name_map = {0: "因子", 1: "变换", 2: "辅助", 3: "方向"}
    bucket = defaultdict(list)
    for r in records:
        for fn in r["funcs"]:
            comps = split_func(fn)
            bucket[comps[component_idx]].append(r)

    rows = []
    for comp, rs in bucket.items():
        n = len(rs)
        rows.append({
            name_map[component_idx]: comp,
            "出现次数": n,
            "平均收益%": sum(x["return"] for x in rs) / n,
            "平均sharpe": sum(x["sharpe"] for x in rs) / n,
            "平均回撤%": sum(x["mdd"] for x in rs) / n,
            "平均10月%": sum(x["oct"] for x in rs) / n,
        })

    df = pd.DataFrame(rows, columns=[name_map[component_idx], "出现次数",
                                     "平均收益%", "平均sharpe", "平均回撤%", "平均10月%"])
    if len(df):
        df = df.sort_values("平均sharpe", ascending=False).reset_index(drop=True)
    return df


def compute_long_short_balance(records):
    """
    按 (因子, 变换, 辅助) 组合，计算多空均衡指数
    balance = min(best_sharpe_long, best_sharpe_short) / max(...)
    越接近 1 越对称
    """
    bucket = defaultdict(lambda: {"long": [], "short": []})
    for r in records:
        for fn in r["funcs"]:
            factor, transform, aux, direction = split_func(fn)
            if direction in ("long", "short"):
                bucket[(factor, transform, aux)][direction].append(r)

    rows = []
    for key, dirs in bucket.items():
        longs = dirs["long"]
        shorts = dirs["short"]
        if not longs or not shorts:
            continue
        best_long = max(longs, key=lambda x: x.get("sharpe", -float("inf")))
        best_short = max(shorts, key=lambda x: x.get("sharpe", -float("inf")))
        long_s = best_long["sharpe"]
        short_s = best_short["sharpe"]
        if long_s <= 0 or short_s <= 0:
            balance = 0.0
        else:
            balance = min(long_s, short_s) / max(long_s, short_s)
        rows.append({
            "因子": key[0],
            "变换": key[1],
            "辅助": key[2],
            "long最佳sharpe": long_s,
            "long最佳收益%": best_long["return"],
            "short最佳sharpe": short_s,
            "short最佳收益%": best_short["return"],
            "多空均衡指数": balance,
            "long样本": len(longs),
            "short样本": len(shorts),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("多空均衡指数", ascending=False).reset_index(drop=True)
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
        filters, signals, funcs, direction = parse_name(name)
        rec = {
            "name": name,
            "filters": filters,
            "signals": signals,
            "funcs": funcs,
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
        print(filt_df)
    else:
        print("(无过滤器——所有策略都是单通道结构)")

    # ---------- 2. 主信号统计 ----------
    print()
    print("=" * 92)
    print("【2】每个通道作为「主信号」的表现")
    print("=" * 92)
    sig_df = summarize(records, "signals")
    if len(sig_df):
        print(sig_df)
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
    print(strat_df)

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
        duel_df = pd.DataFrame(duel_rows).sort_values(
            "信号sharpe", ascending=False, na_position="last"
        ).reset_index(drop=True)
        print(duel_df)

    # ---------- 5. 结论 ----------
    print()
    print("=" * 92)
    print("【5】结论（通道层）")
    print("=" * 92)

    if len(filt_df):
        bf = filt_df.iloc[0]
        print(f"★ 最优过滤器：{bf['通道']}")
        print(f"   次数 {int(bf['出现次数'])} | sharpe {bf['平均sharpe']:.3f} | "
              f"收益 {bf['平均收益%']:.3f}% | 回撤 {bf['平均回撤%']:.3f}% | "
              f"10月 {bf['平均10月%']:.3f}%")
    else:
        print("★ 最优过滤器：（本批数据无过滤器）")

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

    # ---------- 6. 通道专项对决 ----------
    print()
    print("=" * 92)
    print("【6】通道专项对决（sharpe 高的胜）")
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

    # ---------- 7. 函数统计 ----------
    print()
    print("=" * 92)
    print("【7】每个策略函数（right_<factor>_<transform>[_<aux>]_<direction>）的表现")
    print("=" * 92)
    func_df = summarize_funcs(records)
    if len(func_df):
        print(func_df)
        print()
        print(f"共 {len(func_df)} 个不同函数，已按平均 sharpe 降序排列。")
    else:
        print("(未识别到任何 right_XXX 函数名)")

    # ---------- 8. 函数对决 ----------
    print()
    print("=" * 92)
    print("【8】函数专项对决（平均 sharpe 高的胜）")
    print("=" * 92)
    if len(func_df) >= 2:
        top = func_df.head(2)
        print(f"  最优函数：{top.iloc[0]['函数']}")
        print(f"   平均 sharpe {top.iloc[0]['平均sharpe']:.3f} | "
              f"平均收益 {top.iloc[0]['平均收益%']:.3f}% | "
              f"平均回撤 {top.iloc[0]['平均回撤%']:.3f}% | "
              f"次数 {int(top.iloc[0]['次数'])}")
        print(f"  次优函数：{top.iloc[1]['函数']}")
        print(f"   平均 sharpe {top.iloc[1]['平均sharpe']:.3f} | "
              f"平均收益 {top.iloc[1]['平均收益%']:.3f}% | "
              f"平均回撤 {top.iloc[1]['平均回撤%']:.3f}% | "
              f"次数 {int(top.iloc[1]['次数'])}")
        gap = top.iloc[0]["平均sharpe"] - top.iloc[1]["平均sharpe"]
        print(f"  sharpe 差距：{gap:+.3f}")
    else:
        print(f"  (只有 {len(func_df)} 个函数样本，无法做函数对决)")

    # ---------- 9. 因子对决 ----------
    print()
    print("=" * 92)
    print("【9】因子维度对决")
    print("=" * 92)
    factor_df = summarize_by_component(records, 0)
    if len(factor_df):
        print(factor_df)
        if len(factor_df) >= 2:
            bf = factor_df.iloc[0]
            print(f"\n  → 最优因子：{bf['因子']}（平均 sharpe {bf['平均sharpe']:.3f}，"
                  f"平均收益 {bf['平均收益%']:.3f}%，{int(bf['出现次数'])} 个样本）")
    else:
        print("(无因子信息)")

    # ---------- 9.5. 辅助因子对决（新增） ----------
    print()
    print("=" * 92)
    print("【9.5】辅助因子维度对决（adx / exhaustion / real / none）")
    print("=" * 92)
    aux_df = summarize_by_component(records, 2)
    if len(aux_df):
        print(aux_df)
        if len(aux_df) >= 2:
            ba = aux_df.iloc[0]
            print(f"\n  → 平均 sharpe 最高的辅助：{ba['辅助']}"
                  f"（sharpe {ba['平均sharpe']:.3f}，"
                  f"收益 {ba['平均收益%']:.3f}%，"
                  f"{int(ba['出现次数'])} 个样本）")
    else:
        print("(无辅助因子信息)")

    # ---------- 10. 变换对决 ----------
    print()
    print("=" * 92)
    print("【10】变换维度对决（direct / bzh / 2madiff / hist）")
    print("=" * 92)
    transform_df = summarize_by_component(records, 1)
    if len(transform_df):
        print(transform_df)
        if len(transform_df) >= 2:
            bt = transform_df.iloc[0]
            print(f"\n  → 最优变换：{bt['变换']}（平均 sharpe {bt['平均sharpe']:.3f}，"
                  f"平均收益 {bt['平均收益%']:.3f}%，{int(bt['出现次数'])} 个样本）")
    else:
        print("(无变换信息)")

    # ---------- 11. 综合最优 ----------
    print()
    print("=" * 92)
    print("【11】综合最优（通道 + 函数 + 单策略）")
    print("=" * 92)

    print("通道层：")
    if len(filt_df):
        print(f"  最优过滤器 = {filt_df.iloc[0]['通道']}")
    if len(sig_df):
        print(f"  最优主信号 = {sig_df.iloc[0]['通道']}")

    print("\n函数层：")
    if len(func_df):
        print(f"  最优函数 = {func_df.iloc[0]['函数']}")
        print(f"  最优因子 = {func_df.iloc[0]['因子']}")
        print(f"  最优变换 = {func_df.iloc[0]['变换']}")
        print(f"  最优辅助 = {func_df.iloc[0]['辅助']}")

    print("\n单策略层：")
    print(f"  最优策略 = {best['策略名(截断)']}")
    print(f"  收益 {best['收益%']:.3f}% | sharpe {best['sharpe']:.3f} | "
          f"回撤 {best['回撤%']:.3f}% | 10月 {best['10月%']:.3f}%")

    # ---------- 12. 多空均衡指数（新增，最关键） ----------
    print()
    print("=" * 92)
    print("【12】多空均衡指数（按 因子 × 变换 × 辅助 分组）")
    print("=" * 92)
    print("说明：balance = min(sharpe_L, sharpe_S) / max(sharpe_L, sharpe_S)")
    print("      越接近 1 越对称，> 0.7 可认为多空均衡\n")
    balance_df = compute_long_short_balance(records)
    if len(balance_df):
        print(balance_df)
        print()
        # 只看辅助因子的多空均衡
        aux_balance = balance_df.groupby("辅助").agg({
            "多空均衡指数": "mean",
            "long最佳sharpe": "mean",
            "short最佳sharpe": "mean",
            "long样本": "sum",
            "short样本": "sum",
        }).reset_index().sort_values("多空均衡指数", ascending=False)
        print("=" * 92)
        print("【12.1】辅助因子级别的多空均衡汇总")
        print("=" * 92)
        print(aux_balance)
        print()
        best_bal = aux_balance.iloc[0]
        print(f"★ 多空最均衡的辅助因子：{best_bal['辅助']}")
        print(f"   平均均衡指数 {best_bal['多空均衡指数']:.3f} | "
              f"long 平均 sharpe {best_bal['long最佳sharpe']:.3f} | "
              f"short 平均 sharpe {best_bal['short最佳sharpe']:.3f}")
    else:
        print("(需要同时存在 long 和 short 样本才能计算均衡指数)")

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