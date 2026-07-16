"""
策略信号因子筛选脚本 V1
---------------------------------
输入: 信号结果02.csv
分组: 按 (symbol, cl_func) 双重分组, 每个品种每个信号因子独立筛 Top3
逻辑:
  Step1 4条硬门槛 AND (各剔除组内极端20%)
  Step2 月度稳定性硬约束 (盈利月数 >= 5)
  Step3 rank 求和综合评分
  Step4 排序 (综合分desc -> 交易胜率desc -> 交易次数desc)
  Step5 Top3 + 第一个参数尽可能不一样
输出:
  入选策略清单-过滤.csv           (精简版)
  入选策略_完整指标快照-过滤.csv   (完整版)
日志:
  VERBOSE=0 沿用 print 简洁输出
  VERBOSE=1 用 loguru 打印每步明细
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import orjson
from loguru import logger

# 配置 loguru 控制台输出
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
)


def parse_first_param(strategy_name, cl_func):
    """
    从策略名称里找 <cl_func>^ 后的第一个数值作为 p1
    用 lookbehind 防止 cl_func 名作为更长字符串的子串被误匹配
    例:
      策略名称='ema_fast_higher_slow^60^160&is_true_signal^1&...'
      cl_func='ema_fast_higher_slow' -> p1=60.0
    """
    if pd.isna(strategy_name) or pd.isna(cl_func):
        return np.nan
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(str(cl_func))}\^([0-9.]+)"
    m = re.search(pattern, str(strategy_name))
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return np.nan
    return np.nan


def filter_group(g, symbol_name="", cl_func_name="", verbose=0):
    """对单个 (symbol, cl_func) 组执行 Step1~5"""
    g = g.copy()
    N = len(g)
    if N == 0:
        return None

    if verbose >= 1:
        logger.info(f"[{symbol_name} | {cl_func_name}] 起始 N={N}")

    # ===== Step 1: 4条硬门槛 AND =====
    mask = pd.Series([True] * N, index=g.index)
    n_drop = int(np.ceil(N * DROP_RATIO))
    drop_counts = {}

    if n_drop > 0:
        # 规则2: 剔除 total+交易次数 最高的20% (ascending=False → 值大rank小)
        r = g["total+交易次数"].rank(method="first", ascending=False)
        m = r <= n_drop
        drop_counts["规则2(交易次数最高20%)"] = int(m.sum())
        mask &= ~m
        # 规则3: 剔除 total+交易胜率% 最低的20% (ascending=True → 值小rank小)
        r = g["total+交易胜率%"].rank(method="first", ascending=True)
        m = r <= n_drop
        drop_counts["规则3(交易胜率最低20%)"] = int(m.sum())
        mask &= ~m
        # 规则4: 剔除 |total+最大回撤%| 最高的20%
        r = g["total+最大回撤%"].abs().rank(method="first", ascending=False)
        m = r <= n_drop
        drop_counts["规则4(回撤最高20%)"] = int(m.sum())
        mask &= ~m
        # 规则5: 剔除 total+总收益率% 最低的20%
        r = g["total+总收益率%"].rank(method="first", ascending=True)
        m = r <= n_drop
        drop_counts["规则5(收益率最低20%)"] = int(m.sum())
        mask &= ~m

    survivors0 = g[mask].copy()

    if verbose >= 1:
        for k, v in drop_counts.items():
            logger.info(f"  Step1 {k}: 剔除 {v} 条")
        logger.info(f"  Step1 AND 后剩余: {len(survivors0)} 条")

    if len(survivors0) == 0:
        if verbose >= 1:
            logger.warning(f"  [{symbol_name} | {cl_func_name}] Step1 后无策略")
        return None

    # ===== Step 2: 月度稳定性硬约束 =====
    before = len(survivors0)
    MIN_PROFIT_MONTHS0 = MIN_PROFIT_MONTHS
    for _ in range(3):
        survivors = survivors0[survivors0["盈利月数"] >= MIN_PROFIT_MONTHS0].copy()
        after = len(survivors)
        if after == 0:
            MIN_PROFIT_MONTHS0 -= 1
            continue
        else:
            break


    if verbose >= 1:
        logger.info(
            f"  Step2 盈利月数>={MIN_PROFIT_MONTHS}: "
            f"剔除 {before - after} 条, 剩余 {after} 条"
        )
    if after == 0:
        if verbose >= 1:
            logger.warning(f"  [{symbol_name} | {cl_func_name}] Step2 后无策略")
        return None

    # ===== Step 3: 综合评分 (rank 求和) =====
    # 正向: ascending=True  → 值大rank大
    # 反向: ascending=False → 值小rank大
    survivors["_r_sharpe"] = survivors["total+sharpe比率"].rank(method="average", ascending=True)
    survivors["_r_calmar"] = survivors["total+calmar比率"].rank(method="average", ascending=True)
    survivors["_r_annual"] = survivors["total+年化收益率%"].rank(method="average", ascending=True)
    survivors["_r_plratio"] = survivors["total+盈亏比"].rank(method="average", ascending=True)
    survivors["_r_drawdown_inv"] = survivors["total+最大回撤%"].abs().rank(method="average", ascending=False)
    survivors["_r_std_inv"] = survivors["月度收益std"].rank(method="average", ascending=False)

    survivors["综合分"] = (
        WEIGHTS["sharpe"] * survivors["_r_sharpe"]
        + WEIGHTS["calmar"] * survivors["_r_calmar"]
        + WEIGHTS["annual_return"] * survivors["_r_annual"]
        + WEIGHTS["profit_loss_ratio"] * survivors["_r_plratio"]
        + WEIGHTS["drawdown_inverse"] * survivors["_r_drawdown_inv"]
        + WEIGHTS["monthly_std_inverse"] * survivors["_r_std_inv"]
    )

    # ===== Step 4: 排序 (综合分 -> 交易胜率 -> 交易次数) =====
    survivors = survivors.sort_values(
        by=["综合分", "total+交易胜率%", "total+交易次数"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    if verbose >= 1:
        top_show = min(5, len(survivors))
        logger.info(f"  Step3 综合分 Top{top_show}:")
        for i in range(top_show):
            row = survivors.loc[i]
            logger.info(
                f"    Rank{i + 1}: p1={row['第一个参数p1']}, "
                f"综合分={row['综合分']:.2f}, "
                f"sharpe={row['total+sharpe比率']:.2f}, "
                f"回撤={row['total+最大回撤%']:.2f}%, "
                f"胜率={row['total+交易胜率%']:.1f}%, "
                f"盈利月={row['盈利月数']}"
            )

    # ===== Step 5: Top3 + 第一个参数多样性 =====
    p1_vals = survivors["第一个参数p1"].dropna()
    p1_range = (p1_vals.max() - p1_vals.min()) if len(p1_vals) >= 2 else 0.0
    min_gap = PARAM_GAP_RATIO * p1_range

    selected = [0]
    selection_notes = ["Rank1 (最高分)"]
    fallback = []

    for i in range(1, len(survivors)):
        if len(selected) >= TOP_N:
            break
        c_p1 = survivors.loc[i, "第一个参数p1"]
        if pd.isna(c_p1) or p1_range == 0:
            selected.append(i)
            selection_notes.append(f"Rank{i + 1} (无p1或p1_range=0, 直接选)")
            continue
        selected_p1s = [
            survivors.loc[j, "第一个参数p1"]
            for j in selected
            if not pd.isna(survivors.loc[j, "第一个参数p1"])
        ]
        if all(abs(c_p1 - p) >= min_gap for p in selected_p1s):
            selected.append(i)
            gaps = [abs(c_p1 - p) for p in selected_p1s]
            selection_notes.append(
                f"Rank{i + 1} (与已选p1最近距 {min(gaps):.1f} ≥ min_gap {min_gap:.1f})"
            )
        else:
            fallback.append(i)

    for i in fallback:
        if len(selected) >= TOP_N:
            break
        selected.append(i)
        selection_notes.append(f"Rank{i + 1} (fallback补位)")

    result = survivors.loc[selected].copy()
    result["排名"] = range(1, len(result) + 1)

    if verbose >= 1:
        logger.info(
            f"  Step5 入选 Top{len(result)} "
            f"(p1_range={p1_range:.1f}, min_gap={min_gap:.1f})"
        )
        for k, idx in enumerate(selected):
            row = result.iloc[k]
            logger.info(
                f"    {selection_notes[k]}: "
                f"p1={row['第一个参数p1']}, 综合分={row['综合分']:.2f}, "
                f"cl_canshu={row['cl_canshu']}"
            )
    return result


def main(save_falg_ix = (0,'filter_name')):
    if VERBOSE >= 1:
        logger.info(f"===== 启动策略筛选 (VERBOSE={VERBOSE}) =====")
        logger.info(f"输入: {INPUT_PATH}")
    else:
        print(f"输入: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    # 清洗: 所有 "+" 指标列强制转 float (剔除上游嵌入的表头字符串脏数据)
    metric_cols = [c for c in df.columns if "+" in c]
    for c in metric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 删除全指标为空的脏行 (即嵌入表头那种行)
    df = df.dropna(subset=metric_cols, how="all").reset_index(drop=True)

    msg = (
        f"读取: {len(df)} 行, "
        f"{df['symbol'].nunique()} 个 symbol, "
        f"{df['cl_func'].nunique()} 个 cl_func"
    )
    if VERBOSE >= 1:
        logger.info(msg)
    else:
        print(msg)

    # 识别月份字段
    month_pat = re.compile(r"^(\d{4}-\d{2}-\d{2})\+(.+)$")
    months = sorted({
        m.group(1)
        for col in df.columns
        if (m := month_pat.match(col))
    })
    monthly_return_cols = [f"{m}+总收益率%" for m in months]
    if VERBOSE >= 1:
        logger.info(
            f"识别到 {len(months)} 个月份: {months[0]} ~ {months[-1]}"
        )

    # 解析第一个参数 + 月度辅助字段
    df["第一个参数p1"] = df.apply(
        lambda r: parse_first_param(r["策略名称"], r["cl_func"]), axis=1
    )
    df["盈利月数"] = (df[monthly_return_cols] > 0).sum(axis=1)
    df["月度收益std"] = df[monthly_return_cols].std(axis=1)

    # 分组筛选: 按 (symbol, cl_func) 双重分组
    results_list = []
    sym_stats = {}
    for (symbol, cl_func), g in df.groupby(["symbol", "cl_func"]):
        r = filter_group(g, symbol_name=symbol, cl_func_name=cl_func, verbose=VERBOSE)
        if r is not None and len(r) > 0:
            results_list.append(r)
            sym_stats[symbol] = sym_stats.get(symbol, 0) + len(r)

    if not results_list:
        if VERBOSE >= 1:
            logger.warning("无策略通过筛选")
        else:
            print("无策略通过筛选")
        return

    results = pd.concat(results_list, ignore_index=True)
    summary = (
        f"筛选完成: {len(results)} 条策略入选, "
        f"覆盖 {results['symbol'].nunique()} 个 symbol, "
        f"{results['cl_func'].nunique()} 个 cl_func, "
        f"{results.groupby(['symbol', 'cl_func']).ngroups} 个 (symbol,cl_func) 组合"
    )
    if VERBOSE >= 1:
        logger.info(summary)
        logger.info("各 symbol 入选统计:")
        for sym, cnt in sorted(sym_stats.items()):
            logger.info(f"  symbol={sym}: 入选 {cnt} 条")
    else:
        print(summary)


    all_symbol_clname = {}
    for s,vv in results.groupby('symbol'):
        all_symbol_clname[s] = {save_falg_ix[1] :[i for i in vv['策略名称'].apply(lambda v: str(v).split('&')[save_falg_ix[0]]).unique()]}
    with open(OUTPUT_SHORT, "wb") as ff:
        ff.write(orjson.dumps(all_symbol_clname))

    # 输出2: 完整快照 (去掉中间 rank 列)
    rank_cols = [
        "_r_sharpe", "_r_calmar", "_r_annual",
        "_r_plratio", "_r_drawdown_inv", "_r_std_inv",
    ]
    full_cols = [c for c in results.columns if c not in rank_cols]
    results[full_cols].to_csv(OUTPUT_FULL, index=False, encoding="utf-8-sig")

    if VERBOSE >= 1:
        logger.info(f"精简清单: {OUTPUT_SHORT}")
        logger.info(f"完整快照: {OUTPUT_FULL}")
    else:
        print(f"精简清单: {OUTPUT_SHORT}")
        print(f"完整快照: {OUTPUT_FULL}")


if __name__ == "__main__":


    if 1:
        symbol_id = rf'GCmain'
        INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min\过滤结果-long-{symbol_id}-.csv"
        OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min"
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-过滤-{symbol_id}.json")
        OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-过滤-{symbol_id}.csv")

        DROP_RATIO = 0.20  # 剔除组内最高/最低20%
        MIN_PROFIT_MONTHS = 5  # Step2: 9个月度中盈利月数下限
        TOP_N = 3  # 每个cl_func最终选出条数上限
        PARAM_GAP_RATIO = 0.20  # Step5: 第一个参数最小间距 = p1_range * 0.20

        VERBOSE = 1  # 0=简洁print; 1=loguru详细日志

        WEIGHTS = {
            "sharpe": 0.25,
            "calmar": 0.25,
            "annual_return": 0.20,
            "profit_loss_ratio": 0.15,
            "drawdown_inverse": 0.10,
            "monthly_std_inverse": 0.05,
        }

        main((0,'filter_name'))

    if 1:
        INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min\信号结果-long-{symbol_id}.csv"
        OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min"
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-信号-{symbol_id}.json")
        OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-信号-{symbol_id}.csv")

        DROP_RATIO = 0.20  # 剔除组内最高/最低20%
        MIN_PROFIT_MONTHS = 5  # Step2: 9个月度中盈利月数下限
        TOP_N = 3  # 每个cl_func最终选出条数上限
        PARAM_GAP_RATIO = 0.20  # Step5: 第一个参数最小间距 = p1_range * 0.20
        VERBOSE = 1  # 0=简洁print; 1=loguru详细日志
        WEIGHTS = {
            "sharpe": 0.25,
            "calmar": 0.25,
            "annual_return": 0.20,
            "profit_loss_ratio": 0.15,
            "drawdown_inverse": 0.10,
            "monthly_std_inverse": 0.05,
        }

        main((1,'signal_name'))
