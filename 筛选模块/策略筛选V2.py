

import os
import re
import sys
import numpy as np
import pandas as pd
import orjson
from loguru import logger

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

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


def filter_main(INPUT_PATH,symbol_id,TOP_N=3,aim_filter_col='总收益率%'):

    df = pd.read_csv(INPUT_PATH)
    df = df[df['symbol']==symbol_id].reset_index(drop=True)
    df['cl_filter_name'] = df['策略名称'].apply(lambda x:x.split('&')[0])
    df['cl_signal_name'] = df['策略名称'].apply(lambda x:x.split('&')[1])
    # metric_cols = [c for c in df.columns if ("+" in c) &('总收益率%' in c)&('交易次数' in c)]
    # for c in metric_cols:
    #     df[c] = pd.to_numeric(df[c], errors="coerce")
    # # 删除全指标为空的脏行 (即嵌入表头那种行)
    # df = df.dropna(subset=metric_cols, how="all").reset_index(drop=True)

    # print(df)
    date_cols =sorted( set([c.split('+')[0] for c in df.columns if "+" in c]))
    filter_cols = [dt0+"+"+'交易次数' for dt0 in date_cols]
    filter_cols += [dt0+"+"+'总收益率%' for dt0 in date_cols]
    all_filter_df = pd.DataFrame()
    filter_list_name = set()
    all_filter_list_name = set()
    for cl_func0,df0 in df.groupby('cl_func'):

        for dt0 in date_cols:
            df0[dt0 + "+" + '交易次数'] = df0[dt0 + "+" + '交易次数'].astype(float)
            df0[dt0+"+"+aim_filter_col] = df0[dt0+"+"+aim_filter_col].astype(float)

            con = df0[dt0 + "+" + '交易次数'] > 5
            l0 = df0[con].sort_values(dt0+"+"+aim_filter_col).iloc[-1:]['策略名称'].unique()
            filter_list_name.update(list(l0))

        df00 = df0[df0['策略名称'].isin(filter_list_name)].copy()
        df00['p1']  = df00['cl_canshu'].apply(lambda x: float(x.split('^')[1]))
        df00 =  df00.sort_values('p1')
        df00['p1'] = df00['p1'] .diff()
        df00 =  df00.sort_values('p1').dropna(subset=['p1'])
        df00 = df00.iloc[-1*TOP_N:]

        all_filter_df = pd.concat([all_filter_df, df00])
        all_filter_list_name.update(df00['策略名称'].tolist())
    all_filter_df = all_filter_df.reset_index(drop=True)
    print(all_filter_df)

    return all_filter_df,list(all_filter_list_name)

if __name__ == "__main__":
    direction = "long"
    code_ids =['GCmain', 'SImain', 'HGmain', 'CLmain', 'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                    "NQmain", "ESmain", "HSImain", "HTImain"]
    for symbol_id in code_ids:
        if 1:
            INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min-310-630\过滤结果-{direction}-{symbol_id}-{direction}.csv"
            OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min-310-630"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-过滤-{symbol_id}.json")
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-过滤-{symbol_id}-{direction}.csv")

            filter_cl_df,cl_name = filter_main(INPUT_PATH,symbol_id,TOP_N=3,aim_filter_col='总收益率%')
            filter_cl_df.to_csv(OUTPUT_FULL, index=False)

        if 1:
            INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min-310-630\信号结果-{direction}-{symbol_id}-{direction}.csv"
            OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min-310-630"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-信号-{symbol_id}.json")
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-信号-{symbol_id}-{direction}.csv")

            filter_cl_df,cl_name = filter_main(INPUT_PATH,symbol_id,TOP_N=3,aim_filter_col='总收益率%')
            filter_cl_df.to_csv(OUTPUT_FULL, index=False)

    direction = "short"
    code_ids = ['GCmain', 'SImain', 'HGmain', 'CLmain', 'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                    "NQmain", "ESmain", "HSImain", "HTImain"]
    for symbol_id in code_ids:
        if 1:
            INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min-310-630\过滤结果-{direction}-{symbol_id}-{direction}.csv"
            OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min-310-630"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-过滤-{symbol_id}.json")
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-过滤-{symbol_id}-{direction}.csv")

            filter_cl_df,cl_name = filter_main(INPUT_PATH,symbol_id,TOP_N=3,aim_filter_col='总收益率%')
            filter_cl_df.to_csv(OUTPUT_FULL, index=False)

        if 1:
            INPUT_PATH = rf"D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号结果-15min-310-630\信号结果-{direction}-{symbol_id}-{direction}.csv"
            OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-15min-310-630"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            OUTPUT_SHORT = os.path.join(OUTPUT_DIR, f"入选策略清单-信号-{symbol_id}.json")
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选策略_完整指标快照-信号-{symbol_id}-{direction}.csv")

            filter_cl_df,cl_name = filter_main(INPUT_PATH,symbol_id,TOP_N=3,aim_filter_col='总收益率%')
            filter_cl_df.to_csv(OUTPUT_FULL, index=False)

