# -*- coding: utf-8 -*-
"""
demo：读取 top_results.csv（每行一个策略组合），拆分 stg_names 里的每个子策略，
生成新 CSV：每个子策略一行，组合级指标在组内每行重复。

输入目录名格式：{周期}-{方向}-{品种}，如 15min-long-CLmain
  -> inv0 = 15min, 方向 = long, coin_name = CLmain
"""
import ast

import pandas as pd


def parse_dir_name(dir_name: str):
    """目录名拆成 (周期, 方向, 品种)，如 15min-long-CLmain -> ('15min', 'long', 'CLmain')"""
    parts = dir_name.split("-")
    if len(parts) != 3:
        raise ValueError(f"目录名格式应为 周期-方向-品种，实际: {dir_name}")
    return parts[0], parts[1], parts[2]


def parse_to_g_df(df):
    ACCOUNT_ID = "acc-003"  # account_id 固定占位值（另有用途）
    CL_CANSHU = "[1,1]"     # cl_canshu 固定占位参数
    IS_RUN = 1              # is_run 固定值
    GROUP_FMT = "G{:02d}"   # 组名编号：第1个组合 -> 组名01，第2个 -> 组名02 ...
    inv0 = '15min'
    _direction = 'long'
    coin_name = 'CLmain'


    # 组合级指标列 = 原表全部列，去掉 stg_names（其内容已拆到每行 cl_name）
    metric_cols = [c for c in df.columns if c != "stg_names"]

    rows = []
    for i, combo in df.iterrows():
        group = GROUP_FMT.format(i + 1)
        stg_list = ast.literal_eval(combo["stg_names"])
        metrics = {c: combo[c] for c in metric_cols}
        for stg in stg_list:
            rows.append({
                "account_id": ACCOUNT_ID,
                "group": group,
                "coin_name": coin_name,
                "inv0": inv0,
                "cl_name": stg,
                "cl_canshu": CL_CANSHU,
                "is_run": IS_RUN,
                **metrics,
            })

    out = pd.DataFrame(rows)
    return out

if __name__ == "__main__":
    main()
