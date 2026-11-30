from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from loguru import logger
from functools import reduce, partial
from multiprocessing import Pool

from tigeropen.examples.oauth2_client_config import describe
from tqdm import tqdm

# ==================== 强制底层库单线程，防止多进程死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# from factor_pool_channel import *
# from factor_pool_channel_pro import *
from factor_pool_channel_V2_raw import *

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")  # INFO, DEBUG

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

sys.path.append(rf'D:\nick01\stg_multi_factor_nick\全流程运行文档')
from 优化回测_V400_new import run_batch_single_stg, run_strategy_single

frequency = "15min"
MARKET_DATA_PATHS = {
    "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
    "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
    "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
    "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
    "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
    "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
    "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
    "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
    "ZRmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZRmain_{frequency}.csv",
    "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
    "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
    "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
    "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
    "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
}


def signal_con(df0):
    # con = (df0['累计收益率%'] >= 5) & (df0['最大回撤%'] <= 11) & (df0['{b_a_col}'] >= 1)
    # df000 = df0[con]
    df000 = df0
    all_df_list = []


    return df0


def filter_con(df0, is_nor):
    con = (df0['累计收益率%'] >= 5) & (df0['最大回撤%'] <= 11) & (df0['{b_a_col}'] >= 1)
    df000 = df0[con]
    all_df_list = []
    Nss = 40
    for dr in ['long', 'short']:
        df00 = df000[df000['direction'] == dr]
        for col0 in ['累计收益率%', '{b_a_col}', 'sortino比率', '最大连续亏损次数', '{b_a_col}', "{b_a_col}", '{b_a_col}', 'bar胜率%', '{b_a_col}']:
            df01 = df00[df00[col0] > df00[col0].quantile(0.1)]
            all_df_list.append(df01.sort_values(by=col0, ascending=True).tail(Nss))
        for col0 in ['最大回撤%', '日波动率%', '最大连续亏损次数']:
            df02 = df00[df00[col0] < df00[col0].quantile(0.9)]
            all_df_list.append(df02.sort_values(by=col0, ascending=False).tail(Nss))

        print(pd.concat(all_df_list).tail())

    df0 = pd.concat(all_df_list).drop_duplicates(subset=['策略名称'], keep='last')

    df0['信号名称'] = df0['策略名称'].apply(lambda x: x.split('&')[0])
    if  "inverse" in is_nor :
        df0['信号名称'] = df0['信号名称'].apply(lambda x: x.replace('short', 'long') if 'short' in x else x.replace('long', 'short'))
    elif  "nor" in is_nor :
        df0['信号名称'] = df0['信号名称'].apply(lambda x: x.replace('short', 'long') if 'short' in x else x.replace('long', 'short'))
    else:
        raise ValueError("Invalid is_nor value")

    return df0['信号名称'].tolist()


def run_single_stg_comb(code_id, signal_in_path, filer_path):
   
    df_ft = pd.read_csv(filer_path)
    df_stg = pd.read_csv(signal_in_path)

    df_short = signal_con(df_ft)
    df_long = signal_con(df_stg)



    # df_long['f0'] = df_long['策略名称'].apply(lambda x: x.split("&")[-2].split("^")[0] == "trailing_stop_profit")
    # print(df_long['f0'].value_counts())
    # df_long = df_long[df_long['f0']==True]
    # print(df_long.describe())

    df_short['信号名称_test'] = df_short['策略名称'].apply(lambda x: x.replace('short', 'test'))
    df_long['信号名称_test'] = df_long['策略名称'].apply(lambda x: x.replace('long', 'test'))
    cols = df_long.columns.tolist()
    print(cols)
    b_a_col = "累计收益率%"
    b_a_col = '最大连续盈利次数'
    q = 0.50
    q_cut_n = 10

    a_col = [i for i in cols if ("+累计收益率%" in i) ]
    a_col_ls = [i+"_ls" for i in cols if ("+累计收益率%" in i) ]
    a_col_l_and_s = [i+"_l+s" for i in cols if ("+累计收益率%" in i) ]
    a_col2 = [i for i in cols if (f"+{b_a_col}" in i) ]
    a_col_ls2 = [i+"_ls" for i in cols if (f"+{b_a_col}" in i) ]
    a_col_l_and_s2 = [i+"_l+s" for i in cols if  (f"+{b_a_col}" in i) ]

    df_long .rename(columns={k:k+"_long" for k in  a_col+ a_col2+["累计收益率%"]  }, inplace=True)
    df_short .rename(columns={k:k+"_short" for k in  a_col+ a_col2+["累计收益率%"]  }, inplace=True)
    l_cols = [k+"_long" for k in  a_col+ a_col2+["累计收益率%"]]
    s_cols = [k+"_short" for k in  a_col+ a_col2+["累计收益率%"]]

    df_all = pd.merge(df_long[['信号名称_test']+ l_cols], df_short[['信号名称_test']+ s_cols], on='信号名称_test', how='inner', suffixes=('_long', '_short'))

    a_col_long = [i for i in df_all.columns if "+累计收益率%_long" in i ]
    a_col_short = [i for i in df_all.columns if "+累计收益率%_short" in i ]
    df_all[a_col_ls] = df_all[a_col_long].values + df_all[a_col_short].values
    df_all[a_col_l_and_s] = df_all[a_col_long].values + df_all[a_col_short].values
    a_col_long = [i for i in df_all.columns if f"+{b_a_col}_long" in i]
    a_col_short = [i for i in df_all.columns if f"+{b_a_col}_short" in i]
    df_all[a_col_ls2] = df_all[a_col_long].values + df_all[a_col_short].values
    df_all[a_col_l_and_s2] = df_all[a_col_long].values + df_all[a_col_short].values
    df_all['累计收益率%_ls'] = df_all['累计收益率%_long'] + df_all['累计收益率%_short']

    print(list(df_all.keys()))
    print(a_col_ls)
    print(a_col_long)
    print(a_col_short)
    df_all.set_index('信号名称_test', inplace=True)







    date_list = [["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01"],
                 ["2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"],
                 ["2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"],
                 ["2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01"],
                 ["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01"],
                 ["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"]
                 ]

    for tx, date in enumerate(date_list):




        ls_list = [f'{t}+累计收益率%_ls'  for t in date ]
        df_all[f'{tx}+sum_ls'] = df_all[ls_list[:-1]].sum(axis=1)
        ls_list2 = [f'{t}+{b_a_col}_ls'  for t in date ]
        df_all[f'{tx}+sum_{b_a_col}_ls'] = df_all[ls_list2[:-1]].sum(axis=1)
        con_df_all = df_all[f'{tx}+sum_ls'] > 5
        df_all0 = df_all[con_df_all].copy()

        if b_a_col == "累计收益率%":
            df_all0 = df_all0[(df_all0[f'{tx}+sum_ls'].rank(pct=True)> q)].copy()
        else:
            df_all0 = df_all0[(df_all0[f'{tx}+sum_ls'].rank(pct=True)> q) & (df_all0[f'{tx}+sum_{b_a_col}_ls'].rank(pct=True)> q)].copy()

        df_all0[f'{tx}+累计收益率%_ls_qcut'] = pd.qcut(df_all0[f'{tx}+sum_ls'],q_cut_n)
        ls_index = df_all0.index
        ls_list.append(f'{tx}+sum_ls')
        ls_res = df_all0.groupby(f'{tx}+累计收益率%_ls_qcut', observed=True)[ls_list[-2:]].mean()
        ls_res[ls_list[-2]+'_rank'] = ls_res[ls_list[-2]].rank(method='min')
        print("ls_res:")
        print(ls_res)


        con_short = df_short['累计收益率%_short'] > 5
        con_short &= df_short[f'{date[-2]}+交易胜率%'] > 45
        con_short &= df_short[f'{date[-2]}+最大回撤%'] < 8
        df_short0 = df_short[con_short]

        con_long = df_long['累计收益率%_long'] > 5
        con_long &= df_long[f'{date[-2]}+交易胜率%'] > 45
        con_long &= df_long[f'{date[-2]}+最大回撤%'] < 8

        df_long0 = df_long[con_long]

        long_list = [f'{t}+累计收益率%_long'  for t in date ]
        df_long0[f'{tx}+累计收益率%_sum_long'] = df_long0[long_list[:-1]].sum(axis=1)

        long_list2 = [f'{t}+{b_a_col}_long'  for t in date ]
        df_long0[f'{tx}+{b_a_col}_sum_long'] = df_long0[long_list2[:-1]].sum(axis=1)

        if b_a_col == "累计收益率%":
            ccon = (df_long0[f'{tx}+累计收益率%_sum_long'].rank(pct=True)> q)
            ccon &= (df_long0[f'{tx}+累计收益率%_sum_long']> 5 )
            df_all_long = df_long0[ccon].copy()

        else:

            ccon =(df_long0[f'{tx}+累计收益率%_sum_long'].rank(pct=True)> q) & (df_long0[f'{tx}+{b_a_col}_sum_long'].rank(pct=True)> q)
            ccon &= (df_long0[f'{tx}+累计收益率%_sum_long']> 5 )
            df_all_long = df_long0[ccon].copy()

        df_all_long[f'{tx}+累计收益率%_sum_long_qcut'] = pd.qcut(df_all_long[f'{tx}+累计收益率%_sum_long'],q_cut_n)
        long_index = df_all_long.index
        #he ls_index 不重叠的比例

        df_all_long.sort_values(by=f'{tx}+累计收益率%_sum_long', ascending=False, inplace=True)
        long_list.append(f'{tx}+累计收益率%_sum_long')
        long_res = df_all_long.groupby(f'{tx}+累计收益率%_sum_long_qcut', observed=True)[long_list[-2:]].mean()
        long_res[long_list[-2]+'_rank'] = long_res[long_list[-2]].rank(method='min')

        df_all_long0 = df_all_long[df_all_long.index.isin(ls_index.intersection(long_index))]
        long_res0 = df_all_long0.groupby(f'{tx}+累计收益率%_sum_long_qcut', observed=True)[long_list[-2:]].mean()
        long_res0[long_list[-2]+'_rank'] = long_res0[long_list[-2]].rank(method='min')

        df_all_long00 = df_all_long[df_all_long.index.isin(ls_index.symmetric_difference(long_index))]
        long_res00 = df_all_long00.groupby(f'{tx}+累计收益率%_sum_long_qcut', observed=True)[long_list[-2:]].mean()
        long_res00[long_list[-2]+'_rank'] = long_res00[long_list[-2]].rank(method='min')

        print("long_res:")
        print(long_res)
        # if not long_res.empty:
        #
        #     print(long_res0)
        #     print(long_res00)
        print(f"long_index ls_index 重叠的比例")
        print(len(ls_index.intersection(long_index)) / len(ls_index))


        short_list = [f'{t}+累计收益率%_short'  for t in date ]
        df_short0[f'{tx}+累计收益率%_sum_short'] = df_short0[short_list[:-1]].sum(axis=1)
        short_list2 = [f'{t}+{b_a_col}_short'  for t in date ]
        df_short0[f'{tx}+{b_a_col}_sum_short'] = df_short0[short_list2[:-1]].sum(axis=1)
        if b_a_col == "累计收益率%":
            ccon = (df_short0[f'{tx}+累计收益率%_sum_short'].rank(pct=True)> q)
            ccon &= (df_short0[f'{tx}+累计收益率%_sum_short']> 5 )
            df_all_short = df_short0[ccon].copy()
        else:
            ccon =(df_short0[f'{tx}+累计收益率%_sum_short'].rank(pct=True)> q) & (df_short0  [f'{tx}+{b_a_col}_sum_short'].rank(pct=True)> q)
            ccon &= (df_short0[f'{tx}+累计收益率%_sum_short']> 5 )
            df_all_short = df_short0[ccon].copy()

        df_all_short[f'{tx}+累计收益率%_sum_short_qcut'] = pd.qcut(df_all_short[f'{tx}+累计收益率%_sum_short'],q_cut_n)
        short_index = df_all_short.index

        df_all_short.sort_values(by=f'{tx}+累计收益率%_sum_short', ascending=False, inplace=True)
        short_list.append(f'{tx}+累计收益率%_sum_short')
        short_res = df_all_short.groupby(f'{tx}+累计收益率%_sum_short_qcut', observed=True)[short_list[-2:]].mean()
        short_res[short_list[-2]+'_rank'] = short_res[short_list[-2]].rank(method='min')

        df_all_short0 = df_all_short[df_all_short.index.isin(ls_index.intersection(short_index))]
        short_res0 = df_all_short0.groupby(f'{tx}+累计收益率%_sum_short_qcut', observed=True)[short_list[-2:]].mean()
        short_res0[short_list[-2]+'_rank'] = short_res0[short_list[-2]].rank(method='min')

        df_all_short00 = df_all_short[df_all_short.index.isin(ls_index.symmetric_difference(short_index))]
        short_res00 = df_all_short00.groupby(f'{tx}+累计收益率%_sum_short_qcut', observed=True)[short_list[-2:]].mean()
        short_res00[short_list[-2]+'_rank'] = short_res00[short_list[-2]].rank(method='min')

        print("short_res")
        print(short_res)
        # if not short_res.empty:
        #     print(short_res0)
        #     print(short_res00)

        print("he ls_index 重叠的比例")
        print(len(ls_index.intersection(short_index)) / len(ls_index))

        # long_and_short_list = [f'{tx}+累计收益率%_out', f'{tx}+累计收益率%_l+s']
        # mergee_ls_df = pd.merge(df_all_long[[long_list[-2]]+[f'{tx}+累计收益率%_sum_long']].reset_index(drop=True) , df_all_short[[short_list[-2]]+[f'{tx}+累计收益率%_sum_short']].reset_index(drop=True), left_index=True, right_index=True)
        # mergee_ls_df = mergee_ls_df.fillna(0)
        # mergee_ls_df[f'{tx}+累计收益率%_l+s'] = mergee_ls_df[f'{tx}+累计收益率%_sum_long'] + mergee_ls_df[f'{tx}+累计收益率%_sum_short']
        # mergee_ls_df[f'{tx}+累计收益率%_out'] = mergee_ls_df[long_list[-2]] + mergee_ls_df[short_list[-2]]
        # mergee_ls_df[f'{tx}+累计收益率%_l+s_qcut'] = pd.qcut(mergee_ls_df[f'{tx}+累计收益率%_l+s'],q_cut_n)
        # long_and_short_list.append(f'{tx}+累计收益率%_l+s_qcut')
        # long_and_short_res = mergee_ls_df.groupby(f'{tx}+累计收益率%_l+s_qcut', observed=True).mean()
        # long_and_short_res[long_and_short_list[0]+'_rank'] = long_and_short_res[long_and_short_list[0]].rank(method='min')
        # print("long_and_short_res")
        # print(long_and_short_res)

        # input()

    print(df_all.describe())
    exit()


    return


if __name__ == "__main__":
    from multiprocessing import freeze_support
    from filter_pool import generate_signal_ids
    from filter_pool import *

    freeze_support()  # Windows 下多进程必须

    all_params_entry_filters = {}
    all_params_exit_signals = {}
    code_ids = [ "SImain","CLmain","GCmain",  "HGmain", "ZSmain", "ZMmain", "ZLmain", "ZWmain", "NQmain", "ESmain"][:4]
    m_list = [f"filter_pool", f"factor_pool_channel_V2_raw", f"exit_pool_2"]

    backtest_config = {
        "transaction_cost": 0.0005,
        "rf": 0.0005,
        "jz_mode": "d",
        "start_date": '2026-01-01',
        "end_date": '2026-10-30',
        "resample_rule": "1MS",
    }
    MP_NUM_WORKERS = 10
    NS = 15
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V3-10month-trailing_stop_profit\15min"
    label_id = '20260501_20260830_4_1'
    label_id = '20260701_20261030_4_1'
    is_nor = "_nor"
    is_nor = "_inverse"

    if 1:
        for code_id in code_ids:
            signal_in_path = rf"D:\nick01\stg_multi_factor_nick\因子工程\测试文档\right_SMI_J_direct_long_20260101_20261030_long.csv"
            filter_in_path = rf"D:\nick01\stg_multi_factor_nick\因子工程\测试文档\right_SMI_J_direct_short_20260101_20261030_short.csv"

            all_metrics = run_single_stg_comb(code_id, signal_in_path, filter_in_path)

               