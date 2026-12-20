from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from loguru import logger

from tqdm import tqdm

# ==================== 强制底层库单线程，防止多进程死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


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


from 因子工程.全流程运行文档.优化回测_V600 import run_batch_single_stg
from 因子工程.全流程运行文档.优化回测_V600_pymoo import run_strategy_optimization




def signal_con(df0,direction_type=""):
    df0 = df0[df0['direction'] != 'direction']
    # con = (df0['累计收益率%'] >= 2) & (df0['最大回撤%'] <= 11) & (df0['calmar比率'] >= 1)
    con = (df0['累计收益率%'] >= 0)
    df0['信号名称'] = df0['策略名称'].apply(lambda x: "&".join(x.split('&')[1:]))
    df0 = df0.drop_duplicates(subset=['累计收益率%'], keep='last')
    # exit()
    df000 = df0[con].copy()

    all_df_list = []
    Nss = 40
    for dr in [direction_type]:
        df00 = df000[df000['direction'] == dr]


        for col0 in [ 'calmar比率', 'sortino比率', '最大连续亏损次数', '最大连续盈利次数', "交易胜率%", '分段胜率%', 'bar胜率%', '盈亏比']:
            # df0[col0] = df0[col0].astype(float)
            df001 = df00.drop_duplicates(subset=[col0], keep='last')
            df01 = df001[df001[col0] > df001[col0].quantile(0.1)].copy()
            all_df_list.append(df01.sort_values(by=col0, ascending=True).tail(Nss))
        for col0 in ['最大回撤%', '日波动率%', '最大连续亏损次数']:
            # df0[col0] = df0[col0].astype(float)
            df02 = df00[df00[col0] < df00[col0].quantile(0.9)].copy()
            all_df_list.append(df02.sort_values(by=col0, ascending=False).tail(Nss))

    df0 = pd.concat(all_df_list)
    df0 = df0.drop_duplicates(subset=['策略名称'], keep='last')


    return df0['信号名称'].tolist()


def signal_params(df0,direction_type=""):
    df0 = df0[df0['direction'] != 'direction']
    # con = (df0['累计收益率%'] >= 2) & (df0['最大回撤%'] <= 11) & (df0['calmar比率'] >= 1)
    con = (df0['累计收益率%'] >= 0)
    df0['信号名称'] = df0['策略名称'].apply(lambda x: "&".join(x.split('&')[1:]))
    # 注意: split('&')[N] 取出的是单个字符串, 不能再套 "&".join(否则会把字符串按字符拆开重拼)
    df0['signal_name'] = df0['策略名称'].apply(lambda x: x.split('&')[1])
    df0['exit_name'] = df0['策略名称'].apply(lambda x: x.split('&')[2])
    df0['trail_name'] = df0['策略名称'].apply(lambda x: x.split('&')[3])
    df0['direction_name'] = df0['策略名称'].apply(lambda x: x.split('&')[4])
    df0 = df0.drop_duplicates(subset=['累计收益率%'], keep='last')
    # exit()
    df000 = df0[con].copy()

    all_df_list = []
    Nss = 40
    for dr in [direction_type]:
        df00 = df000[df000['direction'] == dr]


        for col0 in [ 'calmar比率', 'sortino比率', '最大连续亏损次数', '最大连续盈利次数', "交易胜率%", '分段胜率%', 'bar胜率%', '盈亏比']:
            # df0[col0] = df0[col0].astype(float)
            df001 = df00.drop_duplicates(subset=[col0], keep='last')
            df01 = df001[df001[col0] > df001[col0].quantile(0.1)].copy()
            all_df_list.append(df01.sort_values(by=col0, ascending=True).tail(Nss))
        for col0 in ['最大回撤%', '日波动率%', '最大连续亏损次数']:
            # df0[col0] = df0[col0].astype(float)
            df02 = df00[df00[col0] < df00[col0].quantile(0.9)].copy()
            all_df_list.append(df02.sort_values(by=col0, ascending=False).tail(Nss))

    df0 = pd.concat(all_df_list)
    df0 = df0.drop_duplicates(subset=['策略名称'], keep='last')


    return df0['signal_name'].tolist(),df0['exit_name'].tolist(),df0['trail_name'].tolist()


def filter_con(df0, is_nor,):
    # print(is_nor)
    df0 = df0[df0['direction'] != 'direction']
    con = (df0['累计收益率%'] >= 5) & (df0['最大回撤%'] <= 11) & (df0['calmar比率'] >= 1)

    df0['信号名称'] = df0['策略名称'].apply(lambda x: x.split('&')[0])
    df0['信号名称'] = df0['策略名称'].apply(lambda x: x.split('&')[0])
    df000 = df0[con].copy()
    all_df_list = []
    Nss = 40
    for dr in ['long', 'short',"both"]:
        all_df_list0 = []
        df00 = df000[df000['direction'] == dr]

        for col0 in ['累计收益率%', 'calmar比率', 'sortino比率', '最大连续亏损次数', '最大连续盈利次数', "交易胜率%", '分段胜率%', 'bar胜率%', '盈亏比']:
            df01 = df00[df00[col0] > df00[col0].quantile(0.01)].copy()
            all_df_list0.append(df01.sort_values(by=col0, ascending=True).tail(Nss))
        for col0 in ['最大回撤%', '日波动率%', '最大连续亏损次数']:
            df02 = df00[df00[col0] < df00[col0].quantile(0.99)].copy()
            all_df_list0.append(df02.sort_values(by=col0, ascending=False).tail(Nss))


        _df0 = pd.concat(all_df_list0)
        if  "inver" in is_nor :
            if dr == "long":
                _df0['信号名称'] = _df0['信号名称'].apply(lambda x: x.replace('long', 'short'))

            elif dr == "short":

                _df0['信号名称'] = _df0['信号名称'].apply(lambda x: x.replace('short', 'long') )


            else:
                pass
        all_df_list.extend(_df0['信号名称'].tolist())



    return all_df_list


def run_single_stg_comb(code_id, signal_in_path, filer_path, BACKTEST_CONFIG, MP_NUM_WORKERS=10, m_list=[],
                        signal_inv_list = ["15min"],is_nor =True,direction_type = "long"):
    frequency = "15min"
    MARKET_DATA_PATHS = {
        "BTCmain": rf"D:\贵金属_data\comex_{frequency}\BTCmain_{frequency}.csv",
        "ETHmain": rf"D:\贵金属_data\comex_{frequency}\ETHmain_{frequency}.csv",
        "DOGEmain": rf"D:\贵金属_data\comex_{frequency}\DOGEmain_{frequency}.csv",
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
    df_ft = pd.read_csv(filer_path)
    df_stg = pd.read_csv(signal_in_path)
    df_ft['direction'] = df_ft['策略名称'].apply(lambda x: x.split("&")[-1])
    df_stg['direction'] = df_stg['策略名称'].apply(lambda x: x.split("&")[-1])
    print(df_stg.tail())
    print(direction_type)
    print(df_ft.tail())


    signal_list = signal_con(df_stg,direction_type)
    ft_list = filter_con(df_ft,is_nor)

    print(f"signal_list: {len(signal_list)}")
    print(f"ft_list: {len(ft_list)}")
    # exit()

    stg_list = []
    for f in ft_list:
        for stg0 in signal_list:
            if "+" in stg0:
                zq = stg0.split("+")[0]
                if zq not in signal_inv_list and len(zq)<6:
                    continue
            # print(("short" in f),f)
            # print(stg0.endswith("short") )
            if ("short" in f) and stg0.endswith("short") :
                stg_list.append(f"{f}&{stg0}")
            elif ("long" in f and stg0.endswith("long")) :
                stg_list.append(f"{f}&{stg0}")
            elif stg0.endswith("both") :
                stg_list.append(f"{f}&{stg0}")

    print(stg_list[:10])
    print(stg_list[-10:])
    stg_list = [i for i in stg_list if i.endswith(direction_type) ]
    # print(stg_list[:10])
    # print(stg_list[-10:])
    print(f"待筛选策略数量: {len(stg_list)}")

    all_metrics =[]
    if stg_list:
        logger.info(f"Running {code_id} with {len(stg_list)} strategies")
        (all_stg_names, all_pos_df, all_jz_df), all_metrics = run_batch_single_stg(code_id=code_id,
                                                   market_data_paths=MARKET_DATA_PATHS,
                                                   all_stg_str_name_list=stg_list,
                                                   backtest_config=BACKTEST_CONFIG,
                                                   m_list=m_list,
                                                   cpu_n=MP_NUM_WORKERS)
    return pd.DataFrame(all_metrics)

def run_opt_stg_comb(code_id, signal_in_path, filer_path,
                     BACKTEST_CONFIG, MP_NUM_WORKERS=10, m_list=[]
                        ,is_nor =True,direction_type = "long"):
    frequency = "15min"
    MK = {
        "BTCmain": rf"D:\贵金属_data\comex_{frequency}\BTCmain_{frequency}.csv",
        "ETHmain": rf"D:\贵金属_data\comex_{frequency}\ETHmain_{frequency}.csv",
        "DOGEmain": rf"D:\贵金属_data\comex_{frequency}\DOGEmain_{frequency}.csv",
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
    df_ft = pd.read_csv(filer_path)
    df_stg = pd.read_csv(signal_in_path)
    df_ft['direction'] = df_ft['策略名称'].apply(lambda x: x.split("&")[-1])
    df_stg['direction'] = df_stg['策略名称'].apply(lambda x: x.split("&")[-1])
    print(df_stg.tail())
    print(direction_type)
    print(df_ft.tail())

    signal_list,exit_list,trail_list = signal_params(df_stg,direction_type)
    ft_list = filter_con(df_ft,is_nor)

    print(f"ft_list: {len(ft_list)}")
    print(f"signal_list: {len(signal_list)}")
    print(f"exit_list: {len(exit_list)}")
    print(f"trail_list: {len(trail_list)}")

    fn,en,exn,trn = BACKTEST_CONFIG.get("stg_part_choose_cfg",[1,1,1,1])

    strategy_config = [
        {"name": "EntryFilters", "select_count": fn, "combination": "and", "items": [ss for ss in set(ft_list)]},
        {"name": "EntrySignals", "select_count": en, "combination": "or", "items":  [ss for ss in set(signal_list)]},
        {"name": "ExitSignals", "select_count": exn, "combination": "or", "items": [ss for ss in set(exit_list)]},
        {"name": "trail_ExitSignals", "select_count": trn, "combination": "or", "items":  [ss for ss in set(trail_list)]},
    ]

    run_strategy_optimization(
        code_id=code_id,
        start=pd.to_datetime(BACKTEST_CONFIG["start"], utc=True),
        end=pd.to_datetime(BACKTEST_CONFIG["end"], utc=True),
        strategy_config=strategy_config,
        backtest_config=BACKTEST_CONFIG,
        objectives_config=BACKTEST_CONFIG.get("objectives_config", []),
        save_raw_force_filter_config=BACKTEST_CONFIG.get("force_config", []),
        market_data_paths=MK,
        output_dir=BACKTEST_CONFIG.get("output_dir"),
        population_size=BACKTEST_CONFIG.get( "population_size"),
        n_generations=BACKTEST_CONFIG.get( "n_generations"),
        num_processes=MP_NUM_WORKERS,
        m_list=m_list,
        direction=direction_type,
        filter_top_n=BACKTEST_CONFIG.get("filter_top_n", 30),
        filter_total_n=BACKTEST_CONFIG.get("filter_total_n", 200),
    )

if __name__ == "__main__":
    from multiprocessing import freeze_support
    from filter_pool import generate_signal_ids
    from filter_pool import *

    freeze_support()  # Windows 下多进程必须

    all_params_entry_filters = {}
    all_params_exit_signals = {}
    code_ids = ["GCmain","BTCmain",
                # "ETHmain","CLmain","DOGEmain",
                # "SImain",  "HGmain", "ZSmain", "ZMmain", "ZLmain", "ZWmain",
                # "NQmain", "ESmain"
                ][:2]
    m_list = [f"filter_pool", f"factor_pool_channel_V2_raw", f"exit_pool_2"]
    # m_list = [f"filter_pool", f"factor_pool_channel_V2_bzh", f"exit_pool_2"]


    MP_NUM_WORKERS = 8
    NS = 15
    stg_path_dir = rf"D:\stg_multi_factor_nick\run_data_result\signal-V600-11month-trailing_stop-long_short"
    label_id = '20260801_20261125_4_1'


    if 1*0:
        backtest_config = {
            "transaction_cost": 0.0005,
            "rf": 0.0005,
            "jz_mode": "d",
            "start": '2026-04-01',
            "end": '2026-11-30',
            "resample_rule": "1MS",
            "base_time_inv": "15min",
        }

        for is_nor in ["_nor","_inverse"]:
            for code_id in code_ids:
                signal_in_path = rf"{stg_path_dir}\ft_pool\过滤结果_{code_id}_15min_20260801_20261130.csv"
                filter_in_path = rf"D:\stg_multi_factor_nick\run_data_result\filter-V600-11month-long_short\ft_pool_end\过滤结果_{code_id}.csv"
                save_path = rf"{stg_path_dir}\stg_results{is_nor}"
                save_describe_path = rf"{stg_path_dir}\results_describe{is_nor}"
                save_pool_path = rf"{stg_path_dir}\stg_results_new_pool{is_nor}"

                os.makedirs(save_path, exist_ok=True)
                os.makedirs(save_pool_path, exist_ok=True)
                stg_save_path = rf"{save_path}\{code_id}_{label_id}_res_metrics.csv"
                end_f_stg_save_path = rf'{save_pool_path}\{code_id}_{label_id}_res_metrics.csv'
                for direction_type0 in ["short", "long", "both"][:]:
                    print(direction_type0)



                    if 1*0:
                        try:
                            all_metrics = run_single_stg_comb(code_id, signal_in_path, filter_in_path, backtest_config, MP_NUM_WORKERS, m_list=m_list,
                                                              signal_inv_list = ["15min"], is_nor=is_nor,direction_type=direction_type0)
                            df_metrics = pd.DataFrame(all_metrics)
                            if not df_metrics.empty:
                                print(df_metrics.describe())
                                df_metrics = df_metrics[(df_metrics['累计收益率%'] > 5) & (df_metrics['calmar比率'] > 1.25) & (df_metrics['sharpe比率'] > 1.25) & (df_metrics['max_period_sum_rate'] < 65)]
                                print(df_metrics.describe())
                                df_metrics.to_csv(stg_save_path, index=False, mode='a', header= True if not os.path.exists(stg_save_path) else False)
                                logger.info(f"Saved {stg_save_path}")
                        except Exception as e:
                            print(traceback.format_exc())
                            print(f"Failed on {code_id}")
                # exit()

                if 1:

                    try:
                        all_df_list = []
                        if not os.path.exists(stg_save_path):
                            print(code_id, stg_save_path, '文件不存在！')
                            continue
                        df = pd.read_csv(stg_save_path)

                        df['策略名称'] = df['策略名称'].fillna('')
                        df = df[df['策略名称'] != ""].copy()
                        df['no_trade'] = df['策略名称'].apply(lambda x: True if (("higher" in str(x).split("&")[0]) & ("short" in str(x).split("&")[-1])) |
                                                                                (("lower" in str(x).split("&")[0]) & ("long" in str(x).split("&")[-1])) else False)

                        df = df[(df['no_trade'] == False)].copy()

                        df["策略名称_raw"] = df['策略名称'].copy()
                        df['direction'] = df['策略名称_raw'].apply(lambda x: x.split("&")[-1]) if "direction" not in df.columns else df['direction']
                        df['s_name'] = df['策略名称_raw'].apply(lambda x: (x.split("&")[1]).split("^")[0]) if "s_name" not in df.columns else df['s_name']
                        df['f_name'] = df['策略名称_raw'].apply(lambda x: x.split("&")[0]) if "f_name" not in df.columns else df['f_name']
                        df['f_func_name'] = df['f_name'].apply(lambda x: x.split("^")[0]) if "f_func_name" not in df.columns else df['f_func_name']
                        df['f_name_period'] = df['f_name'].apply(lambda x: x.split("^")[1]) if "f_name_period" not in df.columns else df['f_name_period']
                        print(df.tail())
                        df['f_name_inv'] = df['f_name'].apply(lambda x: x.split("+")[0]) if "f_name_inv" not in df.columns else df['f_name_inv']

                    except Exception as e:
                        print(traceback.format_exc())
                        print(code_id)
                    if 1*0:
                        os.makedirs(save_describe_path, exist_ok=True)
                        col = ['direction', 'f_func_name', 'shape_count', '累计收益率%', '年化收益率%', '最大回撤%', '最大回撤持续天数', '最大回撤修复天数', 'sharpe比率', 'sortino比率', 'calmar比率',
                               '年化波动率%', '日波动率%', '持仓比率%',
                               '均持bars', '交易次数', '均持天数', 'max_period_sum_rate', '交易胜率%', '盈亏比', 'ln盈亏比', '分段胜率%', 'bar胜率%', '最大连续盈利次数', '最大连续亏损次数',
                               '交易成本占比%', ]

                        describe_df = []
                        choose_df = []
                        for dr, df0 in df.groupby(['direction', "f_func_name", "f_name_inv"]):
                            df0 = df0.reset_index(drop=True)
                            nc = df0.shape[0]
                            df0 = df0.sort_values('累计收益率%', ascending=True)
                            c_cl_df0 = df0.iloc[[-1, int(nc * 0.95), int(nc * 0.85)]]
                            df_res = df0.describe([0.8, 0.95])
                            df_res['direction'] = dr[0]
                            df_res['f_func_name'] = dr[1]
                            df_res['shape_count'] = nc
                            describe_df.append(df_res)
                            choose_df.append(c_cl_df0)
                            print(dr, code_id)
                            print(df_res)
                        choose_df = pd.concat(choose_df).reset_index(drop=True)

                        describe_df = pd.concat(describe_df).reset_index(drop=False).round(5)
                        describe_df = describe_df.sort_values(by=['index', 'direction', '累计收益率%', 'f_func_name'])
                        describe_df = describe_df[~describe_df['index'].isin(['count', "std", "50%", "min"])]
                        describe_df[['index'] + col].to_csv(rf"{save_describe_path}\{code_id}.csv")

                        if 1 * 0:
                            # from echarts_render_signal_v3 import render_strategy_group
                            from 因子工程.测试文档.echarts_render_signal_v4 import render_strategy_group

                            stg_name_list_cfg = {"EntryFilters": {"select_count": 1, 'combination': 'and', 'items': []},
                                                 'EntrySignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                                 'ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                                 'trail_ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                                 }
                            backtest_res_dict, precomputed_data_full_all = run_strategy_single(
                                code_id=code_id,
                                start=datetime(2026, 1, 1),
                                end=datetime(2026, 11, 20),
                                market_data_paths=MARKET_DATA_PATHS,
                                decoded_params=choose_df["策略名称_raw"].tolist(),
                                stg_name_list_cfg=stg_name_list_cfg,
                                backtest_config=backtest_config,
                                m_list=m_list,
                            )
                            mkdata = backtest_res_dict.pop("market_data")['market_data']

                            metrics = [{**stg_result.get('metrics', {}), "策略名称": stg_name} for stg_name, stg_result in backtest_res_dict.items()]
                            df_cl = pd.DataFrame(metrics)
                            df_cl['f_type'] = df_cl['策略名称'].apply(lambda x: x.split("^")[0] + "+" + x.split("&")[-1])
                            print(pd.DataFrame(metrics))

                            for g, df0 in df_cl.groupby(['f_type']):
                                c_cl0 = df0['策略名称'].tolist()
                                backtest_res_dict0 = {k: v for k, v in backtest_res_dict.items() if k in c_cl0}

                                all_stg_result = {stg_name: {
                                    "code_id": stg_result.get('metrics')["code_id"],  # GCmain
                                    "frequency": stg_result.get('metrics').get('frequency', '15min'),  # 15min
                                    "strategy_name": stg_name,  # name：A1|A2 & B1|B2 & C1 & D1 & E1
                                    "market_data": mkdata,  # kline
                                    "metrics": stg_result.get('metrics', {}),  # 原始指标 dict（_metrics_table 内部剔除前 3 个名称/时间字段）
                                    "signal_series": stg_result.get('position'),  # 持仓信号序列（1=多, -1=空, 0=空仓pos.shift(-1)
                                    "jz_series": stg_result.get('jz'),  # 累计净值序列
                                    "entry_filter": {f0: precomputed_data_full_all["EntryFilters"].get(f0, {}) for f0 in stg_name.split('&')[0].split("|")},  # {A1:{yz1:arr,yz2:arr},A2:{} }
                                    "entry_signals": {f0: precomputed_data_full_all["EntrySignals"].get(f0, {}) for f0 in stg_name.split('&')[1].split("|")},
                                    "exit_signals": {f0: precomputed_data_full_all["ExitSignals"].get(f0, {}) for f0 in stg_name.split('&')[2].split("|")},
                                    "exit_position": {f0: precomputed_data_full_all["trail_ExitSignals"][stg_name].get(f0, {}) for f0 in stg_name.split('&')[3].split("|")},
                                } for stg_name, stg_result in backtest_res_dict0.items()}

                                print('绘制 回测结果', g)
                                html_save_describe_path = rf"{save_describe_path}\{code_id}-html_plot"
                                os.makedirs(html_save_describe_path, exist_ok=True)
                                render_strategy_group(all_stg_result, rf"{g}", output_dir=html_save_describe_path)

                    if 1:
                        all_df_list = []
                        df = df[df['max_period_sum_rate'] < min(65, df['max_period_sum_rate'].quantile(0.6))]
                        df = df.sort_values(['累计收益率%', 's_name'], ascending=True)
                        for dr, df0 in df.groupby(['direction']):
                            print(code_id, dr, "raw")
                            print(df0.describe())
                            if dr[0] == 'long':
                                con0 = df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))
                                con0 &= df0['calmar比率'] > min(1.5, df0['calmar比率'].quantile(0.6))
                                con0 &= df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))
                                con0 &= df0['交易次数'] > 20

                            elif dr[0] == 'short':
                                con0 = df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))
                                con0 &= df0['calmar比率'] > min(1.5, df0['calmar比率'].quantile(0.6))
                                con0 &= df0['交易次数'] > 20
                                con0 &= df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))

                            elif dr[0] == 'both':
                                con0 = df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))
                                con0 &= df0['calmar比率'] > min(1.5, df0['calmar比率'].quantile(0.6))
                                con0 &= df0['交易次数'] > 20
                                con0 &= df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))

                            df0 = df0[con0]
                            print(df0.tail())

                            ls_list = []
                            for gg, _df00 in df0.groupby(['f_func_name',"f_name_inv","s_name" ]):  # 'f_name_period', 'f_name_style',
                                df00 = _df00.reset_index(drop=True)
                                print(gg)
                                print(df00)
                                # df00 = df00.drop_duplicates(['s_name'], keep='last')
                                df00 = df00.tail(NS)
                                ls_list.append(df00)
                                # print(df00.tail())

                            all_df_list.extend(ls_list)
                        if all_df_list:
                            dfall = pd.concat(all_df_list)
                            dfall = dfall.reset_index(drop=True)
                            dfall['symbol'] = code_id
                            dfall.to_csv(end_f_stg_save_path, mode='a', header=True if not os.path.exists(end_f_stg_save_path) else False)
                            for gg, df0 in dfall.groupby(['direction']):
                                print(code_id, gg)
                                print(df0.describe())
                            print(end_f_stg_save_path, "done!")
                        else:

                            print(end_f_stg_save_path, "err!:all_df_list == 0",)

    if 1:
        stg_path_dir = rf"D:\策略dir\signal-V600-11month-trailing_stop-both"
        stg_path_dir = rf"D:\策略dir\signal-V600-11month-trailing_stop-long_short"
        stg_path_dir = rf"D:\策略dir\signal-V600-11month-trailing_stop_profit-long_short"

        stg_p_list = [
         # rf"D:\策略dir\signal-V600-11month-trailing_stop_profit-both",
         # rf"D:\策略dir\signal-V600-11month-trailing_stop_profit_plus-both",
         rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new",
         rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new",
         # rf"D:\策略dir\signal_bzh-V600-11month-trailing_stop_profit-both",
         # rf"D:\策略dir\signal_bzh-V600-11month-trailing_stop_profit_plus-both",
        ]

        direction_type_list = ["short", "long", "both"][2:]

        backtest_config = {
            "transaction_cost": 0.0008,
            "rf": 0.0000,
            "jz_mode": "d",
            "start": '2026-05-01',
            "end": '2026-11-30',
            "resample_rule": "1MS",
            "base_time_inv": "15min",
            "his_buff_days": 30,
            "population_size":800,
            "n_generations":200,
            "stg_part_choose_cfg":[1,1,1,1],
            "filter_top_n": 50,
            "filter_total_n": 300,

            "objectives_config" : [
            # {"name": "累计收益率%", "optimize": "max"},
            {"name": "calmar比率", "optimize": "max"},
            {"name": "交易胜率%", "optimize": "max"},
            {"name": "2026-11-01+累计收益率%", "optimize": "max"},
            {"name": "2026-10-01+累计收益率%", "optimize": "max"},
            {"name": "2026-06-01+累计收益率%", "optimize": "max"},
            {"name": "最大连续亏损次数", "optimize": "min"},
            {"name": "最大回撤%", "optimize": "min"},
            {"name": "max_period_sum_rate", "optimize": "min"},
        ],
            "force_config" : [
                    {"name": "累计收益率%", "optimize": "max","num":16},
                    {"name": "交易胜率%", "optimize": "max","num":45},
                    {"name": "calmar比率", "optimize": "max","num":2},
                    {"name": "交易次数", "optimize": "max","num":30},
                    {"name": "最大回撤%", "optimize": "min","num":10},
                    {"name": "最大连续亏损次数", "optimize": "min","num":8},
                    {"name": "max_period_sum_rate", "optimize": "min","num":60},
        ]
        }
        for stg_path_dir in stg_p_list:
            for stg_part_choose_cfg0 in [[1, 1, 1, 1],[1, 2, 1, 1],[2, 2, 1, 1]]:
                backtest_config['stg_part_choose_cfg'] = stg_part_choose_cfg0
                label_id = "_".join ([str(g) for g in stg_part_choose_cfg0])
                for is_nor in ["_nor","_inverse"][-1:]:
                    for code_id in code_ids:#
                        signal_in_path = rf"{stg_path_dir}\ft_pool\过滤结果_{code_id}_15min_20260701_20261130.csv"
                        filter_in_path = rf"D:\stg_multi_factor_nick\run_data_result\策略dir\filter-V600-11month-both\ft_pool_end\过滤结果_{code_id}.csv"
                        save_path = rf"{stg_path_dir}\stg_results{is_nor}"
                        save_describe_path = rf"{stg_path_dir}\results_describe{is_nor}"
                        save_pool_path = rf"{stg_path_dir}\stg_results_new_pool{is_nor}"
                        os.makedirs(save_path, exist_ok=True)
                        os.makedirs(save_pool_path, exist_ok=True)
                        stg_save_path = rf"{save_path}\{code_id}_{label_id}_res_metrics.csv"
                        end_f_stg_save_path = rf'{save_pool_path}\{code_id}_{label_id}_res_metrics.csv'

                        for direction_type0 in direction_type_list:
                            symbol_save_opt_dir = rf"{stg_path_dir}\opt_stgs\{is_nor}_{code_id}_{direction_type0}_{label_id}"
                            os.makedirs(symbol_save_opt_dir, exist_ok=True)
                            backtest_config.update({"output_dir": symbol_save_opt_dir,})

                            if 1:
                                try:
                                    run_opt_stg_comb(code_id, signal_in_path, filter_in_path, backtest_config, 10, m_list,is_nor, direction_type0)

                                except Exception as e:
                                    print(traceback.format_exc())
                                    print(f"Failed on {code_id}")
