"""
15分钟全品种多目标优化脚本

基于 优化回测.py 核心库，对多个品种进行批量优化
支持自定义指标过滤和权重配置

作者: NICK
日期: 2026-06-13
"""
import sys
import os
import warnings
from datetime import datetime

# 🔥 最重要：在所有导入前强制设置matplotlib后端环境变量
os.environ['MPLBACKEND'] = 'Agg'  # 强制使用非交互式后端

import numpy as np
import pandas as pd
import matplotlib
# 双重保险：显式设置Agg后端
matplotlib.use('Agg')  # 使用非交互式后端，适用于多进程环境
import matplotlib.pyplot as plt
from orjson import orjson
import glob

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测.py导入核心库
from 优化回测_V3 import  (
    run_optimization_batch,
    logger
)

logger.remove()
logger.add(sink=sys.stderr, level="INFO")
# ==================== 配置部分 ====================

def load_json(path):
    import orjson
    from pathlib import Path

    return orjson.loads(Path(path).read_bytes())


def get_fliter(filter_path):
    long_filter_list = {}
    short_filter_list = {}
    df = pd.read_csv(filter_path)
    con = df['direction'] == 'short'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        short_filter_list[k[0]] = v['策略名称'].apply(lambda v:v.split("&")[0]).to_list()
        con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_filter_list[k[0]] = v['策略名称'].apply(lambda v:v.split("&")[0]).to_list()

    return long_filter_list, short_filter_list, df['window_label'].unique()


def get_signal(signal_path):
    short_signal_list = {}
    long_signal_list = {}
    df = pd.read_csv(signal_path)
    con = df['direction'] == 'short'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        short_signal_list[k[0]] = v['策略名称'].apply(lambda v:v.split("&")[1]).to_list()

    con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_signal_list[k[0]] = v['策略名称'].apply(lambda v:v.split("&")[1]).to_list()
    return long_signal_list, short_signal_list, df['window_label'].unique()

if True:

    SAVE_RAW_FORCE_FILTER_CONFIG = {"total+总收益率%":10,
                                    'total+交易胜率%':45 ,
                                    'total+最大回撤%':-10,
                                    'total+最大回撤持续天数':-70,
                                    'total+盈亏比':2,
                                    'total+交易次数':5,
                                    }

    # 优化目标配置
    OBJECTIVES_CONFIG = [{"name": name, "direction": -1*np.sign(val)}
                         if  "最大回撤" not in  name
                         else {"name": name, "direction": abs(np.sign(val)) }
                         for name,val in SAVE_RAW_FORCE_FILTER_CONFIG.items()
                         ]


def stg_filter_main(symbol_id, output_dir, BACKTEST_CONFIG,
                    start_time = datetime(2025, 10, 1),
                    end_time = datetime(2026, 6, 30)):
    # ==================== 配置参数 ====================
    from 策略筛选 import main
    # 筛选参数
    PCT_N = 0.1  # 各维度筛选前/后10%
    Force_N = 300
    LIMIT_N = 80  # 最终数量限制500个
    LOW_CORR_N = 10  # 低相关性策略选50个
    LIMIT_CORR_VAL = 0.1  # 相关系数阈值0.5
    METRICS_CONFIG = {
        'total+总收益率%': ('positive', 3),
        'total+交易胜率%': ('positive', 2),
        'total+盈亏比': ('positive', 2),
        'total+sharpe比率': ('positive', 1.5),
        'total+calmar比率': ('positive', 2.5),
        'total+最大回撤持续天数': ('positive', 70),
        'total+最大回撤%': ('negative', 4),
    }
    Force_CONFIG = {
        'total+年化收益率%': ('positive', -0.5),
        'total+总收益率%': ('positive', 15.5),
        'total+交易次数': ('positive', 3),
        'total+calmar比率': ('positive', -0.5),
        'total+交易胜率%': ('positive', 50),
        'total+盈亏比': ('positive', 2),
        'total+sharpe比率': ('positive', 2.5),
        'total+最大回撤%': ('negative', 10),
        'total+最大回撤持续天数%': ('negative', 70),
    }
    BACKTEST_CONFIG['resample_rule'] = "1MS"

    main(symbol_id, output_dir, METRICS_CONFIG, Force_CONFIG, PCT_N, Force_N, LIMIT_N, LOW_CORR_N, LIMIT_CORR_VAL, BACKTEST_CONFIG,start_time, end_time)


def main_all_in_one(Ns ,code_ids,BACKTEST_CONFIG,OPTIMIZATION_CONFIG,trailing_stg,run_l_s = [True,True],run_opt = True,run_opt_filter = True):
    n1 ,n2,n3 = Ns
    cpu_n = int(len(code_ids)*0.5)
    cpu_n = int(len(code_ids))

    SAVE_DIR_PATH = os.path.join(os.path.dirname(__file__),rf'滚动信号结果-{frequency}')
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)
    roll_signal_path = os.path.join(os.path.dirname(__file__),r'滚动测试文件')

    STRATEGY_PARAMS_CONFIG_long = {}
    STRATEGY_PARAMS_CONFIG_short = {}
    win_label = {}
    look_N = 1
    for symbol_id in code_ids:

        signal_path = rf"{roll_signal_path}\{frequency}\entries_test_results\metrics\{symbol_id}_entries_20251001_20260701_3_1_全量滚动窗口筛选结果.csv"
        filter_path = rf"{roll_signal_path}\{frequency}\filters_test_results\metrics\{symbol_id}_filters_20251001_20260701_3_1_全量滚动窗口筛选结果.csv"

        long_filter_list, short_filter_list, filter_window_labels = get_fliter(filter_path)
        long_signal_list, short_signal_list, signal_window_labels = get_signal(signal_path)
        win_label = set(filter_window_labels) & set(signal_window_labels)
        win_label = sorted(win_label, reverse=True)

        for winlabel0 in win_label[:look_N]:
                stg_cfg0 = [
                    {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items': long_filter_list.get(winlabel0)},
                    {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': long_signal_list.get(winlabel0)},
                    # {'name': 'ExitSignals', 'select_count': n3, 'combination': 'or', 'items': short_signal_list.get(winlabel0)+trailing_stg+['high_tp^30','high_tp^50','high_tp^60','high_tp^80', ]}
                    {'name': 'ExitSignals', 'select_count': n3, 'combination': 'or', 'items': ['low_tp^30', 'low_tp^40', 'low_tp^50','low_tp^60', 'low_tp^70','low_tp^80', ] +trailing_stg}
                ]
                STRATEGY_PARAMS_CONFIG_long = {symbol_id: stg_cfg0,**STRATEGY_PARAMS_CONFIG_long}
                stg_cfg0 = [
                    {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items':short_filter_list.get(winlabel0)},
                    {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': short_signal_list.get(winlabel0) },
                    # {'name': 'ExitSignals', 'select_count': n3, 'combination': 'or', 'items': long_signal_list.get(winlabel0) + trailing_stg  }
                    {'name': 'ExitSignals', 'select_count': n3, 'combination': 'or', 'items': ['high_tp^30','high_tp^40','high_tp^50','high_tp^60','high_tp^70','high_tp^80', ]+ trailing_stg }
                ]
                STRATEGY_PARAMS_CONFIG_short = {symbol_id: stg_cfg0, **STRATEGY_PARAMS_CONFIG_short}

    else:

        for winlabel0 in win_label[:look_N]:

            output_dir_long = f"{SAVE_DIR_PATH}\\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-long"
            os.makedirs(output_dir_long, exist_ok=True)
            output_dir_short = fr"{SAVE_DIR_PATH}\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-short"
            os.makedirs(output_dir_short, exist_ok=True)

            st,et = winlabel0.split('_')
            st = pd.to_datetime(st +" 22:00:00")
            et = pd.to_datetime(et +" 22:00:00")


            BACKTEST_CONFIG['direction_long'] = True
            if run_opt and run_l_s[0]:
                run_optimization_batch( code_ids=code_ids,
                                        start=start,
                                        end=end,
                                        output_dir=output_dir_long,
                                        market_data_paths=MK_DATA_PATHS,
                                        strategy_config=STRATEGY_PARAMS_CONFIG_long,
                                        objectives_config=OBJECTIVES_CONFIG,
                                        backtest_config=BACKTEST_CONFIG,
                                        save_raw_force_filter_config = SAVE_RAW_FORCE_FILTER_CONFIG,
                                        population_size=OPTIMIZATION_CONFIG["population_size"],
                                        n_generations=OPTIMIZATION_CONFIG["n_generations"]  ,
                                        num_processes=cpu_n,
                                        )
            if run_opt_filter and run_l_s[0]:
                for code_id in code_ids:
                    try:
                        stg_filter_main(code_id, output_dir_long,BACKTEST_CONFIG,st,et)
                    except Exception as e:
                        print(e)



            BACKTEST_CONFIG['direction_long'] = False
            if run_opt and run_l_s[1]:

                run_optimization_batch(code_ids=code_ids,
                                       start=start,
                                       end=end,
                                       output_dir=output_dir_short,
                                       market_data_paths=MK_DATA_PATHS,
                                       strategy_config=STRATEGY_PARAMS_CONFIG_short,
                                       objectives_config=OBJECTIVES_CONFIG,
                                       backtest_config=BACKTEST_CONFIG,
                                       save_raw_force_filter_config=SAVE_RAW_FORCE_FILTER_CONFIG,
                                       population_size=OPTIMIZATION_CONFIG["population_size"],
                                       n_generations=OPTIMIZATION_CONFIG["n_generations"],
                                       num_processes=cpu_n,
                                       )
            if run_opt_filter and run_l_s[1]:
                for code_id in code_ids:
                    try:

                        stg_filter_main(code_id, output_dir_short,BACKTEST_CONFIG,st,et)
                    except Exception as e:
                        print(e)

        return output_dir_long, output_dir_short

def main_all_in_one_diy(Ns ,code_ids,BACKTEST_CONFIG,OPTIMIZATION_CONFIG,trailing_stg,run_l_s = [True,True],run_opt = True,run_opt_filter = True,save_label = ""):
    n1 ,n2,n3 = Ns
    cpu_n = int(len(code_ids))
    winlabel0 = "2026-02-01_2026-07-30"

    SAVE_DIR_PATH = os.path.join(os.path.dirname(__file__),rf'{frequency}-{winlabel0}-指标+止损-v3-结果')
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)

    def get_fliter(filter_path):
        df = pd.read_csv(filter_path)
        filter_list = df['策略名称'].apply(lambda v: v.split("&")[0]).to_list()
        return filter_list

    def get_signal(signal_path):
        df = pd.read_csv(signal_path)
        signal_list = df['策略名称'].apply(lambda v: v.split("&")[1]).to_list()
        return signal_list

    STRATEGY_PARAMS_CONFIG_long = {}
    STRATEGY_PARAMS_CONFIG_short = {}


    for symbol_id in code_ids:

        signal_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\{frequency}\entries_results\20250701_20260812__V2\{symbol_id}_{frequency}_entries_全量滚动窗口筛选结果.csv'
        filter_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\{frequency}\filters_results\20260101_20260812__V2\{symbol_id}_{frequency}_filters_全量滚动窗口筛选结果.csv'

        # signal_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号筛选-301-730-15min\入选-信号结果-long-{symbol_id}-long.csv'
        # filter_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号筛选-301-730-15min\入选-过滤结果-long-{symbol_id}-long.csv'
        # long_filter_list = get_fliter(filter_path)
        # long_signal_list = get_signal(signal_path)

        df = pd.read_csv(signal_path,usecols=['signal_id','direction'])
        long_signal_list = df[df['direction'] == 'long']['signal_id'].tolist()

        df = pd.read_csv(filter_path,usecols=['signal_id','direction'])
        long_filter_list = df[df['direction'] == 'long']['signal_id'].tolist()



        df = pd.read_csv(signal_path,usecols=['signal_id','direction'])
        short_signal_list = df[df['direction'] == 'short']['signal_id'].tolist()
        df = pd.read_csv(filter_path,usecols=['signal_id','direction'])
        short_filter_list = df[df['direction'] == 'short']['signal_id'].tolist()
        # signal_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号筛选-301-730-15min\入选-信号结果-short-{symbol_id}-short.csv'
        # filter_path = fr'D:\nick01\stg_multi_factor_nick\筛选模块\滚动信号筛选-301-730-15min\入选-过滤结果-short-{symbol_id}-short.csv'
        # short_filter_list = get_fliter(filter_path)
        # short_signal_list = get_signal(signal_path)


        low_tp = [f'low_tp_shift^{ii}^20' for ii in range(30, 81, 10)] + [f'low_tp^{ii}' for ii in range(30, 81, 10)]
        high_tp = [f'high_tp_shift^{ii}^20' for ii in range(30, 81, 10)] + [f'high_tp^{ii}' for ii in range(30, 81, 10)]

        stg_cfg0 = [
            {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items': long_filter_list},
            {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': long_signal_list},
            {'name': 'ExitSignals', 'select_count': n3-1, 'combination': 'or', 'items': short_signal_list + low_tp },
            {'name': 'trail_ExitSignals', 'select_count': 1, 'combination': 'or', 'items': trailing_stg}
        ]
        STRATEGY_PARAMS_CONFIG_long = {symbol_id: stg_cfg0,**STRATEGY_PARAMS_CONFIG_long}
        stg_cfg0 = [
            {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items':short_filter_list},
            {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': short_signal_list },
            {'name': 'ExitSignals', 'select_count': n3-1, 'combination': 'or', 'items': long_signal_list + high_tp },
            {'name': 'trail_ExitSignals', 'select_count': 1, 'combination': 'or', 'items':  trailing_stg }
        ]
        STRATEGY_PARAMS_CONFIG_short = {symbol_id: stg_cfg0, **STRATEGY_PARAMS_CONFIG_short}



    output_dir_long = f"{SAVE_DIR_PATH}\\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-long-{save_label}"
    os.makedirs(output_dir_long, exist_ok=True)
    output_dir_short = fr"{SAVE_DIR_PATH}\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-short-{save_label}"
    os.makedirs(output_dir_short, exist_ok=True)

    st,et = winlabel0.split('_')
    st = pd.to_datetime(st +" 22:00:00")
    et = pd.to_datetime(et +" 22:00:00")


    BACKTEST_CONFIG['direction_long'] = True
    if run_opt and run_l_s[0]:
        run_optimization_batch( code_ids=code_ids,
                                start=start,
                                end=end,
                                output_dir=output_dir_long,
                                market_data_paths=MK_DATA_PATHS,
                                strategy_config=STRATEGY_PARAMS_CONFIG_long,
                                objectives_config=OBJECTIVES_CONFIG,
                                backtest_config=BACKTEST_CONFIG,
                                save_raw_force_filter_config = SAVE_RAW_FORCE_FILTER_CONFIG,
                                population_size=OPTIMIZATION_CONFIG["population_size"],
                                n_generations=OPTIMIZATION_CONFIG["n_generations"]  ,
                                num_processes=cpu_n,
                                )
    if run_opt_filter and run_l_s[0]:
        for code_id in code_ids:
            try:
                stg_filter_main(code_id, output_dir_long,BACKTEST_CONFIG,st,et)
            except Exception as e:
                print(e)



    BACKTEST_CONFIG['direction_long'] = False
    if run_opt and run_l_s[1]:

        run_optimization_batch(code_ids=code_ids,
                               start=start,
                               end=end,
                               output_dir=output_dir_short,
                               market_data_paths=MK_DATA_PATHS,
                               strategy_config=STRATEGY_PARAMS_CONFIG_short,
                               objectives_config=OBJECTIVES_CONFIG,
                               backtest_config=BACKTEST_CONFIG,
                               save_raw_force_filter_config=SAVE_RAW_FORCE_FILTER_CONFIG,
                               population_size=OPTIMIZATION_CONFIG["population_size"],
                               n_generations=OPTIMIZATION_CONFIG["n_generations"],
                               num_processes=cpu_n,
                               )
    if run_opt_filter and run_l_s[1]:
            for code_id in code_ids:
                try:

                    stg_filter_main(code_id, output_dir_short,BACKTEST_CONFIG,st,et)
                except Exception as e:
                    print(e)

    return output_dir_long, output_dir_short

if __name__ == "__main__":
    # 市场数据路径配置
    frequency = "60min"
    # ==================== 配置区域 ====================
    MK_DATA_PATHS = {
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
        "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
        "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
        "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
        # "BTCUSDT": rf"D:\贵金属_data\BTCUSDT_15m.csv",
        # "ETHUSDT": rf"D:\贵金属_data\ETHUSDT_15m.csv",
        # "SOLUSDT": rf"D:\贵金属_data\SOLUSDT_15m.csv",
        # "DOGEUSDT": rf"D:\贵金属_data\DOGEUSDT_15m.csv",
    }

    OPTIMIZATION_CONFIG = {"population_size": 1500,"n_generations": 1000}
    start = datetime(2025, 7, 1)
    end = datetime(2026, 8, 12)
    BACKTEST_CONFIG = {
                        "direction_long": True,
                        "ignore_new_entry": True,
                        "transaction_cost": 0.0005,
                        "rf": 0.00,
                        "jz_mode": "d",
                        "resample_rule" : "1MS",
                        'mk_data_paths': MK_DATA_PATHS,
                        'start_date': start,
                        'end_date': end,
                        "verbose" :1,
    }

    trailing_stg = [ f'trailing_stop^{ii}^{jj}' for ii in range(50,140,20 )for jj in [2.5,3.0,3.5]]
    trailing_stg += [f'trail_multiple_exit_1^{ii}^3.50^{jj}^3.5^SMA' for ii in range(50,140,20) for jj in range(25,55,5)]
    trailing_stg += [f'trailing_stop_profit^{ii}^{jj}^{kk}' for ii in range(50,140,20) for jj in [2.5,3.0,3.5] for kk in [2.5,3.0,3.5]]
    # trailing_stg += [f'trailing_stop_profit_pro^{ii}^{jj}^{kk}' for ii in range(50,140,20) for jj in [2.5,3.0,3.5] for kk in [2.5,3.0,3.5]]

    # Ns = (3,3,2),,(3,4,2)
    for Ns in [(1,2,2),(2,2,2),(2,3,2),(2,2,3)][:]:
        code_ids = [
                    'GCmain', 'SImain', 'HGmain', 'CLmain',
                    'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                    "NQmain", "ESmain",
                       # "HSImain", "HTImain",
                    # "BTCUSDT","ETHUSDT","SOLUSDT","DOGEUSDT"
                    ][:]
        run_l_s = [1,1 ]
        run_opt = 1
        run_opt_filter = True
        save_label = '新算法'
        output_dir_long, output_dir_short = main_all_in_one_diy(Ns ,code_ids,BACKTEST_CONFIG,OPTIMIZATION_CONFIG,trailing_stg,run_l_s,run_opt,run_opt_filter,save_label)

