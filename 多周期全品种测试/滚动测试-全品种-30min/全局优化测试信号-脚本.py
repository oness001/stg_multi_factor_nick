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
import matplotlib
import numpy as np

matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测.py导入核心库
from 优化回测 import (
    run_single_with_bt,
    logger, load_market_data
)
from cal_func.indicators import *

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
        short_filter_list[k[0]] = v['策略名称'].to_list()
    con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_filter_list[k[0]] = v['策略名称'].to_list()

    return long_filter_list, short_filter_list, df['window_label'].unique()


def get_signal(signal_path):
    short_signal_list = {}
    long_signal_list = {}
    df = pd.read_csv(signal_path)
    con = df['direction'] == 'short'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        short_signal_list[k[0]] = v['策略名称'].to_list()

    con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_signal_list[k[0]] = v['策略名称'].to_list()
    return long_signal_list, short_signal_list, df['window_label'].unique()


if True:
    # 市场数据路径配置
    frequency = "30min"
    MK_DATA_PATHS = {
        "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
        "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
        "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
        "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
        "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
        "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
        "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
        "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
        "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
        "USDCNH": rf"D:\IB_CTA_SYS\ib_data_sv\USDCNH_15m_UTC.csv",
    }

    SAVE_RAW_FORCE_FILTER_CONFIG = {"total+总收益率%": 10,
                                    'total+交易胜率%': 45,
                                    'total+盈亏比': 2,
                                    'total+交易次数': 5,
                                    'total+最大回撤%': -10}

    SAVE_RAW_FORCE_FILTER_CONFIG0 = {"total+总收益率%": 0,
                                     'total+交易胜率%': 45,
                                     'total+盈亏比': 1.5,
                                     'total+交易次数': 5,
                                     'total+最大回撤%': -11}
    # 优化目标配置
    OBJECTIVES_CONFIG = [{"name": name, "direction": -1 * np.sign(val)}
                         if "最大回撤" not in name
                         else {"name": name, "direction": abs(np.sign(val))}
                         for name, val in SAVE_RAW_FORCE_FILTER_CONFIG.items()
                         ]


def stg_filter_main(symbol_id, output_dir, BACKTEST_CONFIG,
                    start_time=datetime(2025, 10, 1),
                    end_time=datetime(2026, 6, 18)):
    # ==================== 配置参数 ====================
    # 筛选参数
    PCT_N = 0.1  # 各维度筛选前/后10%
    Force_N = 200
    LIMIT_N = 80  # 最终数量限制500个
    LOW_CORR_N = 20  # 低相关性策略选50个
    LIMIT_CORR_VAL = 0.1  # 相关系数阈值0.5

    # 指标配置：列名 -> (方向, 权重)
    # 方向: 'positive'=越大越好, 'negative'=越小越好
    METRICS_CONFIG = {
        'total+总收益率%': ('positive', 3),
        'total+交易胜率%': ('positive', 2),
        'total+盈亏比': ('positive', 2),
        'total+sharpe比率': ('positive', 1.5),
        'total+calmar比率': ('positive', 2.5),
        # 'total+bar胜率%': ('positive', 1),
        # 'total+交易次数': ('positive', 0.5),
        'total+最大回撤%': ('negative', 4),
    }
    Force_CONFIG = {
        'total+总收益率%': ('positive', 10.5),  # 总收益率至少20%
        'total+交易次数': ('positive', 3),  # calmar至少0.5
        'total+calmar比率': ('positive', -0.5),  # calmar至少0.5
        'total+交易胜率%': ('positive', 50),  # 交易胜率至少45%
        'total+盈亏比': ('positive', 1.85),  # 盈亏比至少1.5
        'total+sharpe比率': ('positive', 2.5),  # sharpe至少1.0
        'total+最大回撤%': ('negative', 10),  # 最大回撤不超过30%
    }
    BACKTEST_CONFIG['resample_rule '] = "1MS"
    main(symbol_id, output_dir, METRICS_CONFIG, Force_CONFIG, PCT_N, Force_N, LIMIT_N, LOW_CORR_N, LIMIT_CORR_VAL, BACKTEST_CONFIG, start_time, end_time)

from cal_func.new.entry_pool import all_params_long, all_params_short, expand_params
def main_signal_bt( code_ids, BACKTEST_CONFIG,direction):

    if direction:
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_long
        pant_csv = f"信号结果-long"

    else:
        all_params = all_params_short
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"信号结果-short"

    def tianjia(res):
        res = [{"symbol": symbol_id, "cl_func": clfunc_name, "cl_canshu": i['策略名称'].split('&')[0], **i} for i in res]
        res_df = pd.DataFrame(res)
        res_df.to_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), index=False, mode='a')

    SAVE_DIR_PATH = rf'{os.getcwd()}\滚动信号结果'
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)
    cl_list = list(all_params.keys())
    for clfunc_name in cl_list[:]:
        params_list = expand_params(all_params[clfunc_name])
        decoded_params = [rf"no_filter^1&{clfunc_name}^{'^'.join([str(x) for x in i])}&trailing_stop^34^3.0" if len(i) > 1 else rf"no_filter^1&{clfunc_name}^{i[0]}&trailing_stop^34^3.0" for i in params_list]
        for symbol_id in code_ids:
            logger.info(f"{clfunc_name} -{symbol_id}- Done!")
            market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'], MK_DATA_PATHS)
            res = run_single_with_bt(market_df_full, decoded_params, BACKTEST_CONFIG)
            tianjia(res)

    print("All done!")
    df = pd.read_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), on_bad_lines='skip')
    df = df[df['symbol'] != 'symbol']
    df = df[df['策略名称'].apply(lambda x: True if "no_filter"  in x else False)].copy()
    df = df[df['策略名称'].apply(lambda x: True if "is_true_signal"  not in x else False)].copy()

    df = df.groupby(['symbol']).apply(lambda v: v.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True))
    df = df.reset_index(drop=True)
    df.to_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), index=False, mode='w')
    print(df.tail())

from cal_func.new.filter_pool import *
def main_filter_bt( code_ids, BACKTEST_CONFIG,direction):
    if direction:
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_long
        pant_csv = f"过滤结果-long"

    else:
        all_params = all_params_short
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"过滤结果-short"

    def tianjia(res):
        res = [{"symbol": symbol_id, "cl_func": clfunc_name, "cl_canshu": i['策略名称'].split('&')[0], **i} for i in res]
        res_df = pd.DataFrame(res)
        res_df.to_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), index=False, mode='a')

    SAVE_DIR_PATH = rf'{os.getcwd()}\滚动信号结果'
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)
    cl_list = list(all_params.keys())
    for clfunc_name in cl_list[:]:
        params_list = expand_params(filter_params[clfunc_name])
        decoded_params = [rf"{clfunc_name}^{'^'.join([str(x) for x in i])}&is_true_signal^1&trailing_stop^34^3.0" if len(i) > 1 else rf"{clfunc_name}^{i[0]}&is_true_signal^1&trailing_stop^34^3.0" for i in params_list]

        for symbol_id in code_ids:
            market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'], MK_DATA_PATHS)
            all_res = run_single_with_bt(market_df_full, decoded_params, BACKTEST_CONFIG, )
            tianjia(all_res)
        print(clfunc_name, "done!")

    print("All done!")
    df = pd.read_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), on_bad_lines='skip')
    df = df[df['symbol'] != 'symbol']
    df = df[df['策略名称'].apply(lambda x: True if "is_true_signal"  in x else False)].copy()
    df = df[df['策略名称'].apply(lambda x: True if "no_filter" not in x else False)].copy()
    df = df.groupby(['symbol']).apply(lambda v:v.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True))
    df = df.reset_index(drop=True)
    df.to_csv(os.path.join(SAVE_DIR_PATH, f'{pant_csv}.csv'), index=False, mode='w')

    print(df)



if __name__ == "__main__":
    from 策略筛选 import main

    OPTIMIZATION_CONFIG = {"population_size": 4000, "n_generations": 500}
    start = datetime(2026, 3, 1)
    end = datetime(2026, 7, 30)
    BACKTEST_CONFIG = {
        "direction_long": True,
        "ignore_new_entry": True,
        "transaction_cost": 0.00005,
        "rf": 0.00,
        "jz_mode": "d",
        "resample_rule": "1MS",
        "verbose": 1,
        'mk_data_paths': MK_DATA_PATHS,
        'start_date': start,
        'end_date': end,
    }
    code_ids = ['GCmain', 'SImain', 'HGmain', 'CLmain', 'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain'][:]

    trailing_stg = ['trailing_stop^34^1.5', 'trailing_stop^34^2.5',
                    'trailing_stop^34^2.0', 'trailing_stop^34^3.0',
                    'trailing_stop^34^3.5', 'trailing_stop^34^4.0',
                    'trailing_stop^84^3.5', 'trailing_stop^84^4.0'
                    ]
    code_ids = ['USDCNH', 'GCmain', 'SImain', 'HGmain', 'CLmain', 'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain'][1:]

    main_signal_bt( code_ids, BACKTEST_CONFIG,direction = 'short')
    main_filter_bt( code_ids, BACKTEST_CONFIG,direction = 'short')
