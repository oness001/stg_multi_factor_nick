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
from multiprocessing import Pool

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测.py导入核心库
from 优化回测 import (run_single_with_bt,logger, load_market_data, run_single_with_bt_batch
)
from cal_func.indicators import *

logger.remove()
logger.add(sink=sys.stderr, level="INFO")


# ==================== 配置部分 ====================

def load_json(path):
    import orjson
    from pathlib import Path

    return orjson.loads(Path(path).read_bytes())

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


def main_signal_bt( code_ids, BACKTEST_CONFIG,direction,SAVE_DIR_PATH):
    def tianjia(res,save_file_path):
        res = [{"symbol": symbol_id, "cl_func": clfunc_name, "cl_canshu": i['策略名称'].split('&')[0], **i} for
               i in res]
        res_df = pd.DataFrame(res)
        res_df.to_csv(save_file_path, index=False, mode='a')
        return
    if direction == 'long':
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_long_signal
        pant_csv = f"信号结果-long"

    else:
        all_params = all_params_short_signal
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"信号结果-short"



    cl_list = list(all_params.keys())

    for clfunc_name in cl_list[:]:
        params_list = expand_params(all_params[clfunc_name])
        decoded_params = [rf"no_filter^1&{clfunc_name}^{'^'.join([str(x) for x in i])}&trailing_stop^34^3.0" if len(i) > 1 else rf"no_filter^1&{clfunc_name}^{i[0]}&trailing_stop^34^3.0" for i in params_list]
        for symbol_id in code_ids:
            save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')
            logger.info(f"{clfunc_name} -{symbol_id}- Start!")
            try:
                market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'], MK_DATA_PATHS)
                # print(BACKTEST_CONFIG)
                # print(market_df_full.head())
                # print(market_df_full.tail())
                # exit()
                res = run_single_with_bt(market_df_full, decoded_params, BACKTEST_CONFIG)
                tianjia(res,save_file_path)
                # 显式清理内存
                del market_df_full, res
                import gc
                gc.collect()
                logger.info(f"{clfunc_name} -{symbol_id}- Done!")
            except Exception as e:
                logger.error(f"{clfunc_name} -{symbol_id}- Failed: {e}", exc_info=True)
                continue

            df = pd.read_csv(save_file_path, on_bad_lines='skip')
            df = df[df['symbol'] != 'symbol']
            df['过滤名称'] = df['策略名称'].apply(lambda x:x.split('&')[0])
            df['信号名称'] = df['策略名称'].apply(lambda x:x.split('&')[1])
            df = df.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True)
            df.to_csv(save_file_path, index=False, mode='w')

        print(f"All {clfunc_name} done!")


def main_filter_bt( code_ids, BACKTEST_CONFIG,direction,SAVE_DIR_PATH):
    def tianjia(res, save_file_path):
        res = [{"symbol": symbol_id, "cl_func": clfunc_name, "cl_canshu": i['策略名称'].split('&')[0], **i} for
               i in res]
        res_df = pd.DataFrame(res)
        res_df.to_csv(save_file_path, index=False, mode='a')
        return

    if direction == 'long':
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_long_filter
        pant_csv = f"过滤结果-long"

    else:
        all_params = all_params_short_filter
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"过滤结果-short"



    cl_list = list(all_params.keys())

    for clfunc_name in cl_list[7:]:
        params_list = expand_params(all_params[clfunc_name])
        decoded_params = [rf"{clfunc_name}^{'^'.join([str(x) for x in i])}&is_true_signal^1&trailing_stop^34^4.50" if len(i) > 1 else rf"{clfunc_name}^{i[0]}&is_true_signal^1&trailing_stop^34^3.0" for i in params_list]

        for symbol_id in code_ids:
            save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')

            logger.info(f"{clfunc_name} -{symbol_id}- Start!")
            try:
                market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'],
                                                  MK_DATA_PATHS)
                res = run_single_with_bt(market_df_full, decoded_params, BACKTEST_CONFIG)
                tianjia(res, save_file_path)
                # 显式清理内存
                del market_df_full, res
                import gc
                gc.collect()
                logger.info(f"{clfunc_name} -{symbol_id}- Done!")
            except Exception as e:
                logger.error(f"{clfunc_name} -{symbol_id}- Failed: {e}", exc_info=True)
                continue

            df = pd.read_csv(save_file_path, on_bad_lines='skip')
            df = df[df['symbol'] != 'symbol']
            df['过滤名称'] = df['策略名称'].apply(lambda x: x.split('&')[0])
            df['信号名称'] = df['策略名称'].apply(lambda x: x.split('&')[1])
            df = df.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True)
            df.to_csv(save_file_path, index=False, mode='w')

        print(f"All {clfunc_name} done!")


from cal_func.entry_pool import all_params_entry_price_long, all_params_entry_price_short, expand_params
def main_signal_bt2( code_ids, BACKTEST_CONFIG,direction,SAVE_DIR_PATH):


    if direction == 'long':
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_entry_price_long
        pant_csv = f"信号结果-long"

    else:
        all_params = all_params_entry_price_short
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"信号结果-short"

    def tianjia0(res, save_file_path, symbol_id, clfunc_name):
        try:
            logger.info(f"写入文件: {save_file_path}, 记录数: {len(res)}")
            res = [{"symbol": symbol_id, "cl_func": clfunc_name,
                    "cl_canshu": i['策略名称'].split('&')[1], **i} for i in res]
            res_df = pd.DataFrame(res)
            res_df.to_csv(save_file_path, index=False, mode='a')
            logger.info(f"文件写入成功: {save_file_path}")
        except Exception as e:
            logger.error(f"tianjia0 失败: {e}", exc_info=True)
    cl_list = list(all_params.keys())

    for clfunc_name in cl_list[:]:
        params_list = expand_params(all_params[clfunc_name])[:]
        decoded_params = [rf"no_filter^1&{clfunc_name}^{'^'.join([str(x) for x in i])}&trailing_stop^84^3.0" if len(i) > 1 else rf"no_filter^1&{clfunc_name}^{i[0]}&trailing_stop^84^3.0" for i in params_list]

        p00 = Pool(processes=len(code_ids))

        # 多进程并行计算
        for symbol_id in code_ids:
            save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')
            logger.info(f"{clfunc_name} -{symbol_id}- Start!")
            try:
                market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'], MK_DATA_PATHS)
                p00.apply_async(run_single_with_bt_batch, args=(market_df_full, decoded_params, BACKTEST_CONFIG,),
                                callback=lambda v, sp=save_file_path, sid=symbol_id, cn=clfunc_name: tianjia0(v, sp,sid, cn),

                error_callback=lambda e: logger.error(f"Error occurred: {e}", exc_info=True), )                # 显式清理内存

                logger.info(f"{clfunc_name} -{symbol_id}- Done!")
            except Exception as e:
                logger.error(f"{clfunc_name} -{symbol_id}- Failed: {e}", exc_info=True)
                continue
        p00.close()
        p00.join()
    # 多进程并行计算
    for symbol_id in code_ids:
        save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')

        # 检查文件是否存在
        if not os.path.exists(save_file_path):
            logger.warning(f"文件不存在，跳过: {save_file_path}")
            continue

        try:
            df = pd.read_csv(save_file_path, on_bad_lines='skip')
            if df.empty or len(df) == 0:
                logger.warning(f"文件为空: {save_file_path}")
                continue

            df = df[df['symbol'] != 'symbol']
            df['过滤名称'] = df['策略名称'].apply(lambda x: x.split('&')[0])
            df['信号名称'] = df['策略名称'].apply(lambda x: x.split('&')[1])
            df = df.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True)
            df.to_csv(save_file_path, index=False, mode='w')
        except Exception as e:
            logger.error(f"处理文件失败 {save_file_path}: {e}", exc_info=True)

from cal_func.filter_pool import all_params_filter_price_long, all_params_filter_price_short, expand_params
def main_filter_bt2( code_ids, BACKTEST_CONFIG,direction,SAVE_DIR_PATH):

    def tianjia0(res, save_file_path, symbol_id, clfunc_name):
        try:
            logger.info(f"写入文件: {save_file_path}, 记录数: {len(res)}")
            res = [{"symbol": symbol_id, "cl_func": clfunc_name,
                    "cl_canshu": i['策略名称'].split('&')[1], **i} for i in res]
            res_df = pd.DataFrame(res)
            res_df.to_csv(save_file_path, index=False, mode='a')
            logger.info(f"文件写入成功: {save_file_path}")
        except Exception as e:
            logger.error(f"tianjia0 失败: {e}", exc_info=True)

    if direction == 'long':
        BACKTEST_CONFIG["direction_long"] = True
        all_params = all_params_filter_price_long
        pant_csv = f"过滤结果-long"

    else:
        all_params = all_params_filter_price_short
        BACKTEST_CONFIG["direction_long"] = False
        pant_csv = f"过滤结果-short"

    cl_list = list(all_params.keys())

    for clfunc_name in cl_list[:]:
        params_list = expand_params(all_params[clfunc_name])[:]
        decoded_params = [rf"{clfunc_name}^{'^'.join([str(x) for x in i])}&is_true_signal^1&trailing_stop^84^4.50" if len(i) > 1 else rf"{clfunc_name}^{i[0]}&is_true_signal^1&trailing_stop^84^3.0" for i in params_list]

        p00 = Pool(processes=len(code_ids))

        # 多进程并行计算
        for symbol_id in code_ids:
            save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')
            logger.info(f"{clfunc_name} -{symbol_id}- Start!")
            try:
                market_df_full = load_market_data(symbol_id, BACKTEST_CONFIG['start_date'], BACKTEST_CONFIG['end_date'],
                                                  MK_DATA_PATHS)

                p00.apply_async(run_single_with_bt_batch, args=(market_df_full, decoded_params, BACKTEST_CONFIG,),
                                callback=lambda v, sp=save_file_path, sid=symbol_id, cn=clfunc_name: tianjia0(v, sp, sid, cn),
                                error_callback=lambda e: logger.error(f"Error occurred: {e}",exc_info=True), )

                logger.info(f"{clfunc_name} -{symbol_id}- Done!")
            except Exception as e:
                logger.error(f"{clfunc_name} -{symbol_id}- Failed: {e}", exc_info=True)
                continue
        p00.close()
        p00.join()

    # 多进程并行计算
    for symbol_id in code_ids:
        save_file_path = os.path.join(SAVE_DIR_PATH, f'{pant_csv}-{symbol_id}-{direction}.csv')

        # 检查文件是否存在
        if not os.path.exists(save_file_path):
            logger.warning(f"文件不存在，跳过: {save_file_path}")
            continue

        try:
            df = pd.read_csv(save_file_path, on_bad_lines='skip')
            if df.empty or len(df) == 0:
                logger.warning(f"文件为空: {save_file_path}")
                continue

            df = df[df['symbol'] != 'symbol']
            df['过滤名称'] = df['策略名称'].apply(lambda x: x.split('&')[0])
            df['信号名称'] = df['策略名称'].apply(lambda x: x.split('&')[1])
            df = df.drop_duplicates(subset=['策略名称'], keep='first').reset_index(drop=True)
            df.to_csv(save_file_path, index=False, mode='w')
        except Exception as e:
            logger.error(f"处理文件失败 {save_file_path}: {e}", exc_info=True)

if __name__ == "__main__":
    from 策略筛选V1 import main
    # 市场数据路径配置
    frequency = "15min"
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
        "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
        "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
        "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",

    }

    start = datetime(2026, 3, 1)
    end = datetime(2026, 7, 30)
    BACKTEST_CONFIG = {
        "direction_long": True,
        "ignore_new_entry": True,
        "transaction_cost": 0.0002,
        "rf": 0.00,
        "jz_mode": "d",
        "resample_rule": "1MS",
        "verbose": 1,
        'mk_data_paths': MK_DATA_PATHS,
        'start_date': start,
        'end_date': end,
        'cpu_n':20,
        'batch_size':5000,
    }

    code_ids = [ 'GCmain', 'SImain', 'HGmain', 'CLmain',
                 'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                 "NQmain", "ESmain", "HSImain", "HTImain",
                 # "BTCUSDT","ETHUSDT","SOLUSDT","DOGEUSDT",
                 ][:]
    SAVE_DIR_PATH = rf'{os.getcwd()}\滚动信号结果-{frequency}-301-730'
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)

    if 0:
        main_signal_bt2( code_ids, BACKTEST_CONFIG,direction = 'long',SAVE_DIR_PATH=SAVE_DIR_PATH)
        main_filter_bt2( code_ids, BACKTEST_CONFIG,direction = 'long',SAVE_DIR_PATH=SAVE_DIR_PATH)
        OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-301-730-15min"
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for symbol_id in code_ids:
            INPUT_PATH = rf"{SAVE_DIR_PATH}\过滤结果-long-{symbol_id}-long.csv"
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选-" + os.path.basename(INPUT_PATH))
            main((0, 'filter_name'),INPUT_PATH=INPUT_PATH,OUTPUT_FULL=OUTPUT_FULL)

            INPUT_PATH = rf"{SAVE_DIR_PATH}\信号结果-long-{symbol_id}-long.csv"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选-" + os.path.basename(INPUT_PATH))
            main((1, 'signal_name'),INPUT_PATH=INPUT_PATH,OUTPUT_FULL=OUTPUT_FULL)

    if 1:
        # main_signal_bt2( code_ids, BACKTEST_CONFIG,direction = 'short',SAVE_DIR_PATH=SAVE_DIR_PATH)
        # main_filter_bt2( code_ids, BACKTEST_CONFIG,direction = 'short',SAVE_DIR_PATH=SAVE_DIR_PATH)
        OUTPUT_DIR = rf"{os.getcwd()}\滚动信号筛选-301-730-15min"
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for symbol_id in code_ids:
            INPUT_PATH = rf"{SAVE_DIR_PATH}\过滤结果-short-{symbol_id}-short.csv"
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选-" + os.path.basename(INPUT_PATH))
            main((0, 'filter_name'),INPUT_PATH=INPUT_PATH,OUTPUT_FULL=OUTPUT_FULL)

            INPUT_PATH = rf"{SAVE_DIR_PATH}\信号结果-short-{symbol_id}-short.csv"
            OUTPUT_FULL = os.path.join(OUTPUT_DIR, f"入选-" + os.path.basename(INPUT_PATH))
            main((1, 'signal_name'),INPUT_PATH=INPUT_PATH,OUTPUT_FULL=OUTPUT_FULL)
