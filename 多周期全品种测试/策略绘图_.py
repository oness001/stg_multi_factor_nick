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

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from orjson import orjson
import glob

# matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测.py导入核心库
from 优化回测 import  (
    basic_metricsv2,
    logger
)
logger.remove()
logger.add(sink=sys.stderr, level="INFO")


if __name__ == "__main__":
    # 市场数据路径配置
    frequency = "30min"
    # frequency = "15min"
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
    }

    OPTIMIZATION_CONFIG = {"population_size": 1000,"n_generations": 500}
    start = datetime(2026, 1, 1)
    end = datetime(2026, 7, 6)
    BACKTEST_CONFIG = {
                        "direction_long": True,
                        "ignore_new_entry": True,
                        "transaction_cost": 0.0005,
                        "rf": 0.00,
                        "jz_mode": "d",
                        "resample_rule" : "",
                        "verbose" :0,
                        'mk_data_paths': MK_DATA_PATHS,
                        'start_date': start,
                        'end_date': end,
    }
    s0 = 'SImain'
    frequency = '15min'
    ns = 3,4,2
    df_l = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\滚动测试-全品种-{frequency}\滚动信号结果310-630\{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-long\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
    df_s = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\滚动测试-全品种-{frequency}\滚动信号结果310-630\{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-short\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
    # df_s = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}\roll-2_s-3_e-2_jzmode-d-20260228_20260630-short\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
    # df_l = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}\roll-2_s-3_e-2_jzmode-d-20260228_20260630-long\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
    df_s['datetime'] = pd.to_datetime(df_s['datetime'],utc=True)
    df_l['datetime'] = pd.to_datetime(df_l['datetime'],utc=True)
    df_s['s'] = df_s[[i for i in df_s.keys() if "&" in i]].mean(axis=1)
    df_l['l'] = df_l[[i for i in df_l.keys() if "&" in i]].mean(axis=1)

    df_s = df_s[["datetime","open","close","s"]]
    df_l = df_l[["datetime","l"]]
    df = pd.merge(df_s,df_l,on='datetime',how='left')
    df['pos'] = df['s']*-1  +  df['l']
    df["pos"] = df["pos"].shift(1).fillna(0)
    df['datetime'] = pd.to_datetime(df['datetime'],utc=True)

    print(df.head())
    jz,res = basic_metricsv2(
        positions=df["pos"].to_numpy(),
        close=df["close"].to_numpy(),
        open_=df["open"].to_numpy(),
        datetime_arr=df["datetime"].to_numpy(),
        strategy_name='pos',
        fees=0.0005,
        rf=0,
        jz_mode='d',
        time_start=None
    )
    df["jz"] = jz
    jzl,resl = basic_metricsv2(
        positions=df["l"].shift(1).to_numpy(),
        close=df["close"].to_numpy(),
        open_=df["open"].to_numpy(),
        datetime_arr=df["datetime"].to_numpy(),
        strategy_name='pos',
        fees=0.0005,
        rf=0,
        jz_mode='d',
        time_start=None
    )
    df["jzl"] = jzl
    jzs,ress = basic_metricsv2(
        positions=(-1*df["s"].shift(1)).to_numpy(),
        close=df["close"].to_numpy(),
        open_=df["open"].to_numpy(),
        datetime_arr=df["datetime"].to_numpy(),
        strategy_name='pos',
        fees=0.0005,
        rf=0,
        jz_mode='d',
        time_start=None
    )
    df["jzs"] = jzs
    matplotlib.use('tkAgg')
    matplotlib.use('tkAgg')

    # df = df.iloc[3000:4000,:].reset_index(drop=True)
    print(res)
    print(resl)
    print(ress)
    plt.subplot(311)
    plt.title(s0+frequency)
    plt.plot(df['jz']/df['jz'].iloc[0],label='long&short')
    plt.plot(df['jzs']/df['jzs'].iloc[0],label='short')
    plt.plot(df['jzl']/df['jzl'].iloc[0],label='long')
    plt.plot(df['close']/df['close'].iloc[0],label='close')
    plt.grid()
    plt.legend()
    plt.subplot(312)
    plt.plot(df['l'],label='long')
    plt.plot(df['s']*-1,label='short')
    plt.plot(df['pos']+1,label='position',color='black',linewidth=0.5)
    plt.grid()
    plt.legend()
    plt.subplot(313)
    plt.text(0.05,0.10,"\n".join([k+':'+str(v) for k,v in res.items()][1:9]))
    plt.text(0.55,0.10,"\n".join([k+':'+str(v) for k,v in res.items()][9:]))
    plt.show()
