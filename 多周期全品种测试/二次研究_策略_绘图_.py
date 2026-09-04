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

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测.py导入核心库
from 优化回测 import  (
    basic_metrics,
    basic_metricsv2,
    basic_metricsv3,
    logger
)
logger.remove()
logger.add(sink=sys.stderr, level="INFO")


def plot_jz(df, res, resl, ress):
    matplotlib.use('tkAgg')

    plt.figure(figsize=(14, 10))
    plt.subplot(411)
    plt.title(s0 + frequency)
    max_jz = 0
    min_jz = 1
    for ix, (ts00, df0) in enumerate(df.resample('1MS', on='datetime')):

        jz0 = (df0['jzs'] / df0['jzs'].iloc[0])
        max_jz = max(jz0.max(), max_jz)
        min_jz = min(jz0.min(), min_jz)
        dfindex = df0.index[-1]

        plt.plot(df0['jz'] / df0['jz'].iloc[0], label='long&short', color='b', )
        plt.plot(df0['jzs'] / df0['jzs'].iloc[0], label='short', color='r')
        plt.plot(df0['jzl'] / df0['jzl'].iloc[0], label='long', color='g')
        plt.plot(df0['close'] / df0['close'].iloc[0], label='close', color='k')
        plt.vlines(dfindex, 0.8, 1.2, color='r', linewidth=0.5)
        if ix % 2:
            plt.axvspan(df0.index[0] - 0.5, df0.index[-1] + 0.5, color='yellow', alpha=0.1, zorder=0)
        else:
            plt.axvspan(df0.index[0] - 0.5, df0.index[-1] + 0.5, color='gray', alpha=0.1, zorder=0)

    plt.ylim(min_jz * 0.9, max_jz * 1.1)  # 设置y轴显示范围
    plt.xticks(df.index[::4 * 100], df['datetime'].dt.strftime("%y-%m-%d").iloc[::4 * 100], rotation=20)
    plt.grid()

    plt.subplot(412)
    con = df['datetime'] <= pd.to_datetime(sample_data_s_time, utc=True)
    dfindex = df[con].index[-1]
    plt.vlines(dfindex, df[['jz', 'jzl', 'jzs']].min().min(), df[['jz', 'jzl', 'jzs']].max().max(), color='black')
    plt.plot(df['jz'] / df['jz'].iloc[0], label='long&short')
    plt.plot(df['jzs'] / df['jzs'].iloc[0], label='short')
    plt.plot(df['jzl'] / df['jzl'].iloc[0], label='long')
    plt.plot(df['close'] / df['close'].iloc[0], label='close')
    plt.legend()

    plt.twinx().plot((1 - df['jz'] / df['jz'].cummax()) * 100, alpha=0.5, label='mmd%', color='green', linewidth=0.25)
    plt.xticks(df.index[::4 * 100], df['datetime'].dt.strftime("%y-%m-%d").iloc[::4 * 100], rotation=20)
    plt.grid()
    plt.legend()

    plt.subplot(413)
    plt.plot(df['l'], label='long')
    plt.plot(df['s'] * -1, label='short')
    plt.plot(df['pos'] + 2, label='position', color='black', linewidth=0.5)
    plt.xticks(df.index[::4 * 100], df['datetime'].dt.strftime("%y-%m-%d").iloc[::4 * 100], rotation=20)
    plt.grid()
    plt.legend()

    plt.subplot(414)
    plt.text(0.01, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in res.items()][:9]))
    plt.text(0.15, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in res.items()][9:]))

    plt.text(0.30, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in resl.items()][:9]))
    plt.text(0.45, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in resl.items()][9:]))
    #
    plt.text(0.60, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in ress.items()][:9]))
    plt.text(0.85, 0.10, "\n".join([k.split("+")[-1] + ':' + str(v).split(" ")[0] for k, v in ress.items()][9:]))

    plt.show()

if __name__ == "__main__":
    # 市场数据路径配置
    frequency = "30min"
    frequency = "15min"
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
    }

    start = datetime(2025, 7, 1)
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
    s0 = 'GCmain'
    l0 = 1
    ss = [
         'GCmain', 'SImain', 'HGmain','CLmain',
         # 'ZSmain', 'ZLmain','ZMmain',
         #      'ZWmain', 'ZCmain',
         # "NQmain", "ESmain",
             "HSImain", "HTImain"][:]
    for s0 in ss:
        ns = 2,3,2

        frequency = '15min'
        time_flag = r'20260331_20260630'
        sample_data_s_time = '2026-02-01'

        frequency = '60min'
        time_flag = r'20260201_20260630'
        time_flag = r'2026-02-01_2026-06-30'
        time_flag = r'20251231_20260630'
        sample_data_s_time = '2026-01-01'
        #
        # frequency = '30min'
        # time_flag = r'20260228_20260630'
        # sample_data_s_time = '2026-03-01'

        # df_l = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\滚动测试-全品种-{frequency}\滚动信号结果310-630\{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-long\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
        # df_s = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\滚动测试-全品种-{frequency}\滚动信号结果310-630\{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-short\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
        try:
            df_l = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}\roll-{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-{time_flag}-long\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
            df_s = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}\roll-{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-{time_flag}-short\optimization_{s0}\选中策略情况\{s0}_all_position.csv')

            # df_l = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-双向-v2-test\roll-{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-{time_flag}-long\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
            # df_s = pd.read_csv(rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-双向-v2-test\roll-{ns[0]}_s-{ns[1]}_e-{ns[2]}_jzmode-d-{time_flag}-short\optimization_{s0}\选中策略情况\{s0}_all_position.csv')
        except Exception as e:
            print(e)
            continue

        df_s['datetime'] = pd.to_datetime(df_s['datetime'],utc=True)
        df_l['datetime'] = pd.to_datetime(df_l['datetime'],utc=True)
        df_s['s'] = df_s[[i for i in df_s.keys() if "&" in i]].mean(axis=1)
        df_l['l'] = df_l[[i for i in df_l.keys() if "&" in i]].mean(axis=1)

        df_s = df_s[["datetime","open","close","s"]]
        df_l = df_l[["datetime","l"]]
        df = pd.merge(df_s,df_l,on='datetime',how='left')
        df['pos'] = df['s']*-1 +  df['l']

        # 二次优化
        if 0:
            if 0:
                yz_val = 0.25
                df['pos'] =  df['pos'].apply(lambda v: 1 if v>yz_val else -1 if v < -yz_val  else 0)

            if 0:
                yz_val = 1
                rN = 100 * 3
                df['bs'] = (df['pos']-df['pos'].rolling(rN).mean())/df['pos'].rolling(rN).std()
                df.loc[(df['bs'] > yz_val)&(df['bs'].shift() < yz_val),'pos0'] =  1
                df.loc[(df['bs'] < 0)&(df['bs'].shift() > 0),'pos0'] =  0
                df.loc[(df['bs'] < -1*yz_val)&(df['bs'].shift() > -1*yz_val),'pos0'] =  -1
                df.loc[(df['bs'] > 0)&(df['bs'].shift() < 0),'pos0'] =  0
                df["pos"] = df["pos0"].ffill()

            if 0:
                yz_val = 1
                rN = 100 * 3
                df['up'] = df['pos'].rolling(100).std()*0.5
                df['dn'] = df['pos'].rolling(100).std()*0.5
                df['up'] = df['pos'].rolling(100).quantile(0.7)
                df['dn'] = df['pos'].rolling(100).quantile(0.3)
                df['dn1'] = -1*yz_val
                df['up1'] = yz_val
                df['up'] = df[['up','up1']].min(axis=1)
                df['dn'] = df[['dn','dn1']].max(axis=1)
                df['pos0'] = 0
                df.loc[df['pos'] > df['up'],'pos0'] =  1
                df.loc[df['pos'] < df['dn'],'pos0'] =  -1

                df["pos"] = df["pos0"].ffill()

        df["pos"] = df["pos"].shift(1).fillna(0)
        df['datetime'] = pd.to_datetime(df['datetime'],utc=True)
        jz,res = basic_metricsv3(positions=df["pos"].to_numpy(),close=df["close"].to_numpy(),open_=df["open"].to_numpy(),
            datetime_arr=df["datetime"].to_numpy(),strategy_name='pos',fees=0.0005,rf=0,jz_mode='d',time_start=None)
        df["jz"] = jz
        jzl,resl = basic_metricsv3(positions=df["l"].shift(1).to_numpy(),close=df["close"].to_numpy(),open_=df["open"].to_numpy(),
            datetime_arr=df["datetime"].to_numpy(),strategy_name='pos',fees=0.0005,rf=0,jz_mode='d',time_start=None)
        df["jzl"] = jzl
        jzs,ress = basic_metricsv3(positions=(-1*df["s"].shift(1)).to_numpy(),close=df["close"].to_numpy(),open_=df["open"].to_numpy(),
            datetime_arr=df["datetime"].to_numpy(),strategy_name='pos',fees=0.0005,rf=0,jz_mode='d',time_start=None)
        res['策略名称'] = '多空'
        resl['策略名称']  ='多'
        ress['策略名称']  ='空'
        df["jzs"] = jzs
        matplotlib.use('tkAgg')

        # df = df.iloc[3000:4000,:].reset_index(drop=True)
        print(res)
        print(resl)
        print(ress)

        plot_jz(df,res,resl,ress)