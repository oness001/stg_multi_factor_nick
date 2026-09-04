from typing import Union
import numpy as np
import pandas as pd
import talib
import itertools

from indicators import *


def expand_params(config: dict) -> list:
    """展开单个策略的参数配置，返回所有参数组合的 list of lists。

    config 示例:
        {'N1': [10, 85, 5], 'F2': [1.0, 3.0, 0.5], 'T3': ["MA", "EMA", "WMA"],
         "con": ["N1", "N2", "<"]}

    - N 开头 key: int 数值，[start, stop, step] 走 np.arange（左闭右开）
    - F 开头 key: float 数值，[start, stop, step] 走 np.arange（左闭右开）
    - T 开头 key: 字符串枚举，直接遍历 list
    - "con":     可选约束 [A_name, B_name, op]，op 支持 "<" ">" "*"
                  "<" / ">": 保留满足 A<B / A>B 的组合
                  "*":       B 被替换为 A*B，所有组合保留
    - 输出行顺序按 config 中 key 的原始顺序，con 不出现在输出中
    """
    cfg = dict(config)
    con = cfg.pop("con", None)
    keys = list(cfg.keys())

    ranges = []
    for k in keys:
        if k.startswith("N") or k.startswith("F"):
            ranges.append(list(np.arange(*cfg[k])))
        elif k.startswith("T"):
            ranges.append(list(cfg[k]))
        else:
            raise ValueError(f"不支持的参数名: {k}（必须以 N、F 或 T 开头）")

    combos = itertools.product(*ranges)

    def _round_floats(row):
        return [round(x, 4) if isinstance(x, float) else x for x in row]

    if con is None:
        return [_round_floats(list(row)) for row in combos]

    a_name, b_name, op = con
    iA = keys.index(a_name)
    iB = keys.index(b_name)

    result = []
    for row in combos:
        row = list(row)
        if op == "<":
            if not (row[iA] < row[iB]):
                continue
        elif op == ">":
            if not (row[iA] > row[iB]):
                continue
        elif op == "*":
            row[iB] = int(row[iA] * row[iB])
        else:
            raise ValueError(f"不支持的运算符: {op}（仅支持 '<' '>' '*'）")
        result.append(_round_floats(row))
    return result


def crossover(array1: np.ndarray, array2: Union[np.ndarray, float, int]) -> np.ndarray:
    array1_shift1 = np.concatenate(([np.nan], array1[:-1]))
    if isinstance(array2, np.ndarray):
        array2_shift1 = np.concatenate(([np.nan], array2[:-1]))
        return (array1 > array2) & (array1_shift1 <= array2_shift1)
    else:
        return (array1 > array2) & (array1_shift1 <= array2)

def crossunder(array1: np.ndarray, array2: Union[np.ndarray, float, int]) -> np.ndarray:
    array1_shift1 = np.concatenate(([np.nan], array1[:-1]))
    if isinstance(array2, np.ndarray):
        array2_shift1 = np.concatenate(([np.nan], array2[:-1]))
        return (array1 <= array2) & (array1_shift1 > array2_shift1)
    else:
        return (array1 <= array2) & (array1_shift1 > array2)

def increase(array: np.ndarray, timeperiod: int) -> np.ndarray:
    tp = max(1, round(timeperiod / 20))   # 大概取 13 ~ 21
    shift1 = np.concatenate(([np.nan], array[:-1]))
    shifttp = np.concatenate((np.full(tp, np.nan), array[:-tp]))
    return (array > shift1) & (array > shifttp)

def decrease(array: np.ndarray, timeperiod: int) -> np.ndarray:
    tp = max(1, round(timeperiod / 20))   # 大概取 13 ~ 21
    shift1 = np.concatenate(([np.nan], array[:-1]))
    shifttp = np.concatenate((np.full(tp, np.nan), array[:-tp]))
    return (array <= shift1) & (array <= shifttp)

def start_increase(array: np.ndarray, timeperiod: int) -> np.ndarray:
    inc = increase(array, timeperiod)
    prev_inc = np.concatenate(([False], inc[:-1]))
    return inc & (~prev_inc)

def start_decrease(array: np.ndarray, timeperiod: int) -> np.ndarray:
    dec = decrease(array, timeperiod)
    prev_dec = np.concatenate(([False], dec[:-1]))
    return dec & (~prev_dec)

"""信号条件函数（入场和出场）"""
def no_signal(market_df: pd.DataFrame) -> np.ndarray:
    return np.array([False] * len(market_df))
def is_true_signal(market_df: pd.DataFrame,N1 = 1) -> np.ndarray:
    return np.array([True] * len(market_df))

# 多头趋势入场
all_params_long_signal = {}
if True:
    # 突破
    if True:
        all_params_long_signal['high_tp'] = {'N1': [10, 150, 5]}
        def high_tp(market_df,N1) -> np.ndarray:

            price = market_df['close']
            max0 = talib.MAX(price, timeperiod=N1).shift(1)
            return crossover(price, max0)
        all_params_long_signal['min_dn_tp'] = {'N1': [10, 150, 5]}
        def min_dn_tp(market_df,N1) -> np.ndarray:

            price = market_df['close']
            min0 = talib.MIN(price, timeperiod=N1).shift(1)
            return crossover(price, min0) & (talib.MOM(min0,N1)>=0)

        all_params_long_signal['min_dn_tp'] = {'N1': [10, 150, 5]}
        def min_dn_tp(market_df,N1) -> np.ndarray:

            price = market_df['close']
            min0 = talib.MIN(price, timeperiod=N1).shift(1)
            return crossover(price, min0) & (talib.MOM(min0,N1)>=0)

        all_params_long_signal['cci_tp'] = {'N1': [10, 150, 5],'N2': [2, 20, 2]}
        def cci_tp(market_df,N1,N2) -> np.ndarray:
            cci0 = talib.CCI(market_df['high'],market_df['low'],market_df['close'], timeperiod=N1)
            cci0_ma = talib.SMA(cci0.diff(N2),N1)
            return crossover(cci0, cci0_ma)

        all_params_long_signal['cci_tp_pro'] = {'N1': [10, 150, 5],'N2': [2, 20, 2]}
        def cci_tp_pro(market_df,N1,N2) -> np.ndarray:
            cci0 = talib.CCI(market_df['high'],market_df['low'],market_df['close'], timeperiod=N1)
            cci0_ma = talib.SMA(cci0.diff(N2),N1)
            cci0 = cci0+cci0.diff(N2)
            return crossover(cci0, cci0_ma)

        all_params_long_signal['rsi_tp_bzh_l_base'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [-0.5, 0.6, 0.1]}
        def rsi_tp_bzh_l_base(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)

            yz0_bzh =(yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)

            return crossover(yz0_bzh, N3)

        all_params_long_signal['rsi_tp_bzh_l_base2'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [3, 10, 2]}
        def rsi_tp_bzh_l_base2(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_bzh = (yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)
            me = talib.SMA(yz0_bzh,N2)
            up = talib.MAX(yz0_bzh,N2).shift(1)
            dn = talib.MIN(yz0_bzh,N2).shift(1)

            return crossover(yz0_bzh, me)|(crossover(yz0_bzh, up)&(talib.MOM(me,N3)>0))|(crossover(yz0_bzh, dn)&(talib.MOM(me,N3)>0))

        all_params_long_signal['rsi_tp_bzh_l_base3'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [3, 10, 2]}
        def rsi_tp_bzh_l_base3(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_bzh = (yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)
            me = talib.SMA(yz0_bzh,N2)
            up = yz0_bzh.rolling(N2).quantile(0.8)
            dn = yz0_bzh.rolling(N2).quantile(0.2)

            return crossover(yz0_bzh, me)|(crossover(yz0_bzh, up)&(talib.MOM(me,N3)>0))|(crossover(yz0_bzh, dn)&(talib.MOM(me,N3)>0))

        all_params_long_signal['rsi_tp_l_pro'] = {'N1': [10, 150, 5],'N2': [2, 20, 2]}
        def rsi_tp_l_pro(market_df,N1,N2) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_ma = talib.SMA(yz0,N1)
            yz0 = yz0 + yz0_ma.diff(N2)
            return crossover(yz0, 50)

        all_params_long_signal['rsi_tp_l_pro2'] = {'N1': [10, 150, 5],'N2': [2, 20, 2],'N3': [3, 10, 2],"con":["N1","N2","<"]}
        def rsi_tp_l_pro2(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz1 = talib.RSI(market_df['close'], timeperiod=N2)

            yz0ma = talib.SMA(market_df['close'], timeperiod=N1)
            yz1ma = talib.SMA(market_df['close'], timeperiod=N2)

            con1 = yz0.diff(N3)>0
            con2 = yz1.diff(N3)>0

            return crossover(yz0, yz1) & (yz0ma>yz1ma) & (con1 | con2)

    # 追随
    if True:

        all_params_long_signal['n_up_con'] = {'N1': [2, 4, 1]}
        def n_up_con(market_df, N1) -> np.ndarray:
            price = market_df['close']

            con = price > price.shift()
            con &= price.shift() > price.shift(N1)

            return con


        all_params_long_signal['n_up_con_hl'] = {'N1': [2, 4, 1]}
        def n_up_con_hl(market_df, N1) -> np.ndarray:
            high = market_df['high']
            low = market_df['low']

            con = high > high.shift()
            con &= high.shift() > high.shift(N1)
            con &= low > low.shift()
            con &= low.shift() > low.shift(N1)

            return con


        all_params_long_signal['n_up_con_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}
        def n_up_con_pro(market_df, N1, N2) -> np.ndarray:
            price = market_df['close']
            con = price > price.shift(N1)
            con &= price.shift(N1) > price.shift(int(N2))
            return con


        all_params_long_signal['n_up_con_hl_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}
        def n_up_con_hl_pro(market_df, N1, N2) -> np.ndarray:
            high = market_df['high']
            low = market_df['low']
            con = high >= high.shift(N1)
            con &= high.shift(N1) >= high.shift(int(N2))
            con &= low >= low.shift(N1)
            con &= low.shift(N1) >= low.shift(int(N2))
            return con


        all_params_long_signal['n_up_con_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3],
                                                    'con': ("N1", 'N2', "*")}
        def n_up_con_pro2(market_df, N1, N2, N3) -> np.ndarray:
            price = talib.EMA(market_df['close'], N3)
            con = price > price.shift(N1)
            con &= price.shift(N1) > price.shift(int(N2))
            return con


        all_params_long_signal['n_up_con_hl_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3],
                                                       'con': ("N1", 'N2', "*")}
        def n_up_con_hl_pro2(market_df, N1, N2, N3) -> np.ndarray:
            high = talib.MAX(market_df['high'], N3)
            low = talib.MIN(market_df['low'], N3)

            con = high >= high.shift(N1)
            con &= high.shift(N1) >= high.shift(int(N2))
            con &= low >= low.shift(N1)
            con &= low.shift(N1) >= low.shift(int(N2))
            return con

        all_params_long_signal['rsi_tp_trend_l_1'] = {'N1': [10, 150, 5],'N2': [-10, 11, 2],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_l_1(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 > yz0_ma
            con2 = yz0 > N2+50

            yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &(con1 & con2)

        all_params_long_signal['rsi_tp_trend_l_2'] = {'N1': [10, 150, 5],'N2': [100, 301, 50],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_l_2(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_q_max = yz0.rolling(N2).quantile(0.95)
            con0 = (talib.MAX(yz0,N1) > yz0_q_max).astype(int) > 0

            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 > yz0_ma
            con2 = yz0 > 50

            yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &(con1 & con2) &con0

        all_params_long_signal['rsi_tp_trend_l_3'] = {'N1': [10, 150, 5],'N2': [100, 301, 50],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_l_3(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_q_max = yz0.rolling(N2).quantile(0.95)
            con0 = (talib.MAX(yz0,N1) < yz0_q_max).astype(int) > 0
            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 > yz0_ma
            con2 = yz0 > N2
            yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &(con1 & con2) &con0


# 空头趋势入场
all_params_short_signal = {}
if True:
    #突破
    if True:
        all_params_short_signal['low_tp'] = {'N1': [10, 150, 5]}
        def low_tp(market_df,N1) -> np.ndarray:

            price = market_df['close']
            dn = talib.MIN(price, timeperiod=N1).shift(1)
            return crossunder(price, dn)

        all_params_short_signal['max_up_tp'] = {'N1': [10, 150, 5]}
        def max_up_tp(market_df, N1) -> np.ndarray:

            price = market_df['close']
            min0 = talib.MIN(price, timeperiod=N1).shift(1)

            return crossunder(price, min0) & (talib.MOM(min0, N1) <= 0)


        all_params_short_signal['cci_tp_s'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}
        def cci_tp_s(market_df, N1, N2) -> np.ndarray:
            cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
            cci0_ma = talib.SMA(cci0.diff(N2), N1)
            return crossunder(cci0, cci0_ma)


        all_params_short_signal['cci_tp_s_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}
        def cci_tp_s_pro(market_df, N1, N2) -> np.ndarray:
            cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
            cci0_ma = talib.SMA(cci0.diff(N2), N1)
            cci0 = cci0 + cci0.diff(N2)
            return crossunder(cci0, cci0_ma)

        all_params_short_signal['rsi_tp_bzh_s_base'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [-0.5, 0.6, 0.1]}
        def rsi_tp_bzh_s_base(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_bzh =(yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)

            return crossunder(yz0_bzh, N3)

        all_params_short_signal['rsi_tp_bzh_s_base2'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [3, 10, 2]}
        def rsi_tp_bzh_s_base2(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_bzh = (yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)
            me = talib.SMA(yz0_bzh,N2)
            up = talib.MAX(yz0_bzh,N2).shift(1)
            dn = talib.MIN(yz0_bzh,N2).shift(1)

            return crossunder(yz0_bzh, me)|(crossunder(yz0_bzh, up)&(talib.MOM(me,N3)<0))|(crossunder(yz0_bzh, dn)&(talib.MOM(me,N3)<0))

        all_params_short_signal['rsi_tp_bzh_s_base3'] = {'N1': [10, 150, 5],'N2': [100, 320, 10],'N3': [3, 10, 2]}
        def rsi_tp_bzh_s_base3(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_bzh = (yz0 - talib.SMA(yz0,N2))/talib.STDDEV(yz0,N2)
            me = talib.SMA(yz0_bzh,N2)
            up = yz0_bzh.rolling(N2).quantile(0.8)
            dn = yz0_bzh.rolling(N2).quantile(0.2)

            return crossunder(yz0_bzh, me)|(crossunder(yz0_bzh, up)&(talib.MOM(me,N3)<0))|(crossunder(yz0_bzh, dn)&(talib.MOM(me,N3)<0))

        all_params_short_signal['rsi_tp_s_pro'] = {'N1': [10, 150, 5],'N2': [2, 20, 2]}
        def rsi_tp_s_pro(market_df,N1,N2) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_ma = talib.SMA(yz0,N1)
            yz0 = yz0 + yz0_ma.diff(N2)
            return crossunder(yz0, 50)

        all_params_short_signal['rsi_tp_l_pro2'] = {'N1': [10, 150, 5],'N2': [2, 20, 2],'N3': [3, 10, 2],"con":["N1","N2","<"]}
        def rsi_tp_s_pro2(market_df,N1,N2,N3) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz1 = talib.RSI(market_df['close'], timeperiod=N2)

            yz0ma = talib.SMA(market_df['close'], timeperiod=N1)
            yz1ma = talib.SMA(market_df['close'], timeperiod=N2)

            con1 = yz0.diff(N3)<0
            con2 = yz1.diff(N3)<0

            return crossunder(yz0, yz1) & (yz0ma<yz1ma) & (con1 | con2)

    # 追随
    if True:
        all_params_short_signal['n_dn_con'] = {'N1': [2, 4, 1]}
        def n_dn_con(market_df, N1) -> np.ndarray:

            price = market_df['close']

            con = price < price.shift()
            con &= price.shift() < price.shift(N1)


            return con

        all_params_short_signal['n_dn_con_hl'] = {'N1': [2, 4, 1]}
        def n_dn_con_hl(market_df, N1) -> np.ndarray:

            high = market_df['high']
            low = market_df['low']

            con = high <high.shift()
            con &= high.shift() <high.shift(N1)
            con &= low <low.shift()
            con &= low.shift() <low.shift(N1)

            return con


        all_params_short_signal['n_dn_con_pro'] = {'N1': [1, 10, 2],'N2': [1.1, 3.1, 0.5],'con':("N1",'N2',"*")}
        def n_dn_con_pro(market_df, N1, N2) -> np.ndarray:
            price = market_df['close']
            con = price <price.shift(N1)
            con &= price.shift(N1) <price.shift(int(N2))
            return con

        all_params_short_signal['n_dn_con_hl_pro'] = {'N1': [1, 10, 2],'N2': [1.1, 3.1, 0.5],'con':("N1",'N2',"*")}
        def n_dn_con_hl_pro(market_df, N1, N2) -> np.ndarray:

            high = market_df['high']
            low = market_df['low']
            con = high <=high.shift(N1)
            con &= high.shift(N1) <=high.shift(int(N2))
            con &= low <=low.shift(N1)
            con &= low.shift(N1) <=low.shift(int(N2))
            return con


        all_params_short_signal['n_dn_con_pro2'] = {'N1': [1, 10, 2],'N2': [1.1, 3.1, 0.5],'N3': [5, 20, 3],'con':("N1",'N2',"*")}
        def n_dn_con_pro2(market_df, N1, N2,N3) -> np.ndarray:
            price = talib.EMA(market_df['close'],N3)
            con = price < price.shift(N1)
            con &= price.shift(N1) <price.shift(int(N2))
            return con

        all_params_short_signal['n_dn_con_hl_pro2'] = {'N1': [1, 10, 2],'N2': [1.1, 3.1, 0.5],'N3': [5, 20, 3],'con':("N1",'N2',"*")}
        def n_dn_con_hl_pro2(market_df, N1, N2,N3) -> np.ndarray:

            high = talib.MAX(market_df['high'],N3)
            low = talib.MIN(market_df['low'],N3)

            con = high <=high.shift(N1)
            con &= high.shift(N1) <=high.shift(int(N2))
            con &= low <=low.shift(N1)
            con &= low.shift(N1) <=low.shift(int(N2))
            return con

        all_params_short_signal['rsi_tp_trend_s_1'] = {'N1': [10, 150, 5],'N2': [-10, 11, 2],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_s_1(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 < yz0_ma
            con2 = yz0 < N2+50

            yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &(con1 & con2)

        all_params_short_signal['rsi_tp_trend_s_2'] = {'N1': [10, 150, 5],'N2': [100, 301, 50],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_s_2(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_q_max = yz0.rolling(N2).quantile(1-0.95)
            con0 = (talib.MIN(yz0,N1) < yz0_q_max).astype(int) > 0

            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 < yz0_ma
            con2 = yz0 < 50

            yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &con1&con2  &con0

        all_params_short_signal['rsi_tp_trend_s_3'] = {'N1': [10, 150, 5],'N2': [100, 301, 50],'N3': [1, 10, 2],'N4': [5, 9, 2]}
        def rsi_tp_trend_s_3(market_df,N1,N2,N3,N4) -> np.ndarray:
            yz0 = talib.RSI(market_df['close'], timeperiod=N1)
            yz0_q_max = yz0.rolling(N2).quantile(1-0.95)
            con0 = (talib.MIN(yz0,N1) < yz0_q_max).astype(int) > 0
            yz0_ma = talib.SMA(yz0,N1)
            con1 = yz0 > yz0_ma
            con2 = yz0 < 50
            yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int),N4)>=int(N4*0.8)

            return yz_trend &(con1 & con2) &con0



if __name__ == "__main__":

    print(all_params_long_signal.keys())
    print(all_params_short_signal.keys())