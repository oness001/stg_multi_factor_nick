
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
            row[iB] = row[iA] * row[iB]
        else:
            raise ValueError(f"不支持的运算符: {op}（仅支持 '<' '>' '*'）")
        result.append(_round_floats(row))
    return result


def no_filter(market_df: pd.DataFrame, N1: int) -> np.ndarray:
    return np.array([True] * len(market_df))

# 多头趋势过滤
all_params_long_filter = {}
if True:
    all_params_long_filter['ma_trend_long'] = {'N1': [8, 250, 10],'N2': [20, 200, 10],"T3": ["SMA", "EMA"]}
    def ma_trend_long(market_df, N1,N2,T3):
        price = market_df['close']
        ma1 = MA(price, N1, T3)
        con0 = (price-ma1 >0).astype(int)
        con1 = (price.diff(N2)>0).astype(int)
        con2 = (ma1.diff(N2)>0).astype(int)
        con = (con1+con2+con0)
        return con > 1

    all_params_long_filter['rsi_trend_long'] = {'N1': [8, 250, 10],'N2': [20, 100, 10]}
    def rsi_trend_long(market_df, N1, N2):
        price = market_df['close']
        ma1 = talib.RSI(price, N1)
        con0 = (ma1 >50).astype(int)
        con1 = (price.diff(N2)>0).astype(int)
        con2 = (ma1.diff(N2)>0).astype(int)
        con = (con1+con2+con0)
        return con > 1



    all_params_long_filter['cci_trend_long'] = {'N1': [8, 250, 10],'N2': [20, 100, 10]}
    def cci_trend_long(market_df, N1, N2):
        price = market_df['close']
        ma1 = talib.CCI(market_df['high'],market_df['low'],market_df['close'], N1)
        con0 = (ma1 >0).astype(int)
        con1 = (price.diff(N2)>0).astype(int)
        con2 = (ma1.diff(N2)>0).astype(int)
        con = (con1+con2+con0)
        return con > 1


    all_params_long_filter['stgrsi_trend_long'] = {'N1': [8, 250, 10],'N2': [0.05, 0.2, 0.01],'N3': [20, 100, 10], "con": ('N1', "N2", "*")}
    def stgrsi_trend_long(market_df, N1, N2, N3):
        price = market_df['close']
        #timeperiod: 14 fastk_period: 5 fastd_period: 3 fastd_matype: 0
        ma1 = talib.STOCHRSI(market_df['close'], N1 ,N2 ,int(N2+2))
        con0 = (ma1 >50).astype(int)
        con1 = (price.diff(N3)>0).astype(int)
        con2 = (ma1.diff(N3)>0).astype(int)
        con = (con1+con2+con0)
        return con > 1



    all_params_long_filter['multi_ma_trend_long'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.50, 0.5], 'N3': [1.2, 2.0, 0.3], 'N4': [3, 9, 1],"T4": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_ma_trend_long(market_df, N1, N2, N3, N4, T4):
        price = market_df['close']

        ma1 = MA(price, N1, T4)
        ma2 = MA(price, int(N2), T4)
        ma3 = MA(price, int(N3 * N2), T4)

        con1 = (ma1 > ma2).astype(int)
        con2 = (ma1 > ma3).astype(int)
        con3 = (ma2 > ma3).astype(int)
        con4 = (ma1.diff(N1) > 0).astype(int)
        con5 = (ma2.diff(N1) > 0).astype(int)
        con6 = (ma3.diff(N1) > 0).astype(int)
        con7 = (price > ma1).astype(int)
        con8 = (price > ma2).astype(int)
        con9 = (price > ma3).astype(int)

        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8 + con9)

        return con0 > N4

    all_params_long_filter['multi_ma_trend_long0'] = {'N1': [8, 50, 5],'N2': [1.5, 3.0, 0.3],'N3': [1.2, 3.0, 0.3],"N4":[1,8,1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_ma_trend_long0(market_df,N1,N2,N3,N4,T5):
        price = market_df['close']
        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3*N2), T5)

        con0 = (price.diff(N1) > 0).astype(int)
        con1 = (ma1 > ma2).astype(int)
        con2 = (ma1 > ma3).astype(int)
        con3 = (ma2 > ma3).astype(int)
        con4 = (ma1.diff(N1)  > 0).astype(int)
        con5 = (ma2.diff(N1)  > 0).astype(int)
        con6 = (ma3.diff(N1)  > 0).astype(int)
        con0 = (con0+con1+con2+con3+con4+con5+con6)
        return con0 > N4

    all_params_long_filter['multi_macd_trend_long0'] = {'N1': [8, 50, 5],'N2': [1.5, 3.0, 0.3],'N3': [1.2, 3.0, 0.3],"N4":[1,8,2],"N5":[3,11,1],"con":('N1',"N2","*")}
    def multi_macd_trend_long0(market_df,N1,N2,N3,N4,N5):
        price = market_df['close']
        f1,s1,h1 = talib.MACD(price, N1, N2,int(10*N2))
        f2,s2,h2 = talib.MACD(price, int(N2), int(N2*N3),int(10*N2))


        con0 = (price.diff(N4) > 0).astype(int)
        con1 = (f1 > 0).astype(int)
        con2 = (s1 > 0).astype(int)
        con3 = (h1 > 0).astype(int)
        con4 = (f2  > 0).astype(int)
        con5 = (s2  > 0).astype(int)
        con6 = (h2  > 0).astype(int)
        con7 = (f1.diff(N4)  > 0).astype(int)
        con8 = (s1.diff(N4)  > 0).astype(int)
        con9 = (h1.diff(N4)  > 0).astype(int)
        con10 = (f2.diff(N4)  > 0).astype(int)
        con11 = (s2.diff(N4)  > 0).astype(int)
        con12 = (h2.diff(N4)  > 0).astype(int)
        con0 = (con0+con1+con2+con3+con4+con5+con6+con7+con8+con9+con10+con11+con12)

        return con0 > N5

    all_params_long_filter['multi_madiff_trend_long'] = {'N1': [13, 60, 5],'N2': [1.5, 3.0, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_madiff_trend_long(market_df,N1,N2,N3,N4,T5):
        price = market_df['close']

        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3*N2), T5)
        
        ma_diff0 = price-ma1
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3
        
        con1 = (MA(ma_diff0,N1,T5)>0).astype(int)
        con2 = (MA(ma_diff1,N1,T5)>0).astype(int)
        con3 = (MA(ma_diff2,N1,T5)>0).astype(int)
        con4 = (MA(ma_diff3,N1,T5)>0).astype(int)
        con5 = (ma_diff0 > MA(ma_diff0,N1,T5)).astype(int)
        con6 = (ma_diff1 > MA(ma_diff1,N1,T5)).astype(int)
        con7 = (ma_diff2 > MA(ma_diff2,N1,T5)).astype(int)
        con8 = (ma_diff3 > MA(ma_diff3,N1,T5)).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0

    all_params_long_filter['multi_madiff_trend_long2'] = {'N1': [13, 60, 5],'N2': [1.5, 3.0, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_madiff_trend_long2(market_df,N1,N2,N3,N4,T5):
        price = market_df['close']

        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3*N2), T5)

        ma_diff0 = price-ma1
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3

        con1 = (MA(ma_diff0,N1,T5)>0).astype(int)
        con2 = (MA(ma_diff1,N1,T5)>0).astype(int)
        con3 = (MA(ma_diff2,N1,T5)>0).astype(int)
        con4 = (MA(ma_diff3,N1,T5)>0).astype(int)
        con5 = (MA(ma_diff0,N1,T5).diff(N1)>0).astype(int)
        con6 = (MA(ma_diff1,N1,T5).diff(N1)>0).astype(int)
        con7 = (MA(ma_diff2,N1,T5).diff(N1)>0).astype(int)
        con8 = (MA(ma_diff3,N1,T5).diff(N1)>0).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0


    all_params_long_filter['multi_cci_trend_long'] = {'N1': [13, 60, 5],'N2': [1.5, 3, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_cci_trend_long(market_df,N1,N2,N3,N4,T5):

        ma1 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], N1)
        ma2 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], int(N2))
        ma3 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], int(N3*N2))
        ma_diff0 = ma1
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3
        con1 = (ma_diff0>0).astype(int)
        con2 = (ma_diff1>0).astype(int)
        con3 = (ma_diff2>0).astype(int)
        con4 = (ma_diff3>0).astype(int)
        con5 = (ma_diff0 > MA(ma_diff0, N1, T5)).astype(int)
        con6 = (ma_diff1 > MA(ma_diff1, N1, T5)).astype(int)
        con7 = (ma_diff2 > MA(ma_diff2, N1, T5)).astype(int)
        con8 = (ma_diff3 > MA(ma_diff3, N1, T5)).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0


    all_params_long_filter['multi_cci_trend_long2'] = {'N1': [13, 60, 5],'N2': [1.5, 3, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_cci_trend_long2(market_df,N1,N2,N3,N4,T5):

        ma1 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], N1)
        ma2 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], int(N2))
        ma3 = talib.CCI( market_df['high'], market_df['low'],market_df['close'], int(N3*N2))

        ma_diff0 = ma1
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3

        con1 = (ma_diff0>0).astype(int)
        con2 = (ma_diff1>0).astype(int)
        con3 = (ma_diff2>0).astype(int)
        con4 = (ma_diff3>0).astype(int)
        con5 = (MA(ma_diff0,N1,T5).diff(N1)>0).astype(int)
        con6 = (MA(ma_diff1,N1,T5).diff(N1)>0).astype(int)
        con7 = (MA(ma_diff2,N1,T5).diff(N1)>0).astype(int)
        con8 = (MA(ma_diff3,N1,T5).diff(N1)>0).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0

    all_params_long_filter['multi_rsi_trend_long'] = {'N1': [13, 60, 5],'N2': [1.5, 3, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_rsi_trend_long(market_df,N1,N2,N3,N4,T5):

        ma1 = talib.RSI( market_df['close'], N1)
        ma2 = talib.RSI( market_df['close'], int(N2))
        ma3 = talib.RSI( market_df['close'], int(N3*N2))

        ma_diff0 = ma1-50
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3

        con1 = (ma_diff0>0).astype(int)
        con2 = (ma_diff1>0).astype(int)
        con3 = (ma_diff2>0).astype(int)
        con4 = (ma_diff3>0).astype(int)
        con5 = (ma_diff0 > MA(ma_diff0, N1, T5)).astype(int)
        con6 = (ma_diff1 > MA(ma_diff1, N1, T5)).astype(int)
        con7 = (ma_diff2 > MA(ma_diff2, N1, T5)).astype(int)
        con8 = (ma_diff3 > MA(ma_diff3, N1, T5)).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0


    all_params_long_filter['multi_rsi_trend_long2'] = {'N1': [13, 50, 5],'N2': [1.5, 3, 0.5],'N3': [1.5, 2.0, 0.5],'N4': [3, 7, 1],"T5":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_rsi_trend_long2(market_df,N1,N2,N3,N4,T5):

        ma1 = talib.RSI( market_df['close'], N1)
        ma2 = talib.RSI( market_df['close'], int(N2))
        ma3 = talib.RSI( market_df['close'], int(N3*N2))

        ma_diff0 = ma1-50
        ma_diff1 = ma1-ma2
        ma_diff2 = ma2-ma3
        ma_diff3 = ma1-ma3

        con1 = (ma_diff0>0).astype(int)
        con2 = (ma_diff1>0).astype(int)
        con3 = (ma_diff2>0).astype(int)
        con4 = (ma_diff3>0).astype(int)
        con5 = (MA(ma_diff0,N1,T5).diff(N1)>0).astype(int)
        con6 = (MA(ma_diff1,N1,T5).diff(N1)>0).astype(int)
        con7 = (MA(ma_diff2,N1,T5).diff(N1)>0).astype(int)
        con8 = (MA(ma_diff3,N1,T5).diff(N1)>0).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6+con7+con8)>N4
        return con0

# 空头趋势过滤
all_params_short_filter = {}
if True:
    all_params_short_filter['ma_trend_short'] = {'N1': [8, 250, 10], 'N2': [20, 200, 10], "T3": ["SMA", "EMA"]}
    def ma_trend_short(market_df, N1, N2, T3):
        price = market_df['close']
        ma1 = MA(price, N1, T3)
        con0 = (price - ma1 < 0).astype(int)
        con1 = (price.diff(N2) < 0).astype(int)
        con2 = (ma1.diff(N2) < 0).astype(int)
        con = (con1 + con2 + con0)
        return con > 1


    all_params_short_filter['rsi_trend_short'] = {'N1': [8, 250, 10], 'N2': [20, 100, 10]}
    def rsi_trend_short(market_df, N1, N2):
        price = market_df['close']
        ma1 = talib.RSI(price, N1)
        con0 = (ma1 < 50).astype(int)
        con1 = (price.diff(N2) < 0).astype(int)
        con2 = (ma1.diff(N2) < 0).astype(int)
        con = (con1 + con2 + con0)
        return con > 1


    all_params_short_filter['cci_trend_short'] = {'N1': [8, 250, 10], 'N2': [20, 100, 10]}
    def cci_trend_short(market_df, N1, N2):
        price = market_df['close']
        ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
        con0 = (ma1 < 0).astype(int)
        con1 = (price.diff(N2) < 0).astype(int)
        con2 = (ma1.diff(N2) < 0).astype(int)
        con = (con1 + con2 + con0)
        return con > 1


    all_params_short_filter['stgrsi_trend_short'] = {'N1': [8, 250, 10], 'N2': [0.05, 0.2, 0.01], 'N3': [20, 100, 10], "con": ('N1', "N2", "*")}
    def stgrsi_trend_short(market_df, N1, N2, N3):
        price = market_df['close']
        ma1 = talib.STOCHRSI(market_df['close'], N1, N2, int(N2 + 2))
        con0 = (ma1 < 50).astype(int)
        con1 = (price.diff(N3) < 0).astype(int)
        con2 = (ma1.diff(N3) < 0).astype(int)
        con = (con1 + con2 + con0)
        return con > 1

    all_params_short_filter['multi_ma_trend_short'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.50, 0.5], 'N3': [1.2, 2.0, 0.3],'N4': [3,9,1],"T4": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_ma_trend_short(market_df, N1, N2, N3,N4, T4):
        price = market_df['close']

        ma1 = MA(price, N1, T4)
        ma2 = MA(price, int(N2), T4)
        ma3 = MA(price, int(N3 * N2), T4)


        con1 = (ma1 < ma2).astype(int)
        con2 = (ma1 < ma3).astype(int)
        con3 = (ma2 < ma3).astype(int)
        con4 = (ma1.diff(N1) < 0).astype(int)
        con5 = (ma2.diff(N1) < 0).astype(int)
        con6 = (ma3.diff(N1) < 0).astype(int)
        con7 = (price<ma1).astype(int)
        con8 = (price<ma2).astype(int)
        con9 = (price<ma3).astype(int)

        con0 = (con1 + con2 + con3 + con4 + con5 + con6+con7+con8+con9)

        return con0 > N4

    all_params_short_filter['multi_ma_trend_short0'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.0, 0.3], 'N3': [1.2, 3.0, 0.3], "N4": [1, 8, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_ma_trend_short0(market_df, N1, N2, N3, N4, T5):
        price = market_df['close']
        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3 * N2), T5)

        con0 = (price.diff(N1) < 0).astype(int)
        con1 = (ma1 < ma2).astype(int)
        con2 = (ma1 < ma3).astype(int)
        con3 = (ma2 < ma3).astype(int)
        con4 = (ma1.diff(N1) < 0).astype(int)
        con5 = (ma2.diff(N1) < 0).astype(int)
        con6 = (ma3.diff(N1) < 0).astype(int)
        con0 = (con0 + con1 + con2 + con3 + con4 + con5 + con6)

        return con0 > N4

    all_params_short_filter['multi_macd_trend_short0'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.0, 0.3], 'N3': [1.2, 3.0, 0.3], "N4": [1, 8, 2], "N5": [3, 11, 1], "con": ('N1', "N2", "*")}
    def multi_macd_trend_short0(market_df, N1, N2, N3, N4, N5):
        price = market_df['close']
        f1, s1, h1 = talib.MACD(price, N1, N2, int(10*N2))
        f2, s2, h2 = talib.MACD(price, int(N2), int(N2 * N3),int(10*N2))

        con0 = (price.diff(N4) > 0).astype(int)
        con1 = (f1 < 0).astype(int)
        con2 = (s1 < 0).astype(int)
        con3 = (h1 < 0).astype(int)
        con4 = (f2 < 0).astype(int)
        con5 = (s2 < 0).astype(int)
        con6 = (h2 < 0).astype(int)
        con7 = (f1.diff(N4) < 0).astype(int)
        con8 = (s1.diff(N4) < 0).astype(int)
        con9 = (h1.diff(N4) < 0).astype(int)
        con10 = (f2.diff(N4) < 0).astype(int)
        con11 = (s2.diff(N4) < 0).astype(int)
        con12 = (h2.diff(N4) < 0).astype(int)
        con0 = (con0 + con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8 + con9 + con10 + con11 + con12)

        return con0 > N5

    all_params_short_filter['multi_madiff_trend_short'] = {'N1': [8, 60, 5], 'N2': [1.5, 3.50, 0.5],
                                                         'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T4": ["SMA", "EMA"],
                                                         "con": ('N1', "N2", "*")}
    def multi_madiff_trend_short(market_df, N1, N2, N3, N4, T5):
        price = market_df['close']

        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3 * N2), T5)

        ma_diff0 = price - ma1
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (MA(ma_diff0, N1, T5) < 0).astype(int)
        con2 = (MA(ma_diff1, N1, T5) < 0).astype(int)
        con3 = (MA(ma_diff2, N1, T5) < 0).astype(int)
        con4 = (MA(ma_diff3, N1, T5) < 0).astype(int)
        con5 = (ma_diff0 < MA(ma_diff0, N1, T5)).astype(int)
        con6 = (ma_diff1 < MA(ma_diff1, N1, T5)).astype(int)
        con7 = (ma_diff2 < MA(ma_diff2, N1, T5)).astype(int)
        con8 = (ma_diff3 < MA(ma_diff3, N1, T5)).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


    all_params_short_filter['multi_madiff_trend_short2'] = {'N1': [8, 60, 5], 'N2': [1.5, 3.0, 0.5],
                                                          'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T4": ["SMA", "EMA"],
                                                          "con": ('N1', "N2", "*")}
    def multi_madiff_trend_short2(market_df, N1, N2, N3, N4, T5):
        price = market_df['close']

        ma1 = MA(price, N1, T5)
        ma2 = MA(price, int(N2), T5)
        ma3 = MA(price, int(N3 * N2), T5)

        ma_diff0 = price - ma1
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (MA(ma_diff0, N1, T5) < 0).astype(int)
        con2 = (MA(ma_diff1, N1, T5) < 0).astype(int)
        con3 = (MA(ma_diff2, N1, T5) < 0).astype(int)
        con4 = (MA(ma_diff3, N1, T5) < 0).astype(int)
        con5 = (MA(ma_diff0, N1, T5).diff(N1) < 0).astype(int)
        con6 = (MA(ma_diff1, N1, T5).diff(N1) < 0).astype(int)
        con7 = (MA(ma_diff2, N1, T5).diff(N1) < 0).astype(int)
        con8 = (MA(ma_diff3, N1, T5).diff(N1) < 0).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


    all_params_short_filter['multi_cci_trend_short'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                      'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_cci_trend_short(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
        ma2 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N2))
        ma3 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N3 * N2))

        ma_diff0 = ma1
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (ma_diff0 < 0).astype(int)
        con2 = (ma_diff1 < 0).astype(int)
        con3 = (ma_diff2 < 0).astype(int)
        con4 = (ma_diff3 < 0).astype(int)
        con5 = (ma_diff0 < MA(ma_diff0, N1, T5)).astype(int)
        con6 = (ma_diff1 < MA(ma_diff1, N1, T5)).astype(int)
        con7 = (ma_diff2 < MA(ma_diff2, N1, T5)).astype(int)
        con8 = (ma_diff3 < MA(ma_diff3, N1, T5)).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


    all_params_short_filter['multi_cci_trend_short2'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                       'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_cci_trend_short2(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
        ma2 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N2))
        ma3 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N3 * N2))

        ma_diff0 = ma1
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (ma_diff0 < 0).astype(int)
        con2 = (ma_diff1 < 0).astype(int)
        con3 = (ma_diff2 < 0).astype(int)
        con4 = (ma_diff3 < 0).astype(int)
        con5 = (MA(ma_diff0, N1, T5).diff(N1) < 0).astype(int)
        con6 = (MA(ma_diff1, N1, T5).diff(N1) < 0).astype(int)
        con7 = (MA(ma_diff2, N1, T5).diff(N1) < 0).astype(int)
        con8 = (MA(ma_diff3, N1, T5).diff(N1) < 0).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


    all_params_short_filter['multi_rsi_trend_short'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                      'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_rsi_trend_short(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.RSI(market_df['close'], N1)
        ma2 = talib.RSI(market_df['close'], int(N2))
        ma3 = talib.RSI(market_df['close'], int(N3 * N2))

        ma_diff0 = ma1-50
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (ma_diff0 < 0).astype(int)
        con2 = (ma_diff1 < 0).astype(int)
        con3 = (ma_diff2 < 0).astype(int)
        con4 = (ma_diff3 < 0).astype(int)
        con5 = (ma_diff0 < MA(ma_diff0, N1, T5)).astype(int)
        con6 = (ma_diff1 < MA(ma_diff1, N1, T5)).astype(int)
        con7 = (ma_diff2 < MA(ma_diff2, N1, T5)).astype(int)
        con8 = (ma_diff3 < MA(ma_diff3, N1, T5)).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


    all_params_short_filter['multi_rsi_trend_short2'] = {'N1': [13, 50, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                       'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_rsi_trend_short2(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.RSI(market_df['close'], N1)
        ma2 = talib.RSI(market_df['close'], int(N2))
        ma3 = talib.RSI(market_df['close'], int(N3 * N2))

        ma_diff0 = ma1-50
        ma_diff1 = ma1 - ma2
        ma_diff2 = ma2 - ma3
        ma_diff3 = ma1 - ma3

        con1 = (ma_diff0 < 0).astype(int)
        con2 = (ma_diff1 < 0).astype(int)
        con3 = (ma_diff2 < 0).astype(int)
        con4 = (ma_diff3 < 0).astype(int)
        con5 = (MA(ma_diff0, N1, T5).diff(N1) < 0).astype(int)
        con6 = (MA(ma_diff1, N1, T5).diff(N1) < 0).astype(int)
        con7 = (MA(ma_diff2, N1, T5).diff(N1) < 0).astype(int)
        con8 = (MA(ma_diff3, N1, T5).diff(N1) < 0).astype(int)
        con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
        return con0


if __name__ == "__main__":
    print(all_params_long_filter.keys())
    print(all_params_short_filter.keys())
