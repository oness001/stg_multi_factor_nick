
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

def find_confirmed_swing_points(series: np.ndarray, lookback: int = 5, order: str = 'min') -> np.ndarray:
    """已确认的双侧极值点"""
    n = len(series)
    is_extreme = np.zeros(n, dtype=bool)
    
    for i in range(lookback, n-lookback):
        left_part = series[i-lookback: i]
        right_part = series[i+1: i+lookback+1]
        if order == 'min':  # 局部最低点
            if np.all(left_part >= series[i]) and np.all(right_part > series[i]):
                is_extreme[i] = True
        else:  # 局部最高点 order == 'max'
            if np.all(left_part <= series[i]) and np.all(right_part < series[i]):
                is_extreme[i] = True
    return is_extreme

def find_tentative_swing_points(series: np.ndarray, lookback: int = 5, order: str = 'min') -> np.ndarray:
    """潜在的单側尾部极值点"""
    n = len(series)
    is_extreme = np.zeros(n, dtype=bool)
    
    for i in range(lookback*2, n):
        left_part = series[i-lookback: i]  # 这里仅用到左侧数据（无未来数据），但需要使用 lookback 右侧窗口
        if order == 'min':  # 局部最低点
            if np.all(left_part >= series[i]):
                is_extreme[i] = True
        else:  # 局部最高点 order == 'max'
            if np.all(left_part <= series[i]):
                is_extreme[i] = True
    return is_extreme

def detect_bullish_divergence(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 5
) -> np.ndarray:
    """
    检测底背离
    1=普通底背离, -1=隐藏底背离, 0=无信号
    """
    n = len(price)
    divergence = np.zeros(n, dtype=np.int8)
    
    # 寻找波谷（低点）
    price_swings_confirmed = find_confirmed_swing_points(price, lookback, 'min')
    ind_swings_confirmed = find_confirmed_swing_points(indicator, lookback, 'min')
    price_swings_tentative = find_tentative_swing_points(price, lookback, 'min')
    ind_swings_tentative = find_tentative_swing_points(indicator, lookback, 'min')

    psc_idx = np.where(price_swings_confirmed)[0]
    isc_idx = np.where(ind_swings_confirmed)[0]

    signal_countdown = 0  # 用于持续背离的窗口计数
    for i in range(lookback*2, n):

        if not (price_swings_tentative[i] or ind_swings_tentative[i]):  # 只在出现 tentative 时检查新信号
            continue

        # 获取历史已确认低点索引（i-lookback 之前为已确认的波谷）
        valid_psc_idx = psc_idx[psc_idx <= i-lookback]
        valid_isc_idx = isc_idx[isc_idx <= i-lookback]

        if len(valid_psc_idx) < 1 or len(valid_isc_idx) < 1:
            continue

        last_price_swing = price[i]
        prev_price_swing = min(price[valid_psc_idx[-1]], price[valid_isc_idx[-1]])  # 前一个波谷价格
        last_ind_swing = indicator[i]
        prev_ind_swing = min(indicator[valid_psc_idx[-1]], indicator[valid_isc_idx[-1]])  # 前一个波谷指标值

        if last_price_swing < prev_price_swing and last_ind_swing > prev_ind_swing:  # 底背离（看涨）
            divergence[i] = 1
            signal_countdown = lookback
        elif last_price_swing > prev_price_swing and last_ind_swing < prev_ind_swing:  # 隐形底背离（看跌）
            divergence[i] = -1
            signal_countdown = lookback
        elif signal_countdown > 0:  # 信号持续
            divergence[i] = divergence[i-1]
            signal_countdown -= 1

    return divergence

def detect_bearish_divergence(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 5
) -> np.ndarray:
    """
    检测顶背离（看跌背离）
    -1=普通顶背离, 1=隐藏顶背离, 0=无信号
    """
    n = len(price)
    divergence = np.zeros(n, dtype=np.int8)
    
    # 寻找波峰（高点）
    price_swings_confirmed = find_confirmed_swing_points(price, lookback, 'max')
    ind_swings_confirmed = find_confirmed_swing_points(indicator, lookback, 'max')
    price_swings_tentative = find_tentative_swing_points(price, lookback, 'max')
    ind_swings_tentative = find_tentative_swing_points(indicator, lookback, 'max')

    psc_idx = np.where(price_swings_confirmed)[0]
    isc_idx = np.where(ind_swings_confirmed)[0]

    signal_countdown = 0  # 用于持续背离的窗口计数
    for i in range(lookback*2, n):

        if not (price_swings_tentative[i] or ind_swings_tentative[i]):  # 只在出现 tentative 时检查新信号
            continue

        # 获取历史已确认低点索引（i-lookback 之前为已确认的波峰）
        valid_psc_idx = psc_idx[psc_idx <= i-lookback]
        valid_isc_idx = isc_idx[isc_idx <= i-lookback]

        if len(valid_psc_idx) < 1 or len(valid_isc_idx) < 1:
            continue

        last_price_swing = price[i]
        prev_price_swing = max(price[valid_psc_idx[-1]], price[valid_isc_idx[-1]])  # 前一个波峰价格
        last_ind_swing = indicator[i]
        prev_ind_swing = max(indicator[valid_psc_idx[-1]], indicator[valid_isc_idx[-1]])  # 前一个波峰指标值

        if last_price_swing > prev_price_swing and last_ind_swing < prev_ind_swing:  # 顶背离（看跌）
            divergence[i] = -1
            signal_countdown = lookback
        elif last_price_swing < prev_price_swing and last_ind_swing > prev_ind_swing:  # 隐形顶背离（看涨）
            divergence[i] = 1
            signal_countdown = lookback
        elif signal_countdown > 0:  # 信号持续
            divergence[i] = divergence[i-1]
            signal_countdown -= 1

    return divergence

"""过滤条件函数"""
def no_filter(market_df: pd.DataFrame, N1: int) -> np.ndarray:
    return np.array([True] * len(market_df))

# 多头趋势过滤
all_params_long_filter = {}
if True:
    
    all_params_long_filter['multi_ma_trend_long'] = {'N1': [8, 50, 5],'N2': [1.5, 3.50, 0.5],'N3': [1.5, 2.0, 0.3],"T4":["SMA","EMA"],"con":('N1',"N2","*")}
    def multi_ma_trend_long(market_df,N1,N2,N3,T4):
        price = market_df['close']

        ma1 = MA(price, N1, T4)
        ma2 = MA(price, int(N2), T4)
        ma3 = MA(price, int(N3*N2), T4)
        con1 = (ma1 > ma2).astype(int)
        con2 = (ma1 > ma3).astype(int)
        con3 = (ma2 > ma3).astype(int)
        con4 = (ma1.diff(N1)  > 0).astype(int)
        con5 = (ma2.diff(N1)  > 0).astype(int)
        con6 = (ma3.diff(N1)  > 0).astype(int)
        con0 = (con1+con2+con3+con4+con5+con6)

        return con0 > 4
    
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

        ma_diff0 = ma1-50>0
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

        ma_diff0 = ma1-50>0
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





    all_params_long_filter['maatr_long'] = {'N1': [10, 200, 5],'N2': [10, 200, 5],"con":('N1',"N2","<")}
    def maatr_long(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr/atr2
        low0 = talib.MIN(price, timeperiod=N1)
        ma = talib.SMA(low0-atr*r,N2)
        return price > ma

    all_params_long_filter['maatr_long_pro'] = {'N1': [10, 200, 5],'N2': [10, 200, 5],"con":('N1',"N2","<")}
    def maatr_long_pro(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr/atr2
        low0 = talib.MIN(price, timeperiod=N1)
        ma = talib.SMA(low0-atr*r,N2)
        max0 = talib.MAX(ma,N2)
        return price > max0

    all_params_long_filter['maatr_long_pro2'] = {'N1': [10, 200, 5],'N2': [10, 200, 5],"con":('N1',"N2","<")}
    def maatr_long_pro2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr/atr2
        low0 = talib.MIN(price, timeperiod=N1)
        ma = talib.SMA(low0-atr*r,N2)
        min0 = talib.MIN(ma,N2)
        return price > min0

    all_params_long_filter['roc_higher0'] = {'N1': [10, 200, 5]}
    def roc_higher0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return roc > 0

    all_params_long_filter['aroon_diff_higher0'] = {'N1': [10, 200, 5]}
    def aroon_diff_higher0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        """AROON 指标通过最高价/最低价的时间距离当前的时间来判断趋势方向，差值大于0表示多头趋势，差值小于0表示空头趋势"""
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return aroon_diff > 0

    all_params_long_filter['price_higher_sma'] = {'N1': [10, 200, 5]}
    def price_higher_sma(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return price > price_ma

    all_params_long_filter['price_higher_sma_and_increase'] = {'N1': [10, 200, 5]}
    def price_higher_sma_and_increase(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return (price > price_ma) & increase(price_ma, N1)

    all_params_long_filter['price_higher_sma_or_increase'] = {'N1': [10, 200, 5]}
    def price_higher_sma_or_increase(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return (price > price_ma) | increase(price_ma, N1)

    all_params_long_filter['price_higher_ema'] = {'N1': [10, 200, 5]}
    def price_higher_ema(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.EMA(price, N1)
        return price > price_ma

    all_params_long_filter['sma_fast_higher_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        return fast_ma > slow_ma

    all_params_long_filter['sma_fast_higher_slow_and_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_higher_slow_and_increase(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) & increase(macd_line, N1)

    all_params_long_filter['sma_fast_higher_slow_or_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_higher_slow_or_increase(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) | increase(macd_line, N1)

    all_params_long_filter['ema_fast_higher_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        return fast_ma > slow_ma

    all_params_long_filter['ema_fast_higher_slow_and_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_higher_slow_and_increase(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) & increase(macd_line, N1)

    all_params_long_filter['ema_fast_higher_slow_or_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_higher_slow_or_increase(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) | increase(macd_line, N1)

    all_params_long_filter['smacd_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=9)
        return increase(macd_line, N1)

    all_params_long_filter['emacd_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=9)
        return increase(macd_line, N1)

    all_params_long_filter['smacd_histogram_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_histogram_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return increase(histogram, N1)

    all_params_long_filter['smacd_higher_signal'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return histogram > 0

    all_params_long_filter['smacd_higher_signal_and_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram > 0) & increase(histogram, N1)

    all_params_long_filter['smacd_higher_signal_or_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram > 0) | increase(histogram, N1)

    all_params_long_filter['emacd_histogram_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_histogram_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return increase(histogram, N1)

    all_params_long_filter['emacd_higher_signal'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return histogram > 0

    all_params_long_filter['emacd_higher_signal_and_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram > 0) & increase(histogram, N1)

    all_params_long_filter['emacd_higher_signal_or_increase'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram > 0) | increase(histogram, N1)

    all_params_long_filter['trix_higher0'] = {'N1': [10, 200, 5]}
    def trix_higher0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return trix > 0

    all_params_long_filter['trix_increase'] = {'N1': [10, 200, 5]}
    def trix_increase(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return increase(trix, N1)

    all_params_long_filter['trix_higher_signal'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return trix > signal_line

    all_params_long_filter['trix_higher_signal_and_increase'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return (trix > signal_line) & increase(trix, N1)

    all_params_long_filter['trix_higher_signal_or_increase'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return (trix > signal_line) | increase(trix, N1)

    all_params_long_filter['adx_plus_higher_minus'] = {'N1': [10, 200, 5]}
    def adx_plus_higher_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return plus_di > minus_di

    all_params_long_filter['tsi_higher_signal'] = {'N1': [10, 100, 5], 'N2': [5, 70, 10], 'N3': [10, 80, 5], 'T4': ["EMA", "SMA"]}
    def tsi_higher_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return tsi > signal_line

    all_params_long_filter['rsi_fast_higher_slow'] = {'N1': [8, 80, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=int(N2))
        return fast_rsi > slow_rsi

    all_params_long_filter['supertrend_long_period'] = {'N1': [10, 200, 5], 'N2': [2.0, 5.0, 0.3]}
    def supertrend_long_period(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        return trend == 1

    all_params_long_filter['ma_atr_long_period'] = {'N1': [10, 200, 5], 'N2': [10, 100, 5], 'N3': [1.0, 3.0, 0.2]}
    def ma_atr_long_period(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        return direction == 1

    all_params_long_filter['stoch_k_higher_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 20, 3]}
    def stoch_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowk > slowd

    all_params_long_filter['kdj_k_higher_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 20, 3]}
    def kdj_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return k > d

    all_params_long_filter['smi_k_higher_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'T4': ["EMA", "SMA"]}
    def smi_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T4)
        return smi > slowd

    all_params_long_filter['rvi_higher_signal'] = {'N1': [8, 100, 5], 'N2': [3, 80, 3], 'T3': ["EMA", "SMA"]}
    def rvi_higher_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return rvi > signal_line

    all_params_long_filter['rsi_bullish_divergence'] = {'N1': [10, 155, 5]}
    def rsi_bullish_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        """RSI底背离"""
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return detect_bullish_divergence(price, rsi, lookback=N1) == 1

    all_params_long_filter['rsi_bearish_divergence'] = {'N1': [10, 155, 5]}
    def rsi_bearish_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        """RSI顶背离"""
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return detect_bearish_divergence(price, rsi, lookback=N1) == 1

    all_params_long_filter['rsi_divergence'] = {'N1': [10, 155, 5]}
    def rsi_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        """RSI背离"""
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return (detect_bullish_divergence(price, rsi, lookback=N1) == 1) | (detect_bearish_divergence(price, rsi, lookback=N1) == 1)

    all_params_long_filter['macd_bullish_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_bullish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD底背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return detect_bullish_divergence(price, macd_line, lookback=N1) == 1

    all_params_long_filter['macd_bearish_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_bearish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD顶背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return detect_bearish_divergence(price, macd_line, lookback=N1) == 1

    all_params_long_filter['macd_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (detect_bullish_divergence(price, macd_line, lookback=N1) == 1) | (detect_bearish_divergence(price, macd_line, lookback=N1) == 1)

    all_params_long_filter['macd_histogram_bullish_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bullish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD底背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return detect_bullish_divergence(price, histogram, lookback=N1) == 1

    all_params_long_filter['macd_histogram_bearish_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bearish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD顶背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return detect_bearish_divergence(price, histogram, lookback=N1) == 1

    all_params_long_filter['macd_histogram_divergence'] = {'N1': [10, 105, 5], 'N2': [1.30, 3.5, 0.3], 'N3': [8, 35, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        """MACD背离"""
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (detect_bullish_divergence(price, histogram, lookback=N1) == 1) | (detect_bearish_divergence(price, histogram, lookback=N1) == 1)

    all_params_long_filter['ema_slope_bullish_divergence'] = {'N1': [10, 205, 10]}
    def ema_slope_bullish_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma_slope = EMA_SLOPE(price, timeperiod=N1)
        divergence_period = round(N1 / 2)
        return detect_bullish_divergence(price, ma_slope, lookback=divergence_period) == 1

    all_params_long_filter['ema_slope_bearish_divergence'] = {'N1': [10, 205, 10]}
    def ema_slope_bearish_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma_slope = EMA_SLOPE(price, timeperiod=N1)
        divergence_period = round(N1 / 2)
        return detect_bearish_divergence(price, ma_slope, lookback=divergence_period) == 1

    all_params_long_filter['ema_slope_divergence'] = {'N1': [10, 205, 10]}
    def ema_slope_divergence(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma_slope = EMA_SLOPE(price, timeperiod=N1)
        divergence_period = round(N1 / 2)
        return (detect_bullish_divergence(price, ma_slope, lookback=divergence_period) == 1) | (detect_bearish_divergence(price, ma_slope, lookback=divergence_period) == 1)


# 空头趋势过滤
all_params_short_filter = {}
if True:
    all_params_long_filter['multi_ma_trend_short'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.50, 0.5], 'N3': [1.5, 2.0, 0.3],
                                            "T4": ["SMA", "EMA"], "con": ('N1', "N2", "*")}

    def multi_ma_trend_short(market_df, N1, N2, N3, T4):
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
        con0 = (con1 + con2 + con3 + con4 + con5 + con6)

        return con0 > 4


    all_params_long_filter['multi_madiff_trend_short'] = {'N1': [8, 60, 5], 'N2': [1.5, 3.50, 0.5],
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


    all_params_long_filter['multi_madiff_trend_short2'] = {'N1': [8, 60, 5], 'N2': [1.5, 3.0, 0.5],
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


    all_params_long_filter['multi_cci_trend_short'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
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


    all_params_long_filter['multi_cci_trend_short2'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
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


    all_params_long_filter['multi_rsi_trend_short'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                      'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_rsi_trend_short(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.RSI(market_df['close'], N1)
        ma2 = talib.RSI(market_df['close'], int(N2))
        ma3 = talib.RSI(market_df['close'], int(N3 * N2))

        ma_diff0 = ma1-50 < 0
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


    all_params_long_filter['multi_rsi_trend_short2'] = {'N1': [13, 50, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5],
                                                       'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}
    def multi_rsi_trend_short2(market_df, N1, N2, N3, N4, T5):
        ma1 = talib.RSI(market_df['close'], N1)
        ma2 = talib.RSI(market_df['close'], int(N2))
        ma3 = talib.RSI(market_df['close'], int(N3 * N2))

        ma_diff0 = ma1-50 < 0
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


    all_params_short_filter['maatr_short'] = {'N1': [10, 200, 5], 'N2': [10, 200, 5], "con": ('N1', "N2", "<")}
    def maatr_short(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr / atr2
        high0 = talib.MAX(price, timeperiod=N1)
        ma = talib.SMA(high0 + atr * r, N2)
        return price < ma

    all_params_short_filter['maatr_short_pro'] = {'N1': [10, 200, 5], 'N2': [10, 200, 5], "con": ('N1', "N2", "<")}
    def maatr_short_pro(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr / atr2
        high0 = talib.MAX(price, timeperiod=N1)
        ma = talib.SMA(high0 + atr * r, N2)
        min0 = talib.MIN(ma, N2)
        return price < min0

    all_params_short_filter['maatr_short_pro2'] = {'N1': [10, 200, 5], 'N2': [10, 200, 5], "con": ('N1', "N2", "<")}
    def maatr_short_pro2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        atr = talib.ATR(price,price,price, timeperiod=N1)
        atr2 = talib.ATR(price,price,price, timeperiod=N2)
        r = atr / atr2
        high0 = talib.MAX(price, timeperiod=N1)
        ma = talib.SMA(high0 + atr * r, N2)
        max0 = talib.MAX(ma, N2)
        return price < max0


    all_params_short_filter['roc_lower0'] = {'N1': [10, 200, 5]}
    def roc_lower0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return roc <= 0

    all_params_short_filter['aroon_diff_lower0'] = {'N1': [10, 200, 5]}
    def aroon_diff_lower0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return aroon_diff <= 0

    all_params_short_filter['price_lower_sma'] = {'N1': [10, 200, 5]}
    def price_lower_sma(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return price <= price_ma

    all_params_short_filter['price_lower_sma_and_decrease'] = {'N1': [10, 200, 5]}
    def price_lower_sma_and_decrease(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return (price <= price_ma) & decrease(price_ma, N1)

    all_params_short_filter['price_lower_sma_or_decrease'] = {'N1': [10, 200, 5]}
    def price_lower_sma_or_decrease(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.SMA(price, N1)
        return (price <= price_ma) | decrease(price_ma, N1)

    all_params_short_filter['price_lower_ema'] = {'N1': [10, 200, 5]}
    def price_lower_ema(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        price_ma = talib.EMA(price, N1)
        return price <= price_ma

    all_params_short_filter['sma_fast_lower_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        return fast_ma <= slow_ma

    all_params_short_filter['sma_fast_lower_slow_and_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_lower_slow_and_decrease(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) & decrease(macd_line, N1)

    all_params_short_filter['sma_fast_lower_slow_or_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def sma_fast_lower_slow_or_decrease(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.SMA(price, N1)
        slow_ma = talib.SMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) | decrease(macd_line, N1)

    all_params_short_filter['ema_fast_lower_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        return fast_ma <= slow_ma

    all_params_short_filter['ema_fast_lower_slow_and_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_lower_slow_and_decrease(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) & decrease(macd_line, N1)

    all_params_short_filter['ema_fast_lower_slow_or_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def ema_fast_lower_slow_or_decrease(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_ma = talib.EMA(price, N1)
        slow_ma = talib.EMA(price, int(N2))
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) | decrease(macd_line, N1)

    all_params_short_filter['smacd_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=9)
        return decrease(macd_line, N1)

    all_params_short_filter['emacd_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=9)
        return decrease(macd_line, N1)

    all_params_short_filter['smacd_histogram_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_histogram_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return decrease(histogram, N1)

    all_params_short_filter['smacd_lower_signal'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return histogram <= 0

    all_params_short_filter['smacd_lower_signal_and_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal_and_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram <= 0) & decrease(histogram, N1)

    all_params_short_filter['smacd_lower_signal_or_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal_or_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram <= 0) | decrease(histogram, N1)

    all_params_short_filter['emacd_histogram_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_histogram_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return decrease(histogram, N1)

    all_params_short_filter['emacd_lower_signal'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return histogram <= 0

    all_params_short_filter['emacd_lower_signal_and_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal_and_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram <= 0) & decrease(histogram, N1)

    all_params_short_filter['emacd_lower_signal_or_decrease'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.3], 'N3': [8, 34, 5], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal_or_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=int(N2),  signalperiod=N3)
        return (histogram <= 0) | decrease(histogram, N1)

    all_params_short_filter['trix_lower0'] = {'N1': [10, 200, 5]}
    def trix_lower0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return trix <= 0

    all_params_short_filter['trix_decrease'] = {'N1': [10, 200, 5]}
    def trix_decrease(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return decrease(trix, N1)

    all_params_short_filter['trix_lower_signal'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return trix <= signal_line

    all_params_short_filter['trix_lower_signal_and_increase'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_lower_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return (trix <= signal_line) & increase(trix, N1)

    all_params_short_filter['trix_lower_signal_or_increase'] = {'N1': [10, 200, 5], 'N2': [0.4, 1.3, 0.2], "con": ('N1', 'N2', '*')}
    def trix_lower_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=int(N2))
        return (trix <= signal_line) | increase(trix, N1)

    all_params_short_filter['adx_plus_lower_minus'] = {'N1': [10, 200, 5]}
    def adx_plus_lower_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return plus_di <= minus_di

    all_params_short_filter['tsi_lower_signal'] = {'N1': [10, 100, 5], 'N2': [8, 70, 5], 'N3': [10, 70, 5], 'T4': ["EMA", "SMA"]}
    def tsi_lower_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return tsi <= signal_line

    all_params_short_filter['rsi_fast_lower_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=int(N2))
        return fast_rsi <= slow_rsi

    all_params_short_filter['supertrend_short_period'] = {'N1': [10, 200, 5], 'N2': [1.5, 5, 0.3]}
    def supertrend_short_period(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        return trend == -1

    all_params_short_filter['ma_atr_short_period'] = {'N1': [10, 200, 5], 'N2': [10, 100, 5], 'N3': [1.0, 3.0, 0.2]}
    def ma_atr_short_period(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        return direction == -1

    all_params_short_filter['stoch_k_lower_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3]}
    def stoch_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowk <= slowd

    all_params_short_filter['kdj_k_lower_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3]}
    def kdj_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return k <= d

    all_params_short_filter['smi_k_lower_d'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'T4': ["EMA", "SMA"]}
    def smi_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T4)
        return smi <= slowd

    all_params_short_filter['rvi_lower_signal'] = {'N1': [8, 100, 5], 'N2': [3, 80, 3], 'T3': ["EMA", "SMA"]}
    def rvi_lower_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return rvi <= signal_line

# 基于超买超卖过滤
all_params_vol_filter = {}
if True:
    all_params_vol_filter['bb_neutral'] = {'N1': [10, 200, 5], 'N2': [1.5, 5, 0.3]}
    def bb_neutral(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return (price <= upper_band) & (price > lower_band)

    all_params_long_filter['bb_overbought'] = {'N1': [10, 200, 5], 'N2': [1.5, 5, 0.3]}
    def bb_overbought(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return price > upper_band

    all_params_short_filter['bb_oversold'] = {'N1': [10, 200, 5], 'N2': [1.5, 5, 0.3]}
    def bb_oversold(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return price <= lower_band

if True:
    all_params_vol_filter['kc_neutral'] = {'N1': [10, 200, 5], 'N2': [10, 100, 5], 'N3': [1.5, 4, 0.2]}
    def kc_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return (close <= upper_channel) & (close > lower_channel)

    all_params_long_filter['kc_overbought'] = {'N1': [10, 200, 5], 'N2': [10, 100, 5], 'N3': [1.5, 4.0, 0.2]}
    def kc_overbought(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return close > upper_channel

    all_params_short_filter['kc_oversold'] = {'N1': [10, 200, 5], 'N2': [10, 100, 5], 'N3': [1.5, 4.0, 0.2]}
    def kc_oversold(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return close <= lower_channel

if True:
    all_params_vol_filter['tsi_neutral'] = {'N1': [8, 100, 5], 'N2': [5, 70, 5], 'N3': [0, 51, 5], 'N4': [-50, 1, 5], 'T5': ["EMA", "SMA"]}
    def tsi_neutral(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 25, N4: float = -25, T5: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T5)
        return (tsi <= N3) & (tsi > N4)

    all_params_long_filter['tsi_overbought'] = {'N1': [8, 100, 5], 'N2': [5, 70, 5], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def tsi_overbought(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 25, T4: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return tsi > N3

    all_params_short_filter['tsi_oversold'] = {'N1': [8, 100, 5], 'N2': [5, 70, 5], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def tsi_oversold(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = -25, T4: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return tsi <= N3

if True:
    all_params_vol_filter['rsi_neutral'] = {'N1': [8, 100, 5], 'N2': [55, 91, 5], 'N3': [10, 46, 5]}
    def rsi_neutral(market_df: pd.DataFrame, N1: int, N2: float = 70, N3: float = 30) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return (rsi <= N2) & (rsi > N3)

    all_params_long_filter['rsi_overbought'] = {'N1': [8, 100, 5], 'N2': [40, 61, 2]}
    def rsi_overbought(market_df: pd.DataFrame, N1: int, N2: float = 70) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return rsi > N2

    all_params_short_filter['rsi_oversold'] = {'N1': [8, 100, 5], 'N2': [40, 61, 2]}
    def rsi_oversold(market_df: pd.DataFrame, N1: int, N2: float = 30) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return rsi <= N2

if True:
    all_params_vol_filter['stoch_k_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [55, 91, 5], 'N4': [10, 46, 5]}
    def stoch_k_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return (slowk <= N3) & (slowk > N4)

    all_params_long_filter['stoch_k_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [40, 61, 2]}
    def stoch_k_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return slowk > N3

    all_params_short_filter['stoch_k_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [40, 61, 2]}
    def stoch_k_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return slowk <= N3

    all_params_vol_filter['stoch_d_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [55, 91, 5], 'N5': [10, 46, 5]}
    def stoch_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80, N5: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return (slowd <= N4) & (slowd > N5)

    all_params_long_filter['stoch_d_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [40, 61, 2]}
    def stoch_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowd > N4

    all_params_short_filter['stoch_d_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [40, 61, 2]}
    def stoch_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowd <= N4

if True:
    all_params_vol_filter['kdj_k_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [55, 91, 5], 'N4': [10, 46, 5]}
    def kdj_k_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return (k <= N3) & (k > N4)

    all_params_long_filter['kdj_k_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [40, 61, 2]}
    def kdj_k_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k , _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return k > N3

    all_params_short_filter['kdj_k_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [40, 61, 2]}
    def kdj_k_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return k <= N3

    all_params_vol_filter['kdj_d_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [55, 91, 5], 'N5': [10, 46, 5]}
    def kdj_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80, N5: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N2, slowd_matype=talib.MA_Type.EMA)
        return (d <= N4) & (d > N5)

    all_params_long_filter['kdj_d_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [40, 61, 2]}
    def kdj_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N2, slowd_matype=talib.MA_Type.EMA)
        return d > N4

    all_params_short_filter['kdj_d_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [40, 61, 2]}
    def kdj_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N2, slowd_matype=talib.MA_Type.EMA)
        return d <= N4

if True:
    all_params_vol_filter['smi_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [0, 51, 5], 'N4': [-50, 1, 5], 'T5': ["EMA", "SMA"]}
    def smi_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T5)
        return (smi <= N3) & (smi > N4)

    all_params_long_filter['smi_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [-20, 20, 2], 'T4': ["EMA", "SMA"]}
    def smi_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
        return smi > N3

    all_params_short_filter['smi_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [-20, 20, 2], 'T4': ["EMA", "SMA"]}
    def smi_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
        return smi <= N3

    all_params_vol_filter['smi_d_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [0, 51, 5], 'N5': [-50, 1, 5], 'T6': ["EMA", "SMA"]}
    def smi_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20, N5: float = -20, T6: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T6)
        return (slowd <= N4) & (slowd > N5)

    all_params_long_filter['smi_d_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [-20, 20,2], 'T5': ["EMA", "SMA"]}
    def smi_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T5)
        return slowd > N4

    all_params_short_filter['smi_d_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [-20, 20,2], 'T5': ["EMA", "SMA"]}
    def smi_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T5)
        return slowd <= N4

    all_params_vol_filter['smi_std_n'] =  {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [3, 5, 3], 'N4': [1.5, 3.1, 0.5], 'T5': ["EMA", "SMA"]}
    def smi_std_n(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 1.50, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N2, MA_Type=T5)
        up,me,dn = talib.BBANDS(smi,N3,N4,N4)
        return  (smi >= dn) & (smi <= up)
    
if True:
    all_params_vol_filter['rvi_neutral'] = {'N1': [8, 100, 5], 'N2': [0, 51, 5], 'N3': [-50, 1, 5], 'T4': ["EMA", "SMA"]}
    def rvi_neutral(market_df: pd.DataFrame, N1: int = 5, N2: float = 20, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T4)


        return (rvi <= N2) & (rvi > N3)

    all_params_long_filter['rvi_overbought'] = {'N1': [8, 100, 5], 'N2': [-20, 20, 1], 'T3': ["EMA", "SMA"]}
    def rvi_overbought(market_df: pd.DataFrame, N1: int = 5, N2: float = 20, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T3)
        return rvi > N2

    all_params_short_filter['rvi_oversold'] = {'N1': [8, 100, 5], 'N2': [-20, 20, 1], 'T3': ["EMA", "SMA"]}
    def rvi_oversold(market_df: pd.DataFrame, N1: int = 5, N2: float = -20, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T3)
        return rvi <= N2

    all_params_vol_filter['rvi_signal_neutral'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [0, 51, 5], 'N4': [-50, 1, 5], 'T5': ["EMA", "SMA"]}
    def rvi_signal_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T5)
        return (signal_line <= N3) & (signal_line > N4)

    all_params_long_filter['rvi_signal_overbought'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [-20, 20, 2], 'T4': ["EMA", "SMA"]}
    def rvi_signal_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return signal_line > N3

    all_params_short_filter['rvi_signal_oversold'] = {'N1': [8, 100, 5], 'N2': [3, 20, 3], 'N3': [-20, 20, 2], 'T4': ["EMA", "SMA"]}
    def rvi_signal_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return signal_line <= N3


# 基于波动大小过滤
if True:
    all_params_vol_filter['mass_higher1'] = {'N1': [5, 200, 5], 'N2': [3, 100, 3]}
    def mass_higher1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return mass > 1

    all_params_vol_filter['mass_lower1'] = {'N1': [5, 200, 5], 'N2': [3, 100, 3]}
    def mass_lower1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return mass <= 1

    all_params_vol_filter['adx_higher_threshold'] = {'N1': [5, 200, 5], 'N2': [0, 55, 3]}
    def adx_higher_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return adx > N2

    all_params_vol_filter['adx_lower_threshold'] = {'N1': [5, 200, 5], 'N2': [0, 55, 3]}
    def adx_lower_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return adx <= N2

    all_params_vol_filter['atr_fast_higher_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def atr_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        fast_atr = talib.ATR(high, low, close, timeperiod=N1)
        slow_atr = talib.ATR(high, low, close, timeperiod=N2)
        return fast_atr > slow_atr

    all_params_vol_filter['atr_fast_lower_slow'] = {'N1': [10, 100, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def atr_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        fast_atr = talib.ATR(high, low, close, timeperiod=N1)
        slow_atr = talib.ATR(high, low, close, timeperiod=N2)
        return fast_atr <= slow_atr

    all_params_vol_filter['skew_positive'] = {'N1': [10, 200, 5], 'T2': ["EMA", "SMA"]}
    def skew_positive(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        skewness = Skew(price, timeperiod=N1, MA_Type=T2)
        return skewness > 0

    all_params_vol_filter['skew_negative'] = {'N1': [10, 200, 5], 'T2': ["EMA", "SMA"]}
    def skew_negative(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        skewness = Skew(price, timeperiod=N1, MA_Type=T2)
        return skewness <= 0

    all_params_vol_filter['convexity_higher1'] = {'N1': [10, 200, 5], 'T2': ["EMA", "SMA"]}
    def convexity_higher1(market_df: pd.DataFrame, N1: int, T2: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        convexity = Convexity(price, timeperiod=N1, MA_Type=T2)
        return convexity > 1

    all_params_vol_filter['convexity_lower1'] = {'N1': [10, 200, 5], 'T2': ["EMA", "SMA"]}
    def convexity_lower1(market_df: pd.DataFrame, N1: int, T2: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        convexity = Convexity(price, timeperiod=N1, MA_Type=T2)
        return convexity <= 1

