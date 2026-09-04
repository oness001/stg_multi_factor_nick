import numpy as np
import pandas as pd
import talib
from numpy.lib.stride_tricks import sliding_window_view

from indicators import *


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

def find_confirmed_swing_points(array: np.ndarray, lookback: int = 5, order: str = 'min') -> np.ndarray:
    """已确认的双侧极值点"""
    count = len(array)
    is_extreme = np.zeros(count, dtype=bool)
    if order == 'min':  # 局部最低点
        for i in range(lookback, count-lookback):
            left_part = array[i - lookback: i]
            right_part = array[i + 1: i + lookback + 1]
            if np.min(left_part) >= array[i] and np.min(right_part) > array[i]:
                is_extreme[i] = True
    else:  # 'max'
        for i in range(lookback, count-lookback):
            left_part = array[i - lookback: i]
            right_part = array[i + 1: i + lookback + 1]
            if np.max(left_part) <= array[i] and np.max(right_part) < array[i]:
                is_extreme[i] = True
    return is_extreme

def find_tentative_swing_points(array: np.ndarray, lookback: int = 5, order: str = 'min') -> np.ndarray:
    """潜在的单側尾部极值点"""
    count = len(array)
    is_extreme = np.zeros(count, dtype=bool)
    if order == 'min':  # 局部最低点
        for i in range(lookback*2, count):
            left_part = array[i - lookback: i]  # 这里仅用到左侧数据（无未来数据），但需要使用 lookback 右侧窗口
            if np.min(left_part) >= array[i]:
                is_extreme[i] = True
    else:  # 'max'
        for i in range(lookback*2, count):
            left_part = array[i - lookback: i]  # 这里仅用到左侧数据（无未来数据），但需要使用 lookback 右侧窗口
            if np.max(left_part) <= array[i]:
                is_extreme[i] = True
    return is_extreme

def bullish_divergence(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    检测底背离（看涨背离）
    1=普通底背离, -1=隐藏底背离, 0=无信号
    """
    count = len(price)
    divergence = np.zeros(count, dtype=np.int8)
    # 寻找波谷（低点）
    price_swings_confirmed = find_confirmed_swing_points(price, lookback, 'min')
    ind_swings_confirmed = find_confirmed_swing_points(indicator, lookback, 'min')
    price_swings_tentative = find_tentative_swing_points(price, lookback, 'min')
    ind_swings_tentative = find_tentative_swing_points(indicator, lookback, 'min')
    psc_idx = np.where(price_swings_confirmed)[0]
    isc_idx = np.where(ind_swings_confirmed)[0]
    signal_countdown = 0  # 用于持续背离的窗口计数
    for i in range(lookback * 2, count):
        if signal_countdown > 0:  # 信号持续
            divergence[i] = divergence[i - 1]
            signal_countdown -= 1
        if not (price_swings_tentative[i] or ind_swings_tentative[i]):  # 只在出现 tentative 时检查新信号
            continue
        # 获取历史已确认低点索引（i-lookback 之前为已确认的波谷）
        valid_psc_idx = psc_idx[(psc_idx >= i - lookback * 4) & (psc_idx <= i - lookback)]
        valid_isc_idx = isc_idx[(isc_idx >= i - lookback * 4) & (isc_idx <= i - lookback)]
        if len(valid_psc_idx) == 0 or len(valid_isc_idx) == 0 or abs(valid_psc_idx[-1] - valid_isc_idx[-1]) > lookback / 2:
            continue
        curr_price_swing = price[i]
        curr_ind_swing = indicator[i]
        prev_price_swing = price[valid_psc_idx[-1]]  # 前一个波谷价格
        prev_ind_swing = indicator[valid_isc_idx[-1]]  # 前一个波谷指标值
        if curr_price_swing <= prev_price_swing and curr_ind_swing > prev_ind_swing:  # 底背离（看涨）
            divergence[i] = 1
            signal_countdown = lookback
        elif curr_price_swing > prev_price_swing and curr_ind_swing <= prev_ind_swing:  # 隐形底背离（看跌）
            divergence[i] = -1
            signal_countdown = lookback

    # x = np.arange(count)
    # fig = plt.figure(figsize=(12, 8))
    # ax1 = fig.add_subplot(311)
    # ax2 = fig.add_subplot(312, sharex=ax1)
    # ax3 = fig.add_subplot(313, sharex=ax1)
    # ax1.plot(x, price, 'b-', alpha=0.6, linewidth=1, label='Close')
    # ax1.scatter(x, price, color='blue', s=10, alpha=0.3, zorder=1)
    # ax2.plot(x, indicator, 'r-', alpha=0.6, linewidth=1, label='Indicator')
    # ax3.plot(x, divergence, 'y-', alpha=0.6, linewidth=1, label='Signal')
    # ax1.set_xlabel('Time Index')
    # ax1.set_ylabel('Price')
    # ax1.set_xticks(x[::lookback])
    # ax1.set_title("背离", fontsize=14, fontweight='bold')
    # ax1.legend(loc='best')
    # ax1.grid(True, alpha=0.3)
    # ax2.legend(loc='best')
    # ax2.grid(True, alpha=0.3)
    # ax3.legend(loc='best')
    # ax3.grid(True, alpha=0.3)
    # plt.show()

    return divergence

def bearish_divergence(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    检测顶背离（看跌背离）
    -1=普通顶背离, 1=隐藏顶背离, 0=无信号
    """
    count = len(price)
    divergence = np.zeros(count, dtype=np.int8)
    # 寻找波峰（高点）
    price_swings_confirmed = find_confirmed_swing_points(price, lookback, 'max')
    ind_swings_confirmed = find_confirmed_swing_points(indicator, lookback, 'max')
    price_swings_tentative = find_tentative_swing_points(price, lookback, 'max')
    ind_swings_tentative = find_tentative_swing_points(indicator, lookback, 'max')
    psc_idx = np.where(price_swings_confirmed)[0]
    isc_idx = np.where(ind_swings_confirmed)[0]
    signal_countdown = 0  # 用于持续背离的窗口计数
    for i in range(lookback*2, count):
        if signal_countdown > 0:  # 信号持续
            divergence[i] = divergence[i - 1]
            signal_countdown -= 1
        if not (price_swings_tentative[i] or ind_swings_tentative[i]):  # 只在出现 tentative 时检查新信号
            continue
        # 获取历史已确认低点索引（i-lookback 之前为已确认的波峰）
        valid_psc_idx = psc_idx[(psc_idx >= i - lookback * 4) & (psc_idx <= i - lookback)]
        valid_isc_idx = isc_idx[(isc_idx >= i - lookback * 4) & (isc_idx <= i - lookback)]
        if len(valid_psc_idx) == 0 or len(valid_isc_idx) == 0 or abs(valid_psc_idx[-1] - valid_isc_idx[-1]) > lookback / 2:
            continue
        curr_price_swing = price[i]
        curr_ind_swing = indicator[i]
        prev_price_swing = price[valid_psc_idx[-1]]  # 前一个波峰价格
        prev_ind_swing = indicator[valid_isc_idx[-1]]  # 前一个波峰指标值
        if curr_price_swing >= prev_price_swing and curr_ind_swing < prev_ind_swing:  # 顶背离（看跌）
            divergence[i] = -1
            signal_countdown = lookback
        elif curr_price_swing < prev_price_swing and curr_ind_swing >= prev_ind_swing:  # 隐形顶背离（看涨）
            divergence[i] = 1
            signal_countdown = lookback
    return divergence

def bullish_divergence_super_express(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    检测底背离（看涨背离）
    1=普通底背离, -1=隐藏底背离, 0=无信号
    """
    count = len(price)
    divergence = np.zeros(count, dtype=np.int8)
    prev_price_swing = talib.MIN(price, lookback)
    prev_ind_swing = talib.MIN(indicator, lookback)
    divergence[(price <= prev_price_swing) & (indicator > prev_ind_swing)] = 1
    divergence[(price > prev_price_swing) & (indicator <= prev_ind_swing)] = -1

    x = np.arange(count)
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(311)
    ax2 = fig.add_subplot(312, sharex=ax1)
    ax3 = fig.add_subplot(313, sharex=ax1)
    ax1.plot(x, price, 'b-', alpha=0.6, linewidth=1, label='Close')
    ax1.scatter(x, price, color='blue', s=10, alpha=0.3, zorder=1)
    ax2.plot(x, indicator, 'r-', alpha=0.6, linewidth=1, label='Indicator')
    ax3.plot(x, divergence, 'y-', alpha=0.6, linewidth=1, label='Signal')
    ax1.set_xlabel('Time Index')
    ax1.set_ylabel('Price')
    ax1.set_xticks(x[::lookback*10])
    ax1.set_title("背离", fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    plt.show()

    return divergence

def bearish_divergence_super_express(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    检测顶背离（看跌背离）
    -1=普通顶背离, 1=隐藏顶背离, 0=无信号
    """
    count = len(price)
    divergence = np.zeros(count, dtype=np.int8)
    prev_price_swing = talib.MAX(price, lookback)
    prev_ind_swing = talib.MAX(indicator, lookback)
    divergence[(price >= prev_price_swing) & (indicator < prev_ind_swing)] = -1
    divergence[(price < prev_price_swing) & (indicator >= prev_ind_swing)] = 1
    return divergence

def bullish_divergence_express(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20
) -> np.ndarray:
    """
    检测底背离（看涨背离）
    1=普通底背离, -1=隐藏底背离, 0=无信号
    """
    divergence = np.full_like(price, fill_value=np.nan, dtype=np.float16)
    curr_price_swing = talib.MIN(price, lookback)
    prev_price_swing = talib.MIN(price, lookback * 3)
    curr_ind_swing = talib.MIN(indicator, lookback)
    prev_ind_swing = talib.MIN(indicator, lookback * 3)
    # 普通背离逆势需要以价格脱离极值点作为安全垫，隐藏背离顺势则不需要
    divergence[(curr_price_swing <= prev_price_swing) & (curr_ind_swing > prev_ind_swing) & (price > curr_price_swing * 1.001)] = 1
    divergence[(curr_price_swing > prev_price_swing) & (curr_ind_swing <= prev_ind_swing)] = -1
    divergence = ffill_numpy(divergence, limit=lookback)
    divergence = np.nan_to_num(divergence, nan=0)

    # x = np.arange(len(price))
    # fig = plt.figure(figsize=(12, 8))
    # ax1 = fig.add_subplot(311)
    # ax2 = fig.add_subplot(312, sharex=ax1)
    # ax3 = fig.add_subplot(313, sharex=ax1)
    # ax1.plot(x, price, 'b-', alpha=0.6, linewidth=1, label='Close')
    # ax1.scatter(x, price, color='blue', s=10, alpha=0.3, zorder=1)
    # ax2.plot(x, indicator, 'r-', alpha=0.6, linewidth=1, label='Indicator')
    # ax3.plot(x, divergence, 'y-', alpha=0.6, linewidth=1, label='Signal')
    # ax1.set_xlabel('Time Index')
    # ax1.set_ylabel('Price')
    # ax1.set_xticks(x[::lookback*10])
    # ax1.set_title("背离", fontsize=14, fontweight='bold')
    # ax1.legend(loc='best')
    # ax1.grid(True, alpha=0.3)
    # ax2.legend(loc='best')
    # ax2.grid(True, alpha=0.3)
    # ax3.legend(loc='best')
    # ax3.grid(True, alpha=0.3)
    # plt.show()

    return divergence

def bearish_divergence_express(
    price: np.ndarray,
    indicator: np.ndarray,
    lookback: int = 20,
) -> np.ndarray:
    """
    检测顶背离（看跌背离）
    -1=普通顶背离, 1=隐藏顶背离, 0=无信号
    """
    divergence = np.full_like(price, fill_value=np.nan, dtype=np.float16)
    curr_price_swing = talib.MAX(price, lookback)
    prev_price_swing = talib.MAX(price, lookback * 3)
    curr_ind_swing = talib.MAX(indicator, lookback)
    prev_ind_swing = talib.MAX(indicator, lookback * 3)
    # 普通背离逆势需要以价格脱离极值点作为安全垫，隐藏背离顺势则不需要
    divergence[(curr_price_swing >= prev_price_swing) & (curr_ind_swing < prev_ind_swing) & (price < curr_price_swing * 0.999)] = -1
    divergence[(curr_price_swing < prev_price_swing) & (curr_ind_swing >= prev_ind_swing)] = 1
    divergence = ffill_numpy(divergence, limit=lookback)
    divergence = np.nan_to_num(divergence, nan=0)
    return divergence


"""过滤条件函数"""

all_params_filter_price_long = {}
all_params_filter_price_short = {}
all_params_filter_price_vol = {}

all_params_filter_volume_long = {}
all_params_filter_volume_short = {}
all_params_filter_volume_vol = {}


def no_filter(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([True] * len(market_df))


# 多头趋势过滤（价）
if True:
    all_params_filter_price_long['roc_higher0'] = {'N1': [8, 101, 1]}
    def roc_higher0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return roc > 0

    all_params_filter_price_long['aroon_diff_higher0'] = {'N1': [8, 101, 1]}
    def aroon_diff_higher0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        """AROON 指标通过最高价/最低价的时间距离当前的时间来判断趋势方向，差值大于0表示多头趋势，差值小于0表示空头趋势"""
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return aroon_diff > 0

    all_params_filter_price_long['price_higher_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_higher_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, T3)
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return price > price_ma_shift

    all_params_filter_price_long['price_higher_ma_and_increase'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_higher_ma_and_increase(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (price > price_ma_shift) & increase(price_ma_shift, N1)

    all_params_filter_price_long['price_higher_ma_or_increase'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_higher_ma_or_increase(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (price > price_ma_shift) | increase(price_ma_shift, N1)

    all_params_filter_price_long['ma_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return fast_ma > slow_ma

    all_params_filter_price_long['ma_fast_higher_slow_and_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_higher_slow_and_increase(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) & increase(macd_line, N1)

    all_params_filter_price_long['ma_fast_higher_slow_or_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_higher_slow_or_increase(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        macd_line = fast_ma - slow_ma
        return (fast_ma > slow_ma) | increase(macd_line, N1)

    all_params_filter_price_long['smacd_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return increase(macd_line, N1)

    all_params_filter_price_long['emacd_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return increase(macd_line, N1)

    all_params_filter_price_long['smacd_histogram_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return increase(histogram, N1)

    all_params_filter_price_long['smacd_higher_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return histogram > 0

    all_params_filter_price_long['smacd_higher_signal_and_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram > 0) & increase(histogram, N1)

    all_params_filter_price_long['smacd_higher_signal_or_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram > 0) | increase(histogram, N1)

    all_params_filter_price_long['emacd_histogram_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return increase(histogram, N1)

    all_params_filter_price_long['emacd_higher_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return histogram > 0

    all_params_filter_price_long['emacd_higher_signal_and_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram > 0) & increase(histogram, N1)

    all_params_filter_price_long['emacd_higher_signal_or_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram > 0) | increase(histogram, N1)

    all_params_filter_price_long['trix_higher0'] = {'N1': [3, 101, 1]}
    def trix_higher0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return trix > 0

    all_params_filter_price_long['trix_increase'] = {'N1': [3, 101, 1]}
    def trix_increase(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return increase(trix, N1)

    all_params_filter_price_long['trix_higher_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_higher_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return trix > signal_line

    all_params_filter_price_long['trix_higher_signal_and_increase'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_higher_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return (trix > signal_line) & increase(trix, N1)

    all_params_filter_price_long['trix_higher_signal_or_increase'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_higher_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return (trix > signal_line) | increase(trix, N1)

    all_params_filter_price_long['adx_plus_higher_minus'] = {'N1': [8, 101, 1]}
    def adx_plus_higher_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return plus_di > minus_di

    all_params_filter_price_long['tsi_higher_signal'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [3, 40, 3], 'T4': ["EMA"], "con": ('N1', 'N2', '*')}
    def tsi_higher_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return tsi > signal_line

    all_params_filter_price_long['rsi_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=N2)
        return fast_rsi > slow_rsi

    all_params_filter_price_long['supertrend_long_period'] = {'N1': [8, 101, 3], 'N2': [1.5, 5, 0.3]}
    def supertrend_long_period(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        return trend == 1

    all_params_filter_price_long['ma_atr_long_period'] = {'N1': [15, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
    def ma_atr_long_period(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        return direction == 1

    all_params_filter_price_long['stoch_k_higher_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowk > slowd

    all_params_filter_price_long['kdj_k_higher_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return k > d

    all_params_filter_price_long['smi_k_higher_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return smi > slowd

    all_params_filter_price_long['rvi_higher_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_higher_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return rvi > signal_line

    all_params_filter_price_long['cci_higher_ma'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def cci_higher_ma(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        cci_ma = MA(cci, N1, T2)
        return cci > cci_ma

    all_params_filter_price_long['ema_higher_sma'] = {'N1': [8, 101, 1]}
    def ema_higher_sma(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        price_ema = talib.EMA(close, N1)
        price_sma = talib.SMA(close, N1)
        return price_ema > price_sma


# 空头趋势过滤（价）
if True:
    all_params_filter_price_short['roc_lower0'] = {'N1': [8, 101, 1]}
    def roc_lower0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return roc <= 0

    all_params_filter_price_short['aroon_diff_lower0'] = {'N1': [8, 101, 1]}
    def aroon_diff_lower0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return aroon_diff <= 0

    all_params_filter_price_short['price_lower_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_lower_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, T3)
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return price <= price_ma_shift

    all_params_filter_price_short['price_lower_ma_and_decrease'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_lower_ma_and_decrease(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (price <= price_ma_shift) & decrease(price_ma_shift, N1)

    all_params_filter_price_short['price_lower_ma_or_decrease'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_lower_ma_or_decrease(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (price <= price_ma_shift) | decrease(price_ma_shift, N1)

    all_params_filter_price_short['ma_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return fast_ma <= slow_ma

    all_params_filter_price_short['ma_fast_lower_slow_and_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_lower_slow_and_decrease(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) & decrease(macd_line, N1)

    all_params_filter_price_short['ma_fast_lower_slow_or_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_lower_slow_or_decrease(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        macd_line = fast_ma - slow_ma
        return (fast_ma <= slow_ma) | decrease(macd_line, N1)

    all_params_filter_price_short['smacd_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return decrease(macd_line, N1)

    all_params_filter_price_short['emacd_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return decrease(macd_line, N1)

    all_params_filter_price_short['smacd_histogram_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return decrease(histogram, N1)

    all_params_filter_price_short['smacd_lower_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return histogram <= 0

    all_params_filter_price_short['smacd_lower_signal_and_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal_and_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram <= 0) & decrease(histogram, N1)

    all_params_filter_price_short['smacd_lower_signal_or_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_lower_signal_or_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram <= 0) | decrease(histogram, N1)

    all_params_filter_price_short['emacd_histogram_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return decrease(histogram, N1)

    all_params_filter_price_short['emacd_lower_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return histogram <= 0

    all_params_filter_price_short['emacd_lower_signal_and_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal_and_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram <= 0) & decrease(histogram, N1)

    all_params_filter_price_short['emacd_lower_signal_or_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_lower_signal_or_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (histogram <= 0) | decrease(histogram, N1)

    all_params_filter_price_short['trix_lower0'] = {'N1': [3, 101, 1]}
    def trix_lower0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return trix <= 0

    all_params_filter_price_short['trix_decrease'] = {'N1': [3, 101, 1]}
    def trix_decrease(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return decrease(trix, N1)

    all_params_filter_price_short['trix_lower_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_lower_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return trix <= signal_line

    all_params_filter_price_short['trix_lower_signal_and_increase'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_lower_signal_and_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return (trix <= signal_line) & increase(trix, N1)

    all_params_filter_price_short['trix_lower_signal_or_increase'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_lower_signal_or_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return (trix <= signal_line) | increase(trix, N1)

    all_params_filter_price_short['adx_plus_lower_minus'] = {'N1': [8, 101, 1]}
    def adx_plus_lower_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return plus_di <= minus_di

    all_params_filter_price_short['tsi_lower_signal'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [3, 40, 3], 'T4': ["EMA"], "con": ('N1', 'N2', '*')}
    def tsi_lower_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return tsi <= signal_line

    all_params_filter_price_short['rsi_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=N2)
        return fast_rsi <= slow_rsi

    all_params_filter_price_short['supertrend_short_period'] = {'N1': [8, 101, 3], 'N2': [1.5, 5, 0.3]}
    def supertrend_short_period(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        return trend == -1

    all_params_filter_price_short['ma_atr_short_period'] = {'N1': [15, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
    def ma_atr_short_period(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        return direction == -1

    all_params_filter_price_short['stoch_k_lower_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowk <= slowd

    all_params_filter_price_short['kdj_k_lower_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return k <= d

    all_params_filter_price_short['smi_k_lower_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return smi <= slowd

    all_params_filter_price_short['rvi_lower_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_lower_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return rvi <= signal_line

    all_params_filter_price_short['cci_lower_ma'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def cci_lower_ma(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        cci_ma = MA(cci, N1, T2)
        return cci <= cci_ma

    all_params_filter_price_short['ema_lower_sma'] = {'N1': [8, 101, 1]}
    def ema_lower_sma(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        price_ema = talib.EMA(close, N1)
        price_sma = talib.SMA(close, N1)
        return price_ema <= price_sma


# 波动过滤（价）
if True:
    all_params_filter_price_vol['mass_higher1'] = {'N1': [8, 101, 3], 'N2': [8, 101, 3]}
    def mass_higher1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return mass > 1

    all_params_filter_price_vol['mass_lower1'] = {'N1': [8, 101, 3], 'N2': [8, 101, 3]}
    def mass_lower1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return mass <= 1

    all_params_filter_price_vol['adx_higher_threshold'] = {'N1': [8, 101, 3], 'N2': [0, 55, 3]}
    def adx_higher_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return adx > N2

    all_params_filter_price_vol['adx_lower_threshold'] = {'N1': [8, 101, 3], 'N2': [0, 55, 3]}
    def adx_lower_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return adx <= N2

    all_params_filter_price_vol['atr_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def atr_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        fast_atr = talib.ATR(high, low, close, timeperiod=N1)
        slow_atr = talib.ATR(high, low, close, timeperiod=N2)
        return fast_atr > slow_atr

    all_params_filter_price_vol['atr_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def atr_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        fast_atr = talib.ATR(high, low, close, timeperiod=N1)
        slow_atr = talib.ATR(high, low, close, timeperiod=N2)
        return fast_atr <= slow_atr

    all_params_filter_price_vol['skew_positive'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def skew_positive(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        skewness = Skew(price, timeperiod=N1, MA_Type=T2)
        return skewness > 0

    all_params_filter_price_vol['skew_negative'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def skew_negative(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        skewness = Skew(price, timeperiod=N1, MA_Type=T2)
        return skewness <= 0

    all_params_filter_price_vol['convexity_higher1'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def convexity_higher1(market_df: pd.DataFrame, N1: int, T2: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        convexity = Convexity(price, timeperiod=N1, MA_Type=T2)
        return convexity > 1

    all_params_filter_price_vol['convexity_lower1'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def convexity_lower1(market_df: pd.DataFrame, N1: int, T2: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        convexity = Convexity(price, timeperiod=N1, MA_Type=T2)
        return convexity <= 1


# 超买超卖过滤（价）
if True:
    all_params_filter_price_vol['bb_neutral'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_neutral(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return (price <= upper_band) & (price > lower_band)

    all_params_filter_price_long['bb_overbought'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_overbought(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return price > upper_band

    all_params_filter_price_short['bb_oversold'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_oversold(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return price <= lower_band

    all_params_filter_price_vol['kc_neutral'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return (close <= upper_channel) & (close > lower_channel)

    all_params_filter_price_long['kc_overbought'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_overbought(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return close > upper_channel

    all_params_filter_price_short['kc_oversold'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_oversold(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
        return close <= lower_channel

    all_params_filter_price_vol['tsi_neutral'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [0, 51, 5], 'N4': lambda row: - row['N3'], 'T5': ["EMA"], "con": ('N1', 'N2', '*')}
    def tsi_neutral(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 25, N4: float = -25, T5: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T5)
        return (tsi <= N3) & (tsi > N4)

    all_params_filter_price_long['tsi_overbought'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def tsi_overbought(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 25, T4: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return tsi > N3

    all_params_filter_price_short['tsi_oversold'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def tsi_oversold(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = -25, T4: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return tsi <= N3

    all_params_filter_price_vol['rsi_neutral'] = {'N1': [8, 101, 3], 'N2': [55, 91, 5], 'N3': lambda row: 100 - row['N2']}
    def rsi_neutral(market_df: pd.DataFrame, N1: int, N2: float = 70, N3: float = 30) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return (rsi <= N2) & (rsi > N3)

    all_params_filter_price_long['rsi_overbought'] = {'N1': [8, 101, 3], 'N2': [30, 71, 10]}
    def rsi_overbought(market_df: pd.DataFrame, N1: int, N2: float = 70) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return rsi > N2

    all_params_filter_price_short['rsi_oversold'] = {'N1': [8, 101, 3], 'N2': [30, 71, 10]}
    def rsi_oversold(market_df: pd.DataFrame, N1: int, N2: float = 30) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return rsi <= N2

    all_params_filter_price_vol['stoch_k_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [55, 91, 5], 'N4': lambda row: 100 - row['N3']}
    def stoch_k_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return (slowk <= N3) & (slowk > N4)

    all_params_filter_price_long['stoch_k_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [30, 71, 10]}
    def stoch_k_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return slowk > N3

    all_params_filter_price_short['stoch_k_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [30, 71, 10]}
    def stoch_k_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return slowk <= N3

    all_params_filter_price_vol['stoch_d_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [55, 91, 5], 'N5': lambda row: 100 - row['N4']}
    def stoch_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80, N5: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return (slowd <= N4) & (slowd > N5)

    all_params_filter_price_long['stoch_d_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [30, 71, 10]}
    def stoch_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowd > N4

    all_params_filter_price_short['stoch_d_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [30, 71, 10]}
    def stoch_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return slowd <= N4

    all_params_filter_price_vol['kdj_k_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [55, 91, 5], 'N4': lambda row: 100 - row['N3']}
    def kdj_k_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return (k <= N3) & (k > N4)

    all_params_filter_price_long['kdj_k_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [30, 71, 10]}
    def kdj_k_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k , _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return k > N3

    all_params_filter_price_short['kdj_k_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [30, 71, 10]}
    def kdj_k_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return k <= N3

    all_params_filter_price_vol['kdj_d_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [55, 91, 5], 'N5': lambda row: 100 - row['N4']}
    def kdj_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80, N5: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return (d <= N4) & (d > N5)

    all_params_filter_price_long['kdj_d_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [30, 71, 10]}
    def kdj_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return d > N4

    all_params_filter_price_short['kdj_d_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [30, 71, 10]}
    def kdj_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return d <= N4

    all_params_filter_price_vol['smi_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0, 51, 5], 'N4': lambda row: - row['N3'], 'T5': ["EMA"]}
    def smi_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T5)
        return (smi <= N3) & (smi > N4)

    all_params_filter_price_long['smi_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def smi_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
        return smi > N3

    all_params_filter_price_short['smi_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def smi_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
        return smi <= N3

    all_params_filter_price_vol['smi_d_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [0, 51, 5], 'N5': lambda row: - row['N4'], 'T6': ["EMA"]}
    def smi_d_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20, N5: float = -20, T6: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T6)
        return (slowd <= N4) & (slowd > N5)

    all_params_filter_price_long['smi_d_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [-20, 21, 10], 'T5': ["EMA", "SMA"]}
    def smi_d_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T5)
        return slowd > N4

    all_params_filter_price_short['smi_d_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [-20, 21, 10], 'T5': ["EMA", "SMA"]}
    def smi_d_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T5)
        return slowd <= N4

    all_params_filter_price_vol['smi_std_n'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [1.5, 4, 0.3], 'T4': ["EMA"]}
    def smi_std_n(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 2, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
        up,me,dn = talib.BBANDS(smi, N1, N3, N3)
        return  (smi >= dn) & (smi <= up)

    all_params_filter_price_vol['rvi_neutral'] = {'N1': [8, 101, 3], 'N2': [0, 51, 5], 'N3': lambda row: - row['N2'], 'T4': ["EMA", "SMA"]}
    def rvi_neutral(market_df: pd.DataFrame, N1: int = 5, N2: float = 20, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T4)
        return (rvi <= N2) & (rvi > N3)

    all_params_filter_price_long['rvi_overbought'] = {'N1': [8, 101, 3], 'N2': [-20, 21, 10], 'T3': ["EMA", "SMA"]}
    def rvi_overbought(market_df: pd.DataFrame, N1: int = 5, N2: float = 20, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T3)
        return rvi > N2

    all_params_filter_price_short['rvi_oversold'] = {'N1': [8, 101, 3], 'N2': [-20, 21, 10], 'T3': ["EMA", "SMA"]}
    def rvi_oversold(market_df: pd.DataFrame, N1: int = 5, N2: float = -20, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T3)
        return rvi <= N2

    all_params_filter_price_vol['rvi_signal_neutral'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0, 51, 5], 'N4': lambda row: - row['N3'], 'T5': ["SMA"]}
    def rvi_signal_neutral(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, N4: float = -20, T5: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T5)
        return (signal_line <= N3) & (signal_line > N4)

    all_params_filter_price_long['rvi_signal_overbought'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def rvi_signal_overbought(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return signal_line > N3

    all_params_filter_price_short['rvi_signal_oversold'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [-20, 21, 10], 'T4': ["EMA", "SMA"]}
    def rvi_signal_oversold(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = -20, T4: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        return signal_line <= N3


# 背离过滤（价）
if True:
    all_params_filter_price_long['slope_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bullish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return (bullish_divergence_express(close, ma_slope, lookback=N2) == 1) | (bearish_divergence_express(close, ma_slope, lookback=N2) == 1)

    all_params_filter_price_long['slope_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return bullish_divergence_express(close, ma_slope, lookback=N2) == 1

    # all_params_filter_price_long['slope_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return bearish_divergence_express(close, ma_slope, lookback=N2) == 1

    all_params_filter_price_long['rsi_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bullish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return (bullish_divergence_express(close, rsi, lookback=N2) == 1) | (bearish_divergence_express(close, rsi, lookback=N2) == 1)

    all_params_filter_price_long['rsi_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return bullish_divergence_express(close, rsi, lookback=N2) == 1

    # all_params_filter_price_long['rsi_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return bearish_divergence_express(close, rsi, lookback=N2) == 1

    all_params_filter_price_long['cci_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bullish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return (bullish_divergence_express(close, cci, lookback=N2) == 1) | (bearish_divergence_express(close, cci, lookback=N2) == 1)

    all_params_filter_price_long['cci_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return bullish_divergence_express(close, cci, lookback=N2) == 1

    # all_params_filter_price_long['cci_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return bearish_divergence_express(close, cci, lookback=N2) == 1

    all_params_filter_price_long['macd_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bullish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (bullish_divergence_express(price, macd_line, lookback=N1) == 1) | (bearish_divergence_express(price, macd_line, lookback=N1) == 1)

    all_params_filter_price_long['macd_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bullish_divergence_express(price, macd_line, lookback=N1) == 1

    # all_params_filter_price_long['macd_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bearish_divergence_express(price, macd_line, lookback=N1) == 1

    all_params_filter_price_long['macd_histogram_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bullish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (bullish_divergence_express(price, histogram, lookback=N1) == 1) | (bearish_divergence_express(price, histogram, lookback=N1) == 1)

    all_params_filter_price_long['macd_histogram_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bullish_divergence_express(price, histogram, lookback=N1) == 1

    # all_params_filter_price_long['macd_histogram_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bearish_divergence_express(price, histogram, lookback=N1) == 1

    all_params_filter_price_long['ema_slope_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bullish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return (bullish_divergence_express(price, ma_slope, lookback=N2) == 1) | (bearish_divergence_express(price, ma_slope, lookback=N2) == 1)

    all_params_filter_price_long['ema_slope_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return bullish_divergence_express(price, ma_slope, lookback=N2) == 1

    # all_params_filter_price_long['ema_slope_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return bearish_divergence_express(price, ma_slope, lookback=N2) == 1

    all_params_filter_price_long['atr_bullish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bullish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return (bullish_divergence_express(close, atr, lookback=N2) == 1) | (bearish_divergence_express(close, atr, lookback=N2) == 1)

    all_params_filter_price_long['atr_bullish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return bullish_divergence_express(close, atr, lookback=N2) == 1

    # all_params_filter_price_long['atr_bullish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return bearish_divergence_express(close, atr, lookback=N2) == 1

    all_params_filter_price_short['slope_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bearish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return (bullish_divergence_express(close, ma_slope, lookback=N2) == -1) | (bearish_divergence_express(close, ma_slope, lookback=N2) == -1)

    all_params_filter_price_short['slope_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return bullish_divergence_express(close, ma_slope, lookback=N2) == -1

    # all_params_filter_price_short['slope_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def slope_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(close, timeperiod=N1)
        return bearish_divergence_express(close, ma_slope, lookback=N2) == -1

    all_params_filter_price_short['rsi_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bearish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return (bullish_divergence_express(close, rsi, lookback=N2) == -1) | (bearish_divergence_express(close, rsi, lookback=N2) == -1)

    all_params_filter_price_short['rsi_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return bullish_divergence_express(close, rsi, lookback=N2) == -1

    # all_params_filter_price_short['rsi_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def rsi_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        return bearish_divergence_express(close, rsi, lookback=N2) == -1

    all_params_filter_price_short['cci_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bearish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return (bullish_divergence_express(close, cci, lookback=N2) == -1) | (bearish_divergence_express(close, cci, lookback=N2) == -1)

    all_params_filter_price_short['cci_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return bullish_divergence_express(close, cci, lookback=N2) == -1

    # all_params_filter_price_short['cci_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def cci_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        return bearish_divergence_express(close, cci, lookback=N2) == -1

    all_params_filter_price_short['macd_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bearish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (bullish_divergence_express(price, macd_line, lookback=N1) == -1) | (bearish_divergence_express(price, macd_line, lookback=N1) == -1)

    all_params_filter_price_short['macd_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bullish_divergence_express(price, macd_line, lookback=N1) == -1

    # all_params_filter_price_short['macd_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bearish_divergence_express(price, macd_line, lookback=N1) == -1

    all_params_filter_price_short['macd_histogram_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bearish_divergence(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return (bullish_divergence_express(price, histogram, lookback=N1) == -1) | (bearish_divergence_express(price, histogram, lookback=N1) == -1)

    all_params_filter_price_short['macd_histogram_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bullish_divergence_express(price, histogram, lookback=N1) == -1

    # all_params_filter_price_short['macd_histogram_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], 'con':('N1', 'N2','*')}
    def macd_histogram_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return bearish_divergence_express(price, histogram, lookback=N1) == -1

    all_params_filter_price_short['ema_slope_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bearish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return (bullish_divergence_express(price, ma_slope, lookback=N2) == -1) | (bearish_divergence_express(price, ma_slope, lookback=N2) == -1)

    all_params_filter_price_short['ema_slope_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return bullish_divergence_express(price, ma_slope, lookback=N2) == -1

    # all_params_filter_price_short['ema_slope_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def ema_slope_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        price = market_df['close'].values
        ma, ma_slope = EMA_SLOPE(price, timeperiod=N1)
        return bearish_divergence_express(price, ma_slope, lookback=N2) == -1

    all_params_filter_price_short['atr_bearish_divergence'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bearish_divergence(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return (bullish_divergence_express(close, atr, lookback=N2) == -1) | (bearish_divergence_express(close, atr, lookback=N2) == -1)

    all_params_filter_price_short['atr_bearish_divergence_2'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return bullish_divergence_express(close, atr, lookback=N2) == -1

    # all_params_filter_price_short['atr_bearish_divergence_3'] = {'N1': [8, 101, 3], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def atr_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        atr = talib.ATR(high, low, close, timeperiod=N1)
        return bearish_divergence_express(close, atr, lookback=N2) == -1


# 多头趋势过滤（量）
if True:
    all_params_filter_volume_long['obv_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def obv_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        obv_ma = MA(obv, N1, T3)
        obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
        return obv > obv_ma_shift

    all_params_filter_volume_long['obv_ma_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def obv_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        fast_ma = MA(obv, N1, T3)
        slow_ma = MA(obv, N2, T3)
        return fast_ma > slow_ma

    all_params_filter_volume_long['vpt_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vpt_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        vpt = VPT(close, volume)
        vpt_ma = MA(vpt, N1, T3)
        vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
        return vpt > vpt_ma_shift

    all_params_filter_volume_long['vpt_ma_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vpt_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        vpt = VPT(close, volume)
        fast_ma = MA(vpt, N1, T3)
        slow_ma = MA(vpt, N2, T3)
        return fast_ma > slow_ma

    all_params_filter_volume_long['ad_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ad_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        ad = talib.AD(high, low, close, volume)
        ad_ma = MA(ad, N1, T3)
        ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
        return ad > ad_ma_shift

    all_params_filter_volume_long['adosc_higher0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def adosc_higher0(market_df: pd.DataFrame, N1: int, N2: int):
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
        return adosc > 0

    all_params_filter_volume_long['pvi_higher_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def pvi_higher_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        pvi = PVI(close, volume)
        pvi_ma = MA(pvi, N1, T3)
        pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
        return pvi > pvi_ma_shift

    all_params_filter_volume_long['nvi_higher_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def nvi_higher_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        nvi = NVI(close, volume)
        nvi_ma = MA(nvi, N1, T3)
        nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
        return nvi > nvi_ma_shift

    all_params_filter_volume_long['pvi_higher_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
    def pvi_higher_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        volume_ma = MA(volume, N2, T3)
        pvi = PVI(close, volume_ma)
        pvi_ma = MA(pvi, N1, T3)
        return pvi > pvi_ma

    all_params_filter_volume_long['nvi_higher_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
    def nvi_higher_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        volume_ma = MA(volume, N2, T3)
        nvi = NVI(close, volume_ma)
        nvi_ma = MA(nvi, N1, T3)
        return nvi > nvi_ma

    all_params_filter_volume_long['mfi_higher_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def mfi_higher_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        mfi_ma = MA(mfi, N2, T3)
        return mfi > mfi_ma

    all_params_filter_volume_long['price_higher_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_higher_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
        vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
        return close > vwap_shift


# 空头趋势过滤（量）
if True:
    all_params_filter_volume_short['obv_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def obv_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        obv_ma = MA(obv, N1, T3)
        obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
        return obv <= obv_ma_shift

    all_params_filter_volume_short['obv_ma_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def obv_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        fast_ma = MA(obv, N1, T3)
        slow_ma = MA(obv, N2, T3)
        return fast_ma <= slow_ma

    all_params_filter_volume_short['vpt_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vpt_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        vpt = VPT(close, volume)
        vpt_ma = MA(vpt, N1, T3)
        vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
        return vpt <= vpt_ma_shift

    all_params_filter_volume_short['vpt_ma_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vpt_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        vpt = VPT(close, volume)
        fast_ma = MA(vpt, N1, T3)
        slow_ma = MA(vpt, N2, T3)
        return fast_ma <= slow_ma

    all_params_filter_volume_short['ad_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ad_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        ad = talib.AD(high, low, close, volume)
        ad_ma = MA(ad, N1, T3)
        ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
        return ad <= ad_ma_shift

    all_params_filter_volume_short['adosc_lower0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def adosc_lower0(market_df: pd.DataFrame, N1: int, N2: int):
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
        return adosc <= 0

    all_params_filter_volume_short['pvi_lower_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def pvi_lower_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        pvi = PVI(close, volume)
        pvi_ma = MA(pvi, N1, T3)
        pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
        return pvi <= pvi_ma_shift

    all_params_filter_volume_short['nvi_lower_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def nvi_lower_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        nvi = NVI(close, volume)
        nvi_ma = MA(nvi, N1, T3)
        nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
        return nvi <= nvi_ma_shift

    all_params_filter_volume_short['pvi_lower_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
    def pvi_lower_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        volume_ma = MA(volume, N2, T3)
        pvi = PVI(close, volume_ma)
        pvi_ma = MA(pvi, N1, T3)
        return pvi <= pvi_ma

    all_params_filter_volume_short['nvi_lower_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
    def nvi_lower_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        volume_ma = MA(volume, N2, T3)
        nvi = NVI(close, volume_ma)
        nvi_ma = MA(nvi, N1, T3)
        return nvi <= nvi_ma

    all_params_filter_volume_short['mfi_lower_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def mfi_lower_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        mfi_ma = MA(mfi, N2, T3)
        return mfi <= mfi_ma

    all_params_filter_volume_short['price_lower_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_lower_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
        vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
        return close <= vwap_shift


# 波动过滤（量）
if True:
    all_params_filter_volume_vol['volume_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def volume_higher_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        volume_ma = MA(volume, N1, T3)
        volume_ma_shift = np.concatenate(([np.nan] * N2, volume_ma[:len(volume) - N2]))
        return volume > volume_ma_shift

    all_params_filter_volume_vol['volume_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def volume_lower_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        volume_ma = MA(volume, N1, T3)
        volume_ma_shift = np.concatenate(([np.nan] * N2, volume_ma[:len(volume) - N2]))
        return volume <= volume_ma_shift

    all_params_filter_volume_vol['volume_ma_fast_higher_slow'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        fast_ma = MA(volume, N1, T3)
        slow_ma = MA(volume, N2, T3)
        return fast_ma > slow_ma

    all_params_filter_volume_vol['volume_ma_fast_lower_slow'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def volume_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        fast_ma = MA(volume, N1, T3)
        slow_ma = MA(volume, N2, T3)
        return fast_ma <= slow_ma

    all_params_filter_volume_vol['volume_in_higher_price'] = {'N1': [3, 101, 1], 'N2': [0.3, 0.71, 0.02]}
    def volume_in_higher_price(market_df: pd.DataFrame, N1: int = 20, N2: float=0.5) -> np.ndarray:
        """
        成交量分布在高位的占比
            计算高价区(前50%价格区间)成交量占总成交量的比例
            比例高说明资金在高位活跃，可能为派发信号
        """
        N1 = int(N1)
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        typical_price = (high + low + close) / 3
        # 计算价格区间的中位数
        price_mid = (talib.MAX(high, N1) + talib.MIN(low, N1)) / 2
        # 创建窗口视图
        tp_windows = sliding_window_view(typical_price, N1)
        vol_windows = sliding_window_view(volume, N1)
        # 统计高价区成交量占比
        mask = tp_windows > price_mid[N1 - 1:].reshape(-1, 1)
        high_vol = np.sum(vol_windows * mask, axis=1)
        total_vol = np.sum(vol_windows, axis=1)
        ratio = np.zeros_like(high_vol, dtype=float)
        valid = total_vol > 0
        ratio[valid] = high_vol[valid] / total_vol[valid]
        # 计算成交量分布在高位的占比
        result = np.zeros_like(volume, dtype=bool)
        result[N1 - 1:] = ratio > N2
        return result

    all_params_filter_volume_vol['volume_in_lower_price'] = {'N1': [3, 101, 1], 'N2': [0.3, 0.71, 0.02]}
    def volume_in_lower_price(market_df: pd.DataFrame, N1: int = 20, N2: float=0.5) -> np.ndarray:
        N1 = int(N1)
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        typical_price = (high + low + close) / 3
        # 计算价格区间的中位数
        price_mid = (talib.MAX(high, N1) + talib.MIN(low, N1)) / 2
        # 创建窗口视图
        tp_windows = sliding_window_view(typical_price, N1)
        vol_windows = sliding_window_view(volume, N1)
        # 统计高价区成交量占比
        mask = tp_windows > price_mid[N1 - 1:].reshape(-1, 1)
        high_vol = np.sum(vol_windows * mask, axis=1)
        total_vol = np.sum(vol_windows, axis=1)
        ratio = np.zeros_like(high_vol, dtype=float)
        valid = total_vol > 0
        ratio[valid] = high_vol[valid] / total_vol[valid]
        # 计算成交量分布在高位的占比
        result = np.zeros_like(volume, dtype=bool)
        result[N1 - 1:] = ratio <= N2
        return result

    all_params_filter_volume_vol['volume_higher_channel'] = {'N1': [3, 101, 1], 'N2': [1.5, 5, 0.3], 'T3': ["EMA", "SMA"]}
    def volume_higher_channel(market_df: pd.DataFrame, N1: int, N2: float = 2.0, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        volume_ma = MA(volume, N1, T3)
        volume_std = talib.STDDEV(volume, N1)
        return volume > volume_ma + volume_std * N2


# 超买超卖过滤（量）
if True:
    all_params_filter_volume_vol['mfi_neutral'] = {'N1': [8, 101, 2], 'N2': [55, 91, 5], 'N3': lambda row: 100 - row['N2']}
    def mfi_neutral(market_df: pd.DataFrame, N1: int, N2: float, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return (mfi <= N2) & (mfi > N3)

    all_params_filter_volume_long['mfi_overbought'] = {'N1': [8, 101, 2], 'N2': [20, 81, 5]}
    def mfi_overbought(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return mfi > N2

    all_params_filter_volume_short['mfi_oversold'] = {'N1': [8, 101, 2], 'N2': [20, 81, 5]}
    def mfi_oversold(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return mfi <= N2

    all_params_filter_volume_vol['vwap_neutral'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vwap_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str="SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T4)
        atr = talib.ATR(high, low, close, timeperiod=N2)
        upper_channel = vwap + atr * N3
        lower_channel = vwap - atr * N3
        return (close <= upper_channel) & (close > lower_channel)

    all_params_filter_volume_long['vwap_overbought'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vwap_overbought(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str="SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T4)
        atr = talib.ATR(high, low, close, timeperiod=N2)
        upper_channel = vwap + atr * N3
        return close > upper_channel

    all_params_filter_volume_short['vwap_oversold'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def vwap_oversold(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str="SMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T4)
        atr = talib.ATR(high, low, close, timeperiod=N2)
        lower_channel = vwap - atr * N3
        return close <= lower_channel


# 背离过滤（量）
if True:
    all_params_filter_volume_long['obv_bullish_divergence'] = {'N1': [3, 101, 1]}
    def obv_bullish_divergence(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return (bullish_divergence_express(close, obv, lookback=N1) == 1) | (bearish_divergence_express(close, obv, lookback=N1) == 1)

    all_params_filter_volume_long['obv_bullish_divergence_2'] = {'N1': [3, 101, 1]}
    def obv_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return bullish_divergence_express(close, obv, lookback=N1) == 1

    # all_params_filter_volume_long['obv_bullish_divergence_3'] = {'N1': [3, 101, 1]}
    def obv_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return bearish_divergence_express(close, obv, lookback=N1) == 1

    all_params_filter_volume_long['mfi_bullish_divergence'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bullish_divergence(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return (bullish_divergence_express(close, mfi, lookback=N2) == 1) | (bearish_divergence_express(close, mfi, lookback=N2) == 1)

    all_params_filter_volume_long['mfi_bullish_divergence_2'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bullish_divergence_2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return bullish_divergence_express(close, mfi, lookback=N2) == 1

    # all_params_filter_volume_long['mfi_bullish_divergence_3'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bullish_divergence_3(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return bearish_divergence_express(close, mfi, lookback=N2) == 1

    all_params_filter_volume_short['obv_bearish_divergence'] = {'N1': [3, 101, 1]}
    def obv_bearish_divergence(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return (bullish_divergence_express(close, obv, lookback=N1) == -1) | (bearish_divergence_express(close, obv, lookback=N1) == -1)

    all_params_filter_volume_short['obv_bearish_divergence_2'] = {'N1': [3, 101, 1]}
    def obv_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return bullish_divergence_express(close, obv, lookback=N1) == -1

    # all_params_filter_volume_short['obv_bearish_divergence_3'] = {'N1': [3, 101, 1]}
    def obv_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        close = market_df['close'].values
        volume = market_df['volume'].values
        obv = talib.OBV(close, volume)
        return bearish_divergence_express(close, obv, lookback=N1) == -1

    all_params_filter_volume_short['mfi_bearish_divergence'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bearish_divergence(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return (bullish_divergence_express(close, mfi, lookback=N2) == -1) | (bearish_divergence_express(close, mfi, lookback=N2) == -1)

    all_params_filter_volume_short['mfi_bearish_divergence_2'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bearish_divergence_2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return bullish_divergence_express(close, mfi, lookback=N2) == -1

    # all_params_filter_volume_short['mfi_bearish_divergence_3'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
    def mfi_bearish_divergence_3(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        volume = market_df['volume'].values
        mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
        return bearish_divergence_express(close, mfi, lookback=N2) == -1

# 量价相关性



if __name__ == "__main__":

    from typing import Dict, List, Tuple, Optional

    # 回测区间
    start_index = 0
    end_index = -1

    def plot_entry_signals(
        entry_signal: np.ndarray,
        exit_signals: np.ndarray,
        close_price: np.ndarray,
        datetime_arr: np.ndarray,
        title: str = "入场和出场信号可视化",
        figsize: Tuple[int, int] = (15, 8),
    ) -> None:
        """
        绘制入场信号和出场信号的可视化图表

        参数说明：
            entry_signal: 入场信号数组 (-1, 0, 1)
            close_price: 收盘价数组（可选，用于绘制价格曲线）
            title: 图表标题
            figsize: 图表大小
        """
        length = len(entry_signal)

        # 创建图表
        fig, ax1 = plt.subplots(figsize=figsize)

        x = np.arange(length)

        # 分开多头和空头信号
        long_entries = np.where(entry_signal == 1)[0]
        short_entries = np.where(entry_signal == -1)[0]
        exit_points = np.where(exit_signals == True)[0]

        # 绘制信号
        ax1.plot(x, close_price, 'b-', alpha=0.6, linewidth=1, label='Close Price')
        ax1.scatter(x, close_price, color='blue', s=10, alpha=0.3, label='Price Points', zorder=1)

        # 标记入场信号
        if len(long_entries) > 0:
            ax1.scatter(long_entries, close_price[long_entries],
                        color='green', s=50, marker='^', zorder=5,
                        label='Long Entry', alpha=0.8)
        if len(short_entries) > 0:
            ax1.scatter(short_entries, close_price[short_entries],
                        color='red', s=50, marker='v', zorder=5,
                        label='Short Entry', alpha=0.8)

        # 标记出场信号
        if len(exit_points) > 0:
            ax1.scatter(exit_points, close_price[exit_points],
                        color='purple', s=80, marker='x', zorder=6,
                        label='Exit Signal', alpha=0.9)

        # 计算持仓状态
        position = np.zeros(length, dtype=np.int8)
        position[0] = entry_signal[0]
        is_exit = 0
        for i in range(1, length):
            if entry_signal[i] != 0:
                position[i] = entry_signal[i]
            elif is_exit == 1:
                position[i] = 0
            else:
                position[i] = position[i-1]
            if exit_signals[i]:
                is_exit = 1
            else:
                is_exit = 0

        # 绘制持仓状态
        ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == 1), color='green', alpha=0.2, label='Long Position')
        ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == -1), color='red', alpha=0.2, label='Short Position')

        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.set_xlabel('Time Index')
        ax1.set_ylabel('Price')
        ax1.set_xticks(x[::100])
        ax1.set_xticklabels(datetime_arr[::100], rotation=60)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        plt.show()

    # 加载市场数据
    mkt_path = rf"D:\lizhaoxu\code\quick_backtest\market_data\15min\comex_GCmain_15min.csv"
    mkt_data = pd.read_csv(mkt_path)
    mkt_data["datetime"] = pd.to_datetime(mkt_data["candle_begin_time"]).dt.tz_localize(None)
    mkt_data = mkt_data[["datetime", "open", "high", "low", "close", "volume"]].copy()
    mkt_data = mkt_data.iloc[start_index:end_index]
    len_data = len(mkt_data)
    print(mkt_data.head(3))
    print(mkt_data.tail(3))
    print(f"数据长度: {len_data}")

    # filter_signal = pvi_higher_ma(mkt_data, 255)
    filter_signal = slope_bullish_divergence_2(mkt_data, 30, 30)  # cci_bullish_divergence
    # filter_signal = skew_positive(mkt_data, 21, "SMA")

    prev_filter = np.concatenate([[0], filter_signal[:-1]])
    entry_signal = (filter_signal != prev_filter) & (filter_signal != 0)
    exit_signals = (filter_signal != prev_filter) & (prev_filter != 0)

    plot_entry_signals(
        entry_signal=entry_signal,
        exit_signals=exit_signals,
        close_price=mkt_data["close"].values,
        datetime_arr=mkt_data["datetime"].astype(str).values,
        title="entry_signal",
    )