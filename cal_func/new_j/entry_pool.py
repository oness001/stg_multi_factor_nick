from typing import Union
import numpy as np
import pandas as pd
import talib
import itertools

from indicators import *


def expand_params(config: dict) -> np.ndarray:
    """
    展开单个策略的参数配置，返回所有参数组合的 list of lists。

    config 示例:
        {'N1': [10, 85, 5], 'F2': [1.0, 3.0, 0.5], 'T3': ["MA", "EMA", "WMA"],
         'N4': lambda row: row['F2'] + 100, "con": ["N1", "F2", "*"]}

    - N 开头 key: int 数值，[start, stop, step] 走 np.arange（左闭右开）
    - F 开头 key: float 数值，[start, stop, step] 走 np.arange（左闭右开）
    - T 开头 key: 字符串枚举，直接遍历 list
    - 若参数值为字符串（如 'N2'），则表示引用另一个参数的值
    - 若值为 callable，则传入包含所有已计算参数的 dict，返回计算值
    - "con":     可选约束 [A_name, B_name, op]，op 支持 "<" ">" "*"
                  "<" / ">": 保留满足 A<B / A>B 的组合
                  "*":       B 被替换为 A*B，所有组合保留
    - 输出行顺序按 config 中 key 的原始顺序，con 不出现在输出中
    """
    cfg = dict(config)
    con = cfg.pop("con", None)
    keys = list(cfg.keys())

    ranges = []
    dynamic_params = {}
    for k, v in cfg.items():
        if callable(v):
            # 动态计算参数
            dynamic_params[k] = v
            ranges.append(None)  # 占位
        elif k.startswith("N") or k.startswith("F"):
            ranges.append(list(np.arange(*v)))
        elif k.startswith("T"):
            ranges.append(list(v))
        else:
            raise ValueError(f"不支持的参数名: {k}（必须以 N、F 或 T 开头）")

    # 获取所有非动态参数
    static_indices = [i for i, k in enumerate(keys) if k not in dynamic_params]
    static_keys = [keys[i] for i in static_indices]
    static_ranges = [ranges[i] for i in static_indices]

    # 生成所有静态参数组合
    static_combos = list(itertools.product(*static_ranges))

    def _round_floats(row):
        return [round(x, 4) if isinstance(x, float) else x for x in row]

    def build_full_row(static_row):
        """根据静态参数构建完整行，计算所有动态参数"""
        full_row = [None] * len(keys)
        row_dict = {}

        # 1. 填充静态参数
        for i, k in enumerate(keys):
            if k not in dynamic_params:
                idx = static_keys.index(k)
                full_row[i] = static_row[idx]
                row_dict[k] = full_row[i]

        # 2. 计算动态参数（按依赖顺序迭代）
        # 对于简单的依赖，一次迭代就够了；复杂依赖可能需要多次
        for _ in range(len(dynamic_params) + 1):
            for i, k in enumerate(keys):
                if k in dynamic_params and full_row[i] is None:
                    try:
                        result = dynamic_params[k](row_dict)
                        full_row[i] = result
                        row_dict[k] = result
                    except (KeyError, TypeError):
                        # 依赖参数还未计算，跳过
                        pass

        # 检查是否所有参数都已计算
        for i, val in enumerate(full_row):
            if val is None:
                raise ValueError(f"无法计算参数 {keys[i]}（可能缺少依赖）")

        return full_row

    result_list = []
    for static_row in static_combos:
        _row = list(static_row)
        # 应用约束
        if con is not None:
            a_name, b_name, op = con
            iA = keys.index(a_name)
            iB = keys.index(b_name)

            if op == "<":
                if not (_row[iA] < _row[iB]):
                    continue
            elif op == ">":
                if not (_row[iA] > _row[iB]):
                    continue
            elif op == "*":
                value = _row[iA] * _row[iB]
                if value == 0:
                    _row[iB] = 0  # 定义滞后值
                else:
                    _row[iB] = max(2, round(_row[iA] * _row[iB]))  # 仅用于定义 timeperiod ，因此必须为大于等于 2 的整数
            else:
                raise ValueError(f"不支持的运算符: {op}")

        full_row = build_full_row(_row)
        result_list.append(_round_floats(full_row))
    result_array = np.unique(result_list, axis=0)

    return result_array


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

all_params_entry_price_long = {}
all_params_entry_price_short = {}
all_params_entry_price_vol = {}

all_params_entry_volume_long = {}
all_params_entry_volume_short = {}
all_params_entry_volume_vol = {}


def no_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([False] * len(market_df))

def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([True] * len(market_df))


# 多头趋势入场（价）
if True:
    all_params_entry_price_long['price_crossover_max'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def price_crossover_max(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        price_max = talib.MAX(price, timeperiod=N1)
        price_max_shift = np.concatenate(([np.nan] * N2, price_max[:len(price) - N2]))
        return crossover(price, price_max_shift)

    all_params_entry_price_long['price_crossover_min'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def price_crossover_min(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        price_min = talib.MIN(price, timeperiod=N1)
        price_min_shift = np.concatenate(([np.nan] * N2, price_min[:len(price) - N2]))
        return crossover(price, price_min_shift) & (talib.MOM(price_min_shift, N1) >= 0)

    all_params_entry_price_long['roc_crossover0'] = {'N1': [8, 101, 1]}
    def roc_crossover0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return crossover(roc, 0)

    all_params_entry_price_long['aroon_diff_crossover0'] = {'N1': [8, 101, 1]}
    def aroon_diff_crossover0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return crossover(aroon_diff, 0)

    all_params_entry_price_long['price_crossover_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_crossover_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, T3)
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return crossover(price, price_ma_shift) & increase(price, N1)

    all_params_entry_price_long['price_crossover_ma_2'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_crossover_ma_2(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (crossover(price, price_ma_shift) & increase(price_ma_shift, N1)) | (start_increase(price_ma_shift, N1) & (price > price_ma_shift))

    all_params_entry_price_long['ma_fast_crossover_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_crossover_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return crossover(fast_ma, slow_ma) & increase(fast_ma, N1)

    all_params_entry_price_long['ma_fast_crossover_slow_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_crossover_slow_2(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return (crossover(fast_ma, slow_ma) & increase(fast_ma, N1)) | (start_increase(fast_ma, N1) & (fast_ma > slow_ma))

    all_params_entry_price_long['smacd_start_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_start_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return start_increase(macd_line, N1)

    all_params_entry_price_long['emacd_start_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_start_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return start_increase(macd_line, N1)

    all_params_entry_price_long['smacd_histogram_start_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_start_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return start_increase(histogram, N1)

    all_params_entry_price_long['smacd_histogram_start_increase_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_start_increase_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.SMA(price, N1)
        return (start_increase(histogram, N1) & increase(fast_ma, N1)) | (start_increase(fast_ma, N1) & increase(histogram, N1))

    all_params_entry_price_long['smacd_crossover_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_crossover_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return crossover(histogram, 0)

    all_params_entry_price_long['smacd_crossover_signal_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_crossover_signal_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.SMA(price, N1)
        return crossover(histogram, 0) & increase(fast_ma, N1)

    all_params_entry_price_long['emacd_histogram_start_increase'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_start_increase(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return start_increase(histogram, N1)

    all_params_entry_price_long['emacd_histogram_start_increase_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_start_increase_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.EMA(price, N1)
        return (start_increase(histogram, N1) & increase(fast_ma, N1)) | (start_increase(fast_ma, N1) & increase(histogram, N1))

    all_params_entry_price_long['emacd_crossover_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_crossover_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return crossover(histogram, 0)

    all_params_entry_price_long['emacd_crossover_signal_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_crossover_signal_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.EMA(price, N1)
        return crossover(histogram, 0) & increase(fast_ma, N1)

    all_params_entry_price_long['trix_crossover0'] = {'N1': [3, 101, 1]}
    def trix_crossover0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return crossover(trix, 0)

    all_params_entry_price_long['trix_start_increase'] = {'N1': [3, 101, 1]}
    def trix_start_increase(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return start_increase(trix, N1)

    all_params_entry_price_long['trix_crossover_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_crossover_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return crossover(trix, signal_line)

    all_params_entry_price_long['adx_plus_crossover_minus'] = {'N1': [8, 101, 1]}
    def adx_plus_crossover_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return crossover(plus_di, minus_di)

    all_params_entry_price_long['tsi_crossover_signal'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [3, 40, 3], 'T4': ["EMA"], "con": ('N1', 'N2', '*')}
    def tsi_crossover_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return crossover(tsi, signal_line)

    all_params_entry_price_long['rsi_fast_crossover_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_crossover_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=N2)
        return crossover(fast_rsi, slow_rsi)

    all_params_entry_price_long['supertrend_long_signal'] = {'N1': [8, 101, 3], 'N2': [1.5, 5, 0.3]}
    def supertrend_long_signal(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        trend_shift1 = np.concatenate(([np.nan], trend[:-1]))
        return (trend == 1) & (trend_shift1 == -1)

    all_params_entry_price_long['ma_atr_long_signal'] = {'N1': [15, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
    def ma_atr_long_signal(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        direction_shift1 = np.concatenate(([np.nan], direction[:-1]))
        return (direction == 1) & (direction_shift1 == -1)

    all_params_entry_price_long['stoch_k_crossover_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_k_crossover_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return crossover(slowk, slowd)

    all_params_entry_price_long['stoch_k_crossover_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [10.0, 45.0, 5]}
    def stoch_k_crossover_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20.0) -> np.ndarray:
        """低于 oversold_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        cross_signal = crossover(slowk, slowd)
        armed = slowk <= N4
        state = np.zeros_like(slowk, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(slowk)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_long['kdj_k_crossover_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_k_crossover_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return crossover(k, d)

    all_params_entry_price_long['kdj_k_crossover_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [10.0, 45.0, 5]}
    def kdj_k_crossover_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20.0) -> np.ndarray:
        """低于 oversold_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        cross_signal = crossover(k, d)
        armed = k <= N4
        state = np.zeros_like(k, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(k)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_long['smi_k_crossover_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_k_crossover_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return crossover(smi, slowd)

    all_params_entry_price_long['smi_k_crossover_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [10.0, 45.0, 5], 'T5': ["EMA"]}
    def smi_k_crossover_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = -20.0, T5: str = "EMA") -> np.ndarray:
        """低于 oversold_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T5)
        cross_signal = crossover(smi, slowd)
        armed = smi <= N4
        state = np.zeros_like(smi, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(smi)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_long['rvi_crossover_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_crossover_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossover(rvi, signal_line)

    all_params_entry_price_long['tsi_crossover0'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def tsi_crossover0(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, T3: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossover(tsi, 0)

    all_params_entry_price_long['rsi_crossover50'] = {'N1': [8, 101, 1]}
    def rsi_crossover50(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return crossover(rsi, 50)

    all_params_entry_price_long['stoch_k_crossover50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def stoch_k_crossover50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return crossover(slowk, 50)

    all_params_entry_price_long['stoch_d_crossover50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_d_crossover50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return crossover(slowd, 50)

    all_params_entry_price_long['kdj_k_crossover50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def kdj_k_crossover50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k , _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return crossover(k, 50)

    all_params_entry_price_long['kdj_d_crossover50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_d_crossover50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return crossover(d, 50)

    all_params_entry_price_long['smi_k_crossover0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def smi_k_crossover0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
        return crossover(smi, 0)

    all_params_entry_price_long['smi_d_crossover0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_d_crossover0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return crossover(slowd, 0)

    all_params_entry_price_long['rvi_crossover0'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def rvi_crossover0(market_df: pd.DataFrame, N1: int = 5, T2: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T2)
        return crossover(rvi, 0)

    all_params_entry_price_long['cci_crossover_ma'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def cci_crossover_ma(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        cci_ma = MA(cci, N1, T2)
        return crossover(cci, cci_ma)

    all_params_entry_price_long['rvi_signal_crossover0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_signal_crossover0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossover(signal_line, 0)

    all_params_entry_price_long['bb_price_crossover_low'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossover_low(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossover(price, lower_band)

    all_params_entry_price_long['bb_price_crossover_low_2'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossover_low_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossover(price, lower_band) & increase(lower_band, N1)

    all_params_entry_price_long['bb_price_crossover_high'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossover_high(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossover(price, upper_band)

    all_params_entry_price_long['bb_price_crossover_high_2'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossover_high_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossover(price, upper_band) & increase(upper_band, N1)

    all_params_entry_price_long['kc_price_crossover_low'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossover_low(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossover(close, lower_band)

    all_params_entry_price_long['kc_price_crossover_low_2'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossover_low_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossover(close, lower_band) & increase(lower_band, N1)

    all_params_entry_price_long['kc_price_crossover_high'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossover_high(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossover(close, upper_band)

    all_params_entry_price_long['kc_price_crossover_high_2'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossover_high_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossover(close, upper_band) & increase(upper_band, N1)

    all_params_entry_price_long['second_wave_trend_1'] = {'N1': [8, 100, 1]}
    def second_wave_trend_1(market_df: pd.DataFrame, N1: int = 8) -> np.ndarray:
        """
        自定义趋势第二波段入场指标 1
        """

        def cond0_vectorized(is_negative: np.ndarray, window_size: int):
            """
            使用累积和完全向量化，无任何循环
            等价于 is_negative.rolling(window_size).sum() == 0
            """
            # 计算前缀和
            prefix_sum = np.cumsum(is_negative)

            # 初始化结果数组
            result = np.zeros(len(is_negative), dtype=bool)

            # 前 window_size-1 个位置：直接检查前缀和
            valid_indices = np.arange(min(window_size - 1, len(is_negative)))
            result[valid_indices] = prefix_sum[valid_indices] == 0

            # 后续位置：窗口和 = prefix_sum[i] - prefix_sum[i-window_size]
            if len(is_negative) >= window_size:
                window_sums = prefix_sum[window_size-1:] - np.concatenate(([0], prefix_sum[:-window_size]))
                result[window_size-1:] = window_sums == 0

            return result

        price = market_df['close'].values
        fast_ma = talib.EMA(price, timeperiod=N1)
        slow_ma = talib.EMA(fast_ma, timeperiod=N1)

        fast_ma_slope = np.diff(fast_ma, prepend=np.nan)
        slow_ma_slope = np.diff(slow_ma, prepend=np.nan)
        fast_ma_slope_abs = np.abs(fast_ma_slope)
        slow_ma_slope_abs = np.abs(slow_ma_slope)

        is_negative = slow_ma_slope <= 0
        cond0 = cond0_vectorized(is_negative, N1)  # slow_ma 持续上涨
        cond1 = decrease(slow_ma_slope_abs, N1*2)  # slow_ma 斜率变缓
        cond2 = fast_ma_slope <= 0                 # fast_ma 下跌
        cond3 = decrease(fast_ma_slope_abs, N1)    # fast_ma 斜率变缓
        cond4 = increase(price, int(N1/2))         # 价格 上涨

        entry_cond = cond0 & cond1 & cond2 & cond3 & cond4

        return entry_cond

    all_params_entry_price_long['second_wave_trend_2'] = {'N1': [8, 100, 1]}
    def second_wave_trend_2(market_df: pd.DataFrame, N1: int = 8) -> np.ndarray:
        """
        自定义趋势第二波段入场指标 2
        相比指标 1 ，指标 2 的入场条件更宽松，交易次数大约翻倍
        """

        def cond0_vectorized(is_negative: np.ndarray, window_size: int):
            """
            使用累积和完全向量化，无任何循环
            等价于 is_negative.rolling(window_size).sum() == 0
            """
            # 计算前缀和
            prefix_sum = np.cumsum(is_negative)

            # 初始化结果数组
            result = np.zeros(len(is_negative), dtype=bool)

            # 前 window_size-1 个位置：直接检查前缀和
            valid_indices = np.arange(min(window_size - 1, len(is_negative)))
            result[valid_indices] = prefix_sum[valid_indices] == 0

            # 后续位置：窗口和 = prefix_sum[i] - prefix_sum[i-window_size]
            if len(is_negative) >= window_size:
                window_sums = prefix_sum[window_size-1:] - np.concatenate(([0], prefix_sum[:-window_size]))
                result[window_size-1:] = window_sums == 0

            return result

        price = market_df['close'].values
        fast_ma = talib.EMA(price, timeperiod=N1)
        slow_ma = talib.EMA(fast_ma, timeperiod=N1)

        fast_ma_slope = np.diff(fast_ma, prepend=np.nan)
        slow_ma_slope = np.diff(slow_ma, prepend=np.nan)
        fast_ma_slope_abs = np.abs(fast_ma_slope)
        slow_ma_slope_abs = np.abs(slow_ma_slope)
        fast_ma_shift_slope = np.concatenate(([np.nan], fast_ma_slope[:-1]))
        slow_ma_shift_slope_abs = np.concatenate(([np.nan], slow_ma_slope_abs[:-1]))

        is_negative = slow_ma_slope <= 0
        cond0 = cond0_vectorized(is_negative, N1)        # slow_ma 持续上涨
        cond1 = decrease(slow_ma_shift_slope_abs, N1*2)  # slow_ma_shift 斜率变缓
        cond2 = fast_ma_shift_slope <= 0                 # fast_ma_shift 下跌
        cond3 = decrease(fast_ma_slope_abs, N1)          # fast_ma 斜率变缓

        entry_cond = cond0 & cond1 & cond2 & cond3

        return entry_cond


# 空头趋势入场（价）
if True:
    all_params_entry_price_short['price_crossunder_min'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def price_crossunder_min(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        price_min = talib.MIN(price, timeperiod=N1)
        price_min_shift = np.concatenate(([np.nan] * N2, price_min[:len(price) - N2]))
        return crossunder(price, price_min_shift)

    all_params_entry_price_short['price_crossunder_max'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def price_crossunder_max(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        price_max = talib.MAX(price, timeperiod=N1)
        price_max_shift = np.concatenate(([np.nan] * N2, price_max[:len(price) - N2]))
        return crossunder(price, price_max_shift) & (talib.MOM(price_max_shift, N1) <= 0)

    all_params_entry_price_short['roc_crossunder0'] = {'N1': [8, 101, 1]}
    def roc_crossunder0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        roc = talib.ROC(price, timeperiod=N1)
        return crossunder(roc, 0)

    all_params_entry_price_short['aroon_diff_crossunder0'] = {'N1': [8, 101, 1]}
    def aroon_diff_crossunder0(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
        aroon_diff = aroon_up - aroon_down
        return crossunder(aroon_diff, 0)

    all_params_entry_price_short['price_crossunder_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def price_crossunder_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, T3)
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return crossunder(price, price_ma_shift) & decrease(price, N1)

    all_params_entry_price_short['price_crossunder_ma_2'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], "con": ('N1', 'N2', '*')}
    def price_crossunder_ma_2(market_df: pd.DataFrame, N1: int, N2: int = 0) -> np.ndarray:
        price = market_df['close'].values
        price_ma = MA(price, N1, "SMA")
        price_ma_shift = np.concatenate(([np.nan] * N2, price_ma[:len(price) - N2]))
        return (crossunder(price, price_ma_shift) & decrease(price_ma_shift, N1)) | (start_decrease(price_ma_shift, N1) & (price <= price_ma_shift))

    all_params_entry_price_short['ma_fast_crossunder_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_crossunder_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return crossunder(fast_ma, slow_ma) & decrease(fast_ma, N1)

    all_params_entry_price_short['ma_fast_crossunder_slow_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def ma_fast_crossunder_slow_2(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
        price = market_df['close'].values
        fast_ma = MA(price, N1, T3)
        slow_ma = MA(price, N2, T3)
        return (crossunder(fast_ma, slow_ma) & decrease(fast_ma, N1)) | (start_decrease(fast_ma, N1) & (fast_ma <= slow_ma))

    all_params_entry_price_short['smacd_start_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def smacd_start_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return start_decrease(macd_line, N1)

    all_params_entry_price_short['emacd_start_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def emacd_start_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=9)
        return start_decrease(macd_line, N1)

    all_params_entry_price_short['smacd_histogram_start_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_start_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return start_decrease(histogram, N1)

    all_params_entry_price_short['smacd_histogram_start_decrease_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_histogram_start_decrease_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.SMA(price, N1)
        return (start_decrease(histogram, N1) & decrease(fast_ma, N1)) | (start_decrease(fast_ma, N1) & decrease(histogram, N1))

    all_params_entry_price_short['smacd_crossunder_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_crossunder_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return crossunder(histogram, 0)

    all_params_entry_price_short['smacd_crossunder_signal_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def smacd_crossunder_signal_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = SMACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.SMA(price, N1)
        return crossunder(histogram, 0) & decrease(fast_ma, N1)

    all_params_entry_price_short['emacd_histogram_start_decrease'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_start_decrease(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return start_decrease(histogram, N1)

    all_params_entry_price_short['emacd_histogram_start_decrease_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_histogram_start_decrease_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.EMA(price, N1)
        return (start_decrease(histogram, N1) & decrease(fast_ma, N1)) | (start_decrease(fast_ma, N1) & decrease(histogram, N1))

    all_params_entry_price_short['emacd_crossunder_signal'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_crossunder_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2,  signalperiod=N3)
        return crossunder(histogram, 0)

    all_params_entry_price_short['emacd_crossunder_signal_2'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'N3': [9, 50, 3], "con": ('N1', 'N2', '*')}
    def emacd_crossunder_signal_2(market_df: pd.DataFrame, N1: int = 12, N2: int = 26, N3: int = 9) -> np.ndarray:
        price = market_df['close'].values
        macd_line, signal_line, histogram = talib.MACD(price, fastperiod=N1, slowperiod=N2, signalperiod=N3)
        fast_ma = talib.EMA(price, N1)
        return crossunder(histogram, 0) & decrease(fast_ma, N1)

    all_params_entry_price_short['trix_crossunder0'] = {'N1': [3, 101, 1]}
    def trix_crossunder0(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return crossunder(trix, 0)

    all_params_entry_price_short['trix_start_decrease'] = {'N1': [3, 101, 1]}
    def trix_start_decrease(market_df: pd.DataFrame, N1: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        return start_decrease(trix, N1)

    all_params_entry_price_short['trix_crossunder_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def trix_crossunder_signal(market_df: pd.DataFrame, N1: int = 12, N2: int = 12) -> np.ndarray:
        price = market_df['close'].values
        trix = talib.TRIX(price, timeperiod=N1)
        signal_line = talib.EMA(trix, timeperiod=N2)
        return crossunder(trix, signal_line)

    all_params_entry_price_short['adx_plus_crossunder_minus'] = {'N1': [8, 101, 1]}
    def adx_plus_crossunder_minus(market_df: pd.DataFrame, N1: int = 14) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        plus_di = talib.PLUS_DI(high, low, close, timeperiod=N1)
        minus_di = talib.MINUS_DI(high, low, close, timeperiod=N1)
        return crossunder(plus_di, minus_di)

    all_params_entry_price_short['tsi_crossunder_signal'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [3, 40, 3], 'T4': ["EMA"], "con": ('N1', 'N2', '*')}
    def tsi_crossunder_signal(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: int = 13, T4: str = "EMA") -> np.ndarray:
        close = market_df['close'].values
        tsi = TSI(close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
        signal_line = MA(tsi, N3, T4)
        return crossunder(tsi, signal_line)

    all_params_entry_price_short['rsi_fast_crossunder_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
    def rsi_fast_crossunder_slow(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        price = market_df['close'].values
        fast_rsi = talib.RSI(price, timeperiod=N1)
        slow_rsi = talib.RSI(price, timeperiod=N2)
        return crossunder(fast_rsi, slow_rsi)

    all_params_entry_price_short['supertrend_short_signal'] = {'N1': [8, 101, 3], 'N2': [1.5, 5, 0.3]}
    def supertrend_short_signal(market_df: pd.DataFrame, N1: int = 10, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        supertrend, trend = SuperTrend(high, low, close, int(N1), N2)
        trend_shift1 = np.concatenate(([np.nan], trend[:-1]))
        return (trend == -1) & (trend_shift1 == 1)

    all_params_entry_price_short['ma_atr_short_signal'] = {'N1': [15, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
    def ma_atr_short_signal(market_df: pd.DataFrame, N1: int = 140, N2: int = 70, N3: float = 1.5) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        direction = Ma_Atr_Direction(high, low, close, N1, N2, N3)
        direction_shift1 = np.concatenate(([np.nan], direction[:-1]))
        return (direction == -1) & (direction_shift1 == 1)

    all_params_entry_price_short['stoch_k_crossunder_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_k_crossunder_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return crossunder(slowk, slowd)

    all_params_entry_price_short['stoch_k_crossunder_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [55.0, 90.0, 5]}
    def stoch_k_crossunder_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80.0) -> np.ndarray:
        """高于 overbought_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        cross_signal = crossunder(slowk, slowd)
        armed = slowk > N4
        state = np.zeros_like(slowk, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(slowk)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_short['kdj_k_crossunder_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_k_crossunder_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return crossunder(k, d)

    all_params_entry_price_short['kdj_k_crossunder_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [55.0, 90.0, 5]}
    def kdj_k_crossunder_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 80.0) -> np.ndarray:
        """高于 overbought_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        cross_signal = crossunder(k, d)
        armed = k > N4
        state = np.zeros_like(k, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(k)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_short['smi_k_crossunder_d'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_k_crossunder_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return crossunder(smi, slowd)

    all_params_entry_price_short['smi_k_crossunder_d_2'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [55.0, 90.0, 5], 'T5': ["EMA"]}
    def smi_k_crossunder_d_2(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 20.0, T5: str = "EMA") -> np.ndarray:
        """高于 overbought_threshold 就上膛，金叉后清膛"""
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T5)
        cross_signal = crossunder(smi, slowd)
        armed = smi > N4
        state = np.zeros_like(smi, dtype=bool)   # 状态向量：False 未上膛， True 已上膛
        final_signal = np.zeros_like(cross_signal, dtype=bool)
        for i in range(len(smi)):
            if i == 0:
                state[i] = True if armed[i] else False
            else:
                # 遇到金叉且当前已上膛 → 触发信号后清膛
                if cross_signal[i] and state[i-1]:
                    state[i] = False  # 清膛
                    final_signal[i] = True
                elif armed[i]:
                    state[i] = True  # 上膛
                else:
                    state[i] = state[i-1]
        return final_signal

    all_params_entry_price_short['rvi_crossunder_signal'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_crossunder_signal(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossunder(rvi, signal_line)

    all_params_entry_price_short['tsi_crossunder0'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
    def tsi_crossunder0(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, T3: str = "EMA") -> np.ndarray:
        price = market_df['close'].values
        tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossunder(tsi, 0)

    all_params_entry_price_short['rsi_crossunder50'] = {'N1': [8, 101, 1]}
    def rsi_crossunder50(market_df: pd.DataFrame, N1: int) -> np.ndarray:
        price = market_df['close'].values
        rsi = talib.RSI(price, timeperiod=N1)
        return crossunder(rsi, 50)

    all_params_entry_price_short['stoch_k_crossunder50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def stoch_k_crossunder50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
        return crossunder(slowk, 50)

    all_params_entry_price_short['stoch_d_crossunder50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def stoch_d_crossunder50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
        return crossunder(slowd, 50)

    all_params_entry_price_short['kdj_k_crossunder50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3]}
    def kdj_k_crossunder50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        k , _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
        return crossunder(k, 50)

    all_params_entry_price_short['kdj_d_crossunder50'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.1, 1.1, 0.1], "con": ('N2', 'N3', '*')}
    def kdj_d_crossunder50(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
        return crossunder(d, 50)

    all_params_entry_price_short['smi_k_crossunder0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def smi_k_crossunder0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
        return crossunder(smi, 0)

    all_params_entry_price_short['smi_d_crossunder0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [0.6, 2.1, 0.2], 'T4': ["EMA"], "con": ('N1', 'N3', '*')}
    def smi_d_crossunder0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
        return crossunder(slowd, 0)

    all_params_entry_price_short['rvi_crossover0'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def rvi_crossunder0(market_df: pd.DataFrame, N1: int = 5, T2: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T2)
        return crossunder(rvi, 0)

    all_params_entry_price_short['cci_crossunder_ma'] = {'N1': [8, 101, 1], 'T2': ["EMA", "SMA"]}
    def cci_crossunder_ma(market_df: pd.DataFrame, N1: int, T2: str = "EMA") -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        cci = talib.CCI(high, low, close, timeperiod=N1)
        cci_ma = MA(cci, N1, T2)
        return crossunder(cci, cci_ma)

    all_params_entry_price_short['rvi_signal_crossunder0'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'T3': ["EMA", "SMA"]}
    def rvi_signal_crossunder0(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, T3: str = "EMA") -> np.ndarray:
        open = market_df['open'].values
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T3)
        return crossunder(signal_line, 0)

    all_params_entry_price_short['bb_price_crossunder_low'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossunder_low(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossunder(price, lower_band)

    all_params_entry_price_short['bb_price_crossunder_low_2'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossunder_low_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossunder(price, lower_band) & decrease(lower_band, N1)

    all_params_entry_price_short['bb_price_crossunder_high'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossunder_high(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossunder(price, upper_band)

    all_params_entry_price_short['bb_price_crossunder_high_2'] = {'N1': [15, 101, 1], 'N2': [1.5, 5, 0.3]}
    def bb_price_crossunder_high_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
        price = market_df['close'].values
        upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
        return crossunder(price, upper_band) & decrease(upper_band, N1)

    all_params_entry_price_short['kc_price_crossunder_low'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossunder_low(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossunder(close, lower_band)

    all_params_entry_price_short['kc_price_crossunder_low_2'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossunder_low_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossunder(close, lower_band) & decrease(lower_band, N1)

    all_params_entry_price_short['kc_price_crossunder_high'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossunder_high(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossunder(close, upper_band)

    all_params_entry_price_short['kc_price_crossunder_high_2'] = {'N1': [15, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
    def kc_price_crossunder_high_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
        return crossunder(close, upper_band) & decrease(upper_band, N1)


# 波动入场（价）
if True:
    all_params_entry_price_vol['mass_crossover1'] = {'N1': [8, 101, 3], 'N2': [8, 101, 3]}
    def mass_crossover1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return crossover(mass, 1)

    all_params_entry_price_vol['mass_crossunder1'] = {'N1': [8, 101, 3], 'N2': [8, 101, 3]}
    def mass_crossunder1(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        mass = MASS(high, low, close, firstperiod=N1, secondperiod=N2)
        return crossunder(mass, 1)

    all_params_entry_price_vol['adx_crossover_threshold'] = {'N1': [8, 101, 3], 'N2': [0, 55, 3]}
    def adx_crossover_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return crossover(adx, N2)

    all_params_entry_price_vol['adx_crossunder_threshold'] = {'N1': [8, 101, 3], 'N2': [0, 55, 3]}
    def adx_crossunder_threshold(market_df: pd.DataFrame, N1: int = 14, N2: float = 25) -> np.ndarray:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        adx = talib.ADX(high, low, close, timeperiod=N1)
        return crossunder(adx, N2)


# 波动入场（量）
if True:
    all_params_entry_volume_vol['volume_crossover_ma'] = {'N1': [3, 101, 1], 'N2': [1, 3, 0.2], 'T3': ["EMA", "SMA"]}
    def volume_crossover_ma(market_df: pd.DataFrame, N1: int, N2: float, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        volume_ma = MA(volume, N1, T3)
        return crossover(volume, volume_ma * N2)

    all_params_entry_volume_vol['volume_crossunder_ma'] = {'N1': [3, 101, 1], 'N2': [1, 3, 0.2], 'T3': ["EMA", "SMA"]}
    def volume_crossunder_ma(market_df: pd.DataFrame, N1: int, N2: float, T3: str = "SMA") -> np.ndarray:
        volume = market_df['volume'].values
        volume_ma = MA(volume, N1, T3)
        return crossunder(volume, volume_ma / N2)

    all_params_entry_volume_vol['volume_crossover_max'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def volume_crossover_max(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        volume = market_df['volume'].values
        volume_max = talib.MAX(volume, timeperiod=N1)
        volume_max_shift = np.concatenate(([np.nan] * N2, volume_max[:len(volume) - N2]))
        return crossover(volume, volume_max_shift)

    all_params_entry_volume_vol['volume_crossunder_min'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
    def volume_crossunder_min(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
        volume = market_df['volume'].values
        volume_min = talib.MIN(volume, timeperiod=N1)
        volume_min_shift = np.concatenate(([np.nan] * N2, volume_min[:len(volume) - N2]))
        return crossunder(volume, volume_min_shift)


if __name__ == "__main__":
    pass