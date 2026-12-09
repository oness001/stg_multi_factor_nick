"""过滤条件函数"""
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
from numpy.lib.stride_tricks import sliding_window_view
import brisk
import numpy as np
import pandas as pd
import talib
import itertools
from datetime import datetime

from loguru import logger

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")  # INFO, DEBUG

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

# 添加项目根目录到 Python 路径
PROJECT_ROOT = os.path.dirname(__file__)
sys.path.append(PROJECT_ROOT)


# ==================== 函数式管道辅助函数 ====================
def pipeline(data, *funcs):
    """
    函数式管道，将数据依次通过多个函数处理

    Args:
        data: 初始数据
        *funcs: 处理函数序列

    Returns:
        经过所有函数处理后的最终数据

    Examples:
        # 等价于: result = func3(func2(func1(data)))
        result = pipeline(data, func1, func2, func3)

        # 或者用lambda
        result = pipeline(
            data,
            lambda x: filter_data(x, condition),
            lambda x: transform_data(x, params),
            lambda x: save_results(x, path)
        )
    """
    from functools import reduce
    return reduce(lambda acc, f: f(acc), funcs, data)


def compose(*funcs):
    """
    函数组合，返回一个新的组合函数

    Args:
        *funcs: 要组合的函数序列

    Returns:
        组合后的函数

    Examples:
        # 创建组合函数
        process = compose(filter_func, transform_func, save_func)

        # 使用组合函数
        result = process(data)
    """

    def composed(data):
        return pipeline(data, *funcs)

    return composed


def curry(func, *args):
    """
    简单的柯里化支持

    Args:
        func: 要柯里化的函数
        *args: 已提供的参数

    Returns:
        如果参数不足，返回部分应用的函数；否则调用原函数
    """
    from functools import partial

    # 如果参数已足够，直接调用
    if len(args) >= func.__code__.co_argcount:
        return func(*args)

    # 否则返回部分应用的函数
    return partial(func, *args)


# ==================== 配置管理辅助函数 ====================
def create_config_dict(**configs):
    """
    创建配置字典，便于管理和外部化

    Args:
        **configs: 配置项键值对

    Returns:
        配置字典

    Examples:
        config = create_config_dict(
            market_config={'symbols': ['GCmain'], 'frequency': '15min'},
            backtest_config={'fees': 0.0005, 'rf': 0.00},
            constraint_config=[{"name": "calmar比率", "threshold": 1, "direction": 1},]
        )
    """
    return configs


def merge_configs(*config_dicts):
    """
    合并多个配置字典，后面的覆盖前面的

    Args:
        *config_dicts: 配置字典序列

    Returns:
        合并后的配置字典
    """
    result = {}
    for config_dict in config_dicts:
        result.update(config_dict)
    return result


def save_config_to_json(config_dict, file_path):
    """将配置保存到JSON文件"""
    import json
    from datetime import datetime as dt

    def json_serializer(obj):
        """JSON序列化处理器"""
        if isinstance(obj, dt):
            return obj.isoformat()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        else:
            return str(obj)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False, default=json_serializer)
        logger.info(f"配置已保存到: {file_path}")
        return True
    except Exception as e:
        logger.error(f"保存配置失败: {e}")
        return False


def load_config_from_json(file_path):
    """从JSON文件加载配置"""
    import json
    from datetime import datetime

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # 转换datetime字符串回datetime对象
        def datetime_converter(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, str) and 'T' in value:
                        try:
                            obj[key] = datetime.fromisoformat(value)
                        except ValueError:
                            pass
            return obj

        return datetime_converter(config)
    except Exception as e:
        logger.error(f"加载配置失败: {e}")
        return None


# 指标池
if True:

    def ffill_numpy(arr: np.ndarray, limit: Optional[int] = None) -> np.ndarray:
        """
        Numpy 版前向填充（等效于 pandas ffill）
        对 NaN 值用最近的有效值填充；全 NaN 的前缀部分保留 NaN。
        """
        mask = np.isnan(arr)
        if not mask.any():
            return arr.copy()

        # 前向填充主体
        idx = np.arange(len(arr))
        last_valid_idx = np.where(~mask, idx, 0)
        np.maximum.accumulate(last_valid_idx, out=last_valid_idx)
        result = arr[last_valid_idx]  # 花式索引：取出最近的有效值

        # 超出 limit 的 NaN 恢复为 NaN
        if limit is not None:
            dist = idx - last_valid_idx
            result[(dist > limit) & mask] = np.nan

        return result


    # 价
    if True:
        def MA(
                array: np.ndarray,
                timeperiod: int,
                MA_Type: str
        ) -> np.ndarray:
            if MA_Type == 'SMA':
                return talib.SMA(array, timeperiod=timeperiod)
            elif MA_Type == 'EMA':
                return talib.EMA(array, timeperiod=timeperiod)
            elif MA_Type == 'WMA':
                return talib.WMA(array, timeperiod=timeperiod)
            raise ValueError(f"Unsupported MA_Type: {MA_Type}")


        def EMA_SLOPE(
                close: np.ndarray,
                timeperiod: int = 20
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            均线斜率（EMA_SLOPE）
            计算方法：EMA_SLOPE = (Price_EMA - Price_EMA_shift) / 1
            其中 Price_EMA_shift 是 1 期前的价格
            """
            n = len(close)
            if n < timeperiod + 1:
                return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)

            ma = talib.EMA(close, timeperiod=timeperiod)
            ma_shift = np.concatenate(([np.nan], ma[:-1]))
            ma_slope = ma - ma_shift
            return ma, ma_slope


        def ATR(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                timeperiod: int = 14
        ) -> np.ndarray:
            """
            平均真实波动范围（Average True Range, ATR）
            talib.ATR(high, low, close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            prev_close = np.concatenate(([np.nan], close[:-1]))
            tr = np.maximum.reduce([
                high - low,
                np.abs(high - prev_close),
                np.abs(low - prev_close)
            ])
            atr = MA(tr, timeperiod, "EMA")

            return atr


        def MASS(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                firstperiod: int = 9,
                secondperiod: int = 25,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            梅斯线 (Mass Index)
            """
            n = len(close)
            if n < firstperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            prev_close = np.concatenate(([np.nan], close[:-1]))
            tr = np.maximum.reduce([
                high - low,
                np.abs(high - prev_close),
                np.abs(low - prev_close)
            ])
            ma1 = MA(tr, firstperiod, MA_Type)
            ma2 = MA(ma1, firstperiod, MA_Type)
            mask = ma2 > 1e-11
            ratio = np.zeros_like(ma1, dtype=np.float64)
            ratio[mask] = ma1[mask] / ma2[mask]
            mass = MA(ratio, secondperiod, MA_Type)

            return mass


        def BBANDS(
                close: np.ndarray,
                timeperiod: int = 20,
                nbdev: float = 2.0
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """
            布林带（Bollinger Bands）
            talib.BBANDS(close, timeperiod=timeperiod, nbdevup=nbdevup, nbdevdn=nbdevdn)
            talib 默认使用 SMA
            """
            n = len(close)
            if n < timeperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            middle_band = talib.SMA(close, timeperiod=timeperiod)
            std = talib.STDDEV(close, timeperiod=timeperiod)

            upper_band = middle_band + std * nbdev
            lower_band = middle_band - std * nbdev

            return upper_band, middle_band, lower_band


        def KChannels(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                timeperiod: int = 20,
                atr_timeperiod: int = 10,
                multiplier: float = 2.0
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """
            凯尔特通道（Keltner Channels）
            talib 的 ATR 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            middle_band = talib.EMA(close, timeperiod=timeperiod)
            atr = talib.ATR(high, low, close, timeperiod=atr_timeperiod)  # ATR(high, low, close, timeperiod=atr_timeperiod)
            upper_band = middle_band + atr * multiplier
            lower_band = middle_band - atr * multiplier

            return upper_band, middle_band, lower_band


        def ADX(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                timeperiod: int = 14
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """
            平均趋向指标（Average Directional Index, ADX）
            talib.ADX(high, low, close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod + 1:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            # 计算 ATR
            atr = ATR(high, low, close, timeperiod)
            # 计算 +DM 和 -DM
            up = np.diff(high)
            down = - np.diff(low)
            plus_dm = np.where((up > down) & (up > 0), up, 0.0)
            minus_dm = np.where((down > up) & (down > 0), down, 0.0)
            plus_dm = np.concatenate(([np.nan], plus_dm))
            minus_dm = np.concatenate(([np.nan], minus_dm))
            # 计算 +DI 和 -DI
            plus_dm_ma = MA(plus_dm, timeperiod, "EMA")
            minus_dm_ma = MA(minus_dm, timeperiod, "EMA")
            mask = atr > 1e-11
            plus_di = np.zeros_like(plus_dm_ma, dtype=np.float64)
            plus_di[mask] = 100 * (plus_dm_ma[mask] / atr[mask])
            mask = atr > 1e-11
            minus_di = np.zeros_like(minus_dm_ma, dtype=np.float64)
            minus_di[mask] = 100 * (minus_dm_ma[mask] / atr[mask])
            # 计算 ADX
            dx = 100 * (np.abs(plus_di - minus_di) / (plus_di + minus_di))
            adx = MA(dx, timeperiod, "EMA")
            return plus_di, minus_di, adx


        def TSI(
                close: np.ndarray,
                firstperiod: int = 25,
                secondperiod: int = 13,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            真正强弱指标（True Strength Index, TSI）
            """
            n = len(close)
            if n < firstperiod + secondperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            delta = np.diff(close, prepend=np.nan)
            abs_delta = np.abs(delta)

            first_delta = MA(delta, firstperiod, MA_Type)
            second_delta = MA(first_delta, secondperiod, MA_Type)

            first_abs_delta = MA(abs_delta, firstperiod, MA_Type)
            second_abs_delta = MA(first_abs_delta, secondperiod, MA_Type)

            mask = second_abs_delta > 1e-11
            tsi = np.zeros_like(second_delta, dtype=np.float64)
            tsi[mask] = 100 * (second_delta[mask] / second_abs_delta[mask])
            return tsi


        def RSI(
                close: np.ndarray,
                timeperiod: int = 14
        ) -> np.ndarray:
            """
            相对强弱指数（Relative Strength Index, RSI）
            talib.RSI(close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            delta = np.diff(close, prepend=np.nan)
            gain = np.where(delta > 0, delta, 0.0)
            loss = np.where(delta < 0, -delta, 0.0)

            avg_gain = MA(gain, timeperiod, "EMA")
            avg_loss = MA(loss, timeperiod, "EMA")

            mask = avg_loss > 1e-11
            rs = np.zeros_like(avg_gain, dtype=np.float64)
            rs[mask] = avg_gain[mask] / avg_loss[mask]
            rsi = 100 - (100 / (1 + rs))
            return rsi


        def CMO(
                close: np.ndarray,
                timeperiod: int = 14
        ) -> np.ndarray:
            """
            动量振荡器（Chande Momentum Oscillator, CMO）
            talib.CMO(close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            delta = np.diff(close)
            up = np.where(delta > 0, delta, 0.0)
            down = np.where(delta < 0, -delta, 0.0)
            up = np.concatenate(([np.nan], up))
            down = np.concatenate(([np.nan], down))

            sum_gain = MA(up, timeperiod, "EMA")
            sum_loss = MA(down, timeperiod, "EMA")
            cmo = 100 * (sum_gain - sum_loss) / (sum_gain + sum_loss)
            return cmo


        def AROON(high, low, period=14):
            """
            AROON 指标
            talib.AROON(high, low, timeperiod=period)
            """
            high = np.asarray(high, dtype=float)
            low = np.asarray(low, dtype=float)

            if len(high) <= period:
                return np.full_like(high, np.nan), np.full_like(low, np.nan)

            # 初始化结果数组
            aroon_up = np.full_like(high, np.nan)
            aroon_down = np.full_like(low, np.nan)

            # 使用滑动窗口
            for i in range(period, len(high)):
                window_high = high[i - period: i + 1]
                window_low = low[i - period: i + 1]

                max_idx = np.argmax(window_high)  # 窗口内最高价的索引
                min_idx = np.argmin(window_low)  # 窗口内最低价的索引

                pos_max = period - max_idx  # 距离当前bar的距离
                pos_min = period - min_idx

                aroon_up[i] = (period - pos_max) / period * 100
                aroon_down[i] = (period - pos_min) / period * 100

            return aroon_down, aroon_up


        def MACD(
                close: np.ndarray,
                fastperiod: int = 12,
                slowperiod: int = 26,
                signalperiod: int = 9
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """
            平滑异同移动平均线（Moving Average Convergence Divergence, MACD）
            talib.MACD(close, fastperiod=fastperiod, slowperiod=slowperiod, signalperiod=signalperiod)
            talib 默认使用 EMA
            """
            n = len(close)
            if n < slowperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            fast_ma = talib.EMA(close, timeperiod=fastperiod)
            slow_ma = talib.EMA(close, timeperiod=slowperiod)
            macd_line = fast_ma - slow_ma
            signal_line = talib.EMA(macd_line, timeperiod=signalperiod)
            histogram = macd_line - signal_line
            return macd_line, signal_line, histogram


        def MACD_2(
                close: np.ndarray,
                firstperiod: int = 12,
                secondperiod: int = 12,
                signalperiod: int = 9
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """
            平滑异同移动平均线（Moving Average Convergence Divergence, MACD）
            """
            n = len(close)
            if n < secondperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr, arr, arr

            fast_ma = talib.EMA(close, timeperiod=firstperiod)
            slow_ma = talib.EMA(fast_ma, timeperiod=secondperiod)
            macd_line = fast_ma - slow_ma
            signal_line = talib.EMA(macd_line, timeperiod=signalperiod)
            histogram = macd_line - signal_line
            return fast_ma, slow_ma, macd_line, signal_line, histogram


        def SMACD(
                close: np.ndarray,
                fastperiod: int = 12,
                slowperiod: int = 26,
                signalperiod: int = 9
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """
            平滑异同移动平均线（Moving Average Convergence Divergence, MACD）
            """
            n = len(close)
            if n < slowperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            fast_ma = talib.SMA(close, timeperiod=fastperiod)
            slow_ma = talib.SMA(close, timeperiod=slowperiod)
            macd_line = fast_ma - slow_ma
            signal_line = talib.SMA(macd_line, timeperiod=signalperiod)
            histogram = macd_line - signal_line
            return macd_line, signal_line, histogram


        def SMACD_2(
                close: np.ndarray,
                firstperiod: int = 12,
                secondperiod: int = 12,
                signalperiod: int = 9
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """
            平滑异同移动平均线（Moving Average Convergence Divergence, MACD）
            """
            n = len(close)
            if n < secondperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr, arr, arr

            fast_ma = talib.SMA(close, timeperiod=firstperiod)
            slow_ma = talib.SMA(fast_ma, timeperiod=secondperiod)
            macd_line = fast_ma - slow_ma
            signal_line = talib.SMA(macd_line, timeperiod=signalperiod)
            histogram = macd_line - signal_line
            return fast_ma, slow_ma, macd_line, signal_line, histogram


        def STOCH(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                fastk_period: int = 9,
                slowk_period: int = 3,
                slowd_period: int = 3,
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            随机振荡器（Stochastic Oscillator, STOCH）
            talib.STOCH(high, low, close, fastk_period=fastk_period, slowk_period=slowk_period, slowd_period=slowd_period)
            talib 默认使用 SMA
            是 KDJ 的基础指标， KDJ 常使用 EMA/RMA
            """
            n = len(close)
            if n < fastk_period:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            h_max = talib.MAX(high, timeperiod=fastk_period)
            l_min = talib.MIN(low, timeperiod=fastk_period)
            rsv = 100 * (close - l_min) / (h_max - l_min)  # Williams %R = rsv - 100
            slowk = MA(rsv, slowk_period, "EMA")
            slowd = MA(slowk, slowd_period, "EMA")

            return slowk, slowd


        def SMI(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                fastk_period: int = 9,
                slowk_period: int = 3,
                slowd_period: int = 5,
                MA_Type: str = "SMA"
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            随机动量指标（Stochastic Momentum Index, SMI）
            """
            n = len(close)
            if n < fastk_period:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            h_max = talib.MAX(high, timeperiod=fastk_period)
            l_min = talib.MIN(low, timeperiod=fastk_period)
            high_low_range = h_max - l_min
            relative_range = close - (h_max + l_min) / 2
            slowk_high_low_range = MA(MA(high_low_range, slowk_period, MA_Type), slowk_period, MA_Type)
            slowk_relative_range = MA(MA(relative_range, slowk_period, MA_Type), slowk_period, MA_Type)
            mask = slowk_high_low_range > 1e-11
            smi = np.zeros_like(slowk_relative_range, dtype=np.float64)
            smi[mask] = 100 * slowk_relative_range[mask] / slowk_high_low_range[mask]
            slowd = MA(smi, slowd_period, MA_Type)

            return smi, slowd


        def Relative_Vigor_Index(
                open: np.ndarray,
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                fastk_period: int,
                slowk_period: int,
                slowd_period: int,
                MA_Type: str = "SMA"
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            相对活力指数（Relative Vigor Index, RVI）
            """
            n = len(close)
            if n < fastk_period:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            co_diff = MA(close - open, fastk_period, MA_Type)
            hl_diff = MA(high - low, fastk_period, MA_Type)
            mask = hl_diff > 1e-11
            rvi = np.zeros_like(co_diff, dtype=np.float64)
            rvi[mask] = 100 * co_diff[mask] / hl_diff[mask]
            slowk = MA(rvi, slowk_period, MA_Type)
            slowd = MA(slowk, slowd_period, MA_Type)
            return slowk, slowd


        def SuperTrend(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                timeperiod: int = 10,
                multiplier: float = 3
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            超级趋势（SuperTrend）
            talib 的 ATR 默认使用 RMA
            """
            n = len(close)
            if n < timeperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            n = len(close)
            hl2 = (high + low) / 2
            atr = talib.ATR(high, low, close, timeperiod=timeperiod)  # ATR(high, low, close, timeperiod=timeperiod)
            upper_band = hl2 + atr * multiplier
            lower_band = hl2 - atr * multiplier
            supertrend = np.full(n, np.nan, dtype=np.float64)
            direction = np.zeros(n, dtype=np.int8)  # 1=多头，-1=空头
            # 初始值（默认从多头开始）
            start = timeperiod - 1
            direction[start] = 1
            supertrend[start] = lower_band[start]
            # 后续值
            for i in range(timeperiod, n):
                if direction[i - 1] == 1:  # 上一个 bar 是多头
                    final_lower = max(lower_band[i], supertrend[i - 1])
                    if close[i] <= final_lower:  # 反转为空头
                        direction[i] = -1
                        supertrend[i] = upper_band[i]
                    else:  # 保持多头
                        direction[i] = 1
                        supertrend[i] = final_lower
                else:  # 上一个 bar 是空头
                    final_upper = min(upper_band[i], supertrend[i - 1])
                    if close[i] >= final_upper:  # 反转为多头
                        direction[i] = 1
                        supertrend[i] = lower_band[i]
                    else:  # 保持空头
                        direction[i] = -1
                        supertrend[i] = final_upper
            return supertrend, direction


        def RMS(
                close: np.ndarray,
                timeperiod: int,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            均方根收益率（Root Mean Square, RMS）
            和标准差有些类似，区别在于均方根收益率不需要每个元素减平均值
            """
            if len(close) < 2:
                return np.full(len(close), np.nan, dtype=np.float64)

            # 一阶差分的二次幂
            delta = np.diff(close, prepend=np.nan)
            delta_pow = delta ** 2

            delta_variance = MA(delta_pow, timeperiod, MA_Type)
            mask = delta_variance > 1e-11
            delta_rms = np.zeros_like(delta_variance, dtype=np.float64)
            delta_rms[mask] = np.sqrt(delta_variance[mask])
            return delta_rms


        def Skew(
                close: np.ndarray,
                timeperiod: int,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            偏度（Skewness），基于 RMS 的思路
            """
            # delta_skew = pd.Series(close).rolling(timeperiod, min_periods=2).skew().values

            if len(close) < 2:
                return np.full(len(close), np.nan, dtype=np.float64)

            # 一阶差分的三次幂
            delta = np.diff(close, prepend=np.nan)
            delta_pow3 = delta ** 3

            delta_skew_ma = MA(delta_pow3, timeperiod, MA_Type)
            delta_rms = RMS(close, timeperiod, MA_Type)

            delta_rms_pow3 = delta_rms ** 3

            mask = delta_rms_pow3 > 1e-11
            delta_skew = np.zeros_like(delta_skew_ma, dtype=np.float64)
            delta_skew[mask] = delta_skew_ma[mask] / delta_rms_pow3[mask]

            return delta_skew


        def Convexity(
                close: np.ndarray,
                timeperiod: int,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            根据波动率在不同时间尺度下的表现特征，构建 vol_skew 因子（即波动率凸性）
            VAR(T) = (Price_S - Price_0) ^ 2 / T
            VAR(1) = RMS(Delta(Price))
            Convexity = STD(T) / STD(1)
            """
            if len(close) < timeperiod + 1:
                return np.full(len(close), np.nan, dtype=np.float64)

            delta_rms = RMS(close, timeperiod, MA_Type)
            # 每 timeperiod 期的收益率
            delta_n = np.diff(close, n=timeperiod, prepend=[np.nan] * timeperiod)
            # VAR(T) 的平方根
            volatility_t = np.sqrt(delta_n ** 2 / timeperiod)
            # Convexity = STD(T) / STD(1)
            mask = delta_rms > 1e-11
            convexity = np.zeros_like(volatility_t, dtype=np.float64)
            convexity[mask] = volatility_t[mask] / delta_rms[mask]

            return convexity

    # 量
    if True:
        def OBV(
                close: np.ndarray,
                volume: np.ndarray
        ) -> np.ndarray:
            """
            能量潮 (On-Balance Volume, OBV)
            talib.OBV(close, volume)
            """
            direction = np.sign(np.diff(close, prepend=np.nan))
            obv = np.cumsum(direction * volume)
            return obv


        def VPT(
                close: np.ndarray,
                volume: np.ndarray
        ) -> np.ndarray:
            """
            价量趋势 (Volume Price Trend, VPT)
            """
            price_change = np.zeros_like(close, dtype=np.float64)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            vpt = np.cumsum(price_change * volume)
            return vpt


        def AD(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                volume: np.ndarray
        ) -> np.ndarray:
            """
            累积/派发线 (Accumulation/Distribution Line, AD)
            talib.AD(high, low, close, volume)
            """
            price_diff = (close - low) - (high - close)
            price_range = high - low
            mask = price_range > 1e-11
            clv = np.zeros_like(close, dtype=np.float64)
            clv[mask] = price_diff[mask] / price_range[mask]
            ad = np.cumsum(clv * volume)
            return ad


        def PVI(
                close: np.ndarray,
                volume: np.ndarray
        ) -> np.ndarray:
            """
            Positive Volume Index (PVI)
            """
            # 计算价格变化率
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            # 计算成交量上升条件
            volume_increase = np.concatenate([[False], volume[1:] > volume[:-1]])
            # 计算 PVI
            count = len(close)
            pvi = np.ones(count, dtype=np.float64)
            for i in range(1, count):
                if volume_increase[i]:
                    pvi[i] = pvi[i - 1] * (1 + price_change[i])
                else:
                    pvi[i] = pvi[i - 1]
            return pvi


        def NVI(
                close: np.ndarray,
                volume: np.ndarray
        ) -> np.ndarray:
            """
            Negative Volume Index (NVI)
            """
            # 计算价格变化率
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            # 计算成交量下降条件
            volume_decrease = np.concatenate([[False], volume[1:] <= volume[:-1]])
            # 计算 NVI
            count = len(close)
            nvi = np.ones(count, dtype=np.float64)
            for i in range(1, count):
                if volume_decrease[i]:
                    nvi[i] = nvi[i - 1] * (1 + price_change[i])
                else:
                    nvi[i] = nvi[i - 1]
            return nvi


        def MFI(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                volume: np.ndarray,
                timeperiod: int = 14
        ) -> np.ndarray:
            """
            资金流量指标 (Money Flow Index, MFI)
            talib.MFI(high, low, close, volume, timeperiod)
            """
            # 典型价格和资金流量
            typical_price = (high + low + close) / 3
            money_flow = typical_price * volume
            # 判断资金流向
            tp_diff = np.diff(typical_price, prepend=np.nan)
            positive_flow = np.where(tp_diff > 0, money_flow, 0.0)
            negative_flow = np.where(tp_diff <= 0, money_flow, 0.0)
            # 周期内总和
            sum_positive = talib.SUM(positive_flow, timeperiod=timeperiod)
            sum_negative = talib.SUM(negative_flow, timeperiod=timeperiod)
            # 计算 MFI
            mfi = np.zeros_like(close, dtype=np.float64)
            valid_mask = (sum_positive != 0) & (sum_negative != 0)
            mfi[valid_mask] = 100 - 100 / (1 + sum_positive[valid_mask] / sum_negative[valid_mask])
            neg_zero_mask = (sum_positive != 0) & (sum_negative == 0)
            mfi[neg_zero_mask] = 100.0
            both_zero_mask = (sum_positive == 0) & (sum_negative == 0)
            mfi[both_zero_mask] = 50.0
            return mfi


        def VWAP(
                high: np.ndarray,
                low: np.ndarray,
                close: np.ndarray,
                volume: np.ndarray,
                timeperiod: int = 14,
                MA_Type: str = "SMA"
        ) -> np.ndarray:
            """
            成交量加权平均价 (Volume Weighted Average Price, VWAP)
            原版 VWAP 为日内指标（指标每日重置），改版 VWAP 为滚动指标
            """
            # 典型价格 (TP)
            typical_price = (high + low + close) / 3
            price_vol_ma = MA(typical_price * volume, timeperiod, MA_Type)
            vol_ma = MA(volume, timeperiod, MA_Type)
            mask = vol_ma > 1e-11
            vwap = np.zeros_like(close, dtype=np.float64)
            vwap[mask] = price_vol_ma[mask] / vol_ma[mask]
            return vwap

# 因子工具

if True:

    def expand_params(config: dict) -> list:
        """
        展开单个策略的参数配置，返回所有参数组合的 list of lists。

        config 示例:
            {'N1': ["arange", [10, 85, 5]], 'F2': ['*arange', 'N1', [1.0, 3.0, 0.5]], 'T3': ["MA", "EMA", "WMA"],
                'N4': ['100-', 'N1'], 'N5': ['=', 'N1']}

        - N 开头 key: int 数值，[start, stop, step] 走 np.arange（左闭右开）
        - F 开头 key: float 数值，[start, stop, step] 走 np.arange（左闭右开）
        - T 开头 key: 字符串枚举，直接遍历 list
        - B 开头 key: bool 类型，直接遍历 list
        - 若参数值首元素为运算符字符串，则表示引用其他参数，按 config 中 key 的书写顺序依次计算：
                - ['*arange', 'N1', [start, stop, step]]: 基础范围走 np.arange，最终值 = N1 * 基础值
                （N 开头四舍五入取整，乘积为 0 时保留 0，其余下限为 2；F 开头保持浮点数）
                - ['100-', 'N1']: 最终值 = 100 - N1
                - ['0-', 'N1']: 最终值 = - N1
                - ['=', 'N1']: 最终值 = N1
        - 输出列顺序按 key 后缀数字（key[1:]）升序排列，与 config 中的书写顺序无关
        """
        cfg = dict(config)
        # 构建参数范围
        static_params = {}
        for k, v in cfg.items():
            v0 = v[0]
            if v0 in ["100-", "0-", "=", "*"]:
                pass
            elif v0 == "arange":
                static_params[k] = list(np.arange(*v[1]))
            elif v0 == "linspace":
                static_params[k] = list(np.linspace(*v[1]))
            elif v0 == "logspace":
                static_params[k] = list(np.logspace(*v[1]))
            elif v0 == "*arange":
                static_params["_" + k] = list(np.arange(*v[2]))
            elif v0 == "*linspace":
                static_params["_" + k] = list(np.linspace(*v[2]))
            elif v0 == "*logspace":
                static_params["_" + k] = list(np.logspace(*v[2]))
            elif k[0] == "B" and v0 not in [True, False]:
                raise ValueError(f"{config} 的 {k} 的值的类型必须为 list[bool]")
            else:
                static_params[k] = list(v)
        if not static_params:
            raise ValueError(f"{config} 至少包含一个静态参数")
        static_keys = list(static_params.keys())
        static_ranges = list(static_params.values())
        # 生成所有组合
        meshes = np.meshgrid(*static_ranges, indexing='ij')
        raveled = [m.ravel() for m in meshes]
        df = pd.DataFrame({k: raveled[i] for i, k in enumerate(static_keys)})
        # 应用所有约束
        for k, v in cfg.items():
            v0 = v[0]
            if v0 in ["*arange", "*linspace", "*logspace"]:
                values = df[v[1]] * df["_" + k]
                if k[0] == "N":
                    df[k] = np.where(values == 0, 0, np.maximum(2, values))
                elif k[0] == "F":
                    df[k] = values
                else:
                    raise ValueError(f"con 不支持的参数名: {k}（必须以 N 或 F 开头）")
            elif v0 == "100-":
                df[k] = 100 - df[v[1]]
            elif v0 == "0-":
                df[k] = - df[v[1]]
            elif v0 == "=":
                df[k] = df[v[1]]
            elif v0 == "*":
                df[k] = df[v[1]] * v[2]
        # 排序+去重：输出列按 key 后缀数字（key[1:]）升序排列
        keys = sorted(cfg.keys(), key=lambda k: int(k[1:]))
        df = df[keys].drop_duplicates()
        # 数据类型转换
        int_cols = [k for k in cfg.keys() if k[0] == "N"]
        df[int_cols] = df[int_cols].round().astype(int)
        float_cols = [k for k in cfg.keys() if k[0] == "F"]
        df[float_cols] = df[float_cols].round(4)
        bool_cols = [k for k in cfg.keys() if k[0] == "B"]
        df[bool_cols] = df[bool_cols] == True
        # 转换为 list
        result_list = [list(row) for row in df.itertuples(index=False, name=None)]

        return result_list


    def generate_signal_ids(signal_name, signal_params_config: dict) -> list:
        signal_params_list = expand_params(signal_params_config)
        signal_id_list = ["^".join([signal_name] + [str(p) for p in signal_params]) for signal_params in signal_params_list]
        return signal_id_list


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
            return (array1 < array2) & (array1_shift1 >= array2_shift1)
        else:
            return (array1 < array2) & (array1_shift1 >= array2)


    def BB_Long_Period(array: np.ndarray, timeperiod: int, nbdev: float, array_name: str) -> dict:
        upper_band, middle_band, _ = talib.BBANDS(array, timeperiod=timeperiod, nbdevup=nbdev, nbdevdn=nbdev)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, upper_band)] = 1
        result[crossunder(array, middle_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, "signal1^upper_channel": upper_band, "signal1^middle_channel": middle_band}


    def BB_Short_Period(array: np.ndarray, timeperiod: int, nbdev: float, array_name: str) -> dict:
        _, middle_band, lower_band = talib.BBANDS(array, timeperiod=timeperiod, nbdevup=nbdev, nbdevdn=nbdev)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossunder(array, lower_band)] = -1
        result[crossover(array, middle_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == -1, f"signal1^{array_name}": array, "signal1^lower_channel": lower_band, "signal1^middle_channel": middle_band}


    def KC_Long_Period(array: np.ndarray, timeperiod: int, multiplier: float, array_name: str) -> dict:
        upper_channel, middle_channel, _ = KChannels(array, array, array, timeperiod=timeperiod, atr_timeperiod=int((timeperiod + 1) / 2), multiplier=multiplier)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, upper_channel)] = 1
        result[crossunder(array, middle_channel)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, "signal1^upper_channel": upper_channel, "signal1^middle_channel": middle_channel}


    def KC_Short_Period(array: np.ndarray, timeperiod: int, multiplier: float, array_name: str) -> dict:
        _, middle_channel, lower_channel = KChannels(array, array, array, timeperiod=timeperiod, atr_timeperiod=int((timeperiod + 1) / 2), multiplier=multiplier)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossunder(array, lower_channel)] = -1
        result[crossover(array, middle_channel)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == -1, f"signal1^{array_name}": array, "signal1^lower_channel": lower_channel, "signal1^middle_channel": middle_channel}


    def BB_MACD_Long_Period(array: np.ndarray, timeperiod: int, signalperiod: int, nbdev: float, array_name: str) -> dict:
        """解释性太弱，样本外回撤严重"""
        upper_band, middle_band, lower_band = talib.BBANDS(array, timeperiod=timeperiod, nbdevup=nbdev, nbdevdn=nbdev)
        macd_line = array - middle_band
        signal_line = talib.SMA(macd_line, timeperiod=signalperiod)
        histogram = macd_line - signal_line
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[(array > upper_band) & (histogram > 0)] = 1
        result[(array < lower_band) & (histogram < 0)] = -1
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, "signal1^upper_channel": upper_band, "signal1^middle_channel": middle_band,
                "signal1^lower_channel": lower_band, "signal2^histogram": histogram, "signal2^threshold": 0}


    def BB_MACD_Short_Period(array: np.ndarray, timeperiod: int, signalperiod: int, nbdev: float, array_name: str) -> dict:
        upper_band, middle_band, lower_band = talib.BBANDS(array, timeperiod=timeperiod, nbdevup=nbdev, nbdevdn=nbdev)
        macd_line = array - middle_band
        signal_line = talib.SMA(macd_line, timeperiod=signalperiod)
        histogram = macd_line - signal_line
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[(array > upper_band) & (histogram > 0)] = 1
        result[(array < lower_band) & (histogram < 0)] = -1
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == -1, f"signal1^{array_name}": array, "signal1^upper_channel": upper_band, "signal1^middle_channel": middle_band,
                "signal1^lower_channel": lower_band, "signal2^histogram": histogram, "signal2^threshold": 0}


    def MA_Threshold_Long_Period(array: np.ndarray, timeperiod: int, threshold: float, array_name: str) -> dict:
        array_ma = talib.SMA(array, timeperiod)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, array_ma) | (crossover(array, threshold) & (array > array_ma))] = 1
        result[crossunder(array, threshold) | (crossunder(array, array_ma) & (array < threshold))] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, f"signal1^{array_name}_ma": array_ma, "signal1^threshold": threshold}


    def MA_Threshold_Short_Period(array: np.ndarray, timeperiod: int, threshold: float, array_name: str) -> dict:
        array_ma = talib.SMA(array, timeperiod)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossunder(array, array_ma) | (crossunder(array, threshold) & (array < array_ma))] = -1
        result[crossover(array, threshold) | (crossover(array, array_ma) & (array > threshold))] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == -1, f"signal1^{array_name}": array, f"signal1^{array_name}_ma": array_ma, "signal1^threshold": threshold}


    def Up_High_Period(array, timeperiod: int, nup: float, direction_long: bool, array_name: str) -> dict:
        upper_band = array.rolling(timeperiod, min_periods=2).quantile(nup)
        upper_band = np.where(upper_band > 0.5, upper_band, 0.5)
        lower_band = np.full_like(array, fill_value=0.5, dtype=np.float16)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, lower_band)] = 1
        result[crossunder(array, upper_band)] = 0
        result[crossover(array, upper_band)] = 1
        result[crossunder(array, lower_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        if direction_long:
            cond = result == 1
        else:
            cond = result != 1
        return {"price^signal_bool": cond, f"signal1^{array_name}": array, "signal1^lower_band": lower_band,
                "signal1^upper_band": upper_band}


    def is_true_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}


    def is_false_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([False] * len(market_df))
        return {"price^signal_bool": result}


    def Up_High_Period(array, timeperiod: int, upper_quantile: float, lower_quantile: float, direction_long: bool, array_name: str) -> dict:
        upper_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(upper_quantile).values
        lower_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(lower_quantile).values
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, lower_band)] = 1
        result[crossunder(array, upper_band)] = 0
        result[crossover(array, upper_band)] = 1
        result[crossunder(array, lower_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        if direction_long:
            cond = result == 1
        else:
            cond = result != 1
        return {"price^signal_bool": cond, f"signal1^{array_name}": array, "signal1^lower_band": lower_band,
                "signal1^upper_band": upper_band}


    def Dn_High_Period(array, timeperiod: int, upper_quantile: float, lower_quantile: float, direction_long: bool, array_name: str) -> dict:
        upper_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(upper_quantile).values
        lower_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(lower_quantile).values
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, upper_band)] = 1
        result[crossunder(array, upper_band)] = 1
        result[crossover(array, lower_band)] = 0
        result[crossunder(array, lower_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        if direction_long:
            cond = result == 1
        else:
            cond = result != 1
        # print(sum(cond),len(cond))
        return {"price^signal_bool": cond, f"signal1^{array_name}": array, "signal1^lower_band": lower_band,
                "signal1^upper_band": upper_band}


    def Dn_High_Period(array, timeperiod: int, upper_quantile: float, lower_quantile: float, direction_long: bool, array_name: str) -> dict:
        upper_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(upper_quantile).values
        lower_band = pd.Series(array).rolling(timeperiod, min_periods=2).quantile(lower_quantile).values
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, upper_band)] = 1
        result[crossunder(array, upper_band)] = 1
        result[crossover(array, lower_band)] = 0
        result[crossunder(array, lower_band)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        if direction_long:
            cond = result == 1
        else:
            cond = result != 1
        return {"price^signal_bool": cond, f"signal1^{array_name}": array, "signal1^lower_band": lower_band,
                "signal1^upper_band": upper_band}


    def _rolling_pct_rank(x: np.ndarray, window: int) -> np.ndarray:
        """滚动历史分位（0-1）：当前值在过去 window 根中的百分位。"""
        return pd.Series(x).rolling(window).rank(pct=True).values


    def _realized_vol(close: np.ndarray, window: int) -> np.ndarray:
        """已实现波动率（对数收益滚动标准差，未年化——本库全部用于相对比较）。"""
        log_ret = np.diff(np.log(close), prepend=np.nan)
        return talib.STDDEV(log_ret, timeperiod=window, nbdev=1)

all_params_entry_filters = {}
all_params_exit_signals = {}

# 无界震荡过滤池(cci)# roc=cci>slope=trix>macd>ema_sma# SMA>EMA# BB_Long_Period>KC_Long_Period>higher0# hist>dif>ma
if True:

    """过滤条件函数"""

    _cci_long_ma_0 = {}
    _cci_long_ma_bb = {}
    _cci_long_dif_0 = {}
    _cci_long_dif_bb = {}
    _cci_long_hist_0 = {}
    _cci_long_hist_bb = {}
    _cci_short_ma_0 = {}
    _cci_short_ma_bb = {}
    _cci_short_dif_0 = {}
    _cci_short_dif_bb = {}
    _cci_short_hist_0 = {}
    _cci_short_hist_bb = {}


    def get_all_params_cci_long():
        return {
            **_cci_long_ma_0,
            **_cci_long_ma_bb,
            **_cci_long_dif_0,
            **_cci_long_dif_bb,
            **_cci_long_hist_0,
            **_cci_long_hist_bb
        }


    def get_all_params_cci_short():
        return {
            **_cci_short_ma_0,
            **_cci_short_ma_bb,
            **_cci_short_dif_0,
            **_cci_short_dif_bb,
            **_cci_short_hist_0,
            **_cci_short_hist_bb
        }


    # 多头趋势过滤（价）
    if True:
        # _cci_long_ma_0['price_higher_ma'] = {'N1': [30, 151, 1], 'N2': ['*', 'N1', [0, 0.21, 0.05]], 'T3': ["EMA", "SMA"]}
        def price_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T3)
            close_ma_shift = np.concatenate(([np.nan] * N2, close_ma[:len(close) - N2]))
            true_cond = close > close_ma_shift
            return {"price^signal_bool": true_cond, "price^close_ma": close_ma, "price^close_ma_shift": close_ma_shift}


        # _cci_long_ma_bb['ma_in_bb_long_period'] = {'N1': [30, 101, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [1.5, 2.6, 0.25]], 'F4': [1.2, 3.1, 0.3]}
        _cci_long_ma_bb['ma_in_bb_long_period'] = {'N1': ["logspace", [1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [1.5, 2.6, 0.25]], 'F4': ["arange", [1.2, 3.1, 0.3]]}


        def ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T2)
            result = BB_Long_Period(close_ma, timeperiod=N3, nbdev=F4, array_name="close_ma")
            return result


        # _cci_long_ma_bb['ma_in_kc_long_period'] = {'N1': [30, 101, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [1.5, 2.6, 0.25]], 'F4': [1.2, 3.1, 0.3]}
        def ma_in_kc_long_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T2)
            result = KC_Long_Period(close_ma, timeperiod=N3, multiplier=F4, array_name="close_ma")
            return result


        # _cci_long_dif_0['macd_higher0'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        _cci_long_dif_0['macd_higher0'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}


        def macd_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            if T3 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            threshold = 0
            true_cond = macd_line > threshold
            return {"price^signal_bool": true_cond, "signal1^macd_line": macd_line, "signal1^threshold": threshold}


        # _cci_long_dif_bb['macd_in_bb_long_period'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N1', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['macd_in_bb_long_period'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N1', [1.5, 2.6, 0.5]],
                                                      'F5': ["arange", [1.2, 3.1, 0.3]]}


        def macd_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            if T3 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            result = BB_Long_Period(macd_line, timeperiod=N4, nbdev=F5, array_name="macd_line")
            return result


        # _cci_long_hist_0['macd_hist_higher0'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"]}
        _cci_long_hist_0['macd_hist_higher0'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"]}


        def macd_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            threshold = 0
            true_cond = histogram > threshold
            return {"price^signal_bool": true_cond, "signal1^macd_line": macd_line, "signal1^signal_line": signal_line, "signal1^histogram": histogram, "signal1^threshold": threshold}


        # _cci_long_hist_bb['macd_hist_in_bb_long_period'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['macd_hist_in_bb_long_period'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"],
                                                            'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def macd_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            result = BB_Long_Period(histogram, timeperiod=N5, nbdev=F6, array_name="histogram")
            return {**result, **{"signal1^macd_line": macd_line, "signal1^signal_line": signal_line}}


        # _cci_long_ma_0['roc_ma_higher0'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def roc_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            threshold = 0
            true_cond = roc_ma > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma, "signal1^threshold": threshold}


        # _cci_long_ma_bb['roc_ma_in_bb_long_period'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_long_ma_bb['roc_ma_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.1, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                       'F5': ["arange", [1.2, 3.1, 0.3]]}


        def roc_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            result = BB_Long_Period(roc_ma, timeperiod=N4, nbdev=F5, array_name="roc_ma")
            return {**result, **{"signal1^roc": roc}}


        # _cci_long_ma_bb['roc_ma_in_kc_long_period'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def roc_ma_in_kc_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            result = KC_Long_Period(roc_ma, timeperiod=N4, multiplier=F5, array_name="roc_ma")
            return {**result, **{"signal1^roc": roc}}


        # _cci_long_dif_0['roc_dif_higher0'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_long_dif_0['roc_dif_higher0'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def roc_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            threshold = 0
            true_cond = roc_dif > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^threshold": threshold}


        # _cci_long_dif_bb['roc_dif_in_bb_long_period'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['roc_dif_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def roc_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            result = BB_Long_Period(roc_dif, timeperiod=N5, nbdev=F6, array_name="roc_dif")
            return {**result, **{"signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma}}


        # _cci_long_hist_0['roc_hist_higher0'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_long_hist_0['roc_hist_higher0'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def roc_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_long_hist_bb['roc_hist_in_bb_long_period'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['roc_hist_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def roc_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma, "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma}}


        # _cci_long_ma_0['trix_higher0'] = {'N1': [25, 81, 1]}
        def trix_higher0(market_df: pd.DataFrame, N1: int = 12) -> dict:
            """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            threshold = 0
            true_cond = trix > threshold
            return {"price^signal_bool": true_cond, "signal1^trix": trix, "signal1^threshold": threshold}


        # _cci_long_ma_0['trix_ma_higher0'] = {'N1': [25, 51, 1], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]]}
        _cci_long_ma_0['trix_ma_higher0'] = {'N1': ["logspace", [0.7, 1.7, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]]}


        def trix_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_ma = MA(trix, N2, "SMA")
            threshold = 0
            true_cond = trix_ma > threshold
            return {"price^signal_bool": true_cond, "signal1^trix": trix, "signal1^trix_ma": trix_ma, "signal1^threshold": threshold}


        # _cci_long_ma_bb['trix_ma_in_bb_long_period'] = {'N1': [25, 51, 1], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        _cci_long_ma_bb['trix_ma_in_bb_long_period'] = {'N1': ["logspace", [0.7, 1.7, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                        'F4': ["arange", [1.2, 3.1, 0.3]]}


        def trix_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_ma = MA(trix, N2, "SMA")
            result = BB_Long_Period(trix_ma, timeperiod=N3, nbdev=F4, array_name="trix_ma")
            return {**result, **{"signal1^trix": trix}}


        # _cci_long_dif_0['trix_dif_higher0'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2']}
        _cci_long_dif_0['trix_dif_higher0'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2']}


        def trix_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, N3: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            threshold = 0
            true_cond = trix_dif > threshold
            return {"price^signal_bool": true_cond, "signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma,
                    "signal1^trix_dif": trix_dif, "signal1^threshold": threshold}


        # _cci_long_dif_bb['trix_dif_in_bb_long_period'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['trix_dif_in_bb_long_period'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                          'F5': ["arange", [1.2, 3.1, 0.3]]}


        def trix_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            result = BB_Long_Period(trix_dif, timeperiod=N4, nbdev=F5, array_name="trix_dif")
            return {**result, **{"signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma}}


        # _cci_long_hist_0['trix_hist_higher0'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2']}
        _cci_long_hist_0['trix_hist_higher0'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2']}


        def trix_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            trix_dif_ma = MA(trix_dif, N4, "SMA")
            hist = trix_dif - trix_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma,
                    "signal1^trix_dif": trix_dif, "signal1^trix_dif_ma": trix_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_long_hist_bb['trix_hist_in_bb_long_period'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['trix_hist_in_bb_long_period'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'],
                                                            'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def trix_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            trix_dif_ma = MA(trix_dif, N4, "SMA")
            hist = trix_dif - trix_dif_ma
            result = BB_Long_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result,
                    **{"signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma, "signal1^trix_dif": trix_dif, "signal1^trix_dif_ma": trix_dif_ma}}


        # _cci_long_ma_0['cci_higher_cci_ma'] = {'N1': [120, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def cci_higher_cci_ma(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            true_cond = cci > cci_ma
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma}


        # _cci_long_ma_0['cci_ma_higher0'] = {'N1': [120, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def cci_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            threshold = 0
            true_cond = cci_ma > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma, "signal1^threshold": threshold}


        # _cci_long_ma_bb['cci_ma_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_long_ma_bb['cci_ma_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                       'F5': ["arange", [1.2, 3.1, 0.3]]}


        def cci_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            result = BB_Long_Period(cci_ma, timeperiod=N4, nbdev=F5, array_name="cci_ma")
            return {**result, **{"signal1^cci": cci}}


        # _cci_long_ma_bb['cci_ma_in_kc_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def cci_ma_in_kc_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            result = KC_Long_Period(cci_ma, timeperiod=N4, multiplier=F5, array_name="cci_ma")
            return {**result, **{"signal1^cci": cci}}


        # _cci_long_dif_0['cci_dif_higher0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_long_dif_0['cci_dif_higher0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def cci_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            threshold = 0
            true_cond = cci_dif > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^threshold": threshold}


        # _cci_long_dif_bb['cci_dif_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['cci_dif_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def cci_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            result = BB_Long_Period(cci_dif, timeperiod=N5, nbdev=F6, array_name="cci_dif")
            return {**result, **{"signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma}}


        # _cci_long_hist_0['cci_hist_higher0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_long_hist_0['cci_hist_higher0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def cci_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_long_hist_bb['cci_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['cci_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def cci_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma, "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma}}


        # _cci_long_ma_0['slope_higher_slope_ma'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def slope_higher_slope_ma(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            true_cond = slope > slope_ma
            return {"price^signal_bool": true_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_ma": slope_ma}


        # _cci_long_ma_0['slope_ma_higher0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def slope_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            threshold = 0
            true_cond = slope_ma > threshold
            return {"price^signal_bool": true_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_ma": slope_ma, "signal1^threshold": threshold}


        # _cci_long_ma_bb['slope_ma_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_long_ma_bb['slope_ma_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def slope_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            result = BB_Long_Period(slope_ma, timeperiod=N4, nbdev=F5, array_name="slope_ma")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope}}


        # _cci_long_ma_bb['slope_ma_in_kc_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def slope_ma_in_kc_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            result = KC_Long_Period(slope_ma, timeperiod=N4, multiplier=F5, array_name="slope_ma")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope}}


        # _cci_long_dif_0['slope_dif_higher0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_long_dif_0['slope_dif_higher0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def slope_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            threshold = 0
            true_cond = slope_dif > threshold
            return {"price^signal_bool": true_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                    "signal1^slope_dif": slope_dif, "signal1^threshold": threshold}


        # _cci_long_dif_bb['slope_dif_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['slope_dif_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def slope_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            result = BB_Long_Period(slope_dif, timeperiod=N5, nbdev=F6, array_name="slope_dif")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma}}


        # _cci_long_hist_0['slope_hist_higher0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_long_hist_0['slope_hist_higher0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def slope_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            slope_dif_ma = MA(slope_dif, N5, T3)
            hist = slope_dif - slope_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                    "signal1^slope_dif": slope_dif, "signal1^slope_dif_ma": slope_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_long_hist_bb['slope_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['slope_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def slope_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            slope_dif_ma = MA(slope_dif, N5, T3)
            hist = slope_dif - slope_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                                 "signal1^slope_dif": slope_dif, "signal1^slope_dif_ma": slope_dif_ma}}


        # _cci_long_dif_0['ema_sma_dif_higher0'] = {'N1': [50, 201, 1]}
        _cci_long_dif_0['ema_sma_dif_higher0'] = {'N1': ["logspace", [1.1, 2.3, 60]]}


        def ema_sma_dif_higher0(market_df: pd.DataFrame, N1: int = 20) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            threshold = 0
            true_cond = ema_sma_dif > threshold
            return {"price^signal_bool": true_cond, "price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif, "signal1^threshold": threshold}


        # _cci_long_dif_bb['ema_sma_dif_in_bb_long_period'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [1.5, 2.6, 0.5]], 'F3': [1.2, 3.1, 0.3]}
        _cci_long_dif_bb['ema_sma_dif_in_bb_long_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [1.5, 2.6, 0.5]], 'F3': ["arange", [1.2, 3.1, 0.3]]}


        def ema_sma_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            dif = close_ema - close_sma
            result = BB_Long_Period(dif, timeperiod=N2, nbdev=F3, array_name="dif")
            return {**result, **{"price^close_ema": close_ema, "price^close_sma": close_sma}}


        # _cci_long_hist_0['ema_sma_hist_higher0'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [0.6, 1.41, 0.2]]}
        _cci_long_hist_0['ema_sma_hist_higher0'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [0.6, 1.41, 0.2]]}


        def ema_sma_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            ema_sma_dif_ma = MA(ema_sma_dif, N2, "SMA")
            hist = ema_sma_dif - ema_sma_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif,
                    "signal1^ema_sma_dif_ma": ema_sma_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_long_hist_bb['ema_sma_hist_in_bb_long_period'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [0.6, 1.41, 0.2]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        _cci_long_hist_bb['ema_sma_hist_in_bb_long_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [0.6, 1.41, 0.2]], 'N3': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                               'F4': ["arange", [1.2, 3.1, 0.3]]}


        def ema_sma_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            ema_sma_dif_ma = MA(ema_sma_dif, N2, "SMA")
            hist = ema_sma_dif - ema_sma_dif_ma
            result = BB_Long_Period(hist, timeperiod=N3, nbdev=F4, array_name="hist")
            return {**result, **{"price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif, "signal1^ema_sma_dif_ma": ema_sma_dif_ma}}


        # _cci_long_ma_0['ema_atr_long_period'] = {'N1': [10, 51, 2], 'N2': ['*', 'N1', [0.2, 0.81, 0.1]], 'F3': [1.0, 3.1, 0.2]}
        def ema_atr_long_period(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            n = len(close)
            if n < N1:
                return {"price^signal_bool": np.zeros_like(close, dtype=bool)}
            close_ma = talib.EMA(close, N1)
            bias = close - close_ma
            atr = talib.ATR(high, low, close, timeperiod=N2)
            bias_standard = np.full_like(close, fill_value=np.nan, dtype=np.float64)
            mask1 = (~np.isnan(bias)) & (atr > 1e-11)
            bias_standard[mask1] = np.abs(bias[mask1]) / atr[mask1]
            mask2 = (~np.isnan(bias)) & (atr <= 1e-11)
            bias_standard[mask2] = 0
            bias_timeperiod = max(2, round(N1 / 20))  # 大概取 13 ~ 21
            bias_standard_ma = talib.EMA(bias_standard, bias_timeperiod)
            long_cond = (bias_standard_ma > F3) & (bias_standard > bias_standard_ma) & (close > close_ma)
            short_cond = (bias_standard_ma > F3) & (bias_standard > bias_standard_ma) & (close < close_ma)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)  # 1=多头, -1=空头, 0=无信号
            result[long_cond] = 1
            result[short_cond] = -1
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == 1, "price^close_ma": close_ma, "signal1^bias_standard": bias_standard, "signal1^bias_standard_ma": bias_standard_ma, "signal1^threshold": F3}

    # 空头趋势过滤（价）
    if True:
        # _cci_short_ma_0['price_lower_ma'] = {'N1': [30, 151, 1], 'N2': ['*', 'N1', [0, 0.21, 0.05]], 'T3': ["EMA", "SMA"]}
        def price_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T3)
            close_ma_shift = np.concatenate(([np.nan] * N2, close_ma[:len(close) - N2]))
            false_cond = close < close_ma_shift
            return {"price^signal_bool": false_cond, "price^close_ma": close_ma, "price^close_ma_shift": close_ma_shift}


        # _cci_short_ma_bb['ma_in_bb_short_period'] = {'N1': [30, 101, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [1.5, 2.6, 0.25]], 'F4': [1.2, 3.1, 0.3]}
        _cci_short_ma_bb['ma_in_bb_short_period'] = {'N1': ["logspace", [1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [1.5, 2.6, 0.25]], 'F4': ["arange", [1.2, 3.1, 0.3]]}


        def ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T2)
            result = BB_Short_Period(close_ma, timeperiod=N3, nbdev=F4, array_name="close_ma")
            return result


        # _cci_short_ma_bb['ma_in_kc_short_period'] = {'N1': [30, 101, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [1.5, 2.6, 0.25]], 'F4': [1.2, 3.1, 0.3]}
        def ma_in_kc_short_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ma = MA(close, N1, T2)
            result = KC_Short_Period(close_ma, timeperiod=N3, multiplier=F4, array_name="close_ma")
            return result


        # _cci_short_dif_0['macd_lower0'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        _cci_short_dif_0['macd_lower0'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}


        def macd_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            if T3 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            threshold = 0
            false_cond = macd_line < threshold
            return {"price^signal_bool": false_cond, "signal1^macd_line": macd_line, "signal1^threshold": threshold}


        # _cci_short_dif_bb['macd_in_bb_short_period'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N1', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['macd_in_bb_short_period'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N1', [1.5, 2.6, 0.5]],
                                                        'F5': ["arange", [1.2, 3.1, 0.3]]}


        def macd_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            if T3 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=9)
            result = BB_Short_Period(macd_line, timeperiod=N4, nbdev=F5, array_name="macd_line")
            return result


        # _cci_short_hist_0['macd_hist_lower0'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"]}
        _cci_short_hist_0['macd_hist_lower0'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"]}


        def macd_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            threshold = 0
            false_cond = histogram < threshold
            return {"price^signal_bool": false_cond, "signal1^macd_line": macd_line, "signal1^signal_line": signal_line, "signal1^histogram": histogram, "signal1^threshold": threshold}


        # _cci_short_hist_bb['macd_hist_in_bb_short_period'] = {'N2': [50, 151, 5], 'N1': ['*', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['macd_hist_in_bb_short_period'] = {'N2': ["logspace", [1.1, 2.2, 40]], 'N1': ['*arange', 'N2', [0.5, 0.51, 0.1]], 'N3': ['*arange', 'N2', [0.2, 0.61, 0.1]], 'T4': ["SMA"],
                                                              'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def macd_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                macd_line, signal_line, histogram = SMACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            else:
                macd_line, signal_line, histogram = talib.MACD(close, fastperiod=N1, slowperiod=N2, signalperiod=N3)
            result = BB_Short_Period(histogram, timeperiod=N5, nbdev=F6, array_name="histogram")
            return {**result, **{"signal1^macd_line": macd_line, "signal1^signal_line": signal_line}}


        # _cci_short_ma_0['roc_ma_lower0'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def roc_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            threshold = 0
            false_cond = roc_ma < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma, "signal1^threshold": threshold}


        # _cci_short_ma_bb['roc_ma_in_bb_short_period'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_short_ma_bb['roc_ma_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.1, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def roc_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            result = BB_Short_Period(roc_ma, timeperiod=N4, nbdev=F5, array_name="roc_ma")
            return {**result, **{"signal1^roc": roc}}


        # _cci_short_ma_bb['roc_ma_in_kc_short_period'] = {'N1': [70, 111, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def roc_ma_in_kc_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            result = KC_Short_Period(roc_ma, timeperiod=N4, multiplier=F5, array_name="roc_ma")
            return {**result, **{"signal1^roc": roc}}


        # _cci_short_dif_0['roc_dif_lower0'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_short_dif_0['roc_dif_lower0'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def roc_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            threshold = 0
            false_cond = roc_dif < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^threshold": threshold}


        # _cci_short_dif_bb['roc_dif_in_bb_short_period'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['roc_dif_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def roc_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            result = BB_Short_Period(roc_dif, timeperiod=N5, nbdev=F6, array_name="roc_dif")
            return {**result, **{"signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma}}


        # _cci_short_hist_0['roc_hist_lower0'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_short_hist_0['roc_hist_lower0'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def roc_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_short_hist_bb['roc_hist_in_bb_short_period'] = {'N1': [75, 176, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['roc_hist_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def roc_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma, "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma}}


        # _cci_short_ma_0['trix_lower0'] = {'N1': [25, 81, 1]}
        def trix_lower0(market_df: pd.DataFrame, N1: int = 12) -> dict:
            """TRIX 指标是一个基于三重指数移动平均的动量指标，TRIX 大于0表示多头趋势，TRIX 小于0表示空头趋势"""
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            threshold = 0
            false_cond = trix < threshold
            return {"price^signal_bool": false_cond, "signal1^trix": trix, "signal1^threshold": threshold}


        # _cci_short_ma_0['trix_ma_lower0'] = {'N1': [25, 51, 1], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]]}
        _cci_short_ma_0['trix_ma_lower0'] = {'N1': ["logspace", [0.7, 1.7, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]]}


        def trix_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_ma = MA(trix, N2, "SMA")
            threshold = 0
            false_cond = trix_ma < threshold
            return {"price^signal_bool": false_cond, "signal1^trix": trix, "signal1^trix_ma": trix_ma, "signal1^threshold": threshold}


        # _cci_short_ma_bb['trix_ma_in_bb_short_period'] = {'N1': [25, 51, 1], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        _cci_short_ma_bb['trix_ma_in_bb_short_period'] = {'N1': ["logspace", [0.7, 1.7, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                          'F4': ["arange", [1.2, 3.1, 0.3]]}


        def trix_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_ma = MA(trix, N2, "SMA")
            result = BB_Short_Period(trix_ma, timeperiod=N3, nbdev=F4, array_name="trix_ma")
            return {**result, **{"signal1^trix": trix}}


        # _cci_short_dif_0['trix_dif_lower0'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2']}
        _cci_short_dif_0['trix_dif_lower0'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2']}


        def trix_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, N3: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            threshold = 0
            false_cond = trix_dif < threshold
            return {"price^signal_bool": false_cond, "signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma,
                    "signal1^trix_dif": trix_dif, "signal1^threshold": threshold}


        # _cci_short_dif_bb['trix_dif_in_bb_short_period'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['trix_dif_in_bb_short_period'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                            'F5': ["arange", [1.2, 3.1, 0.3]]}


        def trix_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            result = BB_Short_Period(trix_dif, timeperiod=N4, nbdev=F5, array_name="trix_dif")
            return {**result, **{"signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma}}


        # _cci_short_hist_0['trix_hist_lower0'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2']}
        _cci_short_hist_0['trix_hist_lower0'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2']}


        def trix_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            trix_dif_ma = MA(trix_dif, N4, "SMA")
            hist = trix_dif - trix_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma,
                    "signal1^trix_dif": trix_dif, "signal1^trix_dif_ma": trix_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_short_hist_bb['trix_hist_in_bb_short_period'] = {'N1': [30, 81, 2], 'N2': ['*', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['trix_hist_in_bb_short_period'] = {'N1': ["logspace", [0.8, 1.9, 40]], 'N2': ['*arange', 'N1', [0.4, 1.21, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'],
                                                              'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def trix_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            trix = talib.TRIX(close, timeperiod=N1)
            trix_first_ma = MA(trix, N2, "SMA")
            trix_second_ma = MA(trix_first_ma, N3, "SMA")
            trix_dif = trix_first_ma - trix_second_ma
            trix_dif_ma = MA(trix_dif, N4, "SMA")
            hist = trix_dif - trix_dif_ma
            result = BB_Short_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result,
                    **{"signal1^trix": trix, "signal1^trix_first_ma": trix_first_ma, "signal1^trix_second_ma": trix_second_ma, "signal1^trix_dif": trix_dif, "signal1^trix_dif_ma": trix_dif_ma}}


        # _cci_short_ma_0['cci_lower_cci_ma'] = {'N1': [120, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def cci_lower_cci_ma(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            false_cond = cci < cci_ma
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma}


        # _cci_short_ma_0['cci_ma_lower0'] = {'N1': [120, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def cci_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            threshold = 0
            false_cond = cci_ma < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma, "signal1^threshold": threshold}


        # _cci_short_ma_bb['cci_ma_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_short_ma_bb['cci_ma_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def cci_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            result = BB_Short_Period(cci_ma, timeperiod=N4, nbdev=F5, array_name="cci_ma")
            return {**result, **{"signal1^cci": cci}}


        # _cci_short_ma_bb['cci_ma_in_kc_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def cci_ma_in_kc_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            result = KC_Short_Period(cci_ma, timeperiod=N4, multiplier=F5, array_name="cci_ma")
            return {**result, **{"signal1^cci": cci}}


        # _cci_short_dif_0['cci_dif_lower0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_short_dif_0['cci_dif_lower0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def cci_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            threshold = 0
            false_cond = cci_dif < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^threshold": threshold}


        # _cci_short_dif_bb['cci_dif_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['cci_dif_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def cci_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            result = BB_Short_Period(cci_dif, timeperiod=N5, nbdev=F6, array_name="cci_dif")
            return {**result, **{"signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma}}


        # _cci_short_hist_0['cci_hist_lower0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_short_hist_0['cci_hist_lower0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def cci_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_short_hist_bb['cci_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['cci_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def cci_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma, "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma}}


        # _cci_short_ma_0['slope_lower_slope_ma'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def slope_lower_slope_ma(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            false_cond = slope < slope_ma
            return {"price^signal_bool": false_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_ma": slope_ma}


        # _cci_short_ma_0['slope_ma_lower0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"]}
        def slope_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            threshold = 0
            false_cond = slope_ma < threshold
            return {"price^signal_bool": false_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_ma": slope_ma, "signal1^threshold": threshold}


        # _cci_short_ma_bb['slope_ma_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _cci_short_ma_bb['slope_ma_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                           'F5': ["arange", [1.2, 3.1, 0.3]]}


        def slope_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            result = BB_Short_Period(slope_ma, timeperiod=N4, nbdev=F5, array_name="slope_ma")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope}}


        # _cci_short_ma_bb['slope_ma_in_kc_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def slope_ma_in_kc_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_ma = MA(slope, N2, T3)
            result = KC_Short_Period(slope_ma, timeperiod=N4, multiplier=F5, array_name="slope_ma")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope}}


        # _cci_short_dif_0['slope_dif_lower0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        _cci_short_dif_0['slope_dif_lower0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}


        def slope_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            threshold = 0
            false_cond = slope_dif < threshold
            return {"price^signal_bool": false_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                    "signal1^slope_dif": slope_dif, "signal1^threshold": threshold}


        # _cci_short_dif_bb['slope_dif_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['slope_dif_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                             'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def slope_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            result = BB_Short_Period(slope_dif, timeperiod=N5, nbdev=F6, array_name="slope_dif")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma}}


        # _cci_short_hist_0['slope_hist_lower0'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        _cci_short_hist_0['slope_hist_lower0'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def slope_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            slope_dif_ma = MA(slope_dif, N5, T3)
            hist = slope_dif - slope_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                    "signal1^slope_dif": slope_dif, "signal1^slope_dif_ma": slope_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_short_hist_bb['slope_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['slope_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                               'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def slope_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            close_ma, slope = EMA_SLOPE(close, timeperiod=N1)
            slope_first_ma = MA(slope, N2, T3)
            slope_second_ma = MA(slope_first_ma, N4, T3)
            slope_dif = slope_first_ma - slope_second_ma
            slope_dif_ma = MA(slope_dif, N5, T3)
            hist = slope_dif - slope_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"price^close_ma": close_ma, "signal1^slope": slope, "signal1^slope_first_ma": slope_first_ma, "signal1^slope_second_ma": slope_second_ma,
                                 "signal1^slope_dif": slope_dif, "signal1^slope_dif_ma": slope_dif_ma}}


        # _cci_short_dif_0['ema_sma_dif_lower0'] = {'N1': [50, 201, 1]}
        _cci_short_dif_0['ema_sma_dif_lower0'] = {'N1': ["logspace", [1.1, 2.3, 60]]}


        def ema_sma_dif_lower0(market_df: pd.DataFrame, N1: int = 20) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            threshold = 0
            false_cond = ema_sma_dif < threshold
            return {"price^signal_bool": false_cond, "price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif, "signal1^threshold": threshold}


        # _cci_short_dif_bb['ema_sma_dif_in_bb_short_period'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [1.5, 2.6, 0.5]], 'F3': [1.2, 3.1, 0.3]}
        _cci_short_dif_bb['ema_sma_dif_in_bb_short_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [1.5, 2.6, 0.5]], 'F3': ["arange", [1.2, 3.1, 0.3]]}


        def ema_sma_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            dif = close_ema - close_sma
            result = BB_Short_Period(dif, timeperiod=N2, nbdev=F3, array_name="dif")
            return {**result, **{"price^close_ema": close_ema, "price^close_sma": close_sma}}


        # _cci_short_hist_0['ema_sma_hist_lower0'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [0.6, 1.41, 0.2]]}
        _cci_short_hist_0['ema_sma_hist_lower0'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [0.6, 1.41, 0.2]]}


        def ema_sma_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            ema_sma_dif_ma = MA(ema_sma_dif, N2, "SMA")
            hist = ema_sma_dif - ema_sma_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif,
                    "signal1^ema_sma_dif_ma": ema_sma_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # _cci_short_hist_bb['ema_sma_hist_in_bb_short_period'] = {'N1': [50, 151, 5], 'N2': ['*', 'N1', [0.6, 1.41, 0.2]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        _cci_short_hist_bb['ema_sma_hist_in_bb_short_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'N2': ['*arange', 'N1', [0.6, 1.41, 0.2]], 'N3': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                                 'F4': ["arange", [1.2, 3.1, 0.3]]}


        def ema_sma_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            close_ema = talib.EMA(close, N1)
            close_sma = talib.SMA(close, N1)
            ema_sma_dif = close_ema - close_sma
            ema_sma_dif_ma = MA(ema_sma_dif, N2, "SMA")
            hist = ema_sma_dif - ema_sma_dif_ma
            result = BB_Short_Period(hist, timeperiod=N3, nbdev=F4, array_name="hist")
            return {**result, **{"price^close_ema": close_ema, "price^close_sma": close_sma, "signal1^ema_sma_dif": ema_sma_dif, "signal1^ema_sma_dif_ma": ema_sma_dif_ma}}


        # _cci_short_ma_0['ema_atr_short_period'] = {'N1': [10, 51, 2], 'N2': ['*', 'N1', [0.2, 0.81, 0.1]], 'F3': [1.0, 3.1, 0.2]}
        def ema_atr_short_period(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            n = len(close)
            if n < N1:
                return {"price^signal_bool": np.zeros_like(close, dtype=bool)}
            close_ma = talib.EMA(close, N1)
            bias = close - close_ma
            atr = talib.ATR(high, low, close, timeperiod=N2)
            bias_standard = np.full_like(close, fill_value=np.nan, dtype=np.float64)
            mask1 = (~np.isnan(bias)) & (atr > 1e-11)
            bias_standard[mask1] = np.abs(bias[mask1]) / atr[mask1]
            mask2 = (~np.isnan(bias)) & (atr <= 1e-11)
            bias_standard[mask2] = 0
            bias_timeperiod = max(2, round(N1 / 20))  # 大概取 13 ~ 21
            bias_standard_ma = talib.EMA(bias_standard, bias_timeperiod)
            long_cond = (bias_standard_ma > F3) & (bias_standard > bias_standard_ma) & (close > close_ma)
            short_cond = (bias_standard_ma > F3) & (bias_standard > bias_standard_ma) & (close < close_ma)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)  # 1=多头, -1=空头, 0=无信号
            result[long_cond] = 1
            result[short_cond] = -1
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == -1, "price^close_ma": close_ma, "signal1^bias_standard": bias_standard, "signal1^bias_standard_ma": bias_standard_ma, "signal1^threshold": F3}

# 有界相对振荡过滤池(kdj)# rvi>stochrsi>smi=stoch# SMA>EMA# BB_Long_Period>MA_Threshold_Long_Period>KC_Long_Period# hist>j>k
if True:

    """过滤条件函数"""

    _kdj_long_ma_0 = {}
    _kdj_long_ma_bb = {}
    _kdj_long_dif_0 = {}
    _kdj_long_dif_bb = {}
    _kdj_long_hist_0 = {}
    _kdj_long_hist_bb = {}
    _kdj_short_ma_0 = {}
    _kdj_short_ma_bb = {}
    _kdj_short_dif_0 = {}
    _kdj_short_dif_bb = {}
    _kdj_short_hist_0 = {}
    _kdj_short_hist_bb = {}


    def get_all_params_kdj_long():
        return {
            **_kdj_long_ma_0,
            **_kdj_long_ma_bb,
            **_kdj_long_dif_0,
            **_kdj_long_dif_bb,
            **_kdj_long_hist_0,
            **_kdj_long_hist_bb
        }


    def get_all_params_kdj_short():
        return {
            **_kdj_short_ma_0,
            **_kdj_short_ma_bb,
            **_kdj_short_dif_0,
            **_kdj_short_dif_bb,
            **_kdj_short_hist_0,
            **_kdj_short_hist_bb
        }


    # 多头趋势过滤（价）
    if True:

        # _kdj_long_ma_0['stoch_k_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'F4': [40, 61, 2]}
        _kdj_long_ma_0['stoch_k_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [40, 61, 2]]}


        def stoch_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            true_cond = k > F4
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^threshold": F4}


        # _kdj_long_ma_bb['stoch_k_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_long_ma_bb['stoch_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                        'F5': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result


        # _kdj_long_ma_bb['stoch_k_in_bb_long_period_2'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_long_period_2(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            upper_band, middle_band, _ = talib.BBANDS(k, timeperiod=N4, nbdevup=F5, nbdevdn=F5)
            upper_band = np.clip(upper_band, 20, 80)
            middle_band = np.clip(middle_band, 20, 80)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)
            result[crossover(k, upper_band)] = 1
            result[crossunder(k, middle_band)] = 0
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == 1, "signal1^upper_channel": upper_band, "signal1^middle_channel": middle_band, "signal1^k": k}


        # _kdj_long_ma_bb['stoch_k_in_kc_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_kc_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = KC_Long_Period(k, timeperiod=N4, multiplier=F5, array_name="k")
            return result


        # _kdj_long_ma_bb['stoch_k_in_ma_threshold_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [10, 51, 5]}
        def stoch_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Long_Period(k, timeperiod=N4, threshold=F5, array_name="k")
            return result


        # _kdj_long_ma_0['stoch_d_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        def stoch_d_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            true_cond = d > F5
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^threshold": F5}


        # _kdj_long_ma_bb['stoch_d_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_ma_bb['stoch_d_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                        'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_d_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(d, timeperiod=N5, nbdev=F6, array_name="d")
            return {**result, **{"signal1^k": k}}


        # _kdj_long_dif_0['stoch_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-5, 5.1, 1]}
        _kdj_long_dif_0['stoch_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': ["arange", [-5, 5.1, 1]]}


        def stoch_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_long_dif_bb['stoch_j_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_dif_bb['stoch_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}


        # _kdj_long_hist_0['stoch_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'F6': [-2.5, 2.6, 0.5]}
        _kdj_long_hist_0['stoch_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'],
                                                           'F6': ["arange", [-2.5, 2.6, 0.5]]}


        def stoch_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_long_hist_bb['stoch_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_long_hist_bb['stoch_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_long_ma_0['smi_k_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'T3': ["SMA"], 'F4': [-10, 11, 2]}
        _kdj_long_ma_0['smi_k_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'F4': ["arange", [-10, 11, 2]]}


        def smi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            true_cond = smi > F4
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^threshold": F4}


        # _kdj_long_ma_bb['smi_k_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_long_ma_bb['smi_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                      'F5': ["arange", [1.2, 3.1, 0.3]]}


        def smi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Long_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result


        # _kdj_long_dif_0['smi_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        _kdj_long_dif_0['smi_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                     'F5': ["arange", [-5, 6, 1]]}


        def smi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_long_dif_bb['smi_j_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_dif_bb['smi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                       'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def smi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}


        # _kdj_long_hist_0['smi_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-3, 3.1, 0.6]}
        _kdj_long_hist_0['smi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                         'N5': ['=', 'N3'], 'F6': ["arange", [-3, 3.1, 0.6]]}


        def smi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_long_hist_bb['smi_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_long_hist_bb['smi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                           'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def smi_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_long_ma_0['rvi_k_higher_threshold'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'F4': [-2, 2.1, 0.4]}
        _kdj_long_ma_0['rvi_k_higher_threshold'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def rvi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            true_cond = k > F4
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^threshold": F4}


        # _kdj_long_ma_bb['rvi_k_in_bb_long_period'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_long_ma_bb['rvi_k_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                      'F5': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Long_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result


        # _kdj_long_dif_0['rvi_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-1, 1.1, 0.2]}
        _kdj_long_dif_0['rvi_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': ["arange", [-1, 1.1, 0.2]]}


        def rvi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_long_dif_bb['rvi_j_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_dif_bb['rvi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                       'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}


        # _kdj_long_hist_0['rvi_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-0.5, 0.6, 0.1]}
        _kdj_long_hist_0['rvi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def rvi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_long_hist_bb['rvi_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_long_hist_bb['rvi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                           'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_long_ma_0['stochrsi_k_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        _kdj_long_ma_0['stochrsi_k_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'F5': ["arange", [40, 61, 2]]}


        def stochrsi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            true_cond = fastd > F5
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^threshold": F5}


        # _kdj_long_ma_bb['stochrsi_k_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_ma_bb['stochrsi_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"],
                                                           'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}


        # _kdj_long_dif_0['stochrsi_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-6, 6.1, 1.2]}
        _kdj_long_dif_0['stochrsi_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                          'F6': ["arange", [-6, 6.1, 1.2]]}


        def stochrsi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            true_cond = j > F6
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F6}


        # _kdj_long_dif_bb['stochrsi_j_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_long_dif_bb['stochrsi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                            'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            result = BB_Long_Period(j, timeperiod=N6, nbdev=F7, array_name="j")
            return {**result, **{"signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd}}


        # _kdj_long_hist_0['stochrsi_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'F7': [-3, 3.1, 0.6]}
        _kdj_long_hist_0['stochrsi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                              'N6': ['=', 'N5'], 'F7': ["arange", [-3, 3.1, 0.6]]}


        def stochrsi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            hist = j - j_ma
            true_cond = hist > F7
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist,
                    "signal1^threshold": F7}


        # _kdj_long_hist_bb['stochrsi_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
        _kdj_long_hist_bb['stochrsi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                                'N6': ['=', 'N5'], 'N7': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F8': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, N7: int, F8: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N7, nbdev=F8, array_name="hist")
            return {**result, **{"signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}

    # 空头趋势过滤（价）
    if True:
        # _kdj_short_ma_0['stoch_k_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'F4': [40, 61, 2]}
        _kdj_short_ma_0['stoch_k_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [40, 61, 2]]}


        def stoch_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            false_cond = k < F4
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^threshold": F4}


        # _kdj_short_ma_bb['stoch_k_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_short_ma_bb['stoch_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                          'F5': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result


        # _kdj_short_ma_bb['stoch_k_in_bb_short_period_2'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_short_period_2(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            _, middle_band, lower_band = talib.BBANDS(k, timeperiod=N4, nbdevup=F5, nbdevdn=F5)
            lower_band = np.clip(lower_band, 20, 80)
            middle_band = np.clip(middle_band, 20, 80)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)
            result[crossunder(k, lower_band)] = -1
            result[crossover(k, middle_band)] = 0
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == -1, "signal1^lower_channel": lower_band, "signal1^middle_channel": middle_band, "signal1^k": k}


        # _kdj_short_ma_bb['stoch_k_in_kc_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_kc_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = KC_Short_Period(k, timeperiod=N4, multiplier=F5, array_name="k")
            return result


        # _kdj_short_ma_bb['stoch_k_in_ma_threshold_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [10, 51, 5]}
        def stoch_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T3 == "SMA":
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            else:
                k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Short_Period(k, timeperiod=N4, threshold=F5, array_name="k")
            return result


        # _kdj_short_ma_0['stoch_d_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        def stoch_d_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            false_cond = d < F5
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^threshold": F5}


        # _kdj_short_ma_bb['stoch_d_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_ma_bb['stoch_d_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                          'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_d_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(d, timeperiod=N5, nbdev=F6, array_name="d")
            return {**result, **{"signal1^k": k}}


        # _kdj_short_dif_0['stoch_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-5, 5.1, 1]}
        _kdj_short_dif_0['stoch_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': ["arange", [-5, 5.1, 1]]}


        def stoch_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_short_dif_bb['stoch_j_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_dif_bb['stoch_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}


        # _kdj_short_hist_0['stoch_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'F6': [-2.5, 2.6, 0.5]}
        _kdj_short_hist_0['stoch_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'],
                                                           'F6': ["arange", [-2.5, 2.6, 0.5]]}


        def stoch_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_short_hist_bb['stoch_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_short_hist_bb['stoch_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'],
                                                               'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def stoch_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            if T4 == "SMA":
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            else:
                k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_short_ma_0['smi_k_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'T3': ["SMA"], 'F4': [-10, 11, 2]}
        _kdj_short_ma_0['smi_k_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'F4': ["arange", [-10, 11, 2]]}


        def smi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            false_cond = smi < F4
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^threshold": F4}


        # _kdj_short_ma_bb['smi_k_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_short_ma_bb['smi_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                        'F5': ["arange", [1.2, 3.1, 0.3]]}


        def smi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Short_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result


        # _kdj_short_dif_0['smi_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        _kdj_short_dif_0['smi_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                     'F5': ["arange", [-5, 6, 1]]}


        def smi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_short_dif_bb['smi_j_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_dif_bb['smi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                         'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def smi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}


        # _kdj_short_hist_0['smi_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-3, 3.1, 0.6]}
        _kdj_short_hist_0['smi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                         'N5': ['=', 'N3'], 'F6': ["arange", [-3, 3.1, 0.6]]}


        def smi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_short_hist_bb['smi_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_short_hist_bb['smi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"],
                                                             'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def smi_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_short_ma_0['rvi_k_lower_threshold'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'F4': [-2, 2.1, 0.4]}
        _kdj_short_ma_0['rvi_k_lower_threshold'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def rvi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            false_cond = k < F4
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^threshold": F4}


        # _kdj_short_ma_bb['rvi_k_in_bb_short_period'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _kdj_short_ma_bb['rvi_k_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                        'F5': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Short_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result


        # _kdj_short_dif_0['rvi_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-1, 1.1, 0.2]}
        _kdj_short_dif_0['rvi_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': ["arange", [-1, 1.1, 0.2]]}


        def rvi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        # _kdj_short_dif_bb['rvi_j_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_dif_bb['rvi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}


        # _kdj_short_hist_0['rvi_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-0.5, 0.6, 0.1]}
        _kdj_short_hist_0['rvi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def rvi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _kdj_short_hist_bb['rvi_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_short_hist_bb['rvi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def rvi_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}


        # _kdj_short_ma_0['stochrsi_k_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        _kdj_short_ma_0['stochrsi_k_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'F5': ["arange", [40, 61, 2]]}


        def stochrsi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            false_cond = fastd < F5
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^threshold": F5}


        # _kdj_short_ma_bb['stochrsi_k_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_ma_bb['stochrsi_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"],
                                                             'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}


        # _kdj_short_dif_0['stochrsi_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-6, 6.1, 1.2]}
        _kdj_short_dif_0['stochrsi_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                          'F6': ["arange", [-6, 6.1, 1.2]]}


        def stochrsi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            false_cond = j < F6
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F6}


        # _kdj_short_dif_bb['stochrsi_j_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _kdj_short_dif_bb['stochrsi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                              'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            result = BB_Short_Period(j, timeperiod=N6, nbdev=F7, array_name="j")
            return {**result, **{"signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd}}


        # _kdj_short_hist_0['stochrsi_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'F7': [-3, 3.1, 0.6]}
        _kdj_short_hist_0['stochrsi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                              'N6': ['=', 'N5'], 'F7': ["arange", [-3, 3.1, 0.6]]}


        def stochrsi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            hist = j - j_ma
            false_cond = hist < F7
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist,
                    "signal1^threshold": F7}


        # _kdj_short_hist_bb['stochrsi_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
        _kdj_short_hist_bb['stochrsi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                                  'N6': ['=', 'N5'], 'N7': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F8': ["arange", [1.2, 3.1, 0.3]]}


        def stochrsi_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int, N7: int, F8: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N7, nbdev=F8, array_name="hist")
            return {**result, **{"signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}

# 有界动量强度过滤池(rsi)# tsi>rsi>cmo>aroon# SMA>EMA# BB_Long_Period>KC_Long_Period>higher0
if True:

    """过滤条件函数"""

    _rsi_long_ma_0 = {}
    _rsi_long_ma_bb = {}
    _rsi_long_dif_0 = {}
    _rsi_long_dif_bb = {}
    _rsi_long_hist_0 = {}
    _rsi_long_hist_bb = {}
    _rsi_short_ma_0 = {}
    _rsi_short_ma_bb = {}
    _rsi_short_dif_0 = {}
    _rsi_short_dif_bb = {}
    _rsi_short_hist_0 = {}
    _rsi_short_hist_bb = {}


    def get_all_params_rsi_long():
        return {
            **_rsi_long_ma_0,
            **_rsi_long_ma_bb,
            **_rsi_long_dif_0,
            **_rsi_long_dif_bb,
            **_rsi_long_hist_0,
            **_rsi_long_hist_bb
        }


    def get_all_params_rsi_short():
        return {
            **_rsi_short_ma_0,
            **_rsi_short_ma_bb,
            **_rsi_short_dif_0,
            **_rsi_short_dif_bb,
            **_rsi_short_hist_0,
            **_rsi_short_hist_bb
        }


    # 多头趋势过滤（价）
    if True:
        # _rsi_long_ma_0['rsi_ma_higher_threshold'] = {'N1': [60, 101, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [49, 51.1, 0.2]}
        _rsi_long_ma_0['rsi_ma_higher_threshold'] = {'N1': ["logspace", [1.2, 2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [49, 51.1, 0.2]]}


        def rsi_ma_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = MA(rsi, N2, T3)
            true_cond = rsi_ma > F4
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma, "signal1^threshold": F4}


        # _rsi_long_ma_bb['rsi_ma_in_bb_long_period'] = {'N1': [60, 101, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_long_ma_bb['rsi_ma_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                       'F5': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = MA(rsi, N2, T3)
            result = BB_Long_Period(rsi_ma, timeperiod=N4, nbdev=F5, array_name="rsi_ma")
            return {**result, **{"signal1^rsi": rsi}}


        # _rsi_long_dif_0['rsi_dif_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-0.4, 0.41, 0.08]}
        _rsi_long_dif_0['rsi_dif_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                       'F5': ["arange", [-0.4, 0.41, 0.08]]}


        def rsi_dif_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            true_cond = rsi_dif > F5
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma,
                    "signal1^rsi_dif": rsi_dif, "signal1^threshold": F5}


        # _rsi_long_dif_bb['rsi_dif_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_long_dif_bb['rsi_dif_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            result = BB_Long_Period(rsi_dif, timeperiod=N5, nbdev=F6, array_name="rsi_dif")
            return {**result, **{"signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma}}


        # _rsi_long_hist_0['rsi_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-0.2, 0.21, 0.04]}
        _rsi_long_hist_0['rsi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                         'F6': ["arange", [-0.2, 0.21, 0.04]]}


        def rsi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            rsi_dif_ma = MA(rsi_dif, N5, T3)
            hist = rsi_dif - rsi_dif_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma,
                    "signal1^rsi_dif": rsi_dif, "signal1^rsi_dif_ma": rsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_long_hist_bb['rsi_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_long_hist_bb['rsi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            rsi_dif_ma = MA(rsi_dif, N5, T3)
            hist = rsi_dif - rsi_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma, "signal1^rsi_dif": rsi_dif, "signal1^rsi_dif_ma": rsi_dif_ma}}


        # _rsi_long_ma_0['cmo_ma_higher_threshold'] = {'N1': [90, 151, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [-2, 2.1, 0.4]}
        _rsi_long_ma_0['cmo_ma_higher_threshold'] = {'N1': ["logspace", [1.3, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def cmo_ma_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_ma = MA(cmo, N2, T3)
            true_cond = cmo_ma > F4
            return {"price^signal_bool": true_cond, "signal1^cmo": cmo, "signal1^cmo_ma": cmo_ma, "signal1^threshold": F4}


        # _rsi_long_ma_bb['cmo_ma_in_bb_long_period'] = {'N1': [90, 151, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_long_ma_bb['cmo_ma_in_bb_long_period'] = {'N1': ["logspace", [1.3, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                       'F5': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_ma = MA(cmo, N2, T3)
            result = BB_Long_Period(cmo_ma, timeperiod=N4, nbdev=F5, array_name="cmo_ma")
            return {**result, **{"signal1^cmo": cmo}}


        # _rsi_long_dif_0['cmo_dif_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-1, 1.1, 0.2]}
        _rsi_long_dif_0['cmo_dif_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                       'F5': ["arange", [-1, 1.1, 0.2]]}


        def cmo_dif_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            true_cond = cmo_dif > F5
            return {"price^signal_bool": true_cond, "signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma,
                    "signal1^cmo_dif": cmo_dif, "signal1^threshold": F5}


        # _rsi_long_dif_bb['cmo_dif_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_long_dif_bb['cmo_dif_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            result = BB_Long_Period(cmo_dif, timeperiod=N5, nbdev=F6, array_name="cmo_dif")
            return {**result, **{"signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma}}


        # _rsi_long_hist_0['cmo_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-0.5, 0.6, 0.1]}
        _rsi_long_hist_0['cmo_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def cmo_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            cmo_dif_ma = MA(cmo_dif, N5, T3)
            hist = cmo_dif - cmo_dif_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma,
                    "signal1^cmo_dif": cmo_dif, "signal1^cmo_dif_ma": cmo_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_long_hist_bb['cmo_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_long_hist_bb['cmo_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            cmo_dif_ma = MA(cmo_dif, N5, T3)
            hist = cmo_dif - cmo_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma, "signal1^cmo_dif": cmo_dif, "signal1^cmo_dif_ma": cmo_dif_ma}}


        # _rsi_long_ma_0['tsi_ma_higher_threshold'] = {'N1': [50, 91, 2], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'F4': [-2, 2.1, 0.4]}
        _rsi_long_ma_0['tsi_ma_higher_threshold'] = {'N1': ["logspace", [1.1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def tsi_ma_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            true_cond = tsi_ma > F4
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_ma": tsi_ma, "signal1^threshold": F4}


        # _rsi_long_ma_bb['tsi_ma_in_bb_long_period'] = {'N1': [50, 91, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['*', 'N3', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_long_ma_bb['tsi_ma_in_bb_long_period'] = {'N1': ["logspace", [1.1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['*arange', 'N3', [1.5, 2.6, 0.5]],
                                                       'F5': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            result = BB_Long_Period(tsi_ma, timeperiod=N4, nbdev=F5, array_name="tsi_ma")
            return {**result, **{"signal1^tsi": tsi}}


        # _rsi_long_dif_0['tsi_dif_higher_threshold'] = {'N1': [50, 151, 5], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'F5': [-1, 1.1, 0.2]}
        _rsi_long_dif_0['tsi_dif_higher_threshold'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                       'F5': ["arange", [-1, 1.1, 0.2]]}


        def tsi_dif_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            true_cond = tsi_dif > F5
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^threshold": F5}


        # _rsi_long_dif_bb['tsi_dif_in_bb_long_period'] = {'N1': [50, 151, 5], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_long_dif_bb['tsi_dif_in_bb_long_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                         'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            result = BB_Long_Period(tsi_dif, timeperiod=N5, nbdev=F6, array_name="tsi_dif")
            return {**result, **{"signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma}}


        # _rsi_long_hist_0['tsi_hist_higher_threshold'] = {'N1': [50, 151, 5], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'F6': [-0.5, 0.6, 0.1]}
        _rsi_long_hist_0['tsi_hist_higher_threshold'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def tsi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_long_hist_bb['tsi_hist_in_bb_long_period'] = {'N1': [50, 151, 5], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_long_hist_bb['tsi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                           'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma, "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma}}


        # _rsi_long_ma_0['aroon_higher_threshold'] = {'N1': [70, 131, 3], 'F2': [-12, 12.1, 2.4]}
        def aroon_higher_threshold(market_df: pd.DataFrame, N1: int, F2: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            true_cond = aroon > F2
            return {"price^signal_bool": true_cond, "signal1^aroon": aroon, "signal1^threshold": F2}


        # _rsi_long_ma_0['aroon_ma_higher_threshold'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [-12, 12.1, 2.4]}
        _rsi_long_ma_0['aroon_ma_higher_threshold'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-12, 12.1, 2.4]]}


        def aroon_ma_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_ma = MA(aroon, N2, T3)
            true_cond = aroon_ma > F4
            return {"price^signal_bool": true_cond, "signal1^aroon": aroon, "signal1^aroon_ma": aroon_ma, "signal1^threshold": F4}


        # _rsi_long_ma_bb['aroon_ma_in_bb_long_period'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_long_ma_bb['aroon_ma_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_ma_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_ma = MA(aroon, N2, T3)
            result = BB_Long_Period(aroon_ma, timeperiod=N4, nbdev=F5, array_name="aroon_ma")
            return {**result, **{"signal1^aroon": aroon}}


        # _rsi_long_dif_0['aroon_dif_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-6, 6.1, 1.2]}
        _rsi_long_dif_0['aroon_dif_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'F5': ["arange", [-6, 6.1, 1.2]]}


        def aroon_dif_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            true_cond = aroon_dif > F5
            return {"price^signal_bool": true_cond, "signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma,
                    "signal1^aroon_dif": aroon_dif, "signal1^threshold": F5}


        # _rsi_long_dif_bb['aroon_dif_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_long_dif_bb['aroon_dif_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_dif_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            result = BB_Long_Period(aroon_dif, timeperiod=N5, nbdev=F6, array_name="aroon_dif")
            return {**result, **{"signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma}}


        # _rsi_long_hist_0['aroon_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-3, 3.1, 0.6]}
        _rsi_long_hist_0['aroon_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'F6': ["arange", [-3, 3.1, 0.6]]}


        def aroon_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            aroon_dif_ma = MA(aroon_dif, N5, T3)
            hist = aroon_dif - aroon_dif_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma,
                    "signal1^aroon_dif": aroon_dif, "signal1^aroon_dif_ma": aroon_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_long_hist_bb['aroon_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_long_hist_bb['aroon_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            aroon_dif_ma = MA(aroon_dif, N5, T3)
            hist = aroon_dif - aroon_dif_ma
            result = BB_Long_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma, "signal1^aroon_dif": aroon_dif,
                                 "signal1^aroon_dif_ma": aroon_dif_ma}}

    # 空头趋势过滤（价）
    if True:
        # _rsi_short_ma_0['rsi_ma_lower_threshold'] = {'N1': [60, 101, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [49, 51.1, 0.2]}
        _rsi_short_ma_0['rsi_ma_lower_threshold'] = {'N1': ["logspace", [1.2, 2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [49, 51.1, 0.2]]}


        def rsi_ma_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = MA(rsi, N2, T3)
            false_cond = rsi_ma < F4
            return {"price^signal_bool": false_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma, "signal1^threshold": F4}


        # _rsi_short_ma_bb['rsi_ma_in_bb_short_period'] = {'N1': [60, 101, 2], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_short_ma_bb['rsi_ma_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = MA(rsi, N2, T3)
            result = BB_Short_Period(rsi_ma, timeperiod=N4, nbdev=F5, array_name="rsi_ma")
            return {**result, **{"signal1^rsi": rsi}}


        # _rsi_short_dif_0['rsi_dif_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-0.4, 0.41, 0.08]}
        _rsi_short_dif_0['rsi_dif_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                       'F5': ["arange", [-0.4, 0.41, 0.08]]}


        def rsi_dif_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            false_cond = rsi_dif < F5
            return {"price^signal_bool": false_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma,
                    "signal1^rsi_dif": rsi_dif, "signal1^threshold": F5}


        # _rsi_short_dif_bb['rsi_dif_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_short_dif_bb['rsi_dif_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            result = BB_Short_Period(rsi_dif, timeperiod=N5, nbdev=F6, array_name="rsi_dif")
            return {**result, **{"signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma}}


        # _rsi_short_hist_0['rsi_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-0.2, 0.21, 0.04]}
        _rsi_short_hist_0['rsi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                         'F6': ["arange", [-0.2, 0.21, 0.04]]}


        def rsi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            rsi_dif_ma = MA(rsi_dif, N5, T3)
            hist = rsi_dif - rsi_dif_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma,
                    "signal1^rsi_dif": rsi_dif, "signal1^rsi_dif_ma": rsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_short_hist_bb['rsi_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_short_hist_bb['rsi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def rsi_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_first_ma = MA(rsi, N2, T3)
            rsi_second_ma = MA(rsi_first_ma, N4, T3)
            rsi_dif = rsi_first_ma - rsi_second_ma
            rsi_dif_ma = MA(rsi_dif, N5, T3)
            hist = rsi_dif - rsi_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma, "signal1^rsi_second_ma": rsi_second_ma, "signal1^rsi_dif": rsi_dif, "signal1^rsi_dif_ma": rsi_dif_ma}}


        # _rsi_short_ma_0['cmo_ma_lower_threshold'] = {'N1': [90, 151, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [-2, 2.1, 0.4]}
        _rsi_short_ma_0['cmo_ma_lower_threshold'] = {'N1': ["logspace", [1.3, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def cmo_ma_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_ma = MA(cmo, N2, T3)
            false_cond = cmo_ma < F4
            return {"price^signal_bool": false_cond, "signal1^cmo": cmo, "signal1^cmo_ma": cmo_ma, "signal1^threshold": F4}


        # _rsi_short_ma_bb['cmo_ma_in_bb_short_period'] = {'N1': [90, 151, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_short_ma_bb['cmo_ma_in_bb_short_period'] = {'N1': ["logspace", [1.3, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_ma = MA(cmo, N2, T3)
            result = BB_Short_Period(cmo_ma, timeperiod=N4, nbdev=F5, array_name="cmo_ma")
            return {**result, **{"signal1^cmo": cmo}}


        # _rsi_short_dif_0['cmo_dif_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-1, 1.1, 0.2]}
        _rsi_short_dif_0['cmo_dif_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                       'F5': ["arange", [-1, 1.1, 0.2]]}


        def cmo_dif_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            false_cond = cmo_dif < F5
            return {"price^signal_bool": false_cond, "signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma,
                    "signal1^cmo_dif": cmo_dif, "signal1^threshold": F5}


        # _rsi_short_dif_bb['cmo_dif_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_short_dif_bb['cmo_dif_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                           'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            result = BB_Short_Period(cmo_dif, timeperiod=N5, nbdev=F6, array_name="cmo_dif")
            return {**result, **{"signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma}}


        # _rsi_short_hist_0['cmo_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-0.5, 0.6, 0.1]}
        _rsi_short_hist_0['cmo_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def cmo_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            cmo_dif_ma = MA(cmo_dif, N5, T3)
            hist = cmo_dif - cmo_dif_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma,
                    "signal1^cmo_dif": cmo_dif, "signal1^cmo_dif_ma": cmo_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_short_hist_bb['cmo_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_short_hist_bb['cmo_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                             'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def cmo_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            cmo = CMO(close, timeperiod=N1)
            cmo_first_ma = MA(cmo, N2, T3)
            cmo_second_ma = MA(cmo_first_ma, N4, T3)
            cmo_dif = cmo_first_ma - cmo_second_ma
            cmo_dif_ma = MA(cmo_dif, N5, T3)
            hist = cmo_dif - cmo_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^cmo": cmo, "signal1^cmo_first_ma": cmo_first_ma, "signal1^cmo_second_ma": cmo_second_ma, "signal1^cmo_dif": cmo_dif, "signal1^cmo_dif_ma": cmo_dif_ma}}


        # _rsi_short_ma_0['tsi_ma_lower_threshold'] = {'N1': [50, 91, 2], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'F4': [-2, 2.1, 0.4]}
        _rsi_short_ma_0['tsi_ma_lower_threshold'] = {'N1': ["logspace", [1.1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F4': ["arange", [-2, 2.1, 0.4]]}


        def tsi_ma_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            false_cond = tsi_ma < F4
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_ma": tsi_ma, "signal1^threshold": F4}


        # _rsi_short_ma_bb['tsi_ma_in_bb_short_period'] = {'N1': [50, 91, 2], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['*', 'N3', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_short_ma_bb['tsi_ma_in_bb_short_period'] = {'N1': ["logspace", [1.1, 2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['*arange', 'N3', [1.5, 2.6, 0.5]],
                                                         'F5': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            result = BB_Short_Period(tsi_ma, timeperiod=N4, nbdev=F5, array_name="tsi_ma")
            return {**result, **{"signal1^tsi": tsi}}


        # _rsi_short_dif_0['tsi_dif_lower_threshold'] = {'N1': [50, 151, 5], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'F5': [-1, 1.1, 0.2]}
        _rsi_short_dif_0['tsi_dif_lower_threshold'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                       'F5': ["arange", [-1, 1.1, 0.2]]}


        def tsi_dif_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            false_cond = tsi_dif < F5
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^threshold": F5}


        # _rsi_short_dif_bb['tsi_dif_in_bb_short_period'] = {'N1': [50, 151, 5], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_short_dif_bb['tsi_dif_in_bb_short_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                           'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            result = BB_Short_Period(tsi_dif, timeperiod=N5, nbdev=F6, array_name="tsi_dif")
            return {**result, **{"signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma}}


        # _rsi_short_hist_0['tsi_hist_lower_threshold'] = {'N1': [50, 151, 5], 'T2': ["EMA", "SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'F6': [-0.5, 0.6, 0.1]}
        _rsi_short_hist_0['tsi_hist_lower_threshold'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                         'F6': ["arange", [-0.5, 0.6, 0.1]]}


        def tsi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_short_hist_bb['tsi_hist_in_bb_short_period'] = {'N1': [50, 151, 5], 'T2': ["SMA"], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_short_hist_bb['tsi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.1, 2.2, 40]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                             'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def tsi_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, N6: int, F7: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma, "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma}}


        # _rsi_short_ma_0['aroon_lower_threshold'] = {'N1': [70, 131, 3], 'F2': [-12, 12.1, 2.4]}
        def aroon_lower_threshold(market_df: pd.DataFrame, N1: int, F2: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            false_cond = aroon < F2
            return {"price^signal_bool": false_cond, "signal1^aroon": aroon, "signal1^threshold": F2}


        # _rsi_short_ma_0['aroon_ma_lower_threshold'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'F4': [-12, 12.1, 2.4]}
        _rsi_short_ma_0['aroon_ma_lower_threshold'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-12, 12.1, 2.4]]}


        def aroon_ma_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_ma = MA(aroon, N2, T3)
            false_cond = aroon_ma < F4
            return {"price^signal_bool": false_cond, "signal1^aroon": aroon, "signal1^aroon_ma": aroon_ma, "signal1^threshold": F4}


        # _rsi_short_ma_bb['aroon_ma_in_bb_short_period'] = {'N1': [70, 131, 3], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        _rsi_short_ma_bb['aroon_ma_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]],
                                                           'F5': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_ma_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_ma = MA(aroon, N2, T3)
            result = BB_Short_Period(aroon_ma, timeperiod=N4, nbdev=F5, array_name="aroon_ma")
            return {**result, **{"signal1^aroon": aroon}}


        # _rsi_short_dif_0['aroon_dif_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'F5': [-6, 6.1, 1.2]}
        _rsi_short_dif_0['aroon_dif_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                         'F5': ["arange", [-6, 6.1, 1.2]]}


        def aroon_dif_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            false_cond = aroon_dif < F5
            return {"price^signal_bool": false_cond, "signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma,
                    "signal1^aroon_dif": aroon_dif, "signal1^threshold": F5}


        # _rsi_short_dif_bb['aroon_dif_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _rsi_short_dif_bb['aroon_dif_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'],
                                                             'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_dif_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            result = BB_Short_Period(aroon_dif, timeperiod=N5, nbdev=F6, array_name="aroon_dif")
            return {**result, **{"signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma}}


        # _rsi_short_hist_0['aroon_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'F6': [-3, 3.1, 0.6]}
        _rsi_short_hist_0['aroon_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                           'F6': ["arange", [-3, 3.1, 0.6]]}


        def aroon_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            aroon_dif_ma = MA(aroon_dif, N5, T3)
            hist = aroon_dif - aroon_dif_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma,
                    "signal1^aroon_dif": aroon_dif, "signal1^aroon_dif_ma": aroon_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # _rsi_short_hist_bb['aroon_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.3, 0.51, 0.05]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
        _rsi_short_hist_bb['aroon_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2'],
                                                               'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}


        def aroon_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: int, F7: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon = aroon_up - aroon_down
            aroon_first_ma = MA(aroon, N2, T3)
            aroon_second_ma = MA(aroon_first_ma, N4, T3)
            aroon_dif = aroon_first_ma - aroon_second_ma
            aroon_dif_ma = MA(aroon_dif, N5, T3)
            hist = aroon_dif - aroon_dif_ma
            result = BB_Short_Period(hist, timeperiod=N6, nbdev=F7, array_name="hist")
            return {**result, **{"signal1^aroon": aroon, "signal1^aroon_first_ma": aroon_first_ma, "signal1^aroon_second_ma": aroon_second_ma, "signal1^aroon_dif": aroon_dif,
                                 "signal1^aroon_dif_ma": aroon_dif_ma}}

# 波动过滤池(std)
if True:

    """过滤条件函数"""

    _std_ma = {}
    _std_dif = {}
    _std_both = {}
    demo_std = {}


    def get_all_params_std():
        return {
            **_std_ma,
            **_std_dif,
            **_std_both
        }


    # 波动过滤（价）
    if True:

        _std_ma['time_timezone_close'] = {'N1': [0, 1, 7, 8, 12, 13, 23], 'N2': [0, 1, 2, 3]}


        # demo_std['timezone_close'] = {'N1': [0, 1, 7, 8, 12, 13, 23], 'N2': [0, 1, 2, 3]}
        def time_timezone_close(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            datetime_arr = market_df['datetime'].dt.hour.values
            next_datetime_arr = np.concatenate((datetime_arr[1:], [np.nan]))
            if N2 == 0:
                true_cond = (datetime_arr == N1) | (next_datetime_arr != N1)
            elif N1 + N2 >= 24:
                N3 = N1 + N2 - 24
                true_cond = (next_datetime_arr < N1) & (next_datetime_arr >= N3)
            else:
                N3 = N1 + N2
                true_cond = (next_datetime_arr < N1) | (next_datetime_arr >= N3)
            return {"price^signal_bool": true_cond}


        _std_ma['std_std_threshold'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}
        demo_std['std_std_threshold'] = {'N1': [60, 90, 120, 160, 200], 'N2': ["=", "N1"], 'F3': [0.4], 'B4': [True, False]}  # F2:0.4-0.5, 1-1.5


        def std_std_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            close = market_df['close'].values
            std = talib.STDDEV(close, N1)
            mean = talib.SMA(close, N1)
            norm_std = std * 100 / mean
            norm_std = _rolling_pct_rank(norm_std, N2)
            threshold = F3
            if B4:
                true_cond = norm_std >= threshold
            else:
                true_cond = norm_std <= threshold
            return {"price^signal_bool": true_cond, "signal1^std": std, "signal2^norm_std": norm_std, "signal2^threshold": threshold}


        _std_ma['std_rv_pct_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}
        demo_std['std_rv_pct_threshold'] = {'N1': [60, 90, 120, 160, 200], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}


        def std_rv_pct_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            """已实现波动率历史分位。B4=True: 分位>=F3 判高波动；B4=False: <=F3 判低波动。"""
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            close = market_df['close'].values
            rv = _realized_vol(close, N1)
            rv_pct = _rolling_pct_rank(rv, N2)
            threshold = F3
            if B4:
                true_cond = rv_pct >= threshold
            else:
                true_cond = rv_pct <= threshold

            return {"price^signal_bool": true_cond, "signal1^rv": rv, "signal2^rv_pct": rv_pct, "signal2^threshold": threshold}


        _std_ma['std_parkinson_pct_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["*arange", "N1", [2, 4.1, 1]], 'F3': [0.5], 'B4': [True, False]}
        demo_std['std_parkinson_pct_threshold'] = {'N1': [60, 90, 120, 160, 200], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}


        def std_parkinson_pct_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            """Parkinson 高低价波动率历史分位。判定同 rv_pct_threshold。"""
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            hl2 = np.log(high / low) ** 2
            park = pd.Series(hl2).rolling(N1).mean().values
            park_pct = _rolling_pct_rank(park, N2)
            threshold = F3
            if B4:
                true_cond = park_pct >= threshold
            else:
                true_cond = park_pct <= threshold

            return {"price^signal_bool": true_cond, "signal1^parkinson": park, "signal2^parkinson_pct": park_pct, "signal2^threshold": threshold}


        _std_dif['std_std_dif0'] = {'N1': ["logspace", [1.3, 2.5, 30]], 'N2': ['arange', [20, 61, 10]], 'B3': [True, False]}
        demo_std['std_std_dif0'] = {'N1': [60, 90, 120, 160, 200, 250, 300], 'N2': ['*', "N1", 0.2], 'B3': [True, False]}


        def std_std_dif0(market_df: pd.DataFrame, N1: int, N2: int, B3: bool = True) -> dict:
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            close = market_df['close'].values
            std = talib.STDDEV(close, N1)
            std_ma = talib.SMA(std, N2)
            std_dif = std - std_ma
            threshold = 0
            if B3:
                true_cond = std_dif >= threshold
            else:
                true_cond = std_dif <= threshold
            return {"price^signal_bool": true_cond, "signal1^std": std, "signal1^std_ma": std_ma, "signal1^std_dif": std_dif, "signal1^threshold": threshold}


        _std_dif['std_vol_ratio_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["*arange", "N1", [2, 6.1, 1]], 'F3': [50], 'B4': [True, False]}
        demo_std['std_vol_ratio_threshold'] = {'N1': [60, 90, 120, 160, 200], 'N2': ['*', "N1", 2], 'F3': [50], 'B4': [True, False]}


        def std_vol_ratio_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            """波动率比率 RV(N1)/RV(N2)。B4=True: >=F3 判升波；B4=False: <=F3 判降波。"""
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            close = market_df['close'].values
            rv_short = _realized_vol(close, N1)
            rv_long = _realized_vol(close, N2)
            with np.errstate(divide='ignore', invalid='ignore'):
                vol_ratio = rv_short / rv_long
            vol_ratio = 100 - (100 / (1 + vol_ratio))
            threshold = F3
            if B4:
                true_cond = vol_ratio >= threshold
            else:
                true_cond = vol_ratio <= threshold
            return {"price^signal_bool": true_cond, "signal1^rv_short": rv_short, "signal1^rv_long": rv_long,
                    "signal2^vol_ratio": vol_ratio, "signal2^threshold": threshold}


        _std_both['std_std_up_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}
        demo_std['std_std_up_high'] = {'N1': [60, 90, 120, 160, 200, 250], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}


        def std_std_up_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            close = market_df['close'].values
            std = talib.STDDEV(close, N1)
            mean = talib.SMA(close, N1)
            norm_std = std * 100 / mean
            result = Up_High_Period(norm_std, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="norm_std")
            return {**result, **{"signal1^std": std}}


        # _std_both['std_std_dn_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        # demo_std['std_std_dn_high'] = {'N1': [60,90,150,200,300], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        # def std_std_dn_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
        #     assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
        #     close = market_df['close'].values
        #     std = talib.STDDEV(close, N1)
        #     mean = talib.SMA(close, N1)
        #     norm_std = std * 100 / mean
        #     result = Dn_High_Period(norm_std, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="norm_std")
        #     # print(market_df.head())
        #     # print(market_df.tail())
        #     return {**result, **{"signal1^std": std}}

        _std_both['std_std_dn_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        demo_std['std_std_dn_high'] = {'N1': [60, 90, 120, 160, 200, 250], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}


        def std_std_dn_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            close = market_df['close'].values
            std = talib.STDDEV(close, N1)
            mean = talib.SMA(close, N1)
            norm_std = std * 100 / mean
            result = Dn_High_Period(norm_std, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="norm_std")
            return {**result, **{"signal1^std": std}}

# 趋势过滤池(trend)
if True:

    """过滤条件函数"""

    _trend_ma = {}
    _trend_dif = {}
    _trend_both = {}
    demo_trend = {}


    def get_all_params_trend():
        return {
            **_trend_ma,
            **_trend_dif,
            **_trend_both
        }


    # 趋势过滤（价）
    if True:

        _trend_ma['trend_adx_threshold'] = {'N1': ["logspace", [1.1, 2.2, 20]], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}
        demo_trend['trend_adx_threshold'] = {'N1': [30, 40, 60, 90, 150], 'N2': ["=", "N1"], 'F3': [0.4], 'B4': [True, False]}


        def trend_adx_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            norm_adx = _rolling_pct_rank(adx, N2)
            threshold = F3
            if B4:
                true_cond = norm_adx >= threshold
            else:
                true_cond = norm_adx <= threshold
            return {"price^signal_bool": true_cond, "signal1^adx": adx, "signal2^norm_adx": norm_adx, "signal2^threshold": threshold}


        _trend_dif['trend_adx_dif0'] = {'N1': ["logspace", [1.1, 2.2, 20]], 'N2': ['arange', [20, 61, 10]], 'B3': [True, False]}
        demo_trend['trend_adx_dif0'] = {'N1': [90, 150, 200, 300, 400], 'N2': ['*', "N1", 0.2], 'B3': [True, False]}


        def trend_adx_dif0(market_df: pd.DataFrame, N1: int, N2: int, B3: bool = True) -> dict:
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            adx_ma = talib.SMA(adx, timeperiod=N2)
            adx_dif = adx - adx_ma
            threshold = 0
            if B3:
                true_cond = adx_dif >= threshold
            else:
                true_cond = adx_dif <= threshold
            return {"price^signal_bool": true_cond, "signal1^adx": adx, "signal1^adx_ma": adx_ma, "signal1^adx_dif": adx_dif, "signal1^threshold": threshold}


        _trend_both['trend_adx_up_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}
        demo_trend['trend_adx_up_high'] = {'N1': [60, 90, 150, 200, 300], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}


        def trend_adx_up_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            result = Up_High_Period(adx, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="adx")
            return result


        _trend_both['trend_adx_dn_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        demo_trend['trend_adx_dn_high'] = {'N1': [60, 90, 150, 200, 300], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}


        def trend_adx_dn_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            result = Up_High_Period(adx, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="adx")
            return result


        _trend_ma['trend_aroon_mean_ma_threshold'] = {'N1': ["logspace", [1.2, 2.3, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F3': ["arange", [40, 56, 5]], 'B4': [True, False]}
        demo_trend['trend_aroon_mean_ma_threshold'] = {'N1': [60, 90, 150, 200, 300], 'N2': ['*', "N1", 0.2], 'F3': [50], 'B4': [True, False]}


        def trend_aroon_mean_ma_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            """AROON 指标通过最高价/最低价的时间距离当前的时间来判断趋势方向，差值大于0表示多头趋势，差值小于0表示空头趋势"""
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            aroon_down, aroon_up = talib.AROON(high, low, timeperiod=N1)
            aroon_mean = (aroon_up + aroon_down) / 2
            aroon_mean_ma = talib.SMA(aroon_mean, N2)
            threshold = F3
            if B4:
                true_cond = aroon_mean_ma >= threshold
            else:
                true_cond = aroon_mean_ma <= threshold
            return {"price^signal_bool": true_cond, "signal1^aroon_mean": aroon_mean, "signal1^aroon_mean_ma": aroon_mean_ma, "signal1^threshold": threshold}


        _trend_ma['trend_trend_r2_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'F2': ["arange", [0.004, 0.011, 0.002]], 'B3': [True, False]}
        demo_trend['trend_trend_r2_threshold'] = {'N1': [90, 150, 200, 300], 'F2': [0.3], 'B3': [True, False]}


        def trend_trend_r2_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            """趋势R²：对数价格对时间回归的决定系数。B3=True: >=F2 判趋势市。"""
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            close = market_df['close']
            # 一元回归 R² ≡ 与时间的 Pearson 相关系数平方（向量化等价实现）
            log_close = pd.Series(np.log(close))
            c_ret = close.pct_change()
            c_ret_ma = talib.SMA(c_ret, N1) * 10000
            t = pd.Series(np.arange(len(close)), index=close.index)
            trend_r2 = (log_close.rolling(N1).corr(t) ** 2 * abs(c_ret_ma)).values
            # threshold = (talib.STDDEV(c_ret,N1) * F2 * 100).values
            # threshold = F2
            threshold = pd.Series(trend_r2).rolling(300).quantile(F2).values
            if B3:
                true_cond = trend_r2 >= threshold
            else:
                true_cond = trend_r2 <= threshold
            return {"price^signal_bool": true_cond, "signal1^trend_r2": trend_r2, "signal1^threshold": threshold}


        _trend_ma['trend_choppiness_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'F2': ["arange", [35, 60.1, 5]], 'B3': [True, False]}
        demo_trend['trend_choppiness_threshold'] = {'N1': [60, 90, 150, 200, 300], 'F2': [50], 'B3': [True, False]}


        def trend_choppiness_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            """Choppiness 震荡指数。B3=True: >=F2 判震荡市；B3=False: <=F2 判趋势市。"""
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            prev_close = np.roll(close, 1)
            prev_close[0] = np.nan
            tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
            atr_sum = pd.Series(tr).rolling(N1).sum()
            hh = pd.Series(high).rolling(N1).max()
            ll = pd.Series(low).rolling(N1).min()
            rng = (hh - ll).replace(0, np.nan)
            chop = (100 * np.log10(atr_sum / rng) / np.log10(N1)).values
            chop_pct_rank = _rolling_pct_rank(chop, 300)
            threshold = F2
            if B3:
                true_cond = chop_pct_rank <= threshold
            else:
                true_cond = chop_pct_rank >= threshold
            return {"price^signal_bool": true_cond, "signal1^choppiness": chop, "signal1^chop_pct_rank": chop_pct_rank, "signal1^threshold": threshold}

# 动量过滤池(mom)
if True:

    """过滤条件函数"""

    _mom_long_ma_0 = {}
    _mom_long_dif_0 = {}
    _mom_long_hist_0 = {}
    _mom_short_ma_0 = {}
    _mom_short_dif_0 = {}
    _mom_short_hist_0 = {}
    demo_mom_long = {}
    demo_mom_short = {}


    def get_all_params_mom_long():
        return {
            **_mom_long_ma_0,
            **_mom_long_dif_0,
            **_mom_long_hist_0
        }


    def get_all_params_mom_short():
        return {
            **_mom_short_ma_0,
            **_mom_short_dif_0,
            **_mom_short_hist_0
        }


    # 大周期动量多头过滤（价）
    if True:
        demo_mom_long['ma_long_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"]}


        def ma_long_threshold(market_df: pd.DataFrame, N1: int, T2: str) -> dict:
            close = market_df['close'].values
            sma = MA(close, N1, T2)
            true_cond = close >= sma
            return {"price^signal_bool": true_cond, "signal1^sma": sma}


        demo_mom_long['cci_ma_long_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': [5], 'F4': [3.05]}


        def cci_ma_long_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            cci = talib.CCI(close, close, close, N1)
            cci_0 = talib.EMA(cci, N3)
            up, me, dn = talib.BBANDS(cci_0, N1, F4, F4)
            true_cond = cci > 0
            true_cond |= cci <= dn
            return {"price^signal_bool": true_cond, "signal1^cci": cci}


        demo_mom_long['rsi_ma_long_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': [5], 'F4': [3.05]}


        def rsi_ma_long_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            cci = talib.RSI(close, N1) - 50
            cci_0 = talib.EMA(cci, N3)
            up, me, dn = talib.BBANDS(cci_0, N1, F4, F4)
            true_cond = cci > 0
            true_cond |= cci <= dn

            return {"price^signal_bool": true_cond, "signal1^cci": cci}

    # 大周期动量多头过滤（价）
    if True:
        demo_mom_short['ma_short_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"]}


        def ma_short_threshold(market_df: pd.DataFrame, N1: int, T2: str) -> dict:
            close = market_df['close'].values
            sma = MA(close, N1, T2)
            true_cond = close <= sma
            return {"price^signal_bool": true_cond, "signal1^sma": sma}


        demo_mom_short['cci_ma_short_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': [5], 'F4': [3.05]}


        def cci_ma_short_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            cci = talib.CCI(close, close, close, N1)
            cci_0 = talib.EMA(cci, N3)
            up, me, dn = talib.BBANDS(cci_0, N1, F4, F4)
            true_cond = cci < 0
            true_cond |= cci >= up
            return {"price^signal_bool": true_cond, "signal1^cci": cci}


        demo_mom_short['rsi_ma_short_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': [5], 'F4': [3.05]}


        def rsi_ma_short_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            rsi = talib.RSI(close, N1) - 50
            rsi_0 = talib.EMA(rsi, N3)
            up, me, dn = talib.BBANDS(rsi_0, N1, F4, F4)
            true_cond = rsi < 0
            true_cond |= rsi_0 >= up

            return {"price^signal_bool": true_cond, "signal1^rsi": rsi}

    # 大周期动量多头过滤（价）
    if False:
        # 有界动量强度
        _mom_long_ma_0['mom_tsi_ma_higher_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F4': ["arange", [-2, 2.1, 0.4]]}
        demo_mom_long['mom_tsi_ma_higher_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'F4': [0]}


        def mom_tsi_ma_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            true_cond = tsi_ma > F4
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_ma": tsi_ma, "signal1^threshold": F4}


        _mom_long_dif_0['mom_tsi_dif_higher_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                           'F5': ["arange", [-1, 1.1, 0.2]]}
        demo_mom_long['mom_tsi_dif_higher_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'N4': ['=', 'N3'], 'F5': [0]}


        def mom_tsi_dif_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            true_cond = tsi_dif > F5
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^threshold": F5}


        _mom_long_hist_0['mom_tsi_hist_higher_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                             'F6': ["arange", [-0.5, 0.6, 0.1]]}
        demo_mom_long['mom_tsi_hist_higher_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'F6': [0]}


        def mom_tsi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # 有界相对振荡
        _mom_long_ma_0['mom_rvi_k_higher_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}
        demo_mom_long['mom_rvi_k_higher_threshold'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'F4': [0]}


        def mom_rvi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            true_cond = k > F4
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^threshold": F4}


        _mom_long_dif_0['mom_rvi_j_higher_threshold'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                         'F5': ["arange", [-1, 1.1, 0.2]]}
        demo_mom_long['mom_rvi_j_higher_threshold'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [0]}


        def mom_rvi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        _mom_long_hist_0['mom_rvi_hist_higher_threshold'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                             'F6': ["arange", [-0.5, 0.6, 0.1]]}
        demo_mom_long['mom_rvi_hist_higher_threshold'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [0]}


        def mom_rvi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            true_cond = hist > F6
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        # 无界动量强度
        _mom_long_ma_0['mom_roc_ma_higher0'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        demo_mom_long['mom_roc_ma_higher0'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"]}


        def mom_roc_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            threshold = 0
            true_cond = roc_ma > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma, "signal1^threshold": threshold}


        _mom_long_dif_0['mom_roc_dif_higher0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        demo_mom_long['mom_roc_dif_higher0'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2']}


        def mom_roc_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            threshold = 0
            true_cond = roc_dif > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^threshold": threshold}


        _mom_long_hist_0['mom_roc_hist_higher0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        demo_mom_long['mom_roc_hist_higher0'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def mom_roc_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        # 无界相对振荡
        _mom_long_ma_0['mom_cci_ma_higher0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        demo_mom_long['mom_cci_ma_higher0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"]}


        def mom_cci_ma_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            threshold = 0
            true_cond = cci_ma > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma, "signal1^threshold": threshold}


        _mom_long_dif_0['mom_cci_dif_higher0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        demo_mom_long['mom_cci_dif_higher0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2']}


        def mom_cci_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            threshold = 0
            true_cond = cci_dif > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^threshold": threshold}


        _mom_long_hist_0['mom_cci_hist_higher0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        demo_mom_long['mom_cci_hist_higher0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def mom_cci_hist_higher0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            threshold = 0
            true_cond = hist > threshold
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}

    # 大周期动量空头过滤（价）
    if False:
        _mom_short_ma_0['mom_tsi_ma_lower_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F4': ["arange", [-2, 2.1, 0.4]]}
        demo_mom_short['mom_tsi_ma_lower_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'F4': [0]}


        def mom_tsi_ma_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_ma = MA(tsi, N3, T2)
            false_cond = tsi_ma < F4
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_ma": tsi_ma, "signal1^threshold": F4}


        _mom_short_dif_0['mom_tsi_dif_lower_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'],
                                                           'F5': ["arange", [-1, 1.1, 0.2]]}
        demo_mom_short['mom_tsi_dif_lower_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'N4': ['=', 'N3'], 'F5': [0]}


        def mom_tsi_dif_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, F5: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            false_cond = tsi_dif < F5
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^threshold": F5}


        _mom_short_hist_0['mom_tsi_hist_lower_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'T2': ["SMA"], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'],
                                                             'F6': ["arange", [-0.5, 0.6, 0.1]]}
        demo_mom_short['mom_tsi_hist_lower_threshold'] = {'N1': [60, 90, 150, 200, 300], 'T2': ["SMA"], 'N3': ["*", 'N1', 0.4], 'N4': ['=', 'N3'], 'N5': ['=', 'N3'], 'F6': [0]}


        def mom_tsi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, T2: str, N3: int, N4: int, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            tsi = TSI(close, firstperiod=N1, secondperiod=N1, MA_Type=T2)
            tsi_first_ma = MA(tsi, N3, T2)
            tsi_second_ma = MA(tsi_first_ma, N4, T2)
            tsi_dif = tsi_first_ma - tsi_second_ma
            tsi_dif_ma = MA(tsi_dif, N5, T2)
            hist = tsi_dif - tsi_dif_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^tsi": tsi, "signal1^tsi_first_ma": tsi_first_ma, "signal1^tsi_second_ma": tsi_second_ma,
                    "signal1^tsi_dif": tsi_dif, "signal1^tsi_dif_ma": tsi_dif_ma, "signal1^hist": hist, "signal1^threshold": F6}


        _mom_short_ma_0['mom_rvi_k_lower_threshold'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'F4': ["arange", [-2, 2.1, 0.4]]}
        demo_mom_short['mom_rvi_k_lower_threshold'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'F4': [0]}


        def mom_rvi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            false_cond = k < F4
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^threshold": F4}


        _mom_short_dif_0['mom_rvi_j_lower_threshold'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"],
                                                         'F5': ["arange", [-1, 1.1, 0.2]]}
        demo_mom_short['mom_rvi_j_lower_threshold'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [0]}


        def mom_rvi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^threshold": F5}


        _mom_short_hist_0['mom_rvi_hist_lower_threshold'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'],
                                                             'F6': ["arange", [-0.5, 0.6, 0.1]]}
        demo_mom_short['mom_rvi_hist_lower_threshold'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [0]}


        def mom_rvi_hist_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            hist = j - j_ma
            false_cond = hist < F6
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F6}


        _mom_short_ma_0['mom_roc_ma_lower0'] = {'N1': ["logspace", [1.7, 2.6, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        demo_mom_short['mom_roc_ma_lower0'] = {'N1': [60, 90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"]}


        def mom_roc_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = MA(roc, N2, T3)
            threshold = 0
            false_cond = roc_ma < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma, "signal1^threshold": threshold}


        _mom_short_dif_0['mom_roc_dif_lower0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        demo_mom_short['mom_roc_dif_lower0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2']}


        def mom_roc_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            threshold = 0
            false_cond = roc_dif < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^threshold": threshold}


        _mom_short_hist_0['mom_roc_hist_lower0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        demo_mom_short['mom_roc_hist_lower0'] = {'N1': ["logspace", [1.7, 2.7, 20]], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def mom_roc_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_first_ma = MA(roc, N2, T3)
            roc_second_ma = MA(roc_first_ma, N4, T3)
            roc_dif = roc_first_ma - roc_second_ma
            roc_dif_ma = MA(roc_dif, N5, T3)
            hist = roc_dif - roc_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "signal1^roc": roc, "signal1^roc_first_ma": roc_first_ma, "signal1^roc_second_ma": roc_second_ma,
                    "signal1^roc_dif": roc_dif, "signal1^roc_dif_ma": roc_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}


        _mom_short_ma_0['mom_cci_ma_lower0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"]}
        demo_mom_short['mom_cci_ma_lower0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"]}


        def mom_cci_ma_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_ma = MA(cci, N2, T3)
            threshold = 0
            false_cond = cci_ma < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_ma": cci_ma, "signal1^threshold": threshold}


        _mom_short_dif_0['mom_cci_hist_lower0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2']}
        demo_mom_short['mom_cci_hist_lower0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2']}


        def mom_cci_dif_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            threshold = 0
            false_cond = cci_dif < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^threshold": threshold}


        _mom_short_hist_0['mom_cci_hist_lower0'] = {'N1': ["logspace", [1.8, 2.7, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["EMA", "SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}
        demo_mom_short['mom_cci_hist_lower0'] = {'N1': [90, 150, 200, 300], 'N2': ["*", 'N1', 0.4], 'T3': ["SMA"], 'N4': ['=', 'N2'], 'N5': ['=', 'N2']}


        def mom_cci_hist_lower0(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            cci_first_ma = MA(cci, N2, T3)
            cci_second_ma = MA(cci_first_ma, N4, T3)
            cci_dif = cci_first_ma - cci_second_ma
            cci_dif_ma = MA(cci_dif, N5, T3)
            hist = cci_dif - cci_dif_ma
            threshold = 0
            false_cond = hist < threshold
            return {"price^signal_bool": false_cond, "signal1^cci": cci, "signal1^cci_first_ma": cci_first_ma, "signal1^cci_second_ma": cci_second_ma,
                    "signal1^cci_dif": cci_dif, "signal1^cci_dif_ma": cci_dif_ma, "signal1^hist": hist, "signal1^threshold": threshold}

# 成交量过滤池(vol)
if True:

    """过滤条件函数"""

    _vol_ma = {}
    _vol_dif = {}
    _vol_both = {}
    demo_vol = {}
    vol_list_param = [50, 80, 100, 160, 210]


    def get_all_params_vol():
        return {
            **_vol_ma,
            **_vol_dif,
            **_vol_both
        }


    def _rolling_pct_rank(x: np.ndarray, window: int) -> np.ndarray:
        """滚动历史分位（0-1）：当前值在过去 window 根中的百分位。"""
        return pd.Series(x).rolling(window).rank(pct=True).values


    def _ratio_percent(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        result = np.full(numerator.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-12)
        result[valid] = numerator[valid] / denominator[valid] * 100
        return result


    def _rolling_elasticity(y: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
        """滚动 OLS：y 对 x 的回归系数（向量化实现）。"""
        y_s = pd.Series(y)
        x_s = pd.Series(x)
        cov = y_s.rolling(window).cov(x_s).to_numpy()
        var = x_s.rolling(window).var().to_numpy()
        result = np.full(y.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(cov) & np.isfinite(var) & (var > 1e-20)
        result[valid] = cov[valid] / var[valid]
        return result


    demo_vol["volume_trend_slope"] = {"N1": vol_list_param, "N2": [150], "F3": [0.5], "B4": [True, False]}


    def volume_trend_slope(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
        """判断 N2 周期成交量均线的 N1 周期回归斜率是否表明量能趋势性扩张/收缩。"""
        assert isinstance(B4, bool), "B4 参数必须为 bool 类型"
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        log_volume = np.where(volume > 1e-12, volume, np.nan)
        log_volume = np.log(log_volume)
        volume_ma = talib.SMA(log_volume, timeperiod=N1)
        slope = talib.LINEARREG_SLOPE(volume_ma, timeperiod=N1)
        slope_pct = _rolling_pct_rank(slope, N2)
        true_cond = slope_pct >= F3 if B4 else slope_pct <= F3
        return {
            "price^signal_bool": true_cond,
            "signal1^volume": volume,
            "signal1^log_volume": log_volume,
            "signal1^volume_ma": volume_ma,
            "signal2^slope": slope,
            "signal3^slope_pct": slope_pct,
            "signal3^threshold": F3,
        }


    demo_vol["volume_ratio_1"] = {"N1": vol_list_param, "N2": [150], "F3": [0.5], "B4": [True, False]}


    def volume_ratio_1(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
        assert isinstance(B4, bool), "B4 参数必须为 bool 类型"
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        log_volume = np.where(volume > 1e-12, volume, np.nan)
        log_volume = np.log(log_volume)
        log_volume_ma = talib.SMA(log_volume, timeperiod=N1)
        volume_ratio = _ratio_percent(log_volume, log_volume_ma)
        volume_pct = _rolling_pct_rank(volume_ratio, N2)
        threshold = F3
        if B4:
            true_cond = volume_pct >= threshold
        else:
            true_cond = volume_pct <= threshold
        return {
            "price^signal_bool": true_cond,
            "signal1^volume": volume,
            "signal1^log_volume": log_volume,
            "signal1^log_volume_ma": log_volume_ma,
            "signal2^volume_ratio": volume_ratio,
            "signal3^volume_pct": volume_pct,
            "signal3^threshold": threshold,
        }


    demo_vol["volume_ratio_2"] = {"N1": vol_list_param, "N2": ["*", "N1", 2], "N3": [150], "F4": [0.5], "B5": [True, False]}


    def volume_ratio_2(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float, B5: bool = True) -> dict:
        assert isinstance(B5, bool), "B5 参数必须为 bool 类型"
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        log_volume = np.where(volume > 1e-12, volume, np.nan)
        log_volume = np.log(log_volume)
        log_volume_fast_ma = talib.SMA(log_volume, timeperiod=N1)
        log_volume_slow_ma = talib.SMA(log_volume, timeperiod=N2)
        volume_ratio = _ratio_percent(log_volume_fast_ma, log_volume_slow_ma)
        volume_pct = _rolling_pct_rank(volume_ratio, N3)
        threshold = F4
        if B5:
            true_cond = volume_pct >= threshold
        else:
            true_cond = volume_pct <= threshold
        return {
            "price^signal_bool": true_cond,
            "signal1^volume": volume,
            "signal1^log_volume": log_volume,
            "signal1^log_volume_fast_ma": log_volume_fast_ma,
            "signal1^log_volume_slow_ma": log_volume_slow_ma,
            "signal2^volume_ratio": volume_ratio,
            "signal3^volume_pct": volume_pct,
            "signal3^threshold": threshold,
        }


    demo_vol["volume_ma_alignment"] = {"N1": [20, 30, 40], "N2": ["*", "N1", 3], "N3": ["*", "N1", 6], "B4": [True, False]}


    def volume_ma_alignment(market_df: pd.DataFrame, N1: int, N2: int, N3: int, B4: bool = True) -> dict:
        """成交量快/中/慢三均线是否形成多头排列（量能扩张体制）或空头排列（量能萎缩体制）。"""
        assert isinstance(B4, bool), "B4 参数必须为 bool 类型"
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        log_volume = np.where(volume > 1e-12, volume, np.nan)
        log_volume = np.log(log_volume)
        ma_fast = talib.SMA(log_volume, timeperiod=N1)
        ma_mid = talib.SMA(log_volume, timeperiod=N2)
        ma_slow = talib.SMA(log_volume, timeperiod=N3)
        bullish = (ma_fast > ma_mid) & (ma_mid > ma_slow)
        bearish = (ma_fast < ma_mid) & (ma_mid < ma_slow)
        true_cond = bullish if B4 else bearish
        return {
            "price^signal_bool": true_cond,
            "signal1^volume": volume,
            "signal1^log_volume": log_volume,
            "signal1^ma_fast": ma_fast,
            "signal1^ma_mid": ma_mid,
            "signal1^ma_slow": ma_slow
        }


    demo_vol["volume_price_elasticity"] = {"N1": vol_list_param, "N2": [200], "F3": [0], "B4": [True, False]}


    def volume_price_elasticity(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
        """滚动回归 log(volume) 对 |price_return| 的弹性系数，判定量能对价格变动的响应强度。"""
        assert isinstance(B4, bool), "B4 参数必须为 bool 类型"
        close = market_df["close"].to_numpy(dtype=np.float64)
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        log_volume = np.where(volume > 1e-12, volume, np.nan)
        log_volume = np.log(log_volume)
        log_volume_ma = talib.SMA(log_volume, timeperiod=10)
        abs_ret = np.abs(pd.Series(close).pct_change(10).to_numpy())
        abs_ret_ma = talib.SMA(abs_ret, timeperiod=2)
        elasticity = talib.CORREL(log_volume_ma, abs_ret_ma, N1)

        true_cond = elasticity >= F3 if B4 else elasticity <= F3
        return {
            "price^signal_bool": true_cond,
            "signal1^volume": volume,
            "signal1^log_volume": log_volume,
            "signal2^abs_ret": abs_ret,
            "signal3^elasticity": elasticity,
            "signal4^threshold": F3,
        }


    demo_vol["volume_obv_trend_filter"] = {"N1": vol_list_param, "N2": ["*", "N1", 3], "B3": [True, False]}


    def volume_obv_trend_filter(market_df: pd.DataFrame, N1: int, N2: int, B3: bool = True) -> dict:
        """OBV 位于其 N1/N2 双均线何侧，判断量能驱动的中期趋势方向。"""
        assert isinstance(B3, bool), "B3 参数必须为 bool 类型"
        close = market_df["close"].to_numpy(dtype=np.float64)
        volume = market_df["volume"].to_numpy(dtype=np.float64)
        obv = talib.OBV(close, volume)
        obv_ma_short = talib.SMA(obv, timeperiod=N1)
        obv_ma_long = talib.SMA(obv, timeperiod=N2)
        above = (obv > obv_ma_short) & (obv > obv_ma_long)
        below = (obv < obv_ma_short) & (obv < obv_ma_long)
        true_cond = above if B3 else below
        return {
            "price^signal_bool": true_cond,
            "signal1^obv": obv,
            "signal1^obv_ma_short": obv_ma_short,
            "signal1^obv_ma_long": obv_ma_long,
        }


# ---------- numpy 工具层 ----------
def shift_numpy(arr: np.ndarray, n: int = 1) -> np.ndarray:
    arr = np.asarray(arr)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return arr.copy()
    if n >= len(arr):
        return np.full(len(arr), np.nan, dtype=np.float64)
    return np.concatenate((np.full(n, np.nan, dtype=np.float64), arr[:-n]))


def ffill_numpy(arr: np.ndarray, limit: Optional[int] = None) -> np.ndarray:
    """Numpy 版前向填充（等效 pandas ffill），全 NaN 前缀保留 NaN"""
    mask = np.isnan(arr)
    if not mask.any():
        return arr.copy()
    idx = np.arange(len(arr))
    last_valid_idx = np.where(~mask, idx, 0)
    np.maximum.accumulate(last_valid_idx, out=last_valid_idx)
    result = arr[last_valid_idx]
    if limit is not None:
        dist = idx - last_valid_idx
        result[(dist > limit) & mask] = np.nan
    return result


def rolling_func(a, w, apply_func="max", min_periods=1, nan_safe=False,
                 other=None, **kwargs):
    """
    用 sliding_window_view 实现 pandas 风格的 rolling 归约（自包含，复制即用）。

    参数
    ----
    a          : 一维数组（list / np.ndarray / pd.Series 均可）
    w          : 窗口大小
    other      : 第二序列（仅 "corr"/"cov" 需要，与 a 等长）
    apply_func : 内置名称（字符串）或自定义可调用对象 fn(x, axis)
                 ┌──────────────────┬────────────────────────────────────┐
                 │ "max"            │ 窗口最大值                          │
                 │ "min"            │ 窗口最小值                          │
                 │ "sum"            │ 窗口求和                            │
                 │ "prod"           │ 窗口累乘                            │
                 │ "mean"           │ 窗口均值                            │
                 │ "median"         │ 窗口中位数                          │
                 │ "std"            │ 标准差（ddof=1）                    │
                 │ "var"            │ 方差（ddof=1）                      │
                 │ "ptp"            │ 极差（max - min）                   │
                 │ "quantile"       │ 分位数（需传 q=...，如 q=0.25）     │
                 │ "percentile"     │ 分位数（需传 p=...，0~100）         │
                 │ "iqr"            │ 四分位距（q75 - q25）               │
                 │ "rms"            │ 均方根                              │
                 │ "cv"             │ 变异系数（std / mean）              │
                 │ "skew"           │ 偏度（对齐 pandas rolling.skew）    │
                 │ "kurt"           │ 峰度（超额，对齐 rolling.kurt）     │
                 │ "argmax"         │ 最大值在窗口内的位置（0..w-1）      │
                 │ "argmin"         │ 最小值在窗口内的位置（0..w-1）      │
                 │ "count"          │ 窗口内非 NaN 的个数                 │
                 │ "count_nonzero"  │ 窗口内非零的个数                    │
                 │ "pos_ratio"      │ 窗口内大于 0 的比例                 │
                 │ "slope"          │ 线性趋势斜率（对窗口序号回归）      │
                 │ "second_max"     │ 窗口内第二大的值                    │
                 │ "any"            │ 窗口内是否有非零/True（0.0/1.0）    │
                 │ "all"            │ 窗口内是否全为非零/True（0.0/1.0）  │
                 │ "corr"           │ 滚动相关（需传 other=第二序列）     │
                 │ "cov"            │ 滚动协方差 ddof=1（需传 other=）    │
                 │ "rank"           │ 滚动分位 rank：当前值在窗口内的     │
                 │                  │ 百分位（pct=True, 默认）或名次；    │
                 │                  │ method="average"/"min"/"max"       │
                 └──────────────────┴────────────────────────────────────┘
    min_periods: 窗口内最少观测数。
                 >= w 时头部补 NaN（与 pandas rolling(w) 默认行为一致）；
                 == 1 时头部用不完整窗口计算（与 pandas min_periods=1 一致）
    nan_safe   : True 时使用 nan* 系列，跳过 NaN 计算
                 （argmax/argmin/any/all/count/count_nonzero/pos_ratio 本身即 NaN 安全）
    返回
    ----
    与 a 等长的 np.ndarray（float；any/all 返回 0.0/1.0）

    示例
    ----
    >>> rolling_func([1, 3, 2, 5, 4], 3, "max")
    array([1., 3., 3., 5., 5.])
    >>> rolling_func([1, 3, 2, 5, 4], 3, "mean", min_periods=3)
    array([nan, nan, 2. , 3.33..., 3.66...])
    """
    from numpy.lib.stride_tricks import sliding_window_view

    def _slope(x, axis, nan=False):
        # 向量化最小二乘斜率：cov(t, x) / var(t)，t = 0..w-1
        w_ = x.shape[axis]
        t = np.arange(w_, dtype=float)
        tm = t.mean()
        denom = ((t - tm) ** 2).sum()
        xm = (np.nanmean if nan else np.mean)(x, axis=axis, keepdims=True)
        num = (np.nansum if nan else np.sum)((x - xm) * (t - tm), axis=axis)
        return num / denom

    def _moment(x, k, axis, nan=False):
        # k 阶中心矩
        xm = (np.nanmean if nan else np.mean)(x, axis=axis, keepdims=True)
        return (np.nanmean if nan else np.mean)((x - xm) ** k, axis=axis)

    def _skew(x, axis, nan=False):
        # 带偏差校正的偏度，对齐 pandas rolling.skew（需 n>=3，不足返回 NaN）
        with np.errstate(divide="ignore", invalid="ignore"):
            m2 = _moment(x, 2, axis, nan)
            m3 = _moment(x, 3, axis, nan)
            g1 = m3 / np.power(m2, 1.5)
            n = np.sum(~np.isnan(x), axis=axis) if nan else x.shape[axis]
            ns = np.maximum(n, 3)  # 避免 n<3 除零告警
            G1 = np.sqrt(ns * (ns - 1)) / (ns - 2) * g1
        return np.where(np.asarray(n) >= 3, G1, np.nan)

    def _kurt(x, axis, nan=False):
        # 带偏差校正的超额峰度，对齐 pandas rolling.kurt（需 n>=4，不足返回 NaN）
        with np.errstate(divide="ignore", invalid="ignore"):
            m2 = _moment(x, 2, axis, nan)
            m4 = _moment(x, 4, axis, nan)
            g2 = m4 / (m2 * m2) - 3.0
            n = np.sum(~np.isnan(x), axis=axis) if nan else x.shape[axis]
            ns = np.maximum(n, 4)  # 避免 n<4 除零告警
            G2 = ((ns - 1) / ((ns - 2) * (ns - 3))) * ((n + 1) * g2 + 6)
        return np.where(np.asarray(n) >= 4, G2, np.nan)

    def _iqr(x, axis, nan=False):
        src = np.nanquantile if nan else np.quantile
        return src(x, 0.75, axis=axis) - src(x, 0.25, axis=axis)

    def _rms(x, axis, nan=False):
        if nan:
            return np.sqrt(np.nanmean(x * x, axis=axis))
        return np.sqrt(np.mean(x * x, axis=axis))

    funcs = {
        # ---- 基础归约（NumPy 同名函数直连） ----
        "max": (np.max, np.nanmax),
        "min": (np.min, np.nanmin),
        "sum": (np.sum, np.nansum),
        "prod": (np.prod, np.nanprod),
        "mean": (np.mean, np.nanmean),
        "median": (np.median, np.nanmedian),
        "argmax": (np.argmax, np.nanargmax),
        "argmin": (np.argmin, np.nanargmin),
        "any": (lambda x, axis: x.any(axis=axis).astype(float),
                lambda x, axis: np.logical_and(x != 0, ~np.isnan(x)).any(axis=axis).astype(float)),
        "all": (lambda x, axis: x.all(axis=axis).astype(float),
                lambda x, axis: np.logical_and(x != 0, ~np.isnan(x)).all(axis=axis).astype(float)),
        # ---- 统计（对齐 pandas 默认 ddof=1） ----
        "std": (lambda x, axis: np.std(x, axis=axis, ddof=1),
                lambda x, axis: np.nanstd(x, axis=axis, ddof=1)),
        "var": (lambda x, axis: np.var(x, axis=axis, ddof=1),
                lambda x, axis: np.nanvar(x, axis=axis, ddof=1)),
        "ptp": (lambda x, axis: np.ptp(x, axis=axis),
                lambda x, axis: np.nanmax(x, axis=axis) - np.nanmin(x, axis=axis)),
        "iqr": (lambda x, axis: _iqr(x, axis, nan=False),
                lambda x, axis: _iqr(x, axis, nan=True)),
        "rms": (lambda x, axis: _rms(x, axis, nan=False),
                lambda x, axis: _rms(x, axis, nan=True)),
        "skew": (lambda x, axis: _skew(x, axis, nan=False),
                 lambda x, axis: _skew(x, axis, nan=True)),
        "kurt": (lambda x, axis: _kurt(x, axis, nan=False),
                 lambda x, axis: _kurt(x, axis, nan=True)),
        # ---- 计数类（本身 NaN 安全） ----
        "count": (lambda x, axis, _ns=None: np.sum(~np.isnan(x), axis=axis),) * 2,
        "count_nonzero": (lambda x, axis: np.count_nonzero(x, axis=axis).astype(float),) * 2,
        # ---- 衍生指标 ----
        "cv": (lambda x, axis: np.std(x, axis=axis, ddof=1) / np.mean(x, axis=axis),
               lambda x, axis: np.nanstd(x, axis=axis, ddof=1) / np.nanmean(x, axis=axis)),
        "pos_ratio": (lambda x, axis: (x > 0).mean(axis=axis),
                      lambda x, axis: np.sum(x > 0, axis=axis) / np.sum(~np.isnan(x), axis=axis)),
        "slope": (lambda x, axis: _slope(x, axis, nan=False),
                  lambda x, axis: _slope(x, axis, nan=True)),
        "second_max": (lambda x, axis: (np.partition(x, -2, axis=axis)[..., -2]
                                        if x.shape[axis] >= 2 else np.max(x, axis=axis)),
                       lambda x, axis: (np.partition(
                           np.where(np.isnan(x), -np.inf, x), -2, axis=axis)[..., -2]
                                        if x.shape[axis] >= 2 else np.nanmax(x, axis=axis))),
    }

    def _rank_pct(x, axis, nan=False, method="average"):
        """滚动百分位：当前值（窗口每行最后一个元素）在窗口内的排名。
        method: "average" -> rank/n（pandas 默认）；"min" -> (less+1)/n；"max" -> (less+eq)/n"""
        last = x[..., -1:]
        if nan:
            valid = ~np.isnan(x)
            less = ((x < last) & valid).sum(axis=axis)
            eq = ((x == last) & valid).sum(axis=axis)
            cnt = np.maximum(valid.sum(axis=axis), 1)
            cur_nan = np.isnan(x[..., -1])
            if method == "average":
                rank = less + (eq + 1) / 2.0
            elif method == "min":
                rank = less + 1
            else:  # "max"
                rank = less + eq
            return np.where(~cur_nan, rank / cnt, np.nan)
        less = (x < last).sum(axis=axis)
        eq = (x == last).sum(axis=axis)
        n_ = x.shape[axis]
        if method == "average":
            rank = less + (eq + 1) / 2.0
        elif method == "min":
            rank = less + 1
        else:  # "max"
            rank = less + eq
        return rank / n_

    a = np.asarray(a, dtype=float)
    n = len(a)
    if n == 0:
        return a.copy()
    w = min(w, n)

    # ---- 双序列操作：corr / cov ----
    if apply_func in ("corr", "cov"):
        if other is None:
            raise ValueError(f"{apply_func!r} 需要通过 other= 传入第二个序列")
        b = np.asarray(other, dtype=float)
        if len(b) != n:
            raise ValueError(f"other 长度 {len(b)} 与 a 长度 {n} 不一致")
        if nan_safe:
            mask = ~(np.isnan(a) | np.isnan(b))  # 成对剔除 NaN
            a_m = np.where(mask, a, 0.0)
            b_m = np.where(mask, b, 0.0)
        else:
            a_m, b_m = a, b

        wa = sliding_window_view(a_m, w)
        wb = sliding_window_view(b_m, w)
        if nan_safe:
            wm = sliding_window_view(mask.astype(float), w)  # 掩码窗口
            cnt = wm.sum(axis=-1)
        else:
            wm, cnt = None, None

        def _pair_corr(x, y, axis, c=None, m=None):
            # r = Sxy / sqrt(Sxx*Syy)；均值按有效样本算，偏差在掩码位置清零
            if c is None:
                n_ = float(x.shape[axis])
            else:
                n_ = np.asarray(c, dtype=float)
                if n_.ndim == 1:
                    n_ = n_[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                xm = x.sum(axis=axis, keepdims=True) / n_
                ym = y.sum(axis=axis, keepdims=True) / n_
                dx, dy = x - xm, y - ym
                if m is not None:  # 掩码位置不参与 Sxx/Sxy
                    dx, dy = dx * m, dy * m
                r = np.sum(dx * dy, axis=axis) / np.sqrt(
                    np.sum(dx * dx, axis=axis) * np.sum(dy * dy, axis=axis))
            return r

        def _pair_cov(x, y, axis, c=None, m=None):
            # ddof=1，分母为有效样本数-1
            if c is None:
                n_ = float(x.shape[axis])
            else:
                n_ = np.asarray(c, dtype=float)
                if n_.ndim == 1:
                    n_ = n_[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                xm = x.sum(axis=axis, keepdims=True) / n_
                ym = y.sum(axis=axis, keepdims=True) / n_
                dx, dy = x - xm, y - ym
                if m is not None:
                    dx, dy = dx * m, dy * m
                s = np.sum(dx * dy, axis=axis)
                denom = n_ - 1
                if isinstance(denom, np.ndarray):
                    denom = denom.reshape(s.shape)  # 压平对齐，保证输出 1 维
                cov = s / denom
            return cov

        pair_fn = _pair_corr if apply_func == "corr" else _pair_cov
        body = pair_fn(wa, wb, axis=-1, c=cnt, m=wm)

        if nan_safe:  # 掩掉有效样本数 <2 的窗口（与 pandas 一致返回 NaN）
            body = np.where(cnt >= 2, body, np.nan)

        if min_periods >= w:
            return np.concatenate([np.full(w - 1, np.nan), body])
        head = np.array([pair_fn(a_m[:i + 1][None, :], b_m[:i + 1][None, :], axis=-1,
                                 c=(float(mask[:i + 1].sum()) if nan_safe else None),
                                 m=(mask[:i + 1][None, :].astype(float) if nan_safe else None))[0]
                         for i in range(w - 1)])
        if nan_safe:
            head_cnt = np.array([mask[:i + 1].sum() for i in range(w - 1)])
            head = np.where(head_cnt >= 2, head, np.nan)
        return np.concatenate([head, body])

    if callable(apply_func):
        reduce_fn = apply_func
    elif apply_func == "rank_pct":
        method = kwargs.get("method", "average")
        reduce_fn = lambda x, axis: _rank_pct(x, axis, nan=nan_safe, method=method)
    elif apply_func in ("quantile", "percentile"):
        if apply_func == "quantile":
            q = kwargs.get("q", kwargs.get('quantile_num', 0.5))  # 0~1
        else:
            q = kwargs.get('quantile_num', 0.5)  # 0~100 → 0~1
        src = np.nanquantile if nan_safe else np.quantile
        reduce_fn = lambda x, axis: src(x, q, axis=axis)
    else:
        if apply_func not in funcs:
            raise ValueError(f"unsupported apply_func: {apply_func!r}, "
                             f"choose from {list(funcs)} / 'quantile' / 'percentile' / a callable")
        reduce_fn = funcs[apply_func][1 if nan_safe else 0]

    body = np.asarray(reduce_fn(sliding_window_view(a, w), axis=-1), dtype=float)

    if min_periods >= w:
        return np.concatenate([np.full(w - 1, np.nan), body])
    head = np.array([reduce_fn(a[:i + 1][None, :], axis=-1)[0]
                     for i in range(w - 1)], dtype=float)
    return np.concatenate([head, body])


def std_out(df: pd.DataFrame, N1=5, N2=20):
    high0 = df['high'].values
    std = talib.STDDEV(df['close'].values, 100)
    ma1 = talib.SMA(std, N1)
    ma2 = talib.SMA(std, N2)
    exit_signals = crossunder(ma1, ma2)
    exit_signals = (exit_signals).astype(int)
    exit_sum = rolling_func(exit_signals, 20, 'sum')

    up = talib.MAX(high0, 20)
    up = shift_numpy(up, 1)
    exit_signals = (high0 > up) & (exit_sum > 0)

    return {"price^signal_bool": exit_signals}


def std_out2(df: pd.DataFrame, N1=5, N2=20):
    high0 = df['high'].values
    std = talib.STDDEV(df['close'].values, 100)
    ma1 = talib.SMA(std, N1)
    ma2 = talib.SMA(std, N2)
    exit_signals = crossunder(ma1, ma2)
    exit_signals = (exit_signals).astype(int)
    exit_sum = rolling_func(exit_signals, 20, 'sum')

    up = talib.MAX(high0, 20)
    up = shift_numpy(up, 1)
    exit_signals = (high0 > up) & (exit_sum > 0)

    return {"price^signal_bool": exit_signals}


# ----------------------------回测和绘图------------------------
if True:

    # 退出函数
    if False:
        from numba import njit

        all_params_exit_positions = {}


        @njit
        def _ts_numba_base(
                entry_signal_arr: np.ndarray,
                exit_signal_arr: np.ndarray,
                close_arr: np.ndarray,
                upper_band: np.ndarray,
                lower_band: np.ndarray,
                ignore_new_entry: bool,
        ) -> np.ndarray:
            """
            移动止损出场
            """
            # 初始化出场信号 exit_signals 和状态变量
            len_array = len(entry_signal_arr)
            exit_signals = np.zeros(len_array, dtype=np.bool_)
            current_position = 0  # 当前持仓
            current_stop = 0.0  # 当前止损价

            for i in range(len_array):
                current_entry = entry_signal_arr[i]
                current_exit = exit_signal_arr[i]
                current_price = close_arr[i]

                # --- 出场判断 ---
                if current_position == 1:
                    current_stop = max(lower_band[i], current_stop)
                    if current_price <= current_stop or current_exit == -1:
                        current_position = 0
                        exit_signals[i] = True
                elif current_position == -1:
                    current_stop = min(upper_band[i], current_stop)
                    if current_price >= current_stop or current_exit == 1:
                        current_position = 0
                        exit_signals[i] = True

                # --- 入场判断 ---
                if current_entry == 1 and (current_position != 1 or not ignore_new_entry):
                    current_position = 1
                    current_stop = lower_band[i]
                elif current_entry == -1 and (current_position != -1 or not ignore_new_entry):
                    current_position = -1
                    current_stop = upper_band[i]

            return exit_signals


        def _compute_trailing_stop_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                atr_mult_upper: float,
                atr_mult_lower: float
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价
            """
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            upper_price = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            lower_price = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = upper_price + atr_arr * atr_mult_upper
            lower_band = lower_price - atr_arr * atr_mult_lower
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(upper_price)
            isnan_atr_or_lower = isnan_atr | np.isnan(lower_price)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band


        # all_params_exit_positions['trailing_stop'] = {'N1': [40, 101, 30], 'F2': [3.5, 4.1, 0.5]}
        all_params_exit_positions['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}


        def trailing_stop(
                market_df: pd.DataFrame,
                N1: int = 34,  # atr_length
                F2: float = 3.5,  # atr_mult
                B3: bool = True,  # ignore_new_entry
        ) -> dict:
            """
            计算移动止损出场

            参数说明：
                entry_signal_arr: 入场信号，一维数组
                high_arr: 最高价，一维数组
                low_arr: 最低价，一维数组
                close_arr: 收盘价，一维数组
                ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
                atr_length: ATR 计算长度
                atr_mult: ATR 乘数

            返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
            """
            high_arr = market_df['high'].values
            low_arr = market_df['low'].values
            close_arr = market_df['close'].values
            entry_signal_arr = market_df['entry_signal'].values
            exit_signal_arr = market_df['exit_signal'].values

            # 计算 ATR
            atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

            # 计算移动止损价
            ub, lb = _compute_trailing_stop_bounds(
                atr_arr=atr_arr,
                close_arr=close_arr,
                price_for_compute_upper=close_arr,
                price_for_compute_lower=close_arr,
                atr_mult_upper=F2,
                atr_mult_lower=F2
            )

            exit_signals = _ts_numba_base(
                entry_signal_arr=entry_signal_arr,
                exit_signal_arr=exit_signal_arr,
                close_arr=close_arr,
                upper_band=ub,
                lower_band=lb,
                ignore_new_entry=B3
            )

            return {"price^signal_bool": exit_signals, "price^upper_band": ub, "price^lower_band": lb}

    # 退出函数
    if True:
        from numba import njit

        all_params_exit_positions = {}


        @njit
        def _ts_numba_base(
                entry_signal_arr: np.ndarray,
                exit_signal_arr: np.ndarray,
                close_arr: np.ndarray,
                upper_band: np.ndarray,
                lower_band: np.ndarray,
                ignore_new_entry: bool,
        ) -> np.ndarray:
            """
            移动止损出场
            """
            # 初始化出场信号 exit_signals 和状态变量
            len_array = len(entry_signal_arr)
            exit_signals = np.zeros(len_array, dtype=np.bool_)
            current_position = 0  # 当前持仓
            current_stop = 0.0  # 当前止损价

            for i in range(len_array):
                current_entry = entry_signal_arr[i]
                current_exit = exit_signal_arr[i]
                current_price = close_arr[i]

                # --- 出场判断 ---
                if current_position == 1:
                    current_stop = max(lower_band[i], current_stop)
                    if current_price <= current_stop or current_exit == -1:
                        current_position = 0
                        exit_signals[i] = True
                elif current_position == -1:
                    current_stop = min(upper_band[i], current_stop)
                    if current_price >= current_stop or current_exit == 1:
                        current_position = 0
                        exit_signals[i] = True

                # --- 入场判断 ---
                if current_entry == 1 and (current_position != 1 or not ignore_new_entry):
                    current_position = 1
                    current_stop = lower_band[i]
                elif current_entry == -1 and (current_position != -1 or not ignore_new_entry):
                    current_position = -1
                    current_stop = upper_band[i]

            return exit_signals


        @njit
        def _ts_numba_base_stop_profit(
                entry_signal_arr: np.ndarray,
                exit_signal_arr: np.ndarray,
                close_arr: np.ndarray,
                upper_band: np.ndarray,
                lower_band: np.ndarray,
                ignore_new_entry: bool,
        ) -> np.ndarray:
            """
            移动止损出场
            """
            # 初始化出场信号 exit_signals 和状态变量
            len_array = len(entry_signal_arr)
            exit_signals = np.zeros(len_array, dtype=np.bool_)
            exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
            current_position = 0  # 当前持仓
            current_stop_dn = 0.0  # 当前止损价
            current_stop_up = 0.0  # 当前止损价

            for i in range(len_array):
                current_signal = entry_signal_arr[i]
                current_price = close_arr[i]
                ind_exit_signal = exit_signal_arr[i]

                # --- 出场判断 ---
                if current_position != 0:
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    current_stop_up = min(upper_band[i], current_stop_up)

                    if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True

                # --- 入场判断 ---
                if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                    current_position = current_signal
                    current_stop_dn = lower_band[i]
                    current_stop_up = upper_band[i]

            return exit_signals


        def _compute_trailing_stop_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                atr_mult_upper: float,
                atr_mult_lower: float
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价
            """
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            upper_price = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            lower_price = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = upper_price + atr_arr * atr_mult_upper
            lower_band = lower_price - atr_arr * atr_mult_lower
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(upper_price)
            isnan_atr_or_lower = isnan_atr | np.isnan(lower_price)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band


        def _compute_trailing_stop_bounds_2(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                atr_mult: float,
                atr_mult2: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * atr_mult
            lower_band = price_for_compute_lower - atr_arr * atr_mult2
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band


        all_params_exit_positions['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}


        def trailing_stop(
                market_df: pd.DataFrame,
                N1: int = 34,  # atr_length
                F2: float = 3.5,  # atr_mult
                B3: bool = True,  # ignore_new_entry
        ) -> dict:
            """
            计算移动止损出场

            参数说明：
                entry_signal_arr: 入场信号，一维数组
                high_arr: 最高价，一维数组
                low_arr: 最低价，一维数组
                close_arr: 收盘价，一维数组
                ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
                atr_length: ATR 计算长度
                atr_mult: ATR 乘数

            返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
            """
            high_arr = market_df['high'].values
            low_arr = market_df['low'].values
            close_arr = market_df['close'].values
            entry_signal_arr = market_df['entry_signal'].values
            exit_signal_arr = market_df['exit_signal'].values

            # 计算 ATR
            atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

            # 计算移动止损价
            ub, lb = _compute_trailing_stop_bounds(
                atr_arr=atr_arr,
                close_arr=close_arr,
                price_for_compute_upper=close_arr,
                price_for_compute_lower=close_arr,
                atr_mult_upper=F2,
                atr_mult_lower=F2
            )

            exit_signals = _ts_numba_base(
                entry_signal_arr=entry_signal_arr,
                exit_signal_arr=exit_signal_arr,
                close_arr=close_arr,
                upper_band=ub,
                lower_band=lb,
                ignore_new_entry=B3
            )

            return {"price^signal_bool": exit_signals, "price^upper_band": ub, "price^lower_band": lb}


        all_params_trailing_stop_profit = {}
        all_params_trailing_stop_profit['trailing_stop_profit'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 5.1, 0.5]], 'F3': ["arange", [4.0, 4.1, 0.5]]}


        def trailing_stop_profit(
                market_df: pd.DataFrame,
                N1: int = 34,  # atr_length
                F2: float = 3.5,  # atr_mult
                F3: float = 3.5,  # atr_mult
        ) -> np.ndarray:
            """
            计算移动止损出场

            参数说明：
                entry_signal_arr: 入场信号，一维数组
                high_arr: 最高价，一维数组
                low_arr: 最低价，一维数组
                close_arr: 收盘价，一维数组
                ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
                atr_length: ATR 计算长度
                atr_mult: ATR 乘数

            返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
            """

            high_arr = market_df['high'].values
            low_arr = market_df['low'].values
            close_arr = market_df['close'].values
            entry_signal_arr = market_df['entry_signal'].values
            exit_signal_arr = market_df['exit_signal'].values

            atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

            # 计算移动止损价
            up, dn = _compute_trailing_stop_bounds_2(
                atr_arr=atr_arr,
                close_arr=close_arr,
                price_for_compute_upper=close_arr,
                price_for_compute_lower=close_arr,
                atr_mult=F2,
                atr_mult2=F3,
            )

            exit_signals = _ts_numba_base_stop_profit(
                entry_signal_arr=entry_signal_arr,
                exit_signal_arr=exit_signal_arr,
                close_arr=close_arr,
                upper_band=up,
                lower_band=dn,
                ignore_new_entry=True
            )

            return {"price^signal_bool": exit_signals, "price^upper_band": up, "price^lower_band": dn}

    # 策略回测
    if True:
        from functools import reduce
        from functools import partial
        from multiprocessing import Pool

        pool_module = sys.modules[__name__]


        # ==================== 数据加载 ====================

        def get_market_data_path(code_id: str, frequency: str):

            MARKET_DATA_PATHS = {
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
                "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
                "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
                "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
                "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
            }

            return MARKET_DATA_PATHS[code_id]


        def load_market_data(
                start: datetime,
                end: datetime,
                market_path: str,
                buffer_days: int,
        ) -> pd.DataFrame:
            """
            加载并准备市场数据

            读取 CSV 数据，移除时区，裁剪到 [start - buffer_days, end) 范围。

            Args:
                start: 测试起始时间
                end: 测试结束时间
                market_path: CSV 路径映射
                buffer_days: 历史数据缓冲天数（用于指标预热）

            Returns:
                包含 datetime/open/high/low/close/volume 的 DataFrame
            """
            market_df = pd.read_csv(market_path)
            if "volume" not in market_df.columns:
                market_df["volume"] = 0.0
            if np.any(np.isnan(market_df["close"])):
                raise ValueError("close 存在空值")
            if np.any(np.isnan(market_df["open"])):
                logger.warning("open 存在空值，填充为 close")
            if np.any(np.isnan(market_df["high"])):
                logger.warning("high 存在空值，填充为 close")
            if np.any(np.isnan(market_df["low"])):
                logger.warning("low 存在空值，填充为 close")
            if np.any(np.isnan(market_df["volume"])):
                logger.warning("volume 存在空值，填充为 0")
            for col in ['open', 'high', 'low']:
                market_df[col] = np.where(market_df[col].isna(), market_df['close'], market_df[col])
            for col in ['volume']:
                market_df[col] = np.where(market_df[col].isna(), 0, market_df[col])

            market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"]).dt.tz_localize(None)
            market_df['volume'] = market_df['volume'].astype('float')  # talib 要求 volume 格式为 float64
            market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()

            buffer_start = start - pd.Timedelta(days=buffer_days)
            market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= end)].reset_index(
                drop=True)

            logger.info(market_df.head(3))
            logger.info(market_df.tail(3))

            return market_df


        # ==================== Layer 1: 参数解析与编解码 ====================

        if True:

            def split_signal_name(signal_name: str) -> Tuple[str, Union[str, int, float, bool]]:
                """
                解析信号名称为 (函数名, 参数1, 参数2, ...)
                将字符串参数列表转换为正确的类型（int / float / bool / str）
                """
                func_name, *_func_params = signal_name.split("^")

                # 将信号参数由字符串类型转换为 int 或 float 或 bool 类型
                func_params = []
                for param in _func_params:
                    if param in ("True", "False"):
                        func_params.append(param == "True")
                    elif "." in param:
                        func_params.append(round(float(param), 5))
                    elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                        func_params.append(int(param))
                    else:
                        func_params.append(param)  # 保持字符串类型不变
                return func_name, *func_params


            def parse_and_collect_from_decoded_params(decoded_params: List[Dict | str]) -> Tuple[
                List[Dict], Dict[str, Set[str]]]:
                """
                统一解析策略参数列表，并收集所有需要预计算的信号名称。
                输入支持字符串和字典两种输入格式。
                返回标准化的策略参数列表和需要预计算的信号名称字典
                """
                all_stg_params = []
                signals_to_precompute = {"filters": set(), "entries": set(), "exits": set()}
                for p in decoded_params:
                    if isinstance(p, str):
                        enf, ens, exs, exp, direction = p.split('&')
                        enf = [i for i in enf.split('|') if i != ""]
                        ens = [i for i in ens.split('|') if i != ""]
                        exs = [i for i in exs.split('|') if i != ""]
                        exp = [i for i in exp.split('|') if i != ""]
                        s_name = p
                    else:
                        enf = p.get("EntryFilters", [])
                        ens = p.get("EntrySignals", [])
                        exs = p.get("ExitSignals", [])
                        exp = p.get("ExitPositions", [])
                        direction = p.get("Direction")
                        s_name = f"{'|'.join(enf)}&{'|'.join(ens)}&{'|'.join(exs)}&{'|'.join(exp)}&{direction}"
                    if direction == "long":
                        direction_long = True
                    elif direction == "short":
                        direction_long = False
                    else:
                        raise ValueError("direction 必须为 long 或 short")

                    all_stg_params.append(
                        {"StrategyName": s_name, "EntryFilters": enf, "EntrySignals": ens, "ExitSignals": exs,
                         "ExitPositions": exp, "DirectionLong": direction_long})

                    signals_to_precompute["filters"].update(enf)
                    signals_to_precompute["entries"].update(ens)
                    signals_to_precompute["exits"].update(exs)

                return all_stg_params, signals_to_precompute

        # ==================== Layer 2: 信号预计算 ====================

        if True:

            def precompute_all_signals(
                    market_df: pd.DataFrame,
                    signal_names: Set[str],
                    signal_type: str,
                    including_factor: bool = False
            ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
                """
                预计算所有信号。
                内置出场信号（trailing_stop, fixed_bars, stop_loss, take_profit）跳过预计算。
                """
                all_pre = {}
                all_pre_plus = {}
                for signal_name in signal_names:
                    func_name, *func_params = split_signal_name(signal_name)
                    func = getattr(pool_module, func_name)
                    if func is None:
                        raise ValueError(f"Function {func_name} not found")
                    results = func(market_df, *func_params)
                    if func_name in ["is_true_signal", "is_false_signal"]:  # 确保 is_true_signal 和 is_false_signal 不会修正为离散值
                        pass
                    elif signal_type == "entries":  # 取连续值的第一个值
                        pre_res = results["price^signal_bool"]
                        pre_res_shift = np.concatenate([[False], pre_res[:-1]])
                        pre_res = pre_res & ~pre_res_shift
                        results["price^signal_bool"] = pre_res
                    elif signal_type == "exits":  # 取连续值的最后一个值
                        pre_res = results["price^signal_bool"]
                        pre_res_shift = np.concatenate([[False], pre_res[:-1]])
                        pre_res = ~pre_res & pre_res_shift
                        results["price^signal_bool"] = pre_res
                    all_pre[signal_name] = results["price^signal_bool"]
                    all_pre_plus[signal_name] = results if including_factor else {}

                return all_pre, all_pre_plus


            def prepare_precomputed_data(
                    market_df_full: pd.DataFrame,
                    signals_to_precompute: Dict[str, Set[str]],
                    including_factor: bool = False
            ) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, Dict[str, Any]]]]:
                """
                在完整数据上预计算信号
                """
                logger.debug("正在预计算所有信号...")
                filter_all_pre, filter_all_pre_plus = precompute_all_signals(
                    market_df=market_df_full,
                    signal_names=signals_to_precompute["filters"],
                    signal_type="filters",
                    including_factor=including_factor
                )
                entry_all_pre, entry_all_pre_plus = precompute_all_signals(
                    market_df=market_df_full,
                    signal_names=signals_to_precompute["entries"],
                    signal_type="entries",
                    including_factor=including_factor
                )
                exit_all_pre, exit_all_pre_plus = precompute_all_signals(
                    market_df=market_df_full,
                    signal_names=signals_to_precompute["exits"],
                    signal_type="exits",
                    including_factor=including_factor
                )
                precomputed_full = [filter_all_pre, entry_all_pre, exit_all_pre]
                precomputed_full_plus = [filter_all_pre_plus, entry_all_pre_plus, exit_all_pre_plus, {}]

                return precomputed_full, precomputed_full_plus


            def filter_to_period(
                    precomputed_full: List[Dict[str, np.ndarray]],
                    period_cond: np.ndarray
            ) -> List[Dict[str, np.ndarray]]:
                """
                将预计算信号按时间条件过滤到目标回测区间
                """
                return [{signal_name: signal_arr[period_cond] for signal_name, signal_arr in sub_dict.items()} for
                        sub_dict in precomputed_full]

        # ==================== Layer 3: 回测评估 ====================

        if True:

            def generate_signal_array(
                    open_arr: np.ndarray,
                    high_arr: np.ndarray,
                    low_arr: np.ndarray,
                    close_arr: np.ndarray,
                    entry_filter_combined: List[np.ndarray],
                    entry_signal_combined: List[np.ndarray],
                    exit_signal_combined: List[np.ndarray],
                    exit_positions_combined: List[str],
                    entry_filter_vote_size: List[int],
                    direction_long: bool,
                    including_factor: bool = False
            ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
                """
                从过滤器和信号生成持仓序列

                Returns:
                    np.ndarray: 持仓列
                """
                # 入场过滤
                entry_filter_sum = [np.sum(entry_filter_combined, axis=0) >= entry_filter_vote_size[0]]
                entry_filter = np.all(entry_filter_sum, axis=0)
                entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

                # 入场信号
                entry_signal_sum = [np.any(entry_signal_combined, axis=0)]
                entry_signal = np.any(entry_signal_sum, axis=0)
                if np.all(entry_signal):
                    entry_signal = entry_filter & ~entry_filter_shift

                # 整合入场条件
                entry_arr = entry_filter & entry_signal

                # 出场信号
                exit_signal_sum = [np.any(exit_signal_combined, axis=0)]
                exit_signal = np.any(exit_signal_sum, axis=0)
                if np.all(exit_signal):
                    exit_signal = ~entry_filter & entry_filter_shift

                # 基于持仓出场
                all_exit_result = {}
                len_exit_pos = len(exit_positions_combined)
                if len_exit_pos == 1:
                    exit_name = exit_positions_combined[0]
                    _entry_arr = entry_arr.astype(int) if direction_long else - entry_arr.astype(int)
                    _exit_arr = - exit_signal.astype(int) if direction_long else exit_signal.astype(int)
                    market_dict = pd.DataFrame({"open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr, "entry_signal": _entry_arr, "exit_signal": _exit_arr})
                    func_name, *func_params = split_signal_name(exit_name)
                    func = getattr(pool_module, func_name)
                    if func is None:
                        raise ValueError(f"Function {func_name} not found")
                    res = func(market_dict, *func_params)
                    exit_position = res["price^signal_bool"]
                    all_exit_result[exit_name] = res if including_factor else {}
                elif len_exit_pos == 0:
                    exit_position = np.zeros_like(entry_arr, dtype=bool)
                else:
                    raise ValueError(f"基于持仓出场信号个数不允许大于 1 个, {exit_positions_combined}")
                # 整合出场
                exit_arr = exit_position | exit_signal

                # 生成持仓序列
                signal_arr = np.full_like(entry_arr, fill_value=np.nan, dtype=np.float64)
                signal_arr[entry_arr] = 1 if direction_long else -1
                signal_arr[exit_arr] = 0
                signal_arr = ffill_numpy(signal_arr)
                signal_arr = np.nan_to_num(signal_arr, nan=0.0)

                return signal_arr, all_exit_result


            def max_consecutive(cond):
                if not np.any(cond):
                    return 0
                padded = np.concatenate(([False], cond, [False]))
                diff = np.diff(padded.astype(int))
                starts = np.where(diff == 1)[0]
                ends = np.where(diff == -1)[0]
                lengths = ends - starts
                return int(lengths.max()) if len(lengths) > 0 else 0


            def basic_metrics_future(
                    positions: np.ndarray,
                    close: np.ndarray,
                    open: np.ndarray,
                    datetime_arr: np.ndarray,
                    strategy_name: str,
                    fees: float | int = 0.000,
                    rf: float | int = 0.00,
                    jz_mode: str = "d",
                    time_start: pd.Timestamp | None = None,
            ) -> Tuple[np.ndarray, Dict[str, Any]]:
                """
                计算回测指标（支持单利/复利模式）

                Args:
                    positions: 持仓序列（1=多头, -1=空头, 0=空仓）
                    close: 收盘价序列
                    open: 开盘价序列
                    datetime_arr: 时间序列
                    strategy_name: 策略名称
                    fees: 单边交易成本
                    rf: 无风险收益率
                    jz_mode: 净值计算模式 ('f': 复利, 'd': 单利)
                    time_start: 子周期起始时间（None 表示全时段）

                Returns:
                    Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
                """
                total_bars = len(positions)
                if total_bars == 0 or np.all(positions == 0):
                    return np.array([]), {}

                pos = positions.astype(np.float64)

                # --- 前后位移持仓，用于检测开仓/平仓 ---
                prev_position = np.concatenate([[0], pos[:-1]])
                next_position = np.concatenate([pos[1:], [0]])
                next_open = np.concatenate([open[1:], [close[-1]]])
                prev_close = np.concatenate([[open[0]], close[:-1]])

                is_open_pos = (pos != prev_position) & (pos != 0)
                is_close_pos = (pos != next_position) & (pos != 0)
                is_pos_changed = pos != prev_position

                # --- 交易成本 ---
                fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
                total_cost = np.sum(fee_arr)

                # --- 复利收益 ---
                raw_return = np.zeros_like(pos)
                raw_return[1:] = (close[1:] / close[:-1] - 1) * pos[1:]
                raw_return[is_open_pos] = (close[is_open_pos] / open[is_open_pos] - 1) * pos[is_open_pos]
                raw_return[is_close_pos] = (next_open[is_close_pos] / prev_close[is_close_pos] - 1) * pos[is_close_pos]
                net_return = raw_return - fee_arr

                # --- 单利收益 ---
                open_price = np.where(is_open_pos, open, np.nan)
                open_price = ffill_numpy(open_price)
                open_price = np.nan_to_num(open_price, nan=1.0)
                close_price = np.where(is_close_pos, next_open, close)
                with np.errstate(divide='ignore', invalid='ignore'):
                    cum_return_no_fee = (close_price / open_price - 1) * pos

                # --- 累计净值 ---
                if jz_mode == 'f':
                    jz_arr = np.cumprod(net_return + 1)
                elif jz_mode == 'd':
                    daily_raw_return = np.zeros_like(pos)
                    daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
                    daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
                    cumsum_input = daily_raw_return - fee_arr
                    jz_arr = np.cumsum(cumsum_input) + 1
                else:
                    raise ValueError(f"无效的 jz_mode: {jz_mode}")

                # --- 基础指标 ---
                total_return = jz_arr[-1] - 1
                total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
                time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
                days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
                annualized_return = -1.0 if total_return <= -1 else (1 + total_return) ** 36 - 1 if total_days <= 10 else (
                                                                                                                                  1 + total_return) ** (
                                                                                                                                  365 / total_days) - 1
                annualized_return = np.clip(annualized_return, -1.0, 1e8)
                daily_std = 0.0 if np.isnan(net_return).all() or days_per_bar == 0 else np.nanstd(net_return) * np.sqrt(
                    1 / days_per_bar)
                annualized_std = daily_std * (365 ** 0.5)
                total_hold_bars = np.sum(pos != 0)
                bar_win_rate = np.sum(net_return > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

                # 最大回撤（正数）
                running_max = np.maximum.accumulate(jz_arr)
                with np.errstate(divide='ignore', invalid='ignore'):
                    drawdown = (running_max - jz_arr) / running_max
                max_drawdown = 0.0 if np.all(np.isnan(drawdown)) else np.nanmax(drawdown)

                # 最大回撤持续时间和修复时间（天）
                is_drawdown = jz_arr < running_max
                prev_is_drawdown = np.concatenate([[False], is_drawdown[:-1]])
                next_is_drawdown = np.concatenate([is_drawdown[1:], [False]])
                is_drawdown_start = np.where((~prev_is_drawdown) & is_drawdown)[0]
                is_drawdown_end = np.where(is_drawdown & (~next_is_drawdown))[0]
                is_drawdown_max = []
                for s, e in zip(is_drawdown_start, is_drawdown_end):
                    is_drawdown_max.append(s + np.argmin(jz_arr[s:e + 1]))
                is_drawdown_max = np.array(is_drawdown_max)
                drawdown_count = len(is_drawdown_start)
                if drawdown_count == 0:
                    max_drawdown_duration_days = max_drawdown_recovery_days = 0.0
                else:
                    max_drawdown_duration_days = np.max(is_drawdown_max - is_drawdown_start + 1) * days_per_bar
                    max_drawdown_recovery_days = np.max(is_drawdown_end - is_drawdown_start + 1) * days_per_bar
                    # 如果最后一次交易的最大回撤修复时间最长，且截至最后一个bar仍在回撤中，那么使该指标结果乘以1.2作为惩罚
                    if is_drawdown_end[-1] == total_bars - 1 and np.argmax(
                            is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                        max_drawdown_recovery_days *= 1.2

                # Sharpe / Sortino / Calmar
                sharpe = (annualized_return - rf) / annualized_std if annualized_std > 1e-11 else 0.0
                if days_per_bar == 0:
                    sortino = 0.0
                else:
                    mar = rf / 365 * days_per_bar
                    downside = np.minimum(net_return - mar, 0)
                    downside_std = np.sqrt(np.nanmean(downside ** 2))
                    year_downside_std = downside_std * np.sqrt(1 / days_per_bar) * (365 ** 0.5)
                    sortino = (annualized_return - rf) / year_downside_std if year_downside_std > 1e-11 else 0.0
                calmar = annualized_return / max_drawdown if max_drawdown > 1e-11 else 0.0

                # --- 单笔交易统计 ---
                bar_index = np.arange(total_bars)
                open_index_arr = np.where(is_open_pos, bar_index, np.nan)
                open_index_arr = ffill_numpy(open_index_arr)
                trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
                trades_count = int(np.sum(~np.isnan(trade_duration)))

                if trades_count == 0:
                    avg_hold_bars = 0.0
                    avg_hold_days = 0.0
                    hold_rate = 0.0
                    stability_hold_bars = 0.0  # 持仓稳定性
                    stability_pnl = 0.0  # 收益稳定性
                    kurtosis_pnl = 0.0  # 收益峰度
                    cost_rate = 0.0
                    trade_win_rate = 0.0
                    profit_factor = 0.0
                    ln_profit_factor = 0.0
                    max_consecutive_wins = 0
                    max_consecutive_losses = 0
                    segment_win_rate = 0.0
                else:
                    hold_bars = np.nansum(trade_duration)
                    avg_hold_bars = hold_bars / trades_count
                    avg_hold_days = avg_hold_bars * days_per_bar
                    hold_rate = hold_bars / total_bars
                    std_hold_bars = np.nanstd(trade_duration)
                    stability_hold_bars = avg_hold_bars / std_hold_bars if std_hold_bars > 1e-11 else 0.0
                    pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
                    mean_pnl = np.nanmean(pnl_rate)
                    std_pnl = np.nanstd(pnl_rate)
                    stability_pnl = mean_pnl / std_pnl if std_pnl > 1e-11 else 0.0
                    kurtosis_pnl = np.nanmean(((pnl_rate - mean_pnl) / std_pnl) ** 4) - 3 if trades_count > 3 and std_pnl > 1e-11 else 0.0
                    cost_rate = total_cost / (np.nansum(pnl_rate) + total_cost) if mean_pnl > 0 else 1
                    valid_mask = ~np.isnan(pnl_rate)
                    is_profit = (pnl_rate > 0) & valid_mask
                    is_loss = (pnl_rate <= 0) & valid_mask
                    win_count = int(np.sum(is_profit))
                    loss_count = int(np.sum(is_loss))
                    trade_win_rate = win_count / trades_count
                    # 盈亏比 = 平均盈利金额 / 平均亏损金额 （这里用收益率计算，在单例模式下等价）
                    avg_win = np.mean(pnl_rate[is_profit]) if win_count > 0 else 0.0
                    avg_loss = - np.mean(pnl_rate[is_loss]) if loss_count > 0 else 0.0
                    profit_factor = avg_win / avg_loss if avg_loss > 1e-11 else 100
                    # ln(盈亏比) 使其满足线性关系，用于后续分析 （使用收益率计算可以直接相减）
                    ln_profit_factor = avg_win - avg_loss
                    # 连胜和连负
                    pnl_valid = pnl_rate[valid_mask]
                    max_consecutive_wins = max_consecutive(pnl_valid > 0)
                    max_consecutive_losses = max_consecutive(pnl_valid < 0)
                    # 计算策略在 period_num 个时段的胜率
                    period_num = 6
                    pnl_chunks = np.array_split(pnl_rate, period_num)
                    chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
                    segment_win_rate = np.sum(chunk_means > 0) / period_num

                # --- 组装结果 ---
                metrics = {
                    "累计收益率%": float(round(total_return * 100, 3)),
                    "年化收益率%": float(round(annualized_return * 100, 3)),
                    "最大回撤%": float(round(max_drawdown * 100, 3)),
                    "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
                    "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
                    "sharpe比率": float(round(sharpe, 3)),
                    "sortino比率": float(round(sortino, 3)),
                    "calmar比率": float(round(calmar, 3)),
                    "年化波动率%": float(round(annualized_std * 100, 3)),
                    "日波动率%": float(round(daily_std * 100, 3)),
                    "持仓稳定性": float(round(stability_hold_bars, 3)),
                    "持仓比率": float(round(hold_rate, 3)),
                    "均持bars": float(round(avg_hold_bars, 3)),
                    "交易次数": int(trades_count),
                    "均持天数": float(round(avg_hold_days, 3)),
                    # "收益稳定性": float(round(stability_pnl, 3)),
                    # "收益峰度": float(round(kurtosis_pnl, 3)),
                    "交易胜率%": float(round(trade_win_rate * 100, 3)),
                    "盈亏比": float(round(profit_factor, 3)),
                    "ln盈亏比": float(round(ln_profit_factor, 3)),
                    "分段胜率%": float(round(segment_win_rate, 3)),
                    "bar胜率%": float(round(bar_win_rate * 100, 3)),
                    "最大连续盈利次数": int(max_consecutive_wins),
                    "最大连续亏损次数": int(max_consecutive_losses),
                    "交易成本占比%": float(round(cost_rate * 100, 3)),
                }

                if time_start is None:
                    metrics = {
                        **{
                            "策略名称": strategy_name,
                            "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                            "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                        },
                        **metrics,
                    }
                else:
                    metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

                return jz_arr, metrics


            def basic_metrics_basis(
                    positions: np.ndarray,
                    close: np.ndarray,
                    open: np.ndarray,
                    datetime_arr: np.ndarray,
                    strategy_name: str,
                    fees: float | int = 0.000,
                    rf: float | int = 0.00,
                    jz_mode: str = "b",
                    time_start: pd.Timestamp | None = None,
            ) -> Tuple[np.ndarray, Dict[str, Any]]:
                """
                计算回测指标（仅支持单利模式）

                Args:
                    positions: 持仓序列（1=多头, -1=空头, 0=空仓）
                    close: 收盘价序列
                    open: 开盘价序列
                    datetime_arr: 时间序列
                    strategy_name: 策略名称
                    fees: 单边交易成本
                    time_start: 子周期起始时间（None 表示全时段）

                Returns:
                    Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
                """
                total_bars = len(positions)
                if total_bars == 0 or np.all(positions == 0):
                    return np.array([]), {}

                pos = positions.astype(np.float64)

                # --- 前后位移持仓，用于检测开仓/平仓 ---
                prev_position = np.concatenate([[0], pos[:-1]])
                next_position = np.concatenate([pos[1:], [0]])
                next_open = np.concatenate([open[1:], [close[-1]]])

                is_open_pos = (pos != prev_position) & (pos != 0)
                is_close_pos = (pos != next_position) & (pos != 0)
                is_pos_changed = pos != prev_position

                # --- 交易成本 ---
                fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
                total_cost = np.sum(fee_arr)

                # --- 单利收益 ---
                open_price = np.where(is_open_pos, open, np.nan)
                open_price = ffill_numpy(open_price)
                open_price = np.nan_to_num(open_price, nan=1.0)
                close_price = np.where(is_close_pos, next_open, close)
                cum_return_no_fee = (close_price - open_price) * pos  # (close_price / open_price - 1) * pos

                # --- 累计净值 ---
                daily_raw_return = np.zeros_like(pos)
                daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
                daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
                cumsum_input = daily_raw_return - fee_arr
                jz_arr = np.cumsum(cumsum_input)

                # --- 基础指标 ---
                total_return = jz_arr[-1]
                time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
                days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
                total_hold_bars = np.sum(pos != 0)
                bar_win_rate = np.sum(cumsum_input > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

                # 最大回撤（正数）
                running_max = np.maximum.accumulate(jz_arr)
                drawdown = running_max - jz_arr
                max_drawdown = 0.0 if np.all(np.isnan(drawdown)) else np.nanmax(drawdown)

                # 最大回撤持续时间和修复时间（天）
                is_drawdown = jz_arr < running_max
                prev_is_drawdown = np.concatenate([[False], is_drawdown[:-1]])
                next_is_drawdown = np.concatenate([is_drawdown[1:], [False]])
                is_drawdown_start = np.where((~prev_is_drawdown) & is_drawdown)[0]
                is_drawdown_end = np.where(is_drawdown & (~next_is_drawdown))[0]
                is_drawdown_max = []
                for s, e in zip(is_drawdown_start, is_drawdown_end):
                    is_drawdown_max.append(s + np.argmin(jz_arr[s:e + 1]))
                is_drawdown_max = np.array(is_drawdown_max)
                drawdown_count = len(is_drawdown_start)
                if drawdown_count == 0:
                    max_drawdown_duration_days = max_drawdown_recovery_days = 0.0
                else:
                    max_drawdown_duration_days = np.max(is_drawdown_max - is_drawdown_start + 1) * days_per_bar
                    max_drawdown_recovery_days = np.max(is_drawdown_end - is_drawdown_start + 1) * days_per_bar
                    # 如果最后一次交易的最大回撤修复时间最长，且截至最后一个bar仍在回撤中，那么使该指标结果乘以1.2作为惩罚
                    if is_drawdown_end[-1] == total_bars - 1 and np.argmax(
                            is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                        max_drawdown_recovery_days *= 1.2

                # --- 单笔交易统计 ---
                bar_index = np.arange(total_bars)
                open_index_arr = np.where(is_open_pos, bar_index, np.nan)
                open_index_arr = ffill_numpy(open_index_arr)
                trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
                trades_count = int(np.sum(~np.isnan(trade_duration)))

                if trades_count == 0:
                    avg_hold_bars = 0.0
                    avg_hold_days = 0.0
                    hold_rate = 0.0
                    stability_hold_bars = 0.0  # 持仓稳定性
                    stability_pnl = 0.0  # 收益稳定性
                    kurtosis_pnl = 0.0  # 收益峰度
                    cost_rate = 0.0
                    trade_win_rate = 0.0
                    profit_factor = 0.0
                    ln_profit_factor = 0.0
                    max_consecutive_wins = 0
                    max_consecutive_losses = 0
                    segment_win_rate = 0.0
                else:
                    hold_bars = np.nansum(trade_duration)
                    avg_hold_bars = hold_bars / trades_count
                    avg_hold_days = avg_hold_bars * days_per_bar
                    hold_rate = hold_bars / total_bars
                    std_hold_bars = np.nanstd(trade_duration)
                    stability_hold_bars = avg_hold_bars / std_hold_bars if std_hold_bars > 1e-11 else 0.0
                    pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
                    mean_pnl = np.nanmean(pnl_rate)
                    std_pnl = np.nanstd(pnl_rate)
                    stability_pnl = mean_pnl / std_pnl if std_pnl > 1e-11 else 0.0
                    kurtosis_pnl = np.nanmean(((pnl_rate - mean_pnl) / std_pnl) ** 4) - 3 if trades_count > 3 and std_pnl > 1e-11 else 0.0
                    cost_rate = total_cost / (np.nansum(pnl_rate) + total_cost) if mean_pnl > 0 else 1
                    valid_mask = ~np.isnan(pnl_rate)
                    is_profit = (pnl_rate > 0) & valid_mask
                    is_loss = (pnl_rate <= 0) & valid_mask
                    win_count = int(np.sum(is_profit))
                    loss_count = int(np.sum(is_loss))
                    trade_win_rate = win_count / trades_count
                    # 盈亏比 = 平均盈利金额 / 平均亏损金额 （这里用收益率计算，在单例模式下等价）
                    avg_win = np.mean(pnl_rate[is_profit]) if win_count > 0 else 0.0
                    avg_loss = - np.mean(pnl_rate[is_loss]) if loss_count > 0 else 0.0
                    profit_factor = avg_win / avg_loss if avg_loss > 1e-11 else 100
                    # ln(盈亏比) 使其满足线性关系，用于后续分析 （使用收益率计算可以直接相减）
                    ln_profit_factor = avg_win - avg_loss
                    # 连胜和连负
                    pnl_valid = pnl_rate[valid_mask]
                    max_consecutive_wins = max_consecutive(pnl_valid > 0)
                    max_consecutive_losses = max_consecutive(pnl_valid < 0)
                    # 计算策略在 period_num 个时段的胜率
                    period_num = 6
                    pnl_chunks = np.array_split(pnl_rate, period_num)
                    chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
                    segment_win_rate = np.sum(chunk_means > 0) / period_num

                # --- 组装结果 ---
                metrics = {
                    "累计收益率%": float(round(total_return, 3)),
                    "最大回撤%": float(round(max_drawdown, 3)),
                    "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
                    "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
                    "持仓稳定性": float(round(stability_hold_bars, 3)),
                    "持仓比率": float(round(hold_rate, 3)),
                    "均持bars": float(round(avg_hold_bars, 3)),
                    "交易次数": int(trades_count),
                    "均持天数": float(round(avg_hold_days, 3)),
                    # "收益稳定性": float(round(stability_pnl, 3)),
                    # "收益峰度": float(round(kurtosis_pnl, 3)),
                    "交易胜率%": float(round(trade_win_rate * 100, 3)),
                    "盈亏比": float(round(profit_factor, 3)),
                    "ln盈亏比": float(round(ln_profit_factor, 3)),
                    "分段胜率%": float(round(segment_win_rate, 3)),
                    "bar胜率%": float(round(bar_win_rate * 100, 3)),
                    "最大连续盈利次数": int(max_consecutive_wins),
                    "最大连续亏损次数": int(max_consecutive_losses),
                    "交易成本占比%": float(round(cost_rate, 3)),
                }

                if time_start is None:
                    metrics = {
                        **{
                            "策略名称": strategy_name,
                            "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                            "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                        },
                        **metrics,
                    }
                else:
                    metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

                return jz_arr, metrics


            def compute_strategy_metrics(
                    pos_arr: np.ndarray,
                    datetime_arr: np.ndarray,
                    close_arr: np.ndarray,
                    open_arr: np.ndarray,
                    strategy_name: str,
                    fees: float,
                    rf: float,
                    jz_mode: str,
                    sub_groups: List[Tuple[pd.Timestamp, np.ndarray]]
            ) -> Tuple[np.ndarray, Dict[str, Any]]:
                """评估单个信号在单个窗口内的回测

                Args:
                    pos_arr, datetime_arr, close_arr, open_arr, strategy_name, fees, rf, jz_mode, sub_groups

                Returns:
                    Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
                """
                if jz_mode == "d" or jz_mode == "f":
                    basic_metrics = basic_metrics_future
                elif jz_mode == "b":
                    basic_metrics = basic_metrics_basis
                else:
                    raise ValueError(f"Invalid jz_mode: {jz_mode}")

                # 全时段指标
                jz_arr, all_metrics = basic_metrics(
                    pos_arr, close_arr, open_arr, datetime_arr,
                    strategy_name, fees, rf, jz_mode
                )
                if not all_metrics:
                    return jz_arr, all_metrics

                # 子时段指标
                for time_start, indices in sub_groups:
                    _, sub_metrics = basic_metrics(
                        pos_arr[indices], close_arr[indices], open_arr[indices], datetime_arr[indices],
                        strategy_name, fees, rf, jz_mode, time_start
                    )
                    if sub_metrics:
                        all_metrics.update(sub_metrics)

                return jz_arr, all_metrics


            def evaluate_single_strategy(
                    decoded_params: Dict,
                    datetime_arr: np.ndarray,
                    open_arr: np.ndarray,
                    high_arr: np.ndarray,
                    low_arr: np.ndarray,
                    close_arr: np.ndarray,
                    precomputed_data: List[Dict[str, np.ndarray]],
                    backtest_config: Dict[str, Any],
                    sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
                    return_jz: bool = False,
                    including_factor: bool = False
            ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]] | Dict[str, Any]:
                """
                评估单个策略

                Returns:
                    Tuple[Tuple[str, pd.DataFrame], Dict[str, float]]: ((策略名称, 市场数据), 指标字典)
                """
                strategy_name = decoded_params["StrategyName"]
                direction_long = decoded_params["DirectionLong"]

                # 构建入场过滤器组合
                entry_filter_combined = [precomputed_data[0][name] for name in decoded_params["EntryFilters"]]
                # 构建入场信号组合
                entry_signal_combined = [precomputed_data[1][name] for name in decoded_params["EntrySignals"]]
                # 构建出场信号组合
                exit_signal_combined = [precomputed_data[2][name] for name in decoded_params["ExitSignals"]]
                # 处理持仓出场信号
                exit_positions_combined = decoded_params["ExitPositions"]

                # 生成持仓序列
                signal_arr, all_exit_result = generate_signal_array(
                    open_arr=open_arr,
                    high_arr=high_arr,
                    low_arr=low_arr,
                    close_arr=close_arr,
                    entry_filter_combined=entry_filter_combined,
                    entry_signal_combined=entry_signal_combined,
                    exit_signal_combined=exit_signal_combined,
                    exit_positions_combined=exit_positions_combined,
                    entry_filter_vote_size=[len(decoded_params["EntryFilters"])],
                    direction_long=direction_long,
                    including_factor=including_factor
                )

                pos_arr = np.concatenate(([0], signal_arr[:-1]))

                # 计算回测指标
                jz_arr, metrics = compute_strategy_metrics(
                    pos_arr=pos_arr,
                    datetime_arr=datetime_arr,
                    close_arr=close_arr,
                    open_arr=open_arr,
                    strategy_name=strategy_name,
                    fees=backtest_config.get("fees"),
                    rf=backtest_config.get("rf"),
                    jz_mode=backtest_config.get("jz_mode"),
                    sub_groups=sub_groups
                )

                if return_jz:
                    if not metrics:
                        jz_arr_out = np.ones(len(datetime_arr))  # 无持仓时净值恒为 1（等价原标量 1.0 广播）
                    else:
                        jz_arr_out = jz_arr
                    return metrics, signal_arr, jz_arr_out, all_exit_result
                else:
                    return metrics


            def compute_subperiod_groups(
                    datetime_arr: np.ndarray,
                    resample_rule: str = '1MS',
            ) -> List[Tuple[pd.Timestamp, np.ndarray]]:
                """预计算子周期分组的索引（每个窗口只需算一次）

                Args:
                    datetime_arr: 时间序列
                    resample_rule: 重采样规则（如 '1MS' = 月初）

                Returns:
                    [(time_start, index_array), ...] 子周期分组列表
                """
                ts = pd.Series(np.arange(len(datetime_arr)), index=pd.DatetimeIndex(datetime_arr))

                sub_groups = []
                if resample_rule:
                    for time_start, group in ts.resample(resample_rule, closed="left", label="left"):
                        if len(group) > 0:
                            sub_groups.append((time_start, group.values.astype(np.intp)))

                # 定义 resample_rule 参数时尽可能将 datetime_arr 分为三组，确保每段行情有不同的特点，且 bars 不至于太少
                # 当 TIME_LIST 以月末收尾时，需要去除仅有少量 bars 的第一组，防止聚类失败
                sub_groups = sub_groups[-3:]

                return sub_groups

        # ==================== 多进程回测与绘图 ====================

        _worker_context: Dict[str, Any] = {}  # 回测 worker 的公共数据容器（由 Pool initializer 注入）


        def _init_worker(
                precomputed_data: List[Dict[str, np.ndarray]],
                datetime_arr: np.ndarray,
                open_arr: np.ndarray,
                high_arr: np.ndarray,
                low_arr: np.ndarray,
                close_arr: np.ndarray,
                backtest_config: Dict,
                sub_groups: List[Tuple[pd.Timestamp, np.ndarray]]
        ) -> None:
            """Pool 工作进程初始化：把公共大对象注入 worker 全局，避免每个任务重复序列化"""
            _worker_context["precomputed_data"] = precomputed_data
            _worker_context["datetime_arr"] = datetime_arr
            _worker_context["open_arr"] = open_arr
            _worker_context["high_arr"] = high_arr
            _worker_context["low_arr"] = low_arr
            _worker_context["close_arr"] = close_arr
            _worker_context["backtest_config"] = backtest_config
            _worker_context["sub_groups"] = sub_groups


        def _run_single_strategy_task(single_stg_params: Dict) -> Tuple[str, Optional[Dict], Optional[np.ndarray], Optional[np.ndarray], Optional[Dict], str]:
            """在工作进程中评估单个策略。

            Returns:
                (strategy_name, metrics, signal_arr, jz_arr, exit_result, err_str)
                失败时 metrics/signal_arr/jz_arr/exit_result 为 None，err_str 为完整 traceback 字符串。
            """
            strategy_name = single_stg_params.get("StrategyName", "")
            try:
                metrics, signal_arr, jz_arr, exit_result = evaluate_single_strategy(
                    decoded_params=single_stg_params,
                    datetime_arr=_worker_context["datetime_arr"],
                    open_arr=_worker_context["open_arr"],
                    high_arr=_worker_context["high_arr"],
                    low_arr=_worker_context["low_arr"],
                    close_arr=_worker_context["close_arr"],
                    precomputed_data=_worker_context["precomputed_data"],
                    backtest_config=_worker_context["backtest_config"],
                    sub_groups=_worker_context["sub_groups"],
                    return_jz=True,  # 函数最终同时返回策略的持仓和净值
                    including_factor=True  # 函数最终同时返回策略的各因子值
                )
                return strategy_name, metrics, signal_arr, jz_arr, exit_result, ""
            except Exception:
                return strategy_name, None, None, None, None, traceback.format_exc()


        _plot_context: Dict[str, Any] = {}  # 绘图 worker 的公共数据容器（由 Pool initializer 注入）


        def _init_plot_worker(
                all_signal_df: pd.DataFrame,
                all_jz_df: pd.DataFrame,
                all_metrics: pd.DataFrame,
                signal_id_dict: Dict[str, str],
                signal_func_dict: Dict[str, str],
                output_dir: str,
                code_id: str,
                signal_type: str,
                frequency: str,
                precomputed_data_plus: List[Dict[str, Any]],
                is_strategy_plot: bool,
        ) -> None:
            """Pool 工作进程初始化：注入绘图所需的公共大对象"""
            _plot_context["all_signal_df"] = all_signal_df
            _plot_context["all_jz_df"] = all_jz_df
            _plot_context["all_metrics"] = all_metrics
            _plot_context["signal_id_dict"] = signal_id_dict
            _plot_context["signal_func_dict"] = signal_func_dict
            _plot_context["output_dir"] = output_dir
            _plot_context["code_id"] = code_id
            _plot_context["signal_type"] = signal_type
            _plot_context["frequency"] = frequency
            _plot_context["precomputed_data_plus"] = precomputed_data_plus
            _plot_context["is_strategy_plot"] = is_strategy_plot


        def _render_single_strategy(single_stg_params: Dict) -> Tuple[str, str]:
            """为单个策略绘图并在浏览器显示（主进程串行调用或 Pool worker 调用共用）。

            Returns:
                (策略名, 错误信息)；成功时错误信息为空字符串。
            """
            stg_name = single_stg_params['StrategyName']
            direction_long = single_stg_params['DirectionLong']
            direction = "long" if direction_long else "short"
            try:
                all_signal_df = _plot_context["all_signal_df"]
                all_jz_df = _plot_context["all_jz_df"]
                all_metrics = _plot_context["all_metrics"]
                signal_id_dict = _plot_context["signal_id_dict"]
                signal_func_dict = _plot_context["signal_func_dict"]
                output_dir = _plot_context["output_dir"]
                CODE_ID = _plot_context["code_id"]
                SIGNAL_TYPE = _plot_context["signal_type"]
                FREQUENCY = _plot_context["frequency"]
                precomputed_data_plus = _plot_context["precomputed_data_plus"]
                IS_STRATEGY_PLOT = _plot_context["is_strategy_plot"]

                signal_series = all_signal_df[stg_name]
                jz_series = all_jz_df[stg_name]
                study_signal_name = signal_id_dict[stg_name]
                study_signal_func = signal_func_dict[stg_name]
                _output_dir = rf"{output_dir}\{study_signal_func}_{direction}"
                os.makedirs(_output_dir, exist_ok=True)
                signal_param = study_signal_name.split("^", 1)[1]
                output_path = os.path.join(
                    _output_dir,
                    f"{CODE_ID}_{FREQUENCY}_{SIGNAL_TYPE}_{direction}_{signal_param}.html"  # 加入 study_signal_func 后文件名长度可能超过上限
                )

                _metrics = all_metrics.loc[all_metrics["策略名称"] == stg_name].iloc[0, 3:26]
                long_signals = (signal_series == 1) & (signal_series.shift() != 1)
                short_signals = (signal_series == -1) & (signal_series.shift() != -1)
                close_long_signals = (signal_series == 0) & (signal_series.shift() == 1)
                close_short_signals = (signal_series == 0) & (signal_series.shift() == -1)
                if IS_STRATEGY_PLOT:  # 制作策略图（包含统计表格、净值和持仓等）

                    # 创建子图
                    fig = make_subplots(
                        rows=4,
                        cols=1,
                        shared_xaxes=True,  # 共享 x 轴
                        row_heights=[0.1, 0.2, 0.5, 0.2],  # 控制每行高度比例
                        subplot_titles=('统计表格', '累计净值和持仓', '价格与交易信号', '过滤因子'),
                        specs=[[{"type": "table"}], [{"secondary_y": True}], [{}], [{}]],  # 设置双 Y 轴
                        vertical_spacing=0.05,
                    )
                    # 第一张图
                    fig.add_trace(go.Table(
                        header=dict(values=list(_metrics.index)),
                        cells=dict(values=list(_metrics)),
                    ), row=1, col=1)
                    # 第二张图
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df.index,
                            y=jz_series,
                            mode='lines',
                            name='累计净值',
                            line=dict(color='white', width=2)
                        ),
                        row=2,
                        col=1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df.index,
                            y=signal_series,
                            mode="lines",
                            line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                            fill="tozeroy",
                            fillcolor="rgba(0, 255, 0, 0.2)",
                            name="持仓",
                        ),
                        row=2,
                        col=1,
                        secondary_y=True
                    )
                    # 第三张图
                    base_offset = (all_signal_df["high"] - all_signal_df["low"]).mean()
                    open_offset = base_offset * 3.5  # 计算 K 线平均波幅，保证开仓和平仓标记悬空在 K 线外侧
                    fig.add_trace(  # K线图
                        go.Candlestick(
                            x=all_signal_df.index,
                            open=all_signal_df["open"],
                            high=all_signal_df["high"],
                            low=all_signal_df["low"],
                            close=all_signal_df["close"],
                            name="K线"
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 开多
                        go.Scatter(
                            x=all_signal_df[long_signals].index,
                            y=all_signal_df.loc[long_signals, "low"] - open_offset,
                            mode="markers",
                            name="做多开仓",
                            marker=dict(
                                symbol="triangle-up",
                                size=12,
                                color="#00E676",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["开多"] * sum(long_signals),
                            hovertemplate="%{x}<br>开多<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 做空开仓
                        go.Scatter(
                            x=all_signal_df[short_signals].index,
                            y=all_signal_df.loc[short_signals, "high"] + open_offset,
                            mode="markers",
                            name="做空开仓",
                            marker=dict(
                                symbol="triangle-down",
                                size=12,
                                color="#FF1744",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["开空"] * sum(short_signals),
                            hovertemplate="%{x}<br>开空<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 多头平仓
                        go.Scatter(
                            x=all_signal_df[close_long_signals].index,
                            y=all_signal_df.loc[close_long_signals, "high"] + open_offset,
                            mode="markers",
                            name="多头平仓",
                            marker=dict(
                                symbol="x",
                                size=12,
                                color="#FF1744",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["平多"] * sum(close_long_signals),
                            hovertemplate="%{x}<br>平多<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 空头平仓
                        go.Scatter(
                            x=all_signal_df[close_short_signals].index,
                            y=all_signal_df.loc[close_short_signals, "low"] - open_offset,
                            mode="markers",
                            name="空头平仓",
                            marker=dict(
                                symbol="x",
                                size=12,
                                color="#00E676",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["平空"] * sum(close_short_signals),
                            hovertemplate="%{x}<br>平空<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    for filter_name in single_stg_params["EntrySignals"]:
                        pre_data_df = precomputed_data_plus[1][filter_name]["price^signal_bool"]
                        fig.add_trace(
                            go.Scatter(
                                x=all_signal_df[pre_data_df].index,
                                y=all_signal_df.loc[pre_data_df, "low"] - open_offset * 2 if direction_long else
                                all_signal_df.loc[pre_data_df, "high"] + open_offset * 2,
                                mode="markers",
                                name=filter_name,
                                marker=dict(
                                    symbol="0",
                                    size=8
                                ),
                            ),
                            row=3,
                            col=1
                        )
                    for filter_name in single_stg_params["ExitSignals"]:
                        pre_data_df = precomputed_data_plus[2][filter_name]["price^signal_bool"]
                        fig.add_trace(
                            go.Scatter(
                                x=all_signal_df[pre_data_df].index,
                                y=all_signal_df.loc[pre_data_df, "high"] + open_offset * 2 if direction_long else
                                all_signal_df.loc[pre_data_df, "low"] - open_offset * 2,
                                mode="markers",
                                name=filter_name,
                                marker=dict(
                                    symbol="0",
                                    size=8
                                ),
                            ),
                            row=3,
                            col=1
                        )
                    for filter_name in single_stg_params["ExitPositions"]:
                        pre_data_df = precomputed_data_plus[3][stg_name][filter_name]["price^signal_bool"]
                        fig.add_trace(
                            go.Scatter(
                                x=all_signal_df[pre_data_df].index,
                                y=all_signal_df.loc[pre_data_df, "high"] + open_offset * 2 if direction_long else
                                all_signal_df.loc[pre_data_df, "low"] - open_offset * 2,
                                mode="markers",
                                name=filter_name,
                                marker=dict(
                                    symbol="0",
                                    size=8
                                ),
                            ),
                            row=3,
                            col=1
                        )
                    # 第四张图
                    for i, filter_name in enumerate(single_stg_params["EntryFilters"]):
                        pre_data_df = precomputed_data_plus[0][filter_name]["price^signal_bool"]
                        fig.add_trace(
                            go.Scatter(
                                x=all_signal_df.index,
                                y=pre_data_df * (i + 1),
                                mode="lines",
                                line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                                fill="tozeroy",
                                name=filter_name,
                            ),
                            row=4,
                            col=1
                        )
                    # 全局交互与布局配置
                    fig.update_xaxes(
                        rangeslider_visible=False,  # 关闭滑块
                        tickvals=all_signal_df.index[::50],  # 每30个点显示一个刻度
                        ticktext=all_signal_df["datetime"][::50],  # 显示日期
                        tickangle=-90,  # 旋转90度
                    )
                    fig.update_layout(
                        title=f"CODE_ID: {CODE_ID}, Frequency: {FREQUENCY}, DirectionLong: {direction_long}, StrategyName: {stg_name}",
                        hovermode='x unified',  # 鼠标悬停显示整条 X 轴数据
                        template="plotly_dark",  # 暗黑背景
                        paper_bgcolor="#121212",
                        plot_bgcolor="#1E1E1E",
                        legend=dict(
                            orientation="v",
                            yanchor="bottom",
                            y=0.9,
                            xanchor="right",
                            x=1.02,
                            font=dict(size=11, color="#E0E0E0")
                        ),
                        font=dict(color="#E0E0E0")
                    )
                    # 保存并在浏览器显示
                    # fig.show(renderer="browser")
                    fig.write_html(output_path)

                else:  # 制作因子图（包含信号指标等）

                    if study_signal_name in single_stg_params["EntryFilters"]:
                        study_signal_type = 'filter'
                        single_signal_dict = precomputed_data_plus[0][study_signal_name]
                    elif study_signal_name in single_stg_params["EntrySignals"]:
                        study_signal_type = 'entry'
                        single_signal_dict = precomputed_data_plus[1][study_signal_name]
                    elif study_signal_name in single_stg_params["ExitSignals"]:
                        study_signal_type = 'exit'
                        single_signal_dict = precomputed_data_plus[2][study_signal_name]
                    elif study_signal_name in single_stg_params["ExitPositions"]:
                        study_signal_type = 'exit'
                        single_signal_dict = precomputed_data_plus[3][stg_name][study_signal_name]
                    else:
                        raise ValueError(f"{study_signal_name} 不是 {single_stg_params['StrategyName']} 的一个完整因子")

                    fig_dict = {}
                    for key in single_signal_dict.keys():
                        fig_id = key.split("^")[0]
                        fig_ax = fig_dict.setdefault(fig_id, [])
                        fig_ax.append(key)
                    len_fig = len(fig_dict) + 2
                    row_heights = [1 / len_fig] * len_fig
                    row_heights[0] = min(row_heights[0], 0.1)
                    subplot_titles = tuple(["dataframe", "position", "price"] + [i for i in fig_dict.keys() if i != "price"])
                    specs = [[{"type": "table"}]] + [[{"secondary_y": True}]] * (len_fig - 1)
                    # 创建子图
                    fig = make_subplots(
                        rows=len_fig,
                        cols=1,
                        shared_xaxes=True,  # 共享 x 轴
                        row_heights=row_heights,  # 控制每行高度比例
                        subplot_titles=subplot_titles,  # 子图名称
                        specs=specs,  # 设置双 Y 轴
                        vertical_spacing=0.04,
                    )
                    # 第一张图
                    fig.add_trace(
                        go.Table(
                            header=dict(values=list(_metrics.index)),
                            cells=dict(values=list(_metrics)),
                        ),
                        row=1,
                        col=1
                    )
                    # 第二张图
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df.index,
                            y=jz_series,
                            mode='lines',
                            name='累计净值',
                            line=dict(color='white', width=2)
                        ),
                        row=2,
                        col=1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df.index,
                            y=signal_series,
                            mode="lines",
                            line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                            fill="tozeroy",
                            fillcolor="rgba(0, 255, 0, 0.2)",
                            name="持仓",
                        ),
                        row=2,
                        col=1,
                        secondary_y=True
                    )
                    # 第三张图：K 线主图 + 优化箭头与间距后的信号标记
                    base_offset = (all_signal_df["high"] - all_signal_df["low"]).mean()
                    open_offset = base_offset * 3.5  # 计算 K 线平均波幅，保证开仓和平仓标记悬空在 K 线外侧
                    fig.add_trace(  # K线图
                        go.Candlestick(
                            x=all_signal_df.index,
                            open=all_signal_df["open"],
                            high=all_signal_df["high"],
                            low=all_signal_df["low"],
                            close=all_signal_df["close"],
                            name="K线"
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 做多开仓
                        go.Scatter(
                            x=all_signal_df[long_signals].index,
                            y=all_signal_df.loc[long_signals, "low"] - open_offset,
                            mode="markers",
                            name="做多开仓",
                            marker=dict(
                                symbol="triangle-up",
                                size=12,
                                color="#00E676",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["开多"] * sum(long_signals),
                            hovertemplate="%{x}<br>开多<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 做空开仓
                        go.Scatter(
                            x=all_signal_df[short_signals].index,
                            y=all_signal_df.loc[short_signals, "high"] + open_offset,
                            mode="markers",
                            name="做空开仓",
                            marker=dict(
                                symbol="triangle-down",
                                size=12,
                                color="#FF1744",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["开空"] * sum(short_signals),
                            hovertemplate="%{x}<br>开空<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 多头平仓
                        go.Scatter(
                            x=all_signal_df[close_long_signals].index,
                            y=all_signal_df.loc[close_long_signals, "high"] + open_offset,
                            mode="markers",
                            name="多头平仓",
                            marker=dict(
                                symbol="x",
                                size=12,
                                color="#FF1744",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["平多"] * sum(close_long_signals),
                            hovertemplate="%{x}<br>平多<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    fig.add_trace(  # 空头平仓
                        go.Scatter(
                            x=all_signal_df[close_short_signals].index,
                            y=all_signal_df.loc[close_short_signals, "low"] - open_offset,
                            mode="markers",
                            name="空头平仓",
                            marker=dict(
                                symbol="x",
                                size=12,
                                color="#00E676",
                                line=dict(width=1.5, color="#FFFFFF"),
                            ),
                            text=["平空"] * sum(close_short_signals),
                            hovertemplate="%{x}<br>平空<br>价格: %{y:.2f}<extra></extra>",
                        ),
                        row=3,
                        col=1,
                    )
                    # 其他图与指标绘制
                    for subplot_id, fig_id in enumerate(subplot_titles):
                        key_list = fig_dict.get(fig_id, [])

                        if fig_id == "price":
                            for key in key_list:
                                single_signal_series = single_signal_dict[key]
                                if key == "price^signal_bool":
                                    if study_signal_type == "filter":
                                        fig.add_trace(
                                            go.Scatter(
                                                x=all_signal_df.index,
                                                y=single_signal_series.astype(int),
                                                mode="lines",
                                                line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                                                fill="tozeroy",
                                                fillcolor="rgba(255, 179, 0, 0.2)",
                                                name=key,
                                            ),
                                            row=3,
                                            col=1,
                                            secondary_y=True
                                        )
                                    elif study_signal_type == "entry":
                                        fig.add_trace(
                                            go.Scatter(
                                                x=all_signal_df[single_signal_series].index,
                                                y=all_signal_df.loc[
                                                      single_signal_series, "low"] - open_offset * 2 if direction_long else
                                                all_signal_df.loc[single_signal_series, "high"] + open_offset * 2,
                                                mode="markers",
                                                name=key,
                                                marker=dict(
                                                    symbol="0",
                                                    size=8
                                                ),
                                            ),
                                            row=3,
                                            col=1
                                        )
                                    else:  # "exit"
                                        fig.add_trace(
                                            go.Scatter(
                                                x=all_signal_df[single_signal_series].index,
                                                y=all_signal_df.loc[
                                                      single_signal_series, "high"] + open_offset * 2 if direction_long else
                                                all_signal_df.loc[single_signal_series, "low"] - open_offset * 2,
                                                mode="markers",
                                                name=key,
                                                marker=dict(
                                                    symbol="0",
                                                    size=8
                                                ),
                                            ),
                                            row=3,
                                            col=1
                                        )
                                else:
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df.index,
                                            y=single_signal_series,
                                            mode="lines",
                                            name=key,
                                            line=dict(width=1.5)
                                        ),
                                        row=3,
                                        col=1,
                                    )
                        else:
                            bool_signal_id = 0
                            for key in key_list:
                                single_signal_series = single_signal_dict[key]
                                if isinstance(single_signal_series, (int, float)):
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df.index,
                                            y=[single_signal_series] * len(all_signal_df),
                                            mode="lines",
                                            line=dict(width=1.5),
                                            name=key,
                                        ),
                                        row=subplot_id + 1,
                                        col=1,
                                    )
                                elif single_signal_series.dtype == bool:
                                    bool_signal_id += 1
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df.index,
                                            y=single_signal_series.astype(int) * bool_signal_id,
                                            mode="lines",
                                            line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                                            fill="tozeroy",
                                            name=key,
                                        ),
                                        row=subplot_id + 1,
                                        col=1,
                                    )
                                else:
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df.index,
                                            y=single_signal_series,
                                            mode="lines",
                                            line=dict(width=1.5),
                                            name=key,
                                        ),
                                        row=subplot_id + 1,
                                        col=1,
                                    )
                    # 全局交互与布局配置
                    fig.update_layout(
                        title=f"CODE_ID: {CODE_ID}, Frequency: {FREQUENCY}, DirectionLong: {direction_long}, StrategyName: {stg_name}",
                        hovermode="x unified",  # 鼠标悬停显示整条 X 轴数据
                        template="plotly_dark",  # 暗黑背景
                        paper_bgcolor="#121212",
                        plot_bgcolor="#1E1E1E",
                        legend=dict(
                            orientation="v",
                            yanchor="bottom",
                            y=0.9,
                            xanchor="right",
                            x=1.02,
                            font=dict(size=11, color="#E0E0E0")
                        ),
                        font=dict(color="#E0E0E0")
                    )
                    fig.update_xaxes(
                        rangeslider_visible=False,  # 关闭滑块
                        tickvals=all_signal_df.index[::50],
                        ticktext=all_signal_df["datetime"][::50],
                        tickangle=-90,  # 旋转90度
                    )
                    # 保存并在浏览器显示
                    # fig.show(renderer="browser")
                    fig.write_html(output_path)
                return stg_name, ""
            except Exception:
                return stg_name, traceback.format_exc()


        def run_multi_strategy(
                use_multiprocessing: bool,
                mp_num_workers: int,
                start: datetime,
                end: datetime,
                decoded_params: List[Dict | str],
                resample_rule: str,
                backtest_config: Dict,
                market_path: str,
                buffer_days: int
        ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]]]:
            """
            多策略回测入口：对给定策略列表逐一回测。

            Returns: 指标列表, 持仓DataFrame, 净值DataFrame, 策略名称列表)
            """
            # 加载数据
            logger.info("正在加载市场数据...")
            market_df_full = load_market_data(start, end, market_path, buffer_days)
            # 预切片市场数据到目标回测时间段
            dt_arr = market_df_full["datetime"].values
            period_indices = np.where(
                (dt_arr >= np.datetime64(start))
                & (dt_arr < np.datetime64(end))
            )[0]
            datetime_arr = dt_arr[period_indices]
            open_arr = market_df_full["open"].values[period_indices]
            high_arr = market_df_full["high"].values[period_indices]
            low_arr = market_df_full["low"].values[period_indices]
            close_arr = market_df_full["close"].values[period_indices]
            # 策略拆解信号 & 预计算
            all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
            precomputed_full, precomputed_full_plus = prepare_precomputed_data(
                market_df_full=market_df_full,
                signals_to_precompute=signals_to_precompute,
                including_factor=True  # 函数最终同时返回策略的各因子值
            )
            precomputed_data = filter_to_period(
                precomputed_full=precomputed_full,
                period_cond=period_indices
            )
            precomputed_data_plus = [{signal_name:
                {
                    sub_signal_name: sub_signal_arr if isinstance(sub_signal_arr, (float, int)) else sub_signal_arr[period_indices] for sub_signal_name, sub_signal_arr in signal_result.items()
                } for signal_name, signal_result in sub_dict.items()
            } for sub_dict in precomputed_full_plus]
            # 子周期分组切片
            sub_groups = compute_subperiod_groups(
                datetime_arr=datetime_arr,
                resample_rule=resample_rule,
            )
            # 逐策略回测
            all_metrics = []
            signal_cols: Dict[str, np.ndarray] = {}  # 策略名 -> 持仓数组
            jz_cols: Dict[str, np.ndarray] = {}  # 策略名 -> 净值数组
            processed_raw_strategies = set()

            progress_bar = tqdm(total=len(all_stg_params), desc='回测')
            if use_multiprocessing:
                stg_params_by_name = {p["StrategyName"]: p for p in all_stg_params}

                def collect_result(result):
                    """异步结果回调（由 Pool 的结果线程在主进程中串行调用，无需加锁）"""
                    strategy_name, metrics, signal_arr, jz_arr, exit_result, err_str = result
                    progress_bar.update(1)
                    if not metrics:
                        return
                    all_metrics.append(metrics)
                    if stg_params_by_name[strategy_name]["ExitPositions"]:
                        sub_pre_data_plus = precomputed_data_plus[3].setdefault(strategy_name, {})
                        exit_pos = stg_params_by_name[strategy_name]["ExitPositions"][0]
                        value = exit_result.pop(exit_pos)
                        sub_pre_data_plus[exit_pos] = value

                    signal_cols[strategy_name] = signal_arr
                    jz_cols[strategy_name] = jz_arr

                # 公共大数据经 Pool initializer 一次性注入各 worker，任务只传轻量的策略参数
                pool = Pool(
                    processes=mp_num_workers,
                    initializer=_init_worker,
                    initargs=(precomputed_data, datetime_arr, open_arr, high_arr, low_arr, close_arr,
                              backtest_config, sub_groups),
                )
                for idx, single_stg_params in enumerate(all_stg_params):
                    strategy_name = single_stg_params.get("StrategyName", "")

                    if strategy_name in processed_raw_strategies:
                        progress_bar.update(1)
                        logger.info(f"  → 跳过重复策略（索引{idx}）: {strategy_name[:50]}...")
                        continue
                    processed_raw_strategies.add(strategy_name)

                    pool.apply_async(
                        _run_single_strategy_task,
                        args=(single_stg_params,),
                        callback=collect_result,
                    )
                pool.close()
                pool.join()
            else:
                worker_func = partial(
                    evaluate_single_strategy,
                    datetime_arr=datetime_arr,
                    open_arr=open_arr,
                    high_arr=high_arr,
                    low_arr=low_arr,
                    close_arr=close_arr,
                    precomputed_data=precomputed_data,
                    backtest_config=backtest_config,
                    sub_groups=sub_groups,
                    return_jz=True,  # 函数最终同时返回策略的持仓和净值
                    including_factor=True  # 函数最终同时返回策略的各因子值
                )

                for idx, single_stg_params in enumerate(all_stg_params):
                    strategy_name = single_stg_params.get("StrategyName", "")
                    progress_bar.update(1)

                    if strategy_name in processed_raw_strategies:
                        logger.info(f"  → 跳过重复策略（索引{idx}）: {strategy_name[:50]}...")
                        continue
                    processed_raw_strategies.add(strategy_name)
                    try:
                        metrics, signal_arr, jz_arr, exit_result = worker_func(decoded_params=single_stg_params)
                    except Exception as e:
                        # traceback.print_exc()
                        # logger.error(f"策略回测失败：{strategy_name}", exc_info=True)
                        raise e
                    if not metrics:
                        continue
                    all_metrics.append(metrics)
                    if single_stg_params["ExitPositions"]:
                        sub_pre_data_plus = precomputed_data_plus[3].setdefault(strategy_name, {})
                        exit_pos = single_stg_params["ExitPositions"][0]
                        value = exit_result.pop(exit_pos)
                        sub_pre_data_plus[exit_pos] = value

                    signal_cols[strategy_name] = signal_arr
                    jz_cols[strategy_name] = jz_arr

            progress_bar.close()
            all_metrics = pd.DataFrame(all_metrics)
            base_dict = {"datetime": datetime_arr, "open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr}
            all_signal_df = pd.DataFrame({**base_dict, **signal_cols})
            all_jz_df = pd.DataFrame({**base_dict, **jz_cols})

            return all_metrics, all_signal_df, all_jz_df, all_stg_params, precomputed_data_plus

    # 过滤信号筛选
    if True:

        import matplotlib as mpl

        mpl.rcParams['font.family'] = 'SimHei'  # 显示中文
        mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
        import matplotlib.pyplot as plt
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        from tqdm import tqdm
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from scipy.stats import f_oneway


        # =====================================================================    # 回测窗口生成    # =====================================================================

        def generate_backtest_windows(
                start: datetime,
                end: datetime,
                roll_months: int = 4,
                step_months: int = 1,
                time_list: Optional[List] = None
        ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
            """生成回测窗口列表

            滚动窗口，窗口大小为 roll_months 个月，每次滑动 step_months 个月。
            例如 roll_months=3, step_months=1: 2~5, 3~6, 4~7 ...

            Args:
                start: 起始时间
                end: 结束时间
                roll_months: 滚动回看周期月数
                step_months: 滚动步长月数
                time_list: 自定义起止时间

            Returns:
                [(window_start, window_end), ...] 窗口列表
            """
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)

            if time_list:
                windows = [(pd.Timestamp(i), pd.Timestamp(j)) for i, j in time_list]
            else:
                windows = []
                current = start_ts

                while current < end_ts:
                    window_end = current + pd.DateOffset(months=roll_months)
                    if window_end > end_ts:
                        break
                    windows.append((current, window_end))
                    current = current + pd.DateOffset(months=step_months)

            return windows


        # =====================================================================    # 筛选逻辑    # =====================================================================

        def winsorize(data: np.ndarray, qrange: tuple = (0.01, 0.99)) -> np.ndarray:
            """
            百分位去极值
            """
            data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
            data_clean = np.where(np.isinf(data), np.nan, data)  # 处理无穷值
            lower_q, upper_q = qrange[0], qrange[1]
            lower = np.nanpercentile(data_clean, lower_q * 100, axis=0)
            upper = np.nanpercentile(data_clean, upper_q * 100, axis=0)
            return np.clip(data, lower, upper)


        def normalize(data: np.ndarray) -> np.ndarray:
            """
            归一化处理 (Min-Max)
            """
            data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
            data_min = np.nanmin(data, axis=0)
            data_max = np.nanmax(data, axis=0)
            max_min = data_max - data_min
            if isinstance(max_min, np.ndarray):
                max_min = np.where(max_min < 1e-12, 1, max_min)
            elif max_min < 1e-12:
                max_min = 1
            return (data - data_min) / max_min


        def standardize(data: np.ndarray) -> np.ndarray:
            """
            标准化处理 (Z-score)
            """
            data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            if isinstance(std, np.ndarray):
                std = np.where(std < 1e-12, 1, std)
            elif std < 1e-12:
                std = 1
            return (data - mean) / std


        def evaluate_signals(
                results_df: pd.DataFrame,
                constraint_config: List[Dict],
                score_config: Dict[str, float]
        ) -> pd.DataFrame:
            """
            先硬性约束，再打分

            Args:
                results_df: 所有参数组合的回测结果
                constraint_config: 硬性约束条件
                score_config: 打分权重

            Returns:
                打分后的结果 DataFrame
            """
            # 硬性约束
            cond_list = [pd.Series([True] * len(results_df), index=results_df.index, name=0)]
            for obj_config in constraint_config:
                column_name = obj_config['name']
                column_threshold = obj_config["threshold"]
                column_direction = obj_config["direction"]
                if column_direction == -1:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数", "交易成本占比%"
                    cond_series = results_df[column_name] <= column_threshold
                elif column_direction == 1:
                    cond_series = results_df[column_name] >= column_threshold
                else:
                    raise ValueError("direction 必须为 1 或 -1")
                cond_list.append(cond_series)
            filter_cond = pd.DataFrame(cond_list).all(axis=0)
            _results_df = results_df[filter_cond].reset_index(drop=True)
            if _results_df.empty:
                return _results_df

            # 打分
            rank_list = [pd.Series([0] * len(_results_df), index=_results_df.index, name=0)]
            for column_name, column_weight in score_config.items():
                if column_name.endswith("交易次数"):
                    ori_series = np.sqrt(_results_df[column_name])
                else:
                    ori_series = _results_df[column_name]
                # 标准化后加权
                if False:
                    rank_series = ori_series.rank(pct=True, method="average", ascending=True) * column_weight
                else:
                    rank_values = standardize(winsorize(ori_series.values, qrange=(0.001, 0.999)))
                    rank_series = pd.Series(rank_values, index=ori_series.index, name=ori_series.name) * column_weight
                rank_list.append(rank_series)
            _results_df['score'] = pd.DataFrame(rank_list).sum(axis=0)

            return _results_df


        def find_cluster_structure(
                metrics_df: pd.DataFrame,
                n_clusters: int,
                max_clusters: int,
                n_per_cluster: int,
                col_clusters: list[str],
                is_plot: bool = False
        ):
            """
            KMeans 聚类算法

            Parameters:
            -----------
            metrics_df: pd.DataFrame
                每组参数的评价序列
            n_clusters: int
                分组数
            max_clusters: int
                根据打分筛选组数
            n_per_cluster: int
                每组保留策略数量
            col_clusters: int
                分组依据
            is_plot: bool
                可视化（用于优化参数）

            Returns:
            --------
            results_df : pd.DataFrame
                高原
            """
            # 聚类准备
            _metrics_df = metrics_df.copy()
            _df = _metrics_df[col_clusters]
            _col_clusters = _df.columns[np.all(np.isfinite(_df), axis=0)]  # 剔除存在空值的列（例如 "2026-04-01+累计收益率%"）
            _df = _metrics_df[_col_clusters]
            _n_clusters = min(len(np.unique(_df, axis=0)), n_clusters)  # 至少能分成的组数
            scaled_features = standardize(_df.values)  # 标准化
            # KMeans 聚类
            kmeans = KMeans(n_clusters=_n_clusters, random_state=42)
            clusters = kmeans.fit_predict(scaled_features)
            _metrics_df['cluster'] = clusters
            clusters_list = (_metrics_df.groupby('cluster')['score'].mean()
                             .nlargest(max_clusters).index.tolist())
            results_df = (_metrics_df[_metrics_df['cluster'].isin(clusters_list)]
                          .sort_values(['score'], ascending=False)
                          .groupby('cluster').head(n_per_cluster))
            # 可视化（用于优化参数）
            if is_plot:
                # 画图研究分析聚类逻辑
                index = _metrics_df.index
                feature_df = pd.DataFrame(scaled_features, index=index, columns=_col_clusters)
                inertia_list = []
                silhouettes = []
                clusters_range = range(5, 12)
                for n_cluster in clusters_range:
                    # KMeans 聚类
                    kmeans = KMeans(n_clusters=n_cluster, random_state=42)
                    clusters = kmeans.fit_predict(scaled_features)
                    feature_df['cluster'] = clusters
                    # Inertia: 每个策略到它所属簇中心的距离的平方和，随 n_cluster 单调递减。
                    inertia_list.append(kmeans.inertia_)
                    # 轮廓系数(Silhouette Score): 基于簇内紧密度和簇间分离度计算，取值范围为 [-1, 1] ，接近 1 聚类效果极佳，反之极差。
                    silhouettes.append(silhouette_score(scaled_features, clusters))
                    # 计算 ANOVA （观察每个特征总贡献度）
                    feature_names = feature_df.columns[:-1]  # 去掉'cluster'列
                    anova_results = []
                    for feat in feature_names:
                        groups = [feature_df[feature_df['cluster'] == c][feat].values for c in range(n_cluster)]
                        f_stat, p_val = f_oneway(*groups)
                        anova_results.append({'Feature': feat, 'F_Statistic': f_stat, 'P_Value': p_val})
                    anova_results.sort(key=lambda x: x['F_Statistic'], reverse=True)
                    # 画雷达图 （观察每组的每个特征贡献度）
                    group_means = feature_df.groupby('cluster').mean().nlargest(3, '累计收益率%')
                    logger.info(group_means)
                    plot_radar(group_means)
                # 画图（通过肘部法则寻点（边际收益递减的点）或轮廓系数寻点）
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                ax1.plot(clusters_range, inertia_list, 'bo-')
                ax1.set_xlabel('n_clusters')
                ax1.set_ylabel('Inertia')
                ax1.set_title('肘部法则')
                ax2.plot(clusters_range, silhouettes, 'ro-')
                ax2.set_xlabel('n_clusters')
                ax2.set_ylabel('Silhouette Score')
                ax2.set_title('轮廓系数')

            return results_df


        def plot_radar(group_means):
            """雷达图可视化"""
            categories = group_means.columns.tolist()
            index = group_means.index.tolist()
            values = group_means.values.tolist()
            N = len(categories)
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]

            fig, ax = plt.subplots(figsize=(12, 8), subplot_kw=dict(polar=True))
            for i in range(len(values)):
                value = values[i]
                value += value[:1]
                ax.plot(angles, value, linewidth=2, label=f'Cluster {index[i]}')
                ax.fill(angles, value, alpha=0.1)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, size=10)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
            plt.title('各组策略风格雷达图', size=14)
            plt.show()


        def evaluate_single_signal_multi_periods(
                signal_name,
                signal_id_list,
                direction,
                signal_type,
                market_df_full,
                generate_signal_ids,
                all_params_entry_filters,
                all_params_exit_signals,
                all_params_exit_positions,
                window_periods,
                resample_rule,
                backtest_config,
                constraint_config,
                score_config,
                cluster_config,
                entry_filters: list[str],
                entry_signals: list[str],
                exit_signals: list[str],
                exit_positions: list[str],
        ):
            """单个 signal 的预计算 + 全窗口评估（多进程工作函数）

            将原来 main() 中内层循环整体封装，使每个 signal 可以独立并行执行。

            Args:
                signal_name,       # str
                signal_id_list,    # List[str]
                market_df_full,    # pd.DataFrame
                window_periods,    # Dict[str, np.ndarray]
                backtest_config,   # Dict[str, float]

            Returns:
                signal_window_metrics
            """
            dt_arr = market_df_full["datetime"].values
            open_arr = market_df_full["open"].values
            high_arr = market_df_full["high"].values
            low_arr = market_df_full["low"].values
            close_arr = market_df_full["close"].values

            # 获取所有策略配置
            decoded_params = []
            if signal_type == "filters":
                for signal_id in signal_id_list:
                    decoded_params.append({"EntryFilters": [signal_id] + entry_filters, "EntrySignals": entry_signals,
                                           "ExitSignals": exit_signals, "ExitPositions": exit_positions, "Direction": direction})
            else:
                _entry_filters = []
                for func_name in entry_filters:
                    if func_name in all_params_entry_filters.keys():
                        _entry_filters.extend(generate_signal_ids(func_name, all_params_entry_filters[func_name]))
                    else:
                        _entry_filters.append(func_name)
                # _exit_signals = []
                # for func_name in exit_signals:
                #     if func_name in all_params_exit_signals.keys():
                #         _exit_signals.extend(generate_signal_ids(func_name, all_params_exit_signals[func_name]))
                #     else:
                #         _exit_signals.append(func_name)
                _exit_positions = []
                for func_name in exit_positions:
                    if func_name in all_params_exit_positions.keys():
                        _exit_positions.extend(generate_signal_ids(func_name, all_params_exit_positions[func_name]))
                    else:
                        _exit_positions.append(func_name)
                for signal_id in signal_id_list:
                    for entry_filter_id in _entry_filters:
                        # for exit_signal_id in _exit_signals:
                        for exit_position_id in _exit_positions:
                            decoded_params.append({"EntryFilters": [entry_filter_id],
                                                   "EntrySignals": [signal_id] + entry_signals,
                                                   "ExitSignals": exit_signals,
                                                   "ExitPositions": [exit_position_id],
                                                   "Direction": direction})
            # 策略拆解信号 & 预计算
            all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
            precomputed_full, _ = prepare_precomputed_data(
                market_df_full=market_df_full,
                signals_to_precompute=signals_to_precompute
            )
            signal_window_metrics = []
            for window_label, window_indices in window_periods.items():
                logger.debug(f"  {signal_name}: 窗口 {window_label} 开始信号评估")

                # 对每个窗口评估
                if window_indices is None or len(window_indices) == 0:
                    continue
                _datetime_arr = dt_arr[window_indices]
                _open_arr = open_arr[window_indices]
                _high_arr = high_arr[window_indices]
                _low_arr = low_arr[window_indices]
                _close_arr = close_arr[window_indices]
                # 信号切片
                precomputed_data = filter_to_period(precomputed_full, window_indices)
                # 子周期分组切片
                sub_groups = compute_subperiod_groups(
                    datetime_arr=_datetime_arr,
                    resample_rule=resample_rule,
                )
                # 聚类参数的调整
                _col_clusters = []
                for col in cluster_config.get("col_clusters"):
                    if "resample" in col:
                        c = col.split("+")[-1]
                        _col_clusters.extend([f"{i[0]:%Y-%m-%d}+{c}" for i in sub_groups])
                    else:
                        _col_clusters.append(col)

                worker_func = partial(
                    evaluate_single_strategy,
                    datetime_arr=_datetime_arr,
                    open_arr=_open_arr,
                    high_arr=_high_arr,
                    low_arr=_low_arr,
                    close_arr=_close_arr,
                    precomputed_data=precomputed_data,
                    backtest_config=backtest_config,
                    sub_groups=sub_groups,
                    return_jz=False
                )

                window_eval_metrics = []
                for single_stg_params in all_stg_params:
                    signal_id = single_stg_params.get("EntryFilters")[0] if signal_type == "filters" else \
                        single_stg_params.get("EntrySignals")[0]

                    try:
                        metrics = worker_func(decoded_params=single_stg_params)
                    except Exception as e:
                        # traceback.print_exc()
                        # logger.error(f"{signal_id} 存在报错，跳过")
                        raise e
                    else:
                        if not metrics:
                            continue
                        # 添加 signal 信息
                        metrics["signal_id"] = signal_id
                        metrics["signal_func"] = signal_name
                        signal_param = signal_id.split("^")[1:]
                        for i, value in enumerate(signal_param):
                            metrics[f"param_{i}"] = value
                        # 添加 window 信息
                        metrics['window_label'] = window_label
                        # 添加方向信息
                        metrics['direction'] = direction

                        window_eval_metrics.append(metrics)

                if len(window_eval_metrics) == 0:
                    logger.debug(f"  ⚠ {signal_name}: 窗口 {window_label} 的信号评估无结果")
                    continue
                else:
                    logger.debug(f"  ✓ {signal_name}: 窗口 {window_label} 开始过滤筛选打分")
                window_eval_metrics = pd.DataFrame(window_eval_metrics)

                # 硬性约束和评分
                # "持仓比率": 0.3~0.6
                # "均持bars": >30
                # "持仓稳定性": >1
                metrics_df = evaluate_signals(window_eval_metrics, constraint_config, score_config)
                if metrics_df.empty:
                    logger.debug(f"  ⚠ {signal_name}: 窗口 {window_label} 的信号硬性约束后无结果")
                    continue
                else:
                    logger.debug(f"  ✓ {signal_name}: 窗口 {window_label} 开始聚类分组筛选最佳参数")

                # 对每个窗口筛选最佳参数
                group_best = find_cluster_structure(
                    metrics_df=metrics_df,
                    n_clusters=cluster_config.get('n_clusters'),  # 分组数
                    max_clusters=cluster_config.get('max_clusters'),  # 根据打分筛选组数
                    n_per_cluster=cluster_config.get('n_per_cluster'),  # 每组保留策略数量
                    col_clusters=_col_clusters,  # 分组依据
                    is_plot=False
                )
                if group_best.empty:
                    continue
                signal_window_metrics.append(group_best)

            return signal_window_metrics


        # ===================================================================== 主程序 =====================================================================

        def run_main_evaluate_signals(filter_config):
            """
            筛选过滤信号的主函数

            Args:
                filter_config: 筛选配置字典，包含所有回测参数
            """
            # 基础配置
            SAVE_DIR = filter_config["save_dir"]
            USE_MULTIPROCESSING = filter_config["use_multiprocessing"]
            MP_NUM_WORKERS = filter_config["mp_num_workers"]
            # 数据配置
            CODE_IDS = filter_config["code_ids"]
            FREQUENCYS = filter_config["frequencys"]
            # 信号配置
            SIGNAL_TYPE = filter_config["signal_type"]
            ENTRY_FILTERS = filter_config["entry_filters"]
            ENTRY_SIGNALS = filter_config["entry_signals"]
            EXIT_SIGNALS = filter_config["exit_signals"]
            EXIT_POSITIONS = filter_config["exit_positions"]
            ALL_params_exit_positions = filter_config["all_params_exit_positions"]
            # 时间配置
            TEST_START = filter_config["test_start"]
            TEST_END = filter_config["test_end"]
            BUFFER_DAYS = filter_config["buffer_days"]
            # 回测配置
            BACKTEST_CONFIG = filter_config["backtest_config"]
            # 筛选配置
            SCORE_CONFIG = filter_config["score_config"]
            CLUSTER_CONFIG = filter_config["cluster_config"]
            upper_warning = filter_config.get("upper_warning", 10000)
            lower_warning = filter_config.get("lower_warning", 300)

            # ==================== 信号参数构建 ====================
            # 参数数量检查函数
            def check_params_count(test_signals: Dict, upper_limit, lower_limit):
                """检查信号参数数量是否在合理范围内"""
                for key, value in test_signals.items():
                    param_count = len(value)
                    if param_count > upper_limit:
                        logger.warning(f"参数过多警告: {key}: {param_count} 个")
                    elif param_count < lower_limit:
                        logger.warning(f"参数过少警告: {key}: {param_count} 个")
                    else:
                        logger.debug(f"参数正常: {key}: {param_count} 个")
                return test_signals

            # 生成最终测试信号字典
            # TEST_SIGNALS 直接来自 filter_config["test_signals"]：{方向: {信号名: 参数源}}
            TEST_SIGNALS = {
                _d: check_params_count({k: generate_signal_ids(k, v) for k, v in _srcs.items()}, upper_warning, lower_warning)
                for _d, _srcs in filter_config["test_signals"].items()
            }

            # ==================== 主循环：频率遍历 ====================
            for FREQUENCY in FREQUENCYS:
                # 获取当前频率配置
                freq_config = filter_config["frequency_configs"].get(FREQUENCY)
                if not freq_config:
                    logger.error(f"不支持的频率: {FREQUENCY}")
                    continue

                # 从配置中提取参数
                ROLL_MONTHS = freq_config["roll_months"]
                STEP_MONTHS = freq_config["step_months"]
                TIME_LIST = freq_config["time_list"]
                RESAMPLE_RULE = freq_config["resample_rule"]
                CONSTRAINT_CONFIG = freq_config["constraint_config"]

                # 输出目录设置
                WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{ROLL_MONTHS}_{STEP_MONTHS}"
                OUTPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_results"
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                # 更新窗口标签（添加滚动参数）
                TIME_LIST = TIME_LIST[-1:]  # 使用最后一个时间窗口

                # ==================== 窗口生成和回测 ====================
                # 生成回测窗口
                backtest_windows = generate_backtest_windows(
                    TEST_START, TEST_END, ROLL_MONTHS, STEP_MONTHS, TIME_LIST
                )
                logger.info(
                    f"回测模式: 滚动回测，共 {len(backtest_windows)} 个窗口"
                    f"（每 {STEP_MONTHS} 个月滚动一次，每次回看 {ROLL_MONTHS} 个月）："
                )
                for i, (ws, we) in enumerate(backtest_windows):
                    logger.info(f"  窗口 {i}: {ws:%Y-%m-%d %H:%M:%S} ~ {we:%Y-%m-%d %H:%M:%S}")
                logger.info(f"  强约束配置: {CONSTRAINT_CONFIG}")

                n_codes = len(CODE_IDS)
                for i_code, code_id in enumerate(CODE_IDS):
                    logger.info("=" * 80)
                    logger.info(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {FREQUENCY}  —  滚动回测")
                    logger.info("=" * 80)

                    # --- 步骤1：加载市场数据，并切片滚动回测窗口 ---
                    logger.info("加载市场数据...")
                    market_path = get_market_data_path(code_id, FREQUENCY)
                    market_df_full = load_market_data(
                        start=TEST_START,
                        end=TEST_END,
                        market_path=market_path,
                        buffer_days=BUFFER_DAYS,
                    )
                    dt_arr = market_df_full["datetime"].values
                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  已加载 {len(market_df_full)} 条市场数据")

                    # 预切片市场数据
                    window_periods = {}
                    for window_start, window_end in backtest_windows:
                        window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"

                        # 预切片市场数据（每个窗口只做一次 DataFrame 切片）
                        window_indices = np.where(
                            (dt_arr >= np.datetime64(window_start))
                            & (dt_arr < np.datetime64(window_end))
                        )[0]
                        if len(window_indices) == 0:
                            logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  窗口: {window_label} 切片无数据")
                            continue
                        else:
                            window_periods[window_label] = window_indices
                            logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口: {window_label} 切片完成")

                    # --- 步骤2：计算并筛选 signal 信号 ---
                    logger.info("计算并筛选 signal 信号...")
                    if code_id.startswith("基差"):
                        BACKTEST_CONFIG["jz_mode"] = "b"
                    worker_func = partial(
                        evaluate_single_signal_multi_periods,
                        signal_type=SIGNAL_TYPE,
                        market_df_full=market_df_full,
                        generate_signal_ids=generate_signal_ids,
                        all_params_entry_filters=all_params_entry_filters,
                        all_params_exit_signals=all_params_exit_signals,
                        all_params_exit_positions=ALL_params_exit_positions,
                        window_periods=window_periods,
                        resample_rule=RESAMPLE_RULE,
                        backtest_config=BACKTEST_CONFIG,
                        constraint_config=CONSTRAINT_CONFIG,
                        score_config=SCORE_CONFIG,
                        cluster_config=CLUSTER_CONFIG,
                        entry_filters=ENTRY_FILTERS,
                        entry_signals=ENTRY_SIGNALS,
                        exit_signals=EXIT_SIGNALS,
                        exit_positions=EXIT_POSITIONS
                    )

                    # 可选多进程并行评估
                    all_signal_window_metrics = []
                    test_signals_num = len(TEST_SIGNALS["long"]) + len(TEST_SIGNALS["short"])
                    progress_bar = tqdm(total=test_signals_num, desc=f"品种: {code_id} {FREQUENCY}")

                    if USE_MULTIPROCESSING:
                        def tianjia(results):
                            all_signal_window_metrics.extend(results)
                            progress_bar.update(1)

                        pool = Pool(processes=MP_NUM_WORKERS)
                        for direction, test_signals_dict in TEST_SIGNALS.items():
                            for signal_name, signal_id_list in test_signals_dict.items():
                                pool.apply_async(worker_func, args=(signal_name, signal_id_list, direction),
                                                 callback=partial(tianjia), error_callback=lambda e: logger.error(f"Error occurred: {e}"), )
                        pool.close()
                        pool.join()
                    else:
                        # 单进程评估
                        for direction, test_signals_dict in TEST_SIGNALS.items():
                            for signal_name, signal_id_list in test_signals_dict.items():
                                progress_bar.set_postfix(direction=direction, signal_name=signal_name)
                                signal_window_metrics = worker_func(
                                    signal_name, signal_id_list, direction)
                                all_signal_window_metrics.extend(signal_window_metrics)
                                progress_bar.update(1)
                    progress_bar.close()

                    if len(all_signal_window_metrics) == 0:
                        logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  无结果")
                        continue
                    else:
                        logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  开始相关性去重")

                    # --- 步骤3：相关性去重并保存 signal 信号 ---
                    logger.info("相关性去重并保存 signal 信号...")
                    all_signal_window_metrics = pd.concat(
                        all_signal_window_metrics, join='outer', ignore_index=True
                    )
                    all_window_best_df = []
                    for window_label, window_df in all_signal_window_metrics.groupby('window_label'):

                        window_best_df = []
                        for direction, window_direction_df in window_df.groupby('direction'):

                            window_best_num = len(window_direction_df)
                            if window_best_num == 0:
                                logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 无结果")
                                continue
                            elif window_best_num == 1:
                                logger.info(
                                    f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 只剩 1 个结果, 跳过相关性去重")
                                group_best = window_direction_df
                            else:
                                logger.info(
                                    f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 有 {window_best_num} 个结果，开始按相关性去重")
                                group_best = window_direction_df
                                logger.info(
                                    f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 筛选最佳参数剩余 {len(group_best)} 个结果")

                            window_best_df.append(group_best)

                        if not window_best_df:
                            logger.info(
                                f"  ⚠   ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} 的 long 和 short 均无结果，跳过")
                            continue
                        else:
                            logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} 开始保存结果")

                        # 合并到最终结果
                        window_best_df = pd.concat(window_best_df, join='outer', ignore_index=True)

                        all_window_best_df.append(window_best_df)

                    # 汇总所有窗口的结果
                    if not all_window_best_df:
                        logger.info(f"  ⚠   ✓ 品种: {code_id} {FREQUENCY} 的所有窗口均无结果，跳过")
                        continue
                    else:
                        logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY} 开始汇总保存所有窗口结果")

                    all_window_best_df = pd.concat(all_window_best_df, join='outer', ignore_index=True)
                    all_window_best_df = all_window_best_df.sort_values(by=['window_label', 'direction', 'calmar比率'],
                                                                        ascending=True)

                    all_window_path = os.path.join(
                        OUTPUT_DIR,
                        f"{code_id}_{FREQUENCY}_{SIGNAL_TYPE}_{WINDOWS_LABEL}_全量滚动窗口筛选结果.csv"
                    )
                    all_window_best_df.to_csv(
                        all_window_path, index=False, encoding='utf-8-sig'
                    )
                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  全量滚动窗口筛选结果已保存: {all_window_path}")

                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  回测完成！")


        def run_main_plot(filter_config):
            """研究作图"""
            IS_STRATEGY_PLOT = False  # True: 策略作图, False: 信号作图
            # 基础配置
            SAVE_DIR = filter_config["save_dir"]
            USE_MULTIPROCESSING = filter_config["use_multiprocessing"]
            MP_NUM_WORKERS = filter_config["mp_num_workers"]
            # 数据配置
            CODE_IDS = filter_config["code_ids"]
            FREQUENCYS = filter_config["frequencys"]
            # 时间配置
            TEST_START = filter_config["test_start"]
            TEST_END = filter_config["test_end"]
            BUFFER_DAYS = filter_config["buffer_days"]
            # 信号配置
            SIGNAL_TYPE = filter_config["signal_type"]
            # 回测配置
            BACKTEST_CONFIG = filter_config["backtest_config"]
            logger.info(f"回测窗口: {TEST_START} ~ {TEST_END}")

            # ==================== 主循环：频率遍历 ====================
            for FREQUENCY in FREQUENCYS:
                # 从配置中提取参数
                freq_config = filter_config["frequency_configs"][FREQUENCY]
                ROLL_MONTHS = freq_config["roll_months"]
                STEP_MONTHS = freq_config["step_months"]
                RESAMPLE_RULE = freq_config["resample_rule"]

                # 输出目录设置
                WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{ROLL_MONTHS}_{STEP_MONTHS}"
                INPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_results"
                OUTPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_plot"

                columns = ['calmar比率', '持仓稳定性', '持仓比率', '均持bars', '交易次数']
                n_codes = len(CODE_IDS)
                ori_func_df = []
                standard_func_df = []
                for i_code, code_id in enumerate(CODE_IDS):
                    # 行情路径
                    market_path = get_market_data_path(code_id, FREQUENCY)
                    # 读取优秀策略
                    read_path = os.path.join(
                        INPUT_DIR,
                        f"{code_id}_{FREQUENCY}_{SIGNAL_TYPE}_{WINDOWS_LABEL}_全量滚动窗口筛选结果.csv"
                    )
                    if not os.path.exists(read_path):
                        logger.warning(f"{code_id} 无优化策略，{read_path} 不存在")
                        continue
                    strategy_df = pd.read_csv(read_path)
                    ori_func_df.append(strategy_df)
                    signal_id_dict = dict(zip(strategy_df["策略名称"], strategy_df["signal_id"]))
                    signal_func_dict = dict(zip(strategy_df["策略名称"], strategy_df["signal_func"]))
                    for direction in ["long", "short"]:
                        logger.info("=" * 80)
                        logger.info(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {FREQUENCY} {direction}  —  滚动作图")
                        logger.info("=" * 80)

                        direction_df = strategy_df.loc[strategy_df["direction"] == direction]
                        if len(direction_df) == 0:
                            logger.info("无数据，跳过")
                            continue
                        # 各信号函数的统计指标
                        standard_df = direction_df.copy()
                        standard_df[columns] = standardize(winsorize(standard_df[columns].values, qrange=(0.01, 0.99)))
                        standard_mean_df = standard_df.groupby('signal_func')[columns].mean()
                        standard_func_df.append(standard_mean_df.reset_index())
                        # logger.info(f"{code_id} 相对统计指标:\n {standard_mean_df}.sort_values(by='calmar比率')")
                        # continue

                        # 回测
                        decoded_params = list(direction_df["策略名称"])
                        all_metrics, all_signal_df, all_jz_df, all_stg_params, precomputed_data_plus = run_multi_strategy(
                            use_multiprocessing=USE_MULTIPROCESSING,
                            mp_num_workers=MP_NUM_WORKERS,
                            start=TEST_START,
                            end=TEST_END,
                            decoded_params=decoded_params,
                            resample_rule=RESAMPLE_RULE,
                            backtest_config=BACKTEST_CONFIG,
                            market_path=market_path,
                            buffer_days=BUFFER_DAYS
                        )
                        all_signal_df["datetime"] = all_signal_df["datetime"].astype(str)

                        # ==================== 绘图 ====================
                        progress_bar = tqdm(total=len(all_stg_params), desc='绘图')
                        if USE_MULTIPROCESSING and len(all_stg_params) > 1:
                            def collect_plot_result(result):
                                """异步绘图结果回调（由 Pool 结果线程在主进程串行调用）"""
                                strategy_name, err_str = result
                                progress_bar.update(1)
                                if err_str:
                                    logger.error(f"策略绘图失败：{strategy_name} | {err_str}")

                            # 公共数据经 Pool initializer 一次性注入各 worker，任务只传轻量的策略参数
                            plot_pool = Pool(
                                processes=MP_NUM_WORKERS,
                                initializer=_init_plot_worker,
                                initargs=(all_signal_df, all_jz_df, all_metrics, signal_id_dict, signal_func_dict,
                                          OUTPUT_DIR, code_id, SIGNAL_TYPE, FREQUENCY, precomputed_data_plus,
                                          IS_STRATEGY_PLOT),
                            )
                            for single_stg_params in all_stg_params:
                                plot_pool.apply_async(
                                    _render_single_strategy,
                                    args=(single_stg_params,),
                                    callback=collect_plot_result,
                                )
                            plot_pool.close()
                            plot_pool.join()
                        else:
                            _init_plot_worker(  # 注入绘图公共数据
                                all_signal_df=all_signal_df,
                                all_jz_df=all_jz_df,
                                all_metrics=all_metrics,
                                signal_id_dict=signal_id_dict,
                                signal_func_dict=signal_func_dict,
                                output_dir=OUTPUT_DIR,
                                code_id=code_id,
                                signal_type=SIGNAL_TYPE,
                                frequency=FREQUENCY,
                                precomputed_data_plus=precomputed_data_plus,
                                is_strategy_plot=IS_STRATEGY_PLOT,
                            )
                            for single_stg_params in all_stg_params:
                                strategy_name, err_str = _render_single_strategy(single_stg_params)
                                progress_bar.update(1)
                                if err_str:
                                    raise ValueError(err_str)
                        progress_bar.close()
                ori_func_df = pd.concat(ori_func_df, axis=0, join='outer')
                ori_func_mean_df = ori_func_df.groupby('signal_func')[columns].mean()
                logger.info(f"全品种统计指标:\n {ori_func_mean_df.sort_values(by='calmar比率')}")
                standard_func_df = pd.concat(standard_func_df, axis=0, join='outer')
                standard_func_mean_df = standard_func_df.groupby('signal_func')[columns].mean()
                logger.info(f"全品种相对统计指标:\n {standard_func_mean_df.sort_values(by='calmar比率')}")
                # ori_func_std_df = ori_func_df.groupby('signal_func')[columns].std()
                # ori_stability_series = (ori_func_mean_df / ori_func_std_df).mean()
                # logger.info(f"统计指标稳定性:\n {ori_stability_series.sort_values()}")

if __name__ == "__main__":
    # ==================== TEST_SIGNALS 信号池配置（直接引用参数定义，可 {**a, **b} 合并） ====================
    # # 当前为试验态：long/short 仅用 部分 池
    # test_signal_name = "rvi_hist_higher_threshold"
    # test_signals = {
    #     "long": {test_signal_name: _kdj_long_hist_0[test_signal_name]},
    #     "short": {test_signal_name: _kdj_long_hist_0[test_signal_name]},
    # }
    # test_signals = {  # cci, kdj, rsi
    #     "long": {**all_params_filter_rsi_long},
    #     "short": {**all_params_filter_rsi_short},
    # }
    # 全量版（原默认）：
    test_signals = {
        "long": {
            **get_all_params_cci_long(),  # get_all_params_cci_long(), _cci_long_ma_0
            **get_all_params_kdj_long(),  # get_all_params_kdj_long(), _kdj_long_ma_0
            **get_all_params_rsi_long()  # get_all_params_rsi_long(), _rsi_long_ma_0
        },
        "short": {
            **get_all_params_cci_short(),  # get_all_params_cci_short(), _cci_short_ma_0
            **get_all_params_kdj_short(),  # get_all_params_kdj_short(), _kdj_short_ma_0
            **get_all_params_rsi_short()  # get_all_params_rsi_short(), _rsi_short_ma_0
        },
    }

    # 筛选配置字典
    filter_config = {
        # 基础配置
        "save_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块-new-jason-trailing_stop_profit",
        "use_multiprocessing": True,
        "mp_num_workers": 22,

        # 数据配置
        "code_ids": ["GCmain", "SImain", "CLmain", "HGmain",
                     "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                     "ESmain", "NQmain"][:],  # "HSImain", "HTImain",
        "frequencys": ["15min"],  # [ "30min","15min","5min", "60min"][:1],

        # # # 信号配置
        # "signal_type": "filters",
        # "entry_filters": [],
        # "entry_signals": ["is_true_signal"],  # is_true_signal
        # "exit_signals": ["is_true_signal"],  # is_true_signal
        # "exit_positions": [],

        # 信号配置
        "signal_type": "entries",
        "entry_filters": ["is_true_signal"],  # "is_true_signal"on_time_close
        "entry_signals": [],
        "exit_signals": ["is_false_signal"],  # is_false_signal
        "exit_positions": ["trailing_stop_profit"],  # ,"trailing_stop" "trailing_stop^100^5^False": False: 更新止损点, True: 忽略新开仓
        "all_params_exit_positions": all_params_trailing_stop_profit,

        # TEST_SIGNALS 信号池：{方向: 参数源}（直接引用上方 test_signals）
        "test_signals": test_signals,

        # 时间配置
        "test_start": datetime(2026, 5, 1),
        "test_end": datetime(2026, 9, 30),
        "buffer_days": 10,

        # 频率特定配置
        "frequency_configs": {
            "5min": {
                "roll_months": 3,
                "step_months": 1,
                "time_list": [("2026-05-01", "2026-09-30")],
                "resample_rule": "",  # "1MS"
                "constraint_config": [  # 强约束配置
                    {"name": "calmar比率", "threshold": 1, "direction": 1},
                    {"name": "最大回撤%", "threshold": 20, "direction": -1},
                    {"name": "交易次数", "threshold": 3 * 10 * 1.5, "direction": 1},
                    {"name": "交易成本占比%", "threshold": 30, "direction": -1},
                ]
            },
            "15min": {
                "roll_months": 5,
                "step_months": 1,
                "time_list": [("2026-05-01", "2026-09-30")],
                "resample_rule": "1MS",  #
                "constraint_config": [  # 强约束配置
                    {"name": "calmar比率", "threshold": 1.5, "direction": 1},
                    {"name": "最大回撤%", "threshold": 15, "direction": -1},
                    {"name": "交易次数", "threshold": 18, "direction": 1},
                    {"name": "交易成本占比%", "threshold": 20, "direction": -1},
                ]
            },
            "30min": {
                "roll_months": 7,
                "step_months": 1,
                "time_list": [("2026-03-01", "2026-09-30")],
                "resample_rule": "",  # "1MS"
                "per_trade_times": 3,
                "constraint_config": [  # 强约束配置
                    {"name": "calmar比率", "threshold": 1, "direction": 1},
                    # {"name": "sortino比率", "threshold": 1, "direction": 1},
                    {"name": "最大回撤%", "threshold": 20, "direction": -1},
                    {"name": "交易次数", "threshold": 7 * 3, "direction": 1},  # 'roll_months' * 'per_trade_times' * 1.5
                    {"name": "交易成本占比%", "threshold": 30, "direction": -1},
                ]
            },
            "60min": {
                "roll_months": 6,
                "step_months": 1,
                "time_list": [("2026-02-01", "2026-08-01")],
                "resample_rule": "",  # "1MS"
                "per_trade_times": 1,
                "constraint_config": [  # 强约束配置
                    {"name": "calmar比率", "threshold": 1, "direction": 1},
                    # {"name": "sortino比率", "threshold": 1, "direction": 1},
                    {"name": "最大回撤%", "threshold": 20, "direction": -1},
                    {"name": "交易次数", "threshold": 6 * 1 * 1.5, "direction": 1},  # 'roll_months' * 'per_trade_times' * 1.5
                    {"name": "交易成本占比%", "threshold": 30, "direction": -1},
                ]
            }
        },

        # 回测配置
        "backtest_config": {
            "fees": 0.0005,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值计算模式："d":单利, "f":复利, "b":基差单利
        },

        # 打分权重配置
        "score_config": {
            "sortino比率": 1 / 6,
            "calmar比率": 1 / 6,
            "分段胜率%": 1 / 3,
            "最大回撤修复天数": -1 / 3,
        },

        # 聚类配置
        "cluster_config": {
            "n_clusters": 5,  # 分组数
            "max_clusters": 5,  # 根据打分筛选组数
            "n_per_cluster": 1,  # 每组保留策略数量
            "col_clusters": ["交易次数", "均持天数", "交易胜率%", "ln盈亏比", ],  # 分组依据  # "resample+累计收益率%"
        },

        # 参数验证配置
        "upper_warning": 10000,
        "lower_warning": 300,
    }

    run_main_evaluate_signals(filter_config)

    # 筛选配置字典
    # filter_config = {
    #     # 基础配置
    #     "save_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块-new-s",
    #     "use_multiprocessing": True,
    #     "mp_num_workers": 20,
    #
    #     # 数据配置
    #     "code_ids": ["GCmain", "SImain", "CLmain", "HGmain",
    #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
    #                  "ESmain", "NQmain"][:],#"HSImain", "HTImain",
    #     "frequencys": [ "30min","5min","15min", "60min"][:1],
    #
    #     # # 信号配置
    #     "signal_type": "filters",
    #     "entry_filters": [],
    #     "entry_signals": ["is_true_signal"],  # is_true_signal
    #     "exit_signals": ["is_true_signal"],  # is_true_signal
    #     "exit_positions": [],
    #
    #     # # 信号配置
    #     # "signal_type": "entries",
    #     # "entry_filters": ["is_true_signal"],  # "is_true_signal"on_time_close
    #     # "entry_signals": [],
    #     # "exit_signals": ["is_false_signal"],  # is_false_signal
    #     # "exit_positions": ["trailing_stop"],  # "trailing_stop^100^5^False": False: 更新止损点, True: 忽略新开仓
    #
    #     # TEST_SIGNALS 信号池：{方向: 参数源}（直接引用上方 test_signals）
    #     "test_signals": test_signals,
    #
    #     # 时间配置
    #     "test_start": datetime(2026, 7, 1),
    #     "test_end": datetime(2026, 9, 15),
    #     "buffer_days": 10,
    #
    #     # 频率特定配置
    #     "frequency_configs": {
    #         "5min": {
    #             "roll_months": 3,
    #             "step_months": 1,
    #             "time_list": [("2026-07-01", "2026-09-15")],
    #             "resample_rule": "",  # "1MS"
    #             "per_trade_times":12,
    #             "constraint_config": [  # 强约束配置
    #                 {"name": "calmar比率", "threshold": 1, "direction": 1},
    #                 {"name": "最大回撤%", "threshold": 20, "direction": -1},
    #                 {"name": "交易次数", "threshold": 3 * 10 * 1.5, "direction": 1},
    #                 {"name": "交易成本占比%", "threshold": 30, "direction": -1},
    #             ]
    #         }, "15min": {
    #             "roll_months": 3,
    #             "step_months": 1,
    #             "time_list": [("2026-07-01", "2026-09-15")],
    #             "resample_rule": "",  # "1MS"
    #             "per_trade_times": 4,
    #             "constraint_config": [  # 强约束配置
    #                 {"name": "calmar比率", "threshold": 1, "direction": 1},
    #                 {"name": "最大回撤%", "threshold": 20, "direction": -1},
    #                 {"name": "交易次数", "threshold": 3 * 4 * 1.5, "direction": 1},
    #                 {"name": "交易成本占比%", "threshold": 30, "direction": -1},
    #             ]
    #         },
    #         "30min": {
    #             "roll_months": 5,
    #             "step_months": 1,
    #             "time_list": [("2026-03-01", "2026-08-01")],
    #             "resample_rule": "",  # "1MS"
    #             "per_trade_times": 2,
    #             "constraint_config": [  # 强约束配置
    #                 {"name": "calmar比率", "threshold": 1, "direction": 1},
    #                 # {"name": "sortino比率", "threshold": 1, "direction": 1},
    #                 {"name": "最大回撤%", "threshold": 20, "direction": -1},
    #                 {"name": "交易次数", "threshold": 5 * 2 * 1.5, "direction": 1},  # 'roll_months' * 'per_trade_times' * 1.5
    #                 {"name": "交易成本占比%", "threshold": 30, "direction": -1},
    #             ]
    #         },
    #         "60min": {
    #             "roll_months": 6,
    #             "step_months": 1,
    #             "time_list": [("2026-02-01", "2026-08-01")],
    #             "resample_rule": "",  # "1MS"
    #             "per_trade_times": 1,
    #             "constraint_config": [  # 强约束配置
    #                 {"name": "calmar比率", "threshold": 1, "direction": 1},
    #                 # {"name": "sortino比率", "threshold": 1, "direction": 1},
    #                 {"name": "最大回撤%", "threshold": 20, "direction": -1},
    #                 {"name": "交易次数", "threshold": 6 * 1 * 1.5, "direction": 1},  # 'roll_months' * 'per_trade_times' * 1.5
    #                 {"name": "交易成本占比%", "threshold": 30, "direction": -1},
    #             ]
    #         }
    #     },
    #
    #     # 回测配置
    #     "backtest_config": {
    #         "fees": 0.0005,  # 单边交易成本
    #         "rf": 0.00,  # 无风险利率
    #         "jz_mode": "d",  # 净值计算模式："d":单利, "f":复利, "b":基差单利
    #     },
    #
    #     # 打分权重配置
    #     "score_config": {
    #         "sortino比率": 1/6,
    #         "calmar比率": 1/6,
    #         "分段胜率%": 1/3,
    #         "最大回撤修复天数": -1/3,
    #     },
    #
    #     # 聚类配置
    #     "cluster_config": {
    #         "n_clusters": 5,  # 分组数
    #         "max_clusters": 5,  # 根据打分筛选组数
    #         "n_per_cluster": 1,  # 每组保留策略数量
    #         "col_clusters": ["交易次数", "均持天数", "交易胜率%", "ln盈亏比", ],  # 分组依据  # "resample+累计收益率%"
    #     },
    #
    #     # 参数验证配置
    #     "upper_warning": 10000,
    #     "lower_warning": 300,
    # }
    #
    # run_main_evaluate_signals(filter_config)

    # # 研究作图
    # run_main_plot(filter_config)
