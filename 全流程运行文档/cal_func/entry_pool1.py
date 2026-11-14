
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
import itertools
from datetime import datetime
from importlib import import_module

import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
matplotlib.use('Agg')

from loguru import logger

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")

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
        result = pipeline(data, func1, func2, func3)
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
    if len(args) >= func.__code__.co_argcount:
        return func(*args)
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
            param1=10,
            param2=20.5,
            param3="value"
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
def get_plot(
    datetime_arr: np.ndarray,
    price_arr: np.ndarray,
    indicator_arr: np.ndarray,
    interval: int = 100
):

    count = len(price_arr)
    x = np.arange(count)
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax1)
    ax1.plot(x, price_arr, 'b-', alpha=0.6, linewidth=1, label='Price')
    ax1.scatter(x, price_arr, color='blue', s=10, alpha=0.3, zorder=1)
    ax2.plot(x, indicator_arr, 'r-', alpha=0.6, linewidth=1, label='Indicator')
    ax1.set_title("Indicator", fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price')
    ax1.set_xticks(x[::interval])
    ax1.set_xticklabels(datetime_arr.astype('datetime64[m]')[::interval], rotation=60)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax2.set_ylabel('Indicator')
    ax2.set_xticks(x[::interval])
    ax2.set_xticklabels(datetime_arr.astype('datetime64[m]')[::interval], rotation=60)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    # 保存图表而不是显示（适用于多进程环境）
    output_dir = os.path.join(os.path.dirname(__file__), 'plots')
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, f'indicator_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.close()
    logger.info(f"图表已保存: {plot_path}")


# 指标池
if True:
    def ffill_numpy(arr: np.ndarray, limit: int = None) -> np.ndarray:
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
            else:
                return ValueError(f"Unsupported MA_Type: {MA_Type}")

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
                return np.full(n, np.nan, dtype=np.float64)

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
            MA_Type: str = "EMA"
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
            atr =  talib.ATR(high, low, close, timeperiod=atr_timeperiod)  # ATR(high, low, close, timeperiod=atr_timeperiod)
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
            MA_Type: str = "EMA"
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
                window_high = high[i - period : i + 1]
                window_low = low[i - period : i + 1]

                max_idx = np.argmax(window_high)          # 窗口内最高价的索引
                min_idx = np.argmin(window_low)           # 窗口内最低价的索引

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
            rsv = 100 * (close - l_min) / (h_max - l_min)   # Williams %R = rsv - 100
            slowk = MA(rsv, slowk_period, "EMA")
            slowd = MA(slowk, slowd_period, "EMA")

            return slowk, slowd

        def SMI(
            high: np.ndarray,
            low: np.ndarray,
            close: np.ndarray,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 3,
            MA_Type: str = "EMA"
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
            firstperiod: int,
            secondperiod: int,
            MA_Type: str = "EMA"
        ) -> tuple[np.ndarray, np.ndarray]:
            ""
            n = len(close)
            if n < firstperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            co_diff = MA(close-open, firstperiod, MA_Type)
            hl_diff = MA(high-low, firstperiod, MA_Type)
            mask = hl_diff > 1e-11
            rvi = np.zeros_like(co_diff, dtype=np.float64)
            rvi[mask] = 100 * co_diff[mask] / hl_diff[mask]
            signal_line = MA(rvi, secondperiod, MA_Type)
            return rvi, signal_line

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
            direction = np.zeros(n, dtype=np.int8)     # 1=多头，-1=空头
            # 初始值（默认从多头开始）
            start = timeperiod - 1
            direction[start] = 1
            supertrend[start] = lower_band[start]
            # 后续值
            for i in range(timeperiod, n):
                if direction[i-1] == 1:                # 上一个 bar 是多头
                    final_lower = max(lower_band[i], supertrend[i-1])
                    if close[i] <= final_lower:        # 反转为空头
                        direction[i] = -1
                        supertrend[i] = upper_band[i]
                    else:                              # 保持多头
                        direction[i] = 1
                        supertrend[i] = final_lower
                else:                                  # 上一个 bar 是空头
                    final_upper = min(upper_band[i], supertrend[i-1])
                    if close[i] >= final_upper:        # 反转为多头
                        direction[i] = 1
                        supertrend[i] = lower_band[i]
                    else:                              # 保持空头
                        direction[i] = -1
                        supertrend[i] = final_upper
            return supertrend, direction

        def RMS(
            close: np.ndarray,
            timeperiod: int,
            MA_Type: str = "EMA"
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
            MA_Type: str = "EMA"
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
            delta_n = np.diff(close, n=timeperiod, prepend=[np.nan]*timeperiod)
            # VAR(T) 的平方根
            volatility_t = np.sqrt(delta_n ** 2 / timeperiod)
            # Convexity = STD(T) / STD(1)
            mask = delta_rms > 1e-11
            convexity = np.zeros_like(volatility_t, dtype=np.float64)
            convexity[mask] = volatility_t[mask] / delta_rms[mask]

            return convexity

        def Ma_Atr_Direction(
            high: np.ndarray,
            low: np.ndarray,
            close: np.ndarray,
            ema_timeperiod: int = 140,
            atr_timeperiod: int = 70,
            threshold: float = 1.5
        ) -> np.ndarray:
            "自定义看涨跌指标"
            n = len(close)
            if n < ema_timeperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr

            price_ma = talib.EMA(close, ema_timeperiod)
            bias = close - price_ma
            atr = talib.ATR(high, low, close, timeperiod=atr_timeperiod)
            mask = atr > 1e-11
            bias_standard = np.zeros_like(bias, dtype=np.float64)
            bias_standard[mask] = np.abs(bias[mask]) / atr[mask]
            bias_timeperiod = max(2, round(ema_timeperiod / 20))   # 大概取 13 ~ 21
            bias_standard_ma = talib.EMA(bias_standard, bias_timeperiod)

            long_cond  = (bias_standard_ma > threshold) & (bias_standard > bias_standard_ma) & (close > price_ma)
            short_cond = (bias_standard_ma > threshold) & (bias_standard > bias_standard_ma) & (close < price_ma)
            direction = np.zeros(len(close), dtype=np.int8)  # 1=多头, -1=空头, 0=无信号
            direction[long_cond]  = 1
            direction[short_cond] = -1
            direction = np.where(direction != 0, direction, np.nan)    # 把 0 转为 nan
            direction = pd.Series(direction).ffill().fillna(0).values  # 向前填充，最后转为 numpy 数组
            return direction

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

if True:
    import numpy as np
    from typing import List
    import talib
    from numba import njit


    @njit
    def exit_signal_numba(
            ignore_new_entry: bool,
            direction_long: bool,
            close_array: np.ndarray,
            entry_signal_shift: np.ndarray,
            fb_array: np.ndarray,
            sl_price_array: np.ndarray,
            tp_price_array: np.ndarray,
            ts_price_array: np.ndarray,
            exit_signal_array: np.ndarray
    ) -> np.ndarray:
        """
        close_array: 一维 float64
        entry_signal_shift: 一维 bool
        fb_array: 一维 int64
        sl_price_array: 二维 float64, shape=(len_array, len_sl)
        tp_price_array: 二维 float64, shape=(len_array, len_tp)
        ts_price_array: 二维 float64, shape=(len_array, len_ts)
        exit_signal_array: 一维 bool
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(close_array)
        len_ts = ts_price_array.shape[1]
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        in_position = False  # 当前持仓
        entry_idx = -1  # 入场时的 bar 序号
        current_ts_price = np.zeros(len_ts, dtype=np.float64)

        for i in range(len_array):
            exited = False

            # ==================== 1. 执行上个 bar 入场 ====================
            condition1 = ignore_new_entry and not in_position  # 只在无持仓时才更新出场条件
            condition2 = not ignore_new_entry  # 不论是否持仓，都会根据新的入场信号更新出场条件
            if entry_signal_shift[i] and (condition1 or condition2):
                in_position = True
                entry_idx = i
                for j in range(len_ts):
                    current_ts_price[j] = ts_price_array[i, j]

            # ==================== 2. 持仓时检查出场 ====================
            current_close = close_array[i]
            if in_position:

                # ------------------ 分支：不同出场类型 ------------------
                # 预计算的条件，可直接使用
                if exit_signal_array[i]:  # 当前 bar 满足该条件
                    exited = True

                # 持仓达到固定周期数后出场
                if not exited:
                    for j in range(fb_array.shape[0]):
                        bars_held = i - entry_idx + 1
                        if bars_held >= fb_array[j]:
                            exited = True
                            break

                # 固定百分比止损
                if not exited:
                    for j in range(sl_price_array.shape[1]):
                        current_sl_price = sl_price_array[i, j]
                        if (direction_long and current_close <= current_sl_price) or (not direction_long and current_close >= current_sl_price):
                            exited = True
                            break

                # 固定百分比止盈
                if not exited:
                    for j in range(tp_price_array.shape[1]):
                        current_tp_price = tp_price_array[i, j]
                        if (direction_long and current_close >= current_tp_price) or (not direction_long and current_close <= current_tp_price):
                            exited = True
                            break

                # 移动止损，基于 ATR
                if not exited:
                    for j in range(len_ts):
                        temp_ts_price = ts_price_array[i, j]
                        if direction_long:  # 多头移动止损
                            current_ts_price[j] = max(temp_ts_price, current_ts_price[j])
                            if current_close <= current_ts_price[j]:
                                exited = True
                                break
                        else:  # 空头移动止损
                            current_ts_price[j] = min(temp_ts_price, current_ts_price[j])
                            if current_close >= current_ts_price[j]:
                                exited = True
                                break

                if exited:
                    in_position = False
                    exit_signals[i] = True

        return exit_signals


    def compute_exit_signals(
            open_arr: np.ndarray,
            high_arr: np.ndarray,
            low_arr: np.ndarray,
            close_arr: np.ndarray,
            ignore_new_entry: bool,
            direction_long: bool,
            entry_signal_arr: np.ndarray,
            exit_signal_str: List[str],
            exit_signal_arr: np.ndarray
    ) -> np.ndarray:
        """
        计算出场信号

        参数说明：
            open_arr:
            high_arr:
            low_arr:
            close_arr:
            process_orders_on_close: 使用当前 K 线收盘价执行交易，否则使用下一个 K 线的开盘价
            ignore_new_entry: 当存在持仓时，是否根据新开仓条件更新出场条件
            direction_long: 是否做多
            entry_signal_arr: 入场信号（包含过滤） bool 一维数组，True是入场点，False是非入场点（index与market_df一致）
            exit_signal_str: 内置规则列表，例如 ["fixed_bars^10", "stop_loss^0.02", "trailing_stop^21^2.5"]
            exit_signal_arr: 一维数组，预计算的出场信号条件组成的数组

        返回：exit_signals，满足任一出场条件时为 True，否则为 False
        """
        # 预先计算所需数据，并转换为 np.ndarray 用于 numba 加速
        entry_signal_shift = np.concatenate(([False], entry_signal_arr[:-1]))

        fb_array = []
        sl_price_array = []
        tp_price_array = []
        ts_price_array = []
        if False:
            price = close_arr if process_orders_on_close == True else np.concatenate([open_arr[1:], [close_arr[-1]]])
        else:
            price = close_arr
        for name in exit_signal_str:
            func_name, *func_params = name.split("^")
            if func_name == "fixed_bars":
                fixed_bars = int(func_params[0]) if func_params else 5  # 默认持仓 5 个 bar
                fb_array.append(fixed_bars)
            elif func_name == "stop_loss":
                sl_pct = float(func_params[0]) if func_params else 0.02  # 默认止损 2%
                sl_price = price * (1 - sl_pct) if direction_long else price * (1 + sl_pct)
                sl_price_array.append(sl_price)
            elif func_name == "take_profit":
                tp_pct = float(func_params[0]) if func_params else 0.05  # 默认止盈 5%
                tp_price = price * (1 + tp_pct) if direction_long else price * (1 - tp_pct)
                tp_price_array.append(tp_price)
            elif func_name == "trailing_stop":
                atr_length = int(func_params[0]) if len(func_params) > 0 else 21  # 默认 ATR 长度为 21
                atr_mult = float(func_params[1]) if len(func_params) > 1 else 2.0  # 默认 ATR 乘数为 2.0
                atr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=atr_length)
                # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致 numba 加速失败
                if direction_long:
                    ts_price = np.where(np.isnan(atr), price * 0.001, price - atr * atr_mult)
                else:
                    ts_price = np.where(np.isnan(atr), price * 1000, price + atr * atr_mult)
                ts_price_array.append(ts_price)
            else:
                raise ValueError("不支持的 exit_signal_str 类型")
        fb_array = np.array(fb_array).astype(np.int64) if fb_array else np.empty(0, dtype=np.int64)
        sl_price_array = np.stack(sl_price_array, axis=1).astype(np.float64) if sl_price_array else np.empty((len(close_arr), 0), dtype=np.float64)
        tp_price_array = np.stack(tp_price_array, axis=1).astype(np.float64) if tp_price_array else np.empty((len(close_arr), 0), dtype=np.float64)
        ts_price_array = np.stack(ts_price_array, axis=1).astype(np.float64) if ts_price_array else np.empty((len(close_arr), 0), dtype=np.float64)

        exit_signals = exit_signal_numba(
            ignore_new_entry=ignore_new_entry,
            direction_long=direction_long,
            close_array=close_arr,
            entry_signal_shift=entry_signal_shift,
            fb_array=fb_array,
            sl_price_array=sl_price_array,
            tp_price_array=tp_price_array,
            ts_price_array=ts_price_array,
            exit_signal_array=exit_signal_arr
        )

        return exit_signals

# func_tool
if True:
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
    def is_false_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([False] * len(market_df))

    def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))

    def no_filter(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))

# new
if True:

    multi_entry_dict_long = {}
    multi_entry_dict_short = {}

    def multi_diy_func_yz_base0(df, N1=1, N2=5,T3='cci',aim_corr_col='close'):
        mlist = [int(k) for k in [20,34,54,70,90,110]]
        cal_func = T3
        df = df.copy()

        if 'close' not in df.columns:
            raise ValueError("DataFrame must contain 'close' column")
        if 'low' not in df.columns:
            df['low'] = df['close'].rolling(3).min()
        if 'high' not in df.columns:
            df['high'] = df['close'].rolling(3).max()

        all_list = pd.DataFrame(index=df.index)
        corr_col = []
        yz_col = []

        for m0 in mlist:
            corr_col.append(f'{m0}_corr')
            yz_col.append(f'{m0}')
            if cal_func == 'cci':
                yz00 = talib.CCI(df['high'], df['low'], df['close'], m0)
            elif cal_func == 'rsi':
                yz00 = talib.RSI(df['close'], m0)-50
            elif cal_func == 'ma':
                yz0 = talib.MA(df['close'], m0)
                yz00 = talib.MOM(yz0, int(m0))
            elif cal_func == 'ema':
                yz0 = talib.EMA(df['close'], m0)
                yz00 = talib.MOM(yz0, int(m0))
            elif cal_func == 'mom':
                yz00 = talib.MOM(df['close'], m0)
            elif cal_func == 'cmo':
                yz00 = talib.CMO(df['close'], m0)
            elif cal_func == 'aroon':
                yz00 = talib.AROONOSC(df['low'],df['high'] ,m0)
            elif cal_func == 'macd':
                yz00, _, _ = talib.MACD(df['close'], m0, int(m0 * 1.5), 10)
            elif cal_func == 'macds':
                _, yz00, _ = talib.MACD(df['close'], m0, int(m0 * 1.5), 10)
            elif cal_func == 'macdh':
                 _, _,yz00 = talib.MACD(df['close'], m0, int(m0 * 1.5), 10)

            elif cal_func == 'STOCHRSI':
                ma1, _ = talib.STOCHRSI(df['close'], m0, 3, 5)
                yz00 = ma1 - 50
            elif cal_func == 'STOCHRSI_s':
                _, ma1 = talib.STOCHRSI(df['close'], m0, 3, 5)
                yz00 = ma1 - 50
            elif cal_func == 'STOCHCCI':
                yz00 = talib.CCI(df['high'], df['low'], df['close'], m0)
                ma1, _ = talib.STOCHRSI(yz00, m0, 5, 7)
                yz00 = ma1 - 50
            elif cal_func == 'STOCHCCI_s':
                yz00 = talib.CCI(df['high'], df['low'], df['close'], m0)
                _,ma1, = talib.STOCHRSI(yz00, m0, 5, 7)
                yz00 = ma1 - 50
            else:
                yz00 = cal_func(df, m0)

            all_list[f'{m0}'] = yz00
            all_list[f'{m0}_corr'] = talib.CORREL(yz00, df[aim_corr_col].diff(m0),m0)

        def select_value(x):
            if x.hasnans:
                return np.nan

            vals = x.values.astype(float)
            sorted_pos = np.argsort(vals)  # 升序
            pos = sorted_pos[N1]

            return all_list.loc[x.name, yz_col[pos]]

        all_list['yz'] = all_list[corr_col].apply(axis=1, func=select_value)

        return all_list['yz']

    multi_entry_dict_long['multi_diy_func_yz_long'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]} #
    def multi_diy_func_yz_long(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        return crossover(df['yz'],0)

    multi_entry_dict_long['multi_diy_func_yz_long_q'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_long_q(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yz_q'] = df['yz'].rolling(window=150).quantile(0.4)
        return crossover(df['yz'] ,df['yz_q'])

    multi_entry_dict_long['multi_diy_func_yz_long_pro'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_long_pro(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], 10)
        return crossover(df['yzma'] ,0)

    multi_entry_dict_long['multi_diy_func_yz_long_pro2'] ={'N1': [0, 6, 1],'N2': [20,61,20],'N3': [80,201,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_long_pro2(df, N1=1, N2=5,N3=150,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], int(N3))
        return crossover(df['yz'] ,df['yzma'])


    multi_entry_dict_long['multi_diy_func_yz_long_pro3'] ={'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_long_pro3(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], 200)
        df['yzstd'] = talib.STDDEV(df['yz'], 200)
        df['yz'] = (df['yz']-df['yzma'])/df['yzstd']
        return crossover(df['yz'] , 0)


    multi_entry_dict_short['multi_diy_func_yz_short'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]} #
    def multi_diy_func_yz_short(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')

        return crossunder(df['yz'] , 0)

    multi_entry_dict_short['multi_diy_func_yz_short_q'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_short_q(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yz_q'] = df['yz'].rolling(window=150).quantile(0.6)
        return crossunder(df['yz'] ,df['yz_q'])

    multi_entry_dict_short['multi_diy_func_yz_short_pro'] = {'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_short_pro(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], 10)
        return crossunder(df['yzma'] ,0)

    multi_entry_dict_short['multi_diy_func_yz_short_pro2'] ={'N1': [0, 6, 1],'N2': [20,61,20],'N3': [80,201,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_short_pro2(df, N1=1, N2=5,N3=150,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], int(N3))
        return crossunder(df['yz'] , df['yzma'] )

    multi_entry_dict_short['multi_diy_func_yz_short_pro3'] ={'N1': [0, 6, 1],'N2': [20,61,20], "T3": ["rsi","cmo","cci","macd","macds","macdh","ma","ema","mom",'aroon','STOCHRSI','STOCHRSI_s',"STOCHCCI","STOCHCCI_s"]}
    def multi_diy_func_yz_short_pro3(df, N1=1, N2=5,T3='cci'):
        df['yz'] = multi_diy_func_yz_base0(df, N1, N2, T3, aim_corr_col='close')
        df['yzma'] = talib.MA(df['yz'], 200)
        df['yzstd'] = talib.STDDEV(df['yz'], 200)
        df['yz'] = (df['yz']-df['yzma'])/df['yzstd']
        return crossunder(df['yz'] , 0)





    # 多头趋势入场
    all_params_long_signal = {}
    if True:
        # 突破
        if True:


            all_params_long_signal['high_tp'] = {'N1': [10, 150, 5]}


            def high_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                max0 = talib.MAX(price, timeperiod=N1).shift(1)
                return crossover(price, max0)


            all_params_long_signal['min_dn_tp'] = {'N1': [10, 150, 5]}


            def min_dn_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                min0 = talib.MIN(price, timeperiod=N1).shift(1)
                return crossover(price, min0) & (talib.MOM(min0, N1) >= 0)


            all_params_long_signal['min_dn_tp'] = {'N1': [10, 150, 5]}


            def min_dn_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                min0 = talib.MIN(price, timeperiod=N1).shift(1)
                return crossover(price, min0) & (talib.MOM(min0, N1) >= 0)


            all_params_long_signal['cci_tp'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                return crossover(cci0, cci0_ma)


            all_params_long_signal['cci_tp_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp_pro(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                cci0 = cci0 + cci0.diff(N2)
                return crossover(cci0, cci0_ma)


            all_params_long_signal['rsi_tp_bzh_l_base'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [-0.5, 0.6, 0.1]}


            def rsi_tp_bzh_l_base(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)

                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)

                return crossover(yz0_bzh, N3)


            all_params_long_signal['rsi_tp_bzh_l_base2'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [3, 10, 2]}


            def rsi_tp_bzh_l_base2(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)
                me = talib.SMA(yz0_bzh, N2)
                up = talib.MAX(yz0_bzh, N2).shift(1)
                dn = talib.MIN(yz0_bzh, N2).shift(1)

                return crossover(yz0_bzh, me) | (crossover(yz0_bzh, up) & (talib.MOM(me, N3) > 0)) | (crossover(yz0_bzh, dn) & (talib.MOM(me, N3) > 0))


            all_params_long_signal['rsi_tp_bzh_l_base3'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [3, 10, 2]}


            def rsi_tp_bzh_l_base3(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)
                me = talib.SMA(yz0_bzh, N2)
                up = yz0_bzh.rolling(N2).quantile(0.8)
                dn = yz0_bzh.rolling(N2).quantile(0.2)

                return crossover(yz0_bzh, me) | (crossover(yz0_bzh, up) & (talib.MOM(me, N3) > 0)) | (crossover(yz0_bzh, dn) & (talib.MOM(me, N3) > 0))


            all_params_long_signal['rsi_tp_l_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def rsi_tp_l_pro(market_df, N1, N2) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_ma = talib.SMA(yz0, N1)
                yz0 = yz0 + yz0_ma.diff(N2)
                return crossover(yz0, 50)


            all_params_long_signal['rsi_tp_l_pro2'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2], 'N3': [3, 10, 2], "con": ["N1", "N2", "<"]}


            def rsi_tp_l_pro2(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz1 = talib.RSI(market_df['close'], timeperiod=N2)

                yz0ma = talib.SMA(market_df['close'], timeperiod=N1)
                yz1ma = talib.SMA(market_df['close'], timeperiod=N2)

                con1 = yz0.diff(N3) > 0
                con2 = yz1.diff(N3) > 0

                return crossover(yz0, yz1) & (yz0ma > yz1ma) & (con1 | con2)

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


            all_params_long_signal['rsi_tp_trend_l_1'] = {'N1': [10, 150, 5], 'N2': [-10, 11, 2], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_l_1(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 > yz0_ma
                con2 = yz0 > N2 + 50

                yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & (con1 & con2)


            all_params_long_signal['rsi_tp_trend_l_2'] = {'N1': [10, 150, 5], 'N2': [100, 301, 50], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_l_2(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_q_max = yz0.rolling(N2).quantile(0.95)
                con0 = (talib.MAX(yz0, N1) > yz0_q_max).astype(int) > 0

                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 > yz0_ma
                con2 = yz0 > 50

                yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & (con1 & con2) & con0


            all_params_long_signal['rsi_tp_trend_l_3'] = {'N1': [10, 150, 5], 'N2': [100, 301, 50], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_l_3(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_q_max = yz0.rolling(N2).quantile(0.95)
                con0 = (talib.MAX(yz0, N1) < yz0_q_max).astype(int) > 0
                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 > yz0_ma
                con2 = yz0 > N2
                yz_trend = talib.SUM((yz0.diff(N3) > 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & (con1 & con2) & con0

    # 空头趋势入场
    all_params_short_signal = {}
    if True:
        # 突破
        if True:
            all_params_short_signal['low_tp'] = {'N1': [10, 150, 5]}


            def low_tp(market_df, N1) -> np.ndarray:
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


            all_params_short_signal['rsi_tp_bzh_s_base'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [-0.5, 0.6, 0.1]}


            def rsi_tp_bzh_s_base(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)

                return crossunder(yz0_bzh, N3)


            all_params_short_signal['rsi_tp_bzh_s_base2'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [3, 10, 2]}


            def rsi_tp_bzh_s_base2(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)
                me = talib.SMA(yz0_bzh, N2)
                up = talib.MAX(yz0_bzh, N2).shift(1)
                dn = talib.MIN(yz0_bzh, N2).shift(1)

                return crossunder(yz0_bzh, me) | (crossunder(yz0_bzh, up) & (talib.MOM(me, N3) < 0)) | (crossunder(yz0_bzh, dn) & (talib.MOM(me, N3) < 0))


            all_params_short_signal['rsi_tp_bzh_s_base3'] = {'N1': [10, 150, 5], 'N2': [100, 320, 10], 'N3': [3, 10, 2]}


            def rsi_tp_bzh_s_base3(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_bzh = (yz0 - talib.SMA(yz0, N2)) / talib.STDDEV(yz0, N2)
                me = talib.SMA(yz0_bzh, N2)
                up = yz0_bzh.rolling(N2).quantile(0.8)
                dn = yz0_bzh.rolling(N2).quantile(0.2)

                return crossunder(yz0_bzh, me) | (crossunder(yz0_bzh, up) & (talib.MOM(me, N3) < 0)) | (crossunder(yz0_bzh, dn) & (talib.MOM(me, N3) < 0))


            all_params_short_signal['rsi_tp_s_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def rsi_tp_s_pro(market_df, N1, N2) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_ma = talib.SMA(yz0, N1)
                yz0 = yz0 + yz0_ma.diff(N2)
                return crossunder(yz0, 50)


            all_params_short_signal['rsi_tp_l_pro2'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2], 'N3': [3, 10, 2], "con": ["N1", "N2", "<"]}


            def rsi_tp_s_pro2(market_df, N1, N2, N3) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz1 = talib.RSI(market_df['close'], timeperiod=N2)

                yz0ma = talib.SMA(market_df['close'], timeperiod=N1)
                yz1ma = talib.SMA(market_df['close'], timeperiod=N2)

                con1 = yz0.diff(N3) < 0
                con2 = yz1.diff(N3) < 0

                return crossunder(yz0, yz1) & (yz0ma < yz1ma) & (con1 | con2)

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

                con = high < high.shift()
                con &= high.shift() < high.shift(N1)
                con &= low < low.shift()
                con &= low.shift() < low.shift(N1)

                return con


            all_params_short_signal['n_dn_con_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_dn_con_pro(market_df, N1, N2) -> np.ndarray:
                price = market_df['close']
                con = price < price.shift(N1)
                con &= price.shift(N1) < price.shift(int(N2))
                return con


            all_params_short_signal['n_dn_con_hl_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_dn_con_hl_pro(market_df, N1, N2) -> np.ndarray:
                high = market_df['high']
                low = market_df['low']
                con = high <= high.shift(N1)
                con &= high.shift(N1) <= high.shift(int(N2))
                con &= low <= low.shift(N1)
                con &= low.shift(N1) <= low.shift(int(N2))
                return con


            all_params_short_signal['n_dn_con_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3], 'con': ("N1", 'N2', "*")}


            def n_dn_con_pro2(market_df, N1, N2, N3) -> np.ndarray:
                price = talib.EMA(market_df['close'], N3)
                con = price < price.shift(N1)
                con &= price.shift(N1) < price.shift(int(N2))
                return con


            all_params_short_signal['n_dn_con_hl_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3], 'con': ("N1", 'N2', "*")}


            def n_dn_con_hl_pro2(market_df, N1, N2, N3) -> np.ndarray:
                high = talib.MAX(market_df['high'], N3)
                low = talib.MIN(market_df['low'], N3)

                con = high <= high.shift(N1)
                con &= high.shift(N1) <= high.shift(int(N2))
                con &= low <= low.shift(N1)
                con &= low.shift(N1) <= low.shift(int(N2))
                return con


            all_params_short_signal['rsi_tp_trend_s_1'] = {'N1': [10, 150, 5], 'N2': [-10, 11, 2], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_s_1(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 < yz0_ma
                con2 = yz0 < N2 + 50

                yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & (con1 & con2)


            all_params_short_signal['rsi_tp_trend_s_2'] = {'N1': [10, 150, 5], 'N2': [100, 301, 50], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_s_2(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_q_max = yz0.rolling(N2).quantile(1 - 0.95)
                con0 = (talib.MIN(yz0, N1) < yz0_q_max).astype(int) > 0

                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 < yz0_ma
                con2 = yz0 < 50

                yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & con1 & con2 & con0


            all_params_short_signal['rsi_tp_trend_s_3'] = {'N1': [10, 150, 5], 'N2': [100, 301, 50], 'N3': [1, 10, 2], 'N4': [5, 9, 2]}


            def rsi_tp_trend_s_3(market_df, N1, N2, N3, N4) -> np.ndarray:
                yz0 = talib.RSI(market_df['close'], timeperiod=N1)
                yz0_q_max = yz0.rolling(N2).quantile(1 - 0.95)
                con0 = (talib.MIN(yz0, N1) < yz0_q_max).astype(int) > 0
                yz0_ma = talib.SMA(yz0, N1)
                con1 = yz0 > yz0_ma
                con2 = yz0 < 50
                yz_trend = talib.SUM((yz0.diff(N3) < 0).astype(int), N4) >= int(N4 * 0.8)

                return yz_trend & (con1 & con2) & con0

# 入场信号池
if True:

    # 多头趋势入场（价）
    if True:
        # 突破
        if True:
            all_params_entry_price_long['high_tp'] = {'N1': [10, 150, 5]}


            def high_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                max0 = talib.MAX(price, timeperiod=N1).shift(1)
                return crossover(price, max0)


            all_params_entry_price_long['high_tp_shift'] = {'N1': [10, 150, 5], 'N2': [10, 50, 5]}


            def high_tp_shift(market_df, N1, N2=20) -> np.ndarray:
                price = market_df['close']
                max0 = talib.MAX(price, timeperiod=N1).shift(N2)
                return crossover(price, max0)


            all_params_entry_price_long['min_dn_tp'] = {'N1': [10, 150, 5]}


            def min_dn_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                min0 = talib.MIN(price, timeperiod=N1).shift(1)
                return crossover(price, min0) & (talib.MOM(min0, N1) >= 0)


            all_params_entry_price_long['cci_tp'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                return crossover(cci0, cci0_ma)


            all_params_entry_price_long['cci_tp_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp_pro(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                cci0 = cci0 + cci0.diff(N2)
                return crossover(cci0, cci0_ma)


            all_params_entry_price_long['min_dn_tp'] = {'N1': [10, 150, 5]}


            def min_dn_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                min0 = talib.MIN(price, timeperiod=N1).shift(1)
                return crossover(price, min0) & (talib.MOM(min0, N1) >= 0)

        # 追随
        if True:
            all_params_entry_price_long['n_up_con'] = {'N1': [2, 4, 1]}


            def n_up_con(market_df, N1) -> np.ndarray:
                price = market_df['close']

                con = price > price.shift()
                con &= price.shift() > price.shift(N1)

                return con


            all_params_entry_price_long['n_up_con_hl'] = {'N1': [2, 4, 1]}


            def n_up_con_hl(market_df, N1) -> np.ndarray:
                high = market_df['high']
                low = market_df['low']

                con = high > high.shift()
                con &= high.shift() > high.shift(N1)
                con &= low > low.shift()
                con &= low.shift() > low.shift(N1)

                return con


            all_params_entry_price_long['n_up_con_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_up_con_pro(market_df, N1, N2) -> np.ndarray:
                price = market_df['close']
                con = price > price.shift(N1)
                con &= price.shift(N1) > price.shift(int(N2))
                return con


            all_params_entry_price_long['n_up_con_hl_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_up_con_hl_pro(market_df, N1, N2) -> np.ndarray:
                high = market_df['high']
                low = market_df['low']
                con = high >= high.shift(N1)
                con &= high.shift(N1) >= high.shift(int(N2))
                con &= low >= low.shift(N1)
                con &= low.shift(N1) >= low.shift(int(N2))
                return con


            all_params_entry_price_long['n_up_con_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3],
                                                       'con': ("N1", 'N2', "*")}


            def n_up_con_pro2(market_df, N1, N2, N3) -> np.ndarray:
                price = talib.EMA(market_df['close'], N3)
                con = price > price.shift(N1)
                con &= price.shift(N1) > price.shift(int(N2))
                return con


            all_params_entry_price_long['n_up_con_hl_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3],
                                                          'con': ("N1", 'N2', "*")}


            def n_up_con_hl_pro2(market_df, N1, N2, N3) -> np.ndarray:
                high = talib.MAX(market_df['high'], N3)
                low = talib.MIN(market_df['low'], N3)

                con = high >= high.shift(N1)
                con &= high.shift(N1) >= high.shift(int(N2))
                con &= low >= low.shift(N1)
                con &= low.shift(N1) >= low.shift(int(N2))
                return con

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

        all_params_entry_price_long['ma_atr_long_signal'] = {'N1': [8, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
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

        all_params_entry_price_long['bb_price_crossover_low'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossover_low(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossover(price, lower_band)

        all_params_entry_price_long['bb_price_crossover_low_2'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossover_low_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossover(price, lower_band) & increase(lower_band, N1)

        all_params_entry_price_long['bb_price_crossover_high'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossover_high(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossover(price, upper_band)

        all_params_entry_price_long['bb_price_crossover_high_2'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossover_high_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossover(price, upper_band) & increase(upper_band, N1)

        all_params_entry_price_long['kc_price_crossover_low'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossover_low(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossover(close, lower_band)

        all_params_entry_price_long['kc_price_crossover_low_2'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossover_low_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossover(close, lower_band) & increase(lower_band, N1)

        all_params_entry_price_long['kc_price_crossover_high'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossover_high(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossover(close, upper_band)

        all_params_entry_price_long['kc_price_crossover_high_2'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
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
        # 突破
        if True:
            all_params_entry_price_short['low_tp'] = {'N1': [10, 150, 5]}


            def low_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                dn = talib.MIN(price, timeperiod=N1).shift(1)
                return crossunder(price, dn)


            all_params_entry_price_short['low_tp_shift'] = {'N1': [10, 150, 5], 'N2': [10, 150, 5]}


            def low_tp_shift(market_df, N1, N2=20) -> np.ndarray:
                price = market_df['close']
                dn = talib.MIN(price, timeperiod=N1).shift(N2)
                return crossunder(price, dn)


            all_params_entry_price_short['max_up_tp'] = {'N1': [10, 150, 5]}


            def max_up_tp(market_df, N1) -> np.ndarray:
                price = market_df['close']
                min0 = talib.MIN(price, timeperiod=N1).shift(1)

                return crossunder(price, min0) & (talib.MOM(min0, N1) <= 0)


            all_params_entry_price_short['cci_tp_s'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp_s(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                return crossunder(cci0, cci0_ma)


            all_params_entry_price_short['cci_tp_s_pro'] = {'N1': [10, 150, 5], 'N2': [2, 20, 2]}


            def cci_tp_s_pro(market_df, N1, N2) -> np.ndarray:
                cci0 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], timeperiod=N1)
                cci0_ma = talib.SMA(cci0.diff(N2), N1)
                cci0 = cci0 + cci0.diff(N2)
                return crossunder(cci0, cci0_ma)

        # 追随
        if True:
            all_params_entry_price_short['n_dn_con'] = {'N1': [2, 4, 1]}


            def n_dn_con(market_df, N1) -> np.ndarray:
                price = market_df['close']

                con = price < price.shift()
                con &= price.shift() < price.shift(N1)

                return con


            all_params_entry_price_short['n_dn_con_hl'] = {'N1': [2, 4, 1]}


            def n_dn_con_hl(market_df, N1) -> np.ndarray:
                high = market_df['high']
                low = market_df['low']

                con = high < high.shift()
                con &= high.shift() < high.shift(N1)
                con &= low < low.shift()
                con &= low.shift() < low.shift(N1)

                return con


            all_params_entry_price_short['n_dn_con_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_dn_con_pro(market_df, N1, N2) -> np.ndarray:
                price = market_df['close']
                con = price < price.shift(N1)
                con &= price.shift(N1) < price.shift(int(N2))
                return con


            all_params_entry_price_short['n_dn_con_hl_pro'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'con': ("N1", 'N2', "*")}


            def n_dn_con_hl_pro(market_df, N1, N2) -> np.ndarray:
                high = market_df['high']
                low = market_df['low']
                con = high <= high.shift(N1)
                con &= high.shift(N1) <= high.shift(int(N2))
                con &= low <= low.shift(N1)
                con &= low.shift(N1) <= low.shift(int(N2))
                return con


            all_params_entry_price_short['n_dn_con_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3], 'con': ("N1", 'N2', "*")}


            def n_dn_con_pro2(market_df, N1, N2, N3) -> np.ndarray:
                price = talib.EMA(market_df['close'], N3)
                con = price < price.shift(N1)
                con &= price.shift(N1) < price.shift(int(N2))
                return con


            all_params_entry_price_short['n_dn_con_hl_pro2'] = {'N1': [1, 10, 2], 'N2': [1.1, 3.1, 0.5], 'N3': [5, 20, 3], 'con': ("N1", 'N2', "*")}


            def n_dn_con_hl_pro2(market_df, N1, N2, N3) -> np.ndarray:
                high = talib.MAX(market_df['high'], N3)
                low = talib.MIN(market_df['low'], N3)

                con = high <= high.shift(N1)
                con &= high.shift(N1) <= high.shift(int(N2))
                con &= low <= low.shift(N1)
                con &= low.shift(N1) <= low.shift(int(N2))
                return con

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

        all_params_entry_price_short['ma_atr_short_signal'] = {'N1': [8, 101, 3], 'N2': [8, 70, 3], 'N3': [1.0, 3.0, 0.3]}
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

        all_params_entry_price_short['bb_price_crossunder_low'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossunder_low(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossunder(price, lower_band)

        all_params_entry_price_short['bb_price_crossunder_low_2'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossunder_low_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossunder(price, lower_band) & decrease(lower_band, N1)

        all_params_entry_price_short['bb_price_crossunder_high'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossunder_high(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossunder(price, upper_band)

        all_params_entry_price_short['bb_price_crossunder_high_2'] = {'N1': [8, 101, 1], 'N2': [1.5, 5, 0.3]}
        def bb_price_crossunder_high_2(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            price = market_df['close'].values
            upper_band, middle_band, lower_band = talib.BBANDS(price, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return crossunder(price, upper_band) & decrease(upper_band, N1)

        all_params_entry_price_short['kc_price_crossunder_low'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossunder_low(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossunder(close, lower_band)

        all_params_entry_price_short['kc_price_crossunder_low_2'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossunder_low_2(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossunder(close, lower_band) & decrease(lower_band, N1)

        all_params_entry_price_short['kc_price_crossunder_high'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
        def kc_price_crossunder_high(market_df: pd.DataFrame, N1: int, N2: int, N3: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            upper_band, middle_band, lower_band = KChannels(high, low, close, N1, N2, N3)
            return crossunder(close, upper_band)

        all_params_entry_price_short['kc_price_crossunder_high_2'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], "con": ('N1', 'N2', '*')}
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


    # 多头趋势入场（量）
    if True:
        all_params_entry_volume_long['obv_crossover_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_crossover_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            obv_ma = MA(obv, N1, T3)
            obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
            return crossover(obv, obv_ma_shift)

        all_params_entry_volume_long['obv_ma_fast_crossover_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_ma_fast_crossover_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            fast_ma = MA(obv, N1, T3)
            slow_ma = MA(obv, N2, T3)
            return crossover(fast_ma, slow_ma)

        all_params_entry_volume_long['vpt_crossover_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_crossover_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            vpt_ma = MA(vpt, N1, T3)
            vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
            return crossover(vpt, vpt_ma_shift)

        all_params_entry_volume_long['vpt_ma_fast_crossover_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_ma_fast_crossover_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            fast_ma = MA(vpt, N1, T3)
            slow_ma = MA(vpt, N2, T3)
            return crossover(fast_ma, slow_ma)

        all_params_entry_volume_long['ad_crossover_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def ad_crossover_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            ad = talib.AD(high, low, close, volume)
            ad_ma = MA(ad, N1, T3)
            ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
            return crossover(ad, ad_ma_shift)

        all_params_entry_volume_long['adosc_crossover0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
        def adosc_crossover0(market_df: pd.DataFrame, N1: int, N2: int):
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
            return crossover(adosc, 0)

        all_params_entry_volume_long['pvi_crossover_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def pvi_crossover_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            pvi = PVI(close, volume)
            pvi_ma = MA(pvi, N1, T3)
            pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
            return crossover(pvi, pvi_ma_shift)

        all_params_entry_volume_long['nvi_crossover_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def nvi_crossover_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            nvi = NVI(close, volume)
            nvi_ma = MA(nvi, N1, T3)
            nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
            return crossover(nvi, nvi_ma_shift)

        all_params_entry_volume_long['pvi_crossover_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def pvi_crossover_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            pvi = PVI(close, volume_ma)
            pvi_ma = MA(pvi, N1, T3)
            return crossover(pvi, pvi_ma)

        all_params_entry_volume_long['nvi_crossover_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def nvi_crossover_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            nvi = NVI(close, volume_ma)
            nvi_ma = MA(nvi, N1, T3)
            return crossover(nvi, nvi_ma)

        all_params_entry_volume_long['mfi_crossover_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def mfi_crossover_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            mfi_ma = MA(mfi, N2, T3)
            return crossover(mfi, mfi_ma)

        all_params_entry_volume_long['price_crossover_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def price_crossover_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
            vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
            return crossover(close, vwap_shift)

        all_params_entry_volume_long['price_crossover_ma_with_high_volume'] = {'N1': [8, 101, 3], 'N2': [0.2, 2.1, 0.2], 'N3': [1.2, 2.1, 0.2], "con": ('N1', 'N2', '*')}
        def price_crossover_ma_with_high_volume(market_df: pd.DataFrame, N1: int = 20, N2: int = 20, N3: float = 1.5) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            close_ma = talib.SMA(close, N1)
            high_volume = volume > talib.SMA(volume, N2) * N3
            return crossover(close, close_ma) & increase(close, N1) & high_volume

        all_params_entry_volume_long['kc_price_crossover_high_with_high_volume'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.3, 0.3], 'N3': [0.2, 1.5, 0.2], 'N4': lambda row: row['N1'], 'N5': [1.2, 2.1, 0.2], "con": ('N1', 'N2', '*')}
        def kc_price_crossover_high_with_high_volume(market_df: pd.DataFrame, N1: int, N2: int, N3: float, N4: int, N5: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
            high_volume = volume > talib.SMA(volume, N4) * N5
            return crossover(close, upper_channel) & high_volume


    # 空头趋势入场（量）
    if True:
        all_params_entry_volume_short['obv_crossunder_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_crossunder_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            obv_ma = MA(obv, N1, T3)
            obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
            return crossunder(obv, obv_ma_shift)

        all_params_entry_volume_short['obv_ma_fast_crossunder_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_ma_fast_crossunder_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            fast_ma = MA(obv, N1, T3)
            slow_ma = MA(obv, N2, T3)
            return crossunder(fast_ma, slow_ma)

        all_params_entry_volume_short['vpt_crossunder_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_crossunder_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            vpt_ma = MA(vpt, N1, T3)
            vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
            return crossunder(vpt, vpt_ma_shift)

        all_params_entry_volume_short['vpt_ma_fast_crossunder_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_ma_fast_crossunder_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            fast_ma = MA(vpt, N1, T3)
            slow_ma = MA(vpt, N2, T3)
            return crossunder(fast_ma, slow_ma)

        all_params_entry_volume_short['ad_crossunder_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def ad_crossunder_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            ad = talib.AD(high, low, close, volume)
            ad_ma = MA(ad, N1, T3)
            ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
            return crossunder(ad, ad_ma_shift)

        all_params_entry_volume_short['adosc_crossunder0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
        def adosc_crossunder0(market_df: pd.DataFrame, N1: int, N2: int):
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
            return crossunder(adosc, 0)

        all_params_entry_volume_short['pvi_crossunder_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def pvi_crossunder_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            pvi = PVI(close, volume)
            pvi_ma = MA(pvi, N1, T3)
            pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
            return crossunder(pvi, pvi_ma_shift)

        all_params_entry_volume_short['nvi_crossunder_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def nvi_crossunder_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            nvi = NVI(close, volume)
            nvi_ma = MA(nvi, N1, T3)
            nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
            return crossunder(nvi, nvi_ma_shift)

        all_params_entry_volume_short['pvi_crossunder_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def pvi_crossunder_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            pvi = PVI(close, volume_ma)
            pvi_ma = MA(pvi, N1, T3)
            return crossunder(pvi, pvi_ma)

        all_params_entry_volume_short['nvi_crossunder_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def nvi_crossunder_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            nvi = NVI(close, volume_ma)
            nvi_ma = MA(nvi, N1, T3)
            return crossunder(nvi, nvi_ma)

        all_params_entry_volume_short['mfi_crossunder_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def mfi_crossunder_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            mfi_ma = MA(mfi, N2, T3)
            return crossunder(mfi, mfi_ma)

        all_params_entry_volume_short['price_crossunder_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def price_crossunder_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
            vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
            return crossunder(close, vwap_shift)

        all_params_entry_volume_short['price_crossunder_ma_with_high_volume'] = {'N1': [8, 101, 3], 'N2': [0.2, 2.1, 0.2], 'N3': [1.2, 2.1, 0.2], "con": ('N1', 'N2', '*')}
        def price_crossunder_ma_with_high_volume(market_df: pd.DataFrame, N1: int = 20, N2: int = 20, N3: float = 1.5) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            close_ma = talib.SMA(close, N1)
            high_volume = volume > talib.SMA(volume, N2) * N3
            return crossunder(close, close_ma) & increase(close, N1) & high_volume

        all_params_entry_volume_short['kc_price_crossunder_low_with_high_volume'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.3, 0.3], 'N3': [0.2, 1.5, 0.2], 'N4': lambda row: row['N1'], 'N5': [1.2, 2.1, 0.2], "con": ('N1', 'N2', '*')}
        def kc_price_crossunder_low_with_high_volume(market_df: pd.DataFrame, N1: int, N2: int, N3: float, N4: int, N5: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
            high_volume = volume > talib.SMA(volume, N4) * N5
            return crossunder(close, lower_channel) & high_volume


    # 波动入场（量）
    if True:
        all_params_entry_volume_vol['volume_crossover_ma'] = {'N1': [3, 101, 1], 'N2': [1, 3, 0.2], 'T3': ["EMA", "SMA"]}
        def volume_crossover_ma(market_df: pd.DataFrame, N1: int, N2: float, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N1, T3)
            return crossover(volume, volume_ma * N2)

        all_params_entry_volume_vol['volume_crossunder_ma'] = {'N1': [3, 101, 1], 'N2': [1, 3, 0.2], 'T3': ["EMA", "SMA"]}
        def volume_crossunder_ma(market_df: pd.DataFrame, N1: int, N2: float, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N1, T3)
            return crossunder(volume, volume_ma / N2)

        all_params_entry_volume_vol['volume_crossover_max'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
        def volume_crossover_max(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_max = talib.MAX(volume, timeperiod=N1)
            volume_max_shift = np.concatenate(([np.nan] * N2, volume_max[:len(volume) - N2]))
            return crossover(volume, volume_max_shift)

        all_params_entry_volume_vol['volume_crossunder_min'] = {'N1': [8, 101, 1], 'N2': [0.05, 0.3, 0.05], "con": ('N1', 'N2', '*')}
        def volume_crossunder_min(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_min = talib.MIN(volume, timeperiod=N1)
            volume_min_shift = np.concatenate(([np.nan] * N2, volume_min[:len(volume) - N2]))
            return crossunder(volume, volume_min_shift)

        all_params_entry_volume_vol['kc_neutral_with_low_volume'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [0.2, 1.5, 0.2], 'N4': lambda row: row['N1'], "con": ('N1', 'N2', '*')}
        def kc_neutral_with_low_volume(market_df: pd.DataFrame, N1: int, N2: int, N3: float, N4: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            upper_channel, middle_band, lower_channel = KChannels(high, low, close, N1, N2, N3)
            low_volume = volume <= talib.SMA(volume, N4)
            return (close <= upper_channel) & (close > lower_channel) & low_volume


if True:
    # 策略回测
    if True:
        pool_module = sys.modules[__name__]
        EXIT_FUNC_G = getattr(pool_module, "compute_exit_signals")

        def split_signal_name(signal_name: str) -> Tuple[Union[str, int, float]]:
            """
            解析信号名称为 (函数名, 参数1, 参数2, ...)
            将字符串参数列表转换为正确的类型（int / float / str）
            """
            func_name, *_func_params = signal_name.split("^")

            # 将信号参数由字符串类型转换为 int 或 float 类型
            func_params = []
            for param in _func_params:
                if "." in param:
                    func_params.append(round(float(param), 5))
                elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                    func_params.append(int(param))
                else:
                    func_params.append(param)  # 保持字符串类型不变
            return func_name, *func_params


        def parse_decoded_params_list(decoded_params: List[Dict | str]) -> List[Dict]:
            """
            统一解析策略参数列表，支持字符串和字典两种输入格式。
            返回标准化的 [{"EntryFilters": [...], "EntrySignals": [...], "ExitSignals": [...]}, ...]
            """
            all_cl_params = []
            for p in decoded_params:
                if isinstance(p, str):
                    ef, es, ex = p.split('&')
                    ef = [i for i in ef.split('|')]
                    es = [i for i in es.split('|')]
                    ex = [i for i in ex.split('|')]
                    s_name = p
                else:
                    ef = p.get("EntryFilters", [])
                    es = p.get("EntrySignals", [])
                    ex = p.get("ExitSignals", [])
                    s_name = f"{'|'.join(ef)}&{'|'.join(es)}&{'|'.join(ex)}"
                all_cl_params.append(
                    {"StrategyName": s_name, "EntryFilters": ef, "EntrySignals": es, "ExitSignals": ex})
            return all_cl_params


        def collect_cl_signals_for_precompute(all_cl_params: List[Dict]) -> Dict[str, Set[str]]:
            """从解析后的策略参数列表中收集所有需要预计算的信号名称"""
            result = {"filters": set(), "entries": set(), "exits": set()}
            for p in all_cl_params:
                result["filters"].update(p["EntryFilters"])
                result["entries"].update(p["EntrySignals"])
                result["exits"].update(p["ExitSignals"])
            return result


        # ==================== 数据加载 ====================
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


        # ==================== Layer 2: 信号预计算 ====================

        def precompute_all_signals(
                market_df: pd.DataFrame,
                signal_names: Set[str],
                pool_path: str,
                show_progress: bool = False,
        ) -> Dict[str, np.ndarray]:
            """
            预计算所有信号。
            内置出场信号（trailing_stop, fixed_bars, stop_loss, take_profit）跳过预计算。
            """
            if pool_path =='':
                pool_module = sys.modules[__name__]
            else:
                pool_module = import_module(pool_path)
            extra_exit_names = ["trailing_stop", "fixed_bars", "stop_loss", "take_profit"]
            all_pre = {}

            if show_progress:
                from tqdm import tqdm
                signal_names = tqdm(signal_names, desc=f"预计算信号")

            for signal_name in signal_names:
                func_name, *func_params = split_signal_name(signal_name)
                if func_name in extra_exit_names:
                    continue
                else:
                    func = getattr(pool_module, func_name)
                    if func is None:
                        raise ValueError(f"Function {func_name} not found")

                    res = func(market_df, *func_params)
                all_pre[signal_name] = res

            return all_pre


        def filter_to_period(
                precomputed_full: Dict[str, Dict[str, np.ndarray]],
                period_cond: np.ndarray,
        ) -> Dict[str, Dict[str, np.ndarray]]:
            """将预计算信号按时间条件过滤到目标回测区间"""
            return {
                key: {name: arr[period_cond] for name, arr in signals.items()}
                for key, signals in precomputed_full.items()
            }

        def prepare_precomputed_data(
                market_df_full: pd.DataFrame,
                signals_to_compute: Dict[str, Set[str]],
                show_progress: bool = True,
        ) -> Dict[str, Dict[str, np.ndarray]]:
            """
            通用预计算流程：在完整数据上预计算信号，然后过滤到目标时段。

            Returns:
                Tuple[market_df (已过滤), precomputed_data (已过滤)]
            """
            logger.debug("正在预计算所有信号...")
            precomputed_full = {
                "filters": precompute_all_signals(
                    market_df_full, signals_to_compute["filters"],
                    "", show_progress,
                ),
                "entries": precompute_all_signals(
                    market_df_full, signals_to_compute["entries"],
                    "", show_progress,
                ),
                "exits": precompute_all_signals(
                    market_df_full, signals_to_compute["exits"],
                    "", show_progress,
                ),
            }

            return precomputed_full

        # ==================== Layer 3: 回测评估 ====================

        def generate_signal_array(
                open_arr: np.ndarray,
                high_arr: np.ndarray,
                low_arr: np.ndarray,
                close_arr: np.ndarray,
                entry_filter_combined: List[Tuple[str, np.ndarray]],
                entry_signal_combined: List[Tuple[str, np.ndarray]],
                exit_signal_combined: List,
                entry_filter_vote_size: List[int],
                ignore_new_entry: bool,
                direction_long: bool,
        ) -> np.ndarray:
            """
            从过滤器和信号生成持仓序列

            Args:
                exit_signal_combined: [exit_combined_预计算, exit_combined_trail_内置]

            Returns:
                np.ndarray: 持仓列
            """
            # 入场过滤
            _, f_arrays = zip(*entry_filter_combined)
            entry_filter_sum = [np.sum(f_arrays, axis=0) >= entry_filter_vote_size[0]]
            entry_filter = np.all(entry_filter_sum, axis=0)

            # 入场信号
            _, e_arrays = zip(*entry_signal_combined)
            entry_signal_sum = [np.any(e_arrays, axis=0)]
            entry_signal = np.any(entry_signal_sum, axis=0)

            # 整合入场条件
            entry_arr = entry_filter & entry_signal

            # 出场信号
            exit_signal_combined0 = exit_signal_combined[0]  # 预计算信号
            x_name1 = list(exit_signal_combined[-1])  # 内置出场信号

            if exit_signal_combined0:
                _, x_array = zip(*exit_signal_combined0)
                exit_signal_arr = list(x_array)
            else:
                exit_signal_arr = []

            exit_signal_arr = (
                np.any(exit_signal_arr, axis=0).astype(np.bool_)
                if exit_signal_arr
                else np.zeros(len(close_arr), dtype=np.bool_)
            )

            # 计算出场信号
            if x_name1:
                exit_arr = EXIT_FUNC_G(
                    open_arr=open_arr,
                    high_arr=high_arr,
                    low_arr=low_arr,
                    close_arr=close_arr,
                    ignore_new_entry=ignore_new_entry,
                    direction_long=direction_long,
                    entry_signal_arr=entry_arr,
                    exit_signal_str=x_name1,
                    exit_signal_arr=exit_signal_arr,
                )
            else:
                exit_arr = exit_signal_arr
            # exit_arr = close_trailing_stop(
            #     entry_signal_arr=entry_arr,
            #     open_arr=open_arr,
            #     high_arr=high_arr,
            #     low_arr=low_arr,
            #     close_arr=close_arr,
            #     ignore_new_entry=ignore_new_entry,
            #     atr_length=21,
            #     atr_mult=2.5,
            # )

            # 生成持仓序列
            signal_arr = np.full_like(entry_arr, fill_value=np.nan, dtype=np.float64)
            signal_arr[exit_arr] = 0
            signal_arr[entry_arr] = 1
            signal_arr = ffill_numpy(signal_arr)
            signal_arr = np.nan_to_num(signal_arr, nan=0.0)
            return signal_arr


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
            negative_returns = net_return[net_return < 0]
            if len(negative_returns) == 0 or days_per_bar == 0:
                sortino = 100
            else:
                year_downside_std = np.std(negative_returns) * np.sqrt(1 / days_per_bar) * (365 ** 0.5)
                sortino = (annualized_return - rf) / year_downside_std if year_downside_std > 1e-11 else 0.0
            calmar = annualized_return / max_drawdown if max_drawdown > 1e-11 else 0.0

            # 总交易成本 & bar 胜率
            total_cost = np.sum(fee_arr)
            total_hold_bars = np.sum(pos != 0)
            bar_win_rate = np.sum(net_return > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

            # --- 单笔交易统计 ---
            bar_index = np.arange(total_bars)
            open_index_arr = np.where(is_open_pos, bar_index, np.nan)
            open_index_arr = ffill_numpy(open_index_arr)
            trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
            trades_count = int(np.sum(~np.isnan(trade_duration)))

            if trades_count == 0:
                avg_hold_days = 0.0
                hold_rate = 0.0
                trade_win_rate = 0.0
                profit_factor = 0.0
                ln_profit_factor = 0.0
                max_consecutive_wins = 0
                max_consecutive_losses = 0
            else:
                hold_bars = np.nansum(trade_duration)
                avg_hold_days = hold_bars / trades_count * days_per_bar
                hold_rate = hold_bars / total_bars
                pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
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
                "交易次数": int(trades_count),
                "均持天数": float(round(avg_hold_days, 3)),
                "持仓比率%": float(round(hold_rate, 3)),
                "交易胜率%": float(round(trade_win_rate * 100, 3)),
                "盈亏比": float(round(profit_factor, 3)),
                "ln盈亏比": float(round(ln_profit_factor, 3)),
                "bar胜率%": float(round(bar_win_rate * 100, 3)),
                "最大连续盈利次数": int(max_consecutive_wins),
                "最大连续亏损次数": int(max_consecutive_losses),
                "总交易成本%": float(round(total_cost * 100, 3)),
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

            # 总交易成本 & bar 胜率
            total_cost = np.sum(fee_arr)
            total_hold_bars = np.sum(pos != 0)
            bar_win_rate = np.sum(cumsum_input > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

            # --- 单笔交易统计 ---
            bar_index = np.arange(total_bars)
            open_index_arr = np.where(is_open_pos, bar_index, np.nan)
            open_index_arr = ffill_numpy(open_index_arr)
            trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
            trades_count = int(np.sum(~np.isnan(trade_duration)))

            if trades_count == 0:
                avg_hold_days = 0.0
                hold_rate = 0.0
                trade_win_rate = 0.0
                profit_factor = 0.0
                ln_profit_factor = 0.0
                max_consecutive_wins = 0
                max_consecutive_losses = 0
            else:
                hold_bars = np.nansum(trade_duration)
                avg_hold_days = hold_bars / trades_count * days_per_bar
                hold_rate = hold_bars / total_bars
                pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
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

            # --- 组装结果 ---
            metrics = {
                "累计收益率%": float(round(total_return, 3)),
                "最大回撤%": float(round(max_drawdown, 3)),
                "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
                "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
                "交易次数": int(trades_count),
                "均持天数": float(round(avg_hold_days, 3)),
                "持仓比率%": float(round(hold_rate, 3)),
                "交易胜率%": float(round(trade_win_rate * 100, 3)),
                "盈亏比": float(round(profit_factor, 3)),
                "ln盈亏比": float(round(ln_profit_factor, 3)),
                "bar胜率%": float(round(bar_win_rate * 100, 3)),
                "最大连续盈利次数": int(max_consecutive_wins),
                "最大连续亏损次数": int(max_consecutive_losses),
                "总交易成本%": float(round(total_cost, 3)),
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
                direction_long: bool,
                fees: float,
                rf: float,
                jz_mode: str,
                sub_groups: List[Tuple[pd.Timestamp, np.ndarray]]
        ) -> Tuple[np.ndarray, Dict[str, Any]]:
            """评估单个信号在单个窗口内的回测

            Args:
                pos_arr, datetime_arr, close_arr, open_arr, strategy_name, direction_long, fees, rf, jz_mode, sub_groups

            Returns:
                Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
            """
            if not direction_long:
                pos_arr = pos_arr * -1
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
                decoded_params: Dict[str, str | List[str]],
                datetime_arr: np.ndarray,
                open_arr: np.ndarray,
                high_arr: np.ndarray,
                low_arr: np.ndarray,
                close_arr: np.ndarray,
                precomputed_data: Dict[str, Dict[str, np.ndarray]],
                backtest_config: Dict[str, Any],
                sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
                direction_long: bool,
                return_jz: bool = False,
        ) -> Tuple[pd.DataFrame, Dict[str, float]]:
            """
            评估单个策略

            Returns:
                Tuple[Tuple[str, pd.DataFrame], Dict[str, float]]: ((策略名称, 市场数据), 指标字典)
            """
            strategy_name = decoded_params["StrategyName"]

            # 构建入场过滤器组合
            entry_filter_combined = [(name, precomputed_data["filters"][name]) for name in
                                     decoded_params["EntryFilters"]]

            # 构建入场信号组合
            entry_signal_combined = [(name, precomputed_data["entries"][name]) for name in
                                     decoded_params["EntrySignals"]]

            # 处理出场信号
            exit_combined = []
            exit_combined_trail = []
            extra_exit_names = ["trailing_stop", "fixed_bars", "stop_loss", "take_profit"]

            for name in decoded_params["ExitSignals"]:
                if name.split("^")[0] in extra_exit_names:
                    exit_combined_trail.append(name)
                else:
                    exit_combined.append((name, precomputed_data["exits"][name]))

            exit_signal_combined = [exit_combined, exit_combined_trail]

            # 生成持仓序列
            signal_arr = generate_signal_array(
                open_arr=open_arr,
                high_arr=high_arr,
                low_arr=low_arr,
                close_arr=close_arr,
                entry_filter_combined=entry_filter_combined,
                entry_signal_combined=entry_signal_combined,
                exit_signal_combined=exit_signal_combined,
                entry_filter_vote_size=[len(decoded_params["EntryFilters"])],
                ignore_new_entry=backtest_config.get("ignore_new_entry", True),
                direction_long=direction_long,
            )

            pos_arr = np.concatenate(([0], signal_arr[:-1]))

            # 计算回测指标
            jz_arr, metrics = compute_strategy_metrics(
                pos_arr=pos_arr,
                datetime_arr=datetime_arr,
                close_arr=close_arr,
                open_arr=open_arr,
                strategy_name=strategy_name,
                direction_long=direction_long,
                fees=backtest_config.get("fees"),
                rf=backtest_config.get("rf"),
                jz_mode=backtest_config.get("jz_mode"),
                sub_groups=sub_groups
            )

            if return_jz:
                if not metrics:
                    result_data = pd.DataFrame(
                        {"datetime": datetime_arr, "open": open_arr, "close": close_arr, "pos": signal_arr})
                    result_data["jz"] = 1.0
                else:
                    result_data = pd.DataFrame(
                        {"datetime": datetime_arr, "open": open_arr, "close": close_arr, "pos": signal_arr,
                         "jz": jz_arr})
                return metrics, result_data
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

    if True:
        import matplotlib as mpl

        mpl.use('Agg')  # 使用非交互式后端，避免多进程冲突
        mpl.rcParams['font.family'] = 'SimHei'  # 显示中文
        mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
        import matplotlib.pyplot as plt

        # 主入口（信号画图）
        def run_main_plot():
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
                        position[i] = position[i - 1]
                    if exit_signals[i]:
                        is_exit = 1
                    else:
                        is_exit = 0

                # 绘制持仓状态
                ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == 1), color='green', alpha=0.2,
                                 label='Long Position')
                ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == -1), color='red', alpha=0.2,
                                 label='Short Position')

                ax1.set_title(title, fontsize=14, fontweight='bold')
                ax1.set_xlabel('Time Index')
                ax1.set_ylabel('Price')
                ax1.set_xticks(x[::100])
                ax1.set_xticklabels(datetime_arr[::100], rotation=60)
                ax1.legend(loc='best')
                ax1.grid(True, alpha=0.3)

                # 保存图表而不是显示（适用于多进程环境）
                output_dir = os.path.join(os.path.dirname(__file__), 'plots')
                os.makedirs(output_dir, exist_ok=True)
                plot_path = os.path.join(output_dir, f'entry_signals_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
                plt.savefig(plot_path, dpi=100, bbox_inches='tight')
                plt.close()
                logger.info(f"图表已保存: {plot_path}")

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
            # filter_signal = slope_bullish_divergence_2(mkt_data, 30, 30)  # cci_bullish_divergence
            filter_signal = print(mkt_data, 21, "SMA")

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

    # 信号筛选
    if True :

        from functools import partial
        from multiprocessing import Pool
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from scipy.stats import f_oneway
        from tqdm import tqdm


        # =====================================================================    # 回测窗口生成    # =====================================================================

        def generate_backtest_windows(
            start: datetime,
            end: datetime,
            mode: str = "rolling",
            roll_months: int = 3,
            step_months: int = 1,
            time_list: Optional[List] = None
        ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
            """生成回测窗口列表

            支持两种模式：
            - "rolling"：滚动窗口，窗口大小为 roll_months 个月，每次滑动 step_months 个月。
              例如 roll_months=3, step_months=1: 2~5, 3~6, 4~7 ...
            - "full"：全量单窗口，整个 [start, end) 作为一个窗口，不滚动。

            Args:
                start: 起始时间
                end: 结束时间
                mode: 窗口模式 ("rolling" | "full")
                roll_months: 滚动回看周期月数（仅 rolling 模式生效）
                step_months: 滚动步长月数（仅 rolling 模式生效）

            Returns:
                [(window_start, window_end), ...] 窗口列表
            """
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)

            if mode == "full":
                return [(start_ts, end_ts)]

            # rolling 模式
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

        def winsorize(data: np.ndarray, qrange: tuple=(0.01, 0.99)) -> np.ndarray:
            """
            百分位去极值
            """
            data_clean = np.where(np.isinf(data), np.nan, data)  # 处理无穷值
            lower_q, upper_q = qrange[0], qrange[1]
            lower = np.nanpercentile(data_clean, lower_q * 100, axis=0)
            upper = np.nanpercentile(data_clean, upper_q * 100, axis=0)
            return np.clip(data, lower, upper)

        def normalize(data: np.ndarray) -> np.ndarray:
            """
            归一化处理 (Min-Max)
            """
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
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            if isinstance(std, np.ndarray):
                std = np.where(std < 1e-12, 1, std)
            elif std < 1e-12:
                std = 1
            return (data - mean) / std

        def evaluate_signals(
            results_df: pd.DataFrame,
            constraint_config: Dict[str, float],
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
            for column_name, column_filter in constraint_config.items():
                if "回撤" in column_name:
                    cond_series = results_df[column_name] <= abs(column_filter)
                else:
                    cond_series = results_df[column_name] >= column_filter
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
                elif "回撤" in column_name:
                    ori_series = _results_df[column_name] * -1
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

            # 保存图表而不是显示（适用于多进程环境）
            output_dir = os.path.join(os.path.dirname(__file__), 'plots')
            os.makedirs(output_dir, exist_ok=True)
            plot_path = os.path.join(output_dir, f'radar_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
            plt.savefig(plot_path, dpi=100, bbox_inches='tight')
            plt.close()
            logger.info(f"雷达图已保存: {plot_path}")


        # =====================================================================
        # 主程序
        # =====================================================================

        def evaluate_single_signal_multi_periods(
            signal_name,
            signal_params_config,
            direction,
            signal_type,
            market_df_full,
            window_periods,
            resample_rule,
            backtest_config,
            constraint_config,
            score_config,
            cluster_config,
            entry_filters: list[str],
            entry_signals: list[str],
            exit_signals: list[str],
        ):
            """单个 signal 的预计算 + 全窗口评估（多进程工作函数）

            将原来 main() 中内层循环整体封装，使每个 signal 可以独立并行执行。

            Args:
                signal_name,            # str
                signal_params_config,   # List[Tuple/List]
                market_df_full,        # pd.DataFrame
                window_periods,        # Dict[str, np.ndarray]
                backtest_config,       # Dict[str, float]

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
            for signal_params in signal_params_config:
                signal_id = "^".join([signal_name] + [str(p) for p in signal_params])
                decoded_params.append({"EntryFilters": entry_filters, "EntrySignals": [signal_id]+entry_signals, "ExitSignals": exit_signals})
            all_cl_params = parse_decoded_params_list(decoded_params)
            # 策略拆解信号 & 预计算
            signals_to_compute = collect_cl_signals_for_precompute(all_cl_params)
            precomputed_full = prepare_precomputed_data(
                market_df_full=market_df_full,
                signals_to_compute=signals_to_compute,
                show_progress=False,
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

                run_single_func = partial(
                    evaluate_single_strategy,
                    datetime_arr=_datetime_arr,
                    open_arr=_open_arr,
                    high_arr=_high_arr,
                    low_arr=_low_arr,
                    close_arr=_close_arr,
                    precomputed_data=precomputed_data,
                    backtest_config=backtest_config,
                    sub_groups=sub_groups,
                    direction_long=True if direction == 'long' else False,
                    return_jz=False
                )

                window_eval_metrics = []
                for single_cl_params in all_cl_params:
                    signal_id = single_cl_params.get("EntryFilters")[0] if signal_type == "filters" else single_cl_params.get("EntrySignals")[0]

                    try:
                        metrics = run_single_func(decoded_params=single_cl_params)
                    except Exception as e:
                        traceback.print_exc()
                        logger.error(f"{signal_id} 存在报错，跳过")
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
                metrics_df = evaluate_signals(window_eval_metrics, constraint_config, score_config)
                if metrics_df.empty:
                    logger.debug(f"  ⚠ {signal_name}: 窗口 {window_label} 的信号硬性约束后无结果")
                    continue
                else:
                    logger.debug(f"  ✓ {signal_name}: 窗口 {window_label} 开始聚类分组筛选最佳参数")

                # 对每个窗口筛选最佳参数
                group_best = find_cluster_structure(
                    metrics_df=metrics_df,
                    n_clusters = cluster_config.get('n_clusters'),  # 分组数
                    max_clusters = cluster_config.get('max_clusters'),  # 根据打分筛选组数
                    n_per_cluster = cluster_config.get('n_per_cluster'),  # 每组保留策略数量
                    col_clusters = _col_clusters,  # 分组依据
                    is_plot = False
                )
                if group_best.empty:
                    continue
                signal_window_metrics.append(group_best)

            return signal_window_metrics


        # 主入口（入场信号筛选）
        def run_main_evaluate_signals(filter_config):
            """
            筛选入场信号的主函数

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

            # 时间配置
            TEST_START = filter_config["test_start"]
            TEST_END = filter_config["test_end"]
            BUFFER_DAYS = filter_config["buffer_days"]
            WINDOW_MODE = filter_config["window_mode"]


            WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}"

            # 回测配置
            BACKTEST_CONFIG = filter_config["backtest_config"]

            # 打分权重配置
            SCORE_CONFIG = filter_config["score_config"]

            # 聚类配置
            CLUSTER_CONFIG = filter_config["cluster_config"]

            # 参数验证配置
            upper_warning = filter_config.get("upper_warning", 4000)
            lower_warning = filter_config.get("lower_warning", 150)



            test_all_params_long_signal = {k: expand_params(v) for k, v in all_params_long_signal.items()}
            test_signals_price_long = {k: expand_params(v) for k, v in all_params_entry_price_long.items()}

            test_all_params_short_signal = {k: expand_params(v) for k, v in all_params_short_signal.items()}
            test_signals_price_short = {k: expand_params(v) for k, v in all_params_entry_price_short.items()}
            test_signals_price_vol = {k: expand_params(v) for k, v in all_params_entry_price_vol.items()}
            test_signals_volume_long = {k: expand_params(v) for k, v in all_params_entry_volume_long.items()}
            test_signals_volume_short = {k: expand_params(v) for k, v in all_params_entry_volume_short.items()}
            test_signals_volume_vol = {k: expand_params(v) for k, v in all_params_entry_volume_vol.items()}

            def check_params_count(test_signals):
                for key, value in test_signals.items():
                    if len(value) > upper_warning:
                        logger.info(f" 警告参数过多: {key}: {len(value)}")
                    elif len(value) < lower_warning:
                        logger.info(f" 警告参数过少: {key}: {len(value)}")
            check_params_count(test_signals_price_long)
            check_params_count(test_signals_price_short)
            check_params_count(test_signals_price_vol)
            check_params_count(test_signals_volume_long)
            check_params_count(test_signals_volume_short)
            check_params_count(test_signals_volume_vol)
            # 生成测试信号参数字典
            # TEST_SIGNALS 信号池直接来自 filter_config["test_signals"]：{方向: 参数源dict}，
            # 参数源在 __main__ 配置区直接 {**a, **b} 合并模块内参数定义，此处仅做 expand_params 展开
            TEST_SIGNALS = {
                _d: {k: expand_params(v) for k, v in _srcs.items()}
                for _d, _srcs in filter_config["test_signals"].items()
            }

            for FREQUENCY in FREQUENCYS:
                OUTPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_results\{WINDOWS_LABEL}_V2"

                os.makedirs(OUTPUT_DIR, exist_ok=True)

                # 获取频率配置
                if FREQUENCY not in filter_config["frequency_configs"]:
                    raise ValueError(f"Invalid frequency: {FREQUENCY}")

                freq_config = filter_config["frequency_configs"][FREQUENCY]
                ROLL_MONTHS = freq_config["roll_months"]
                STEP_MONTHS = freq_config["step_months"]
                TIME_LIST = freq_config["time_list"]
                RESAMPLE_RULE = freq_config["resample_rule"]
                freq = freq_config["freq"]
                TIME_LIST = TIME_LIST[-1:]

                bars = ROLL_MONTHS * freq
                trade_times = bars * 1.5
                drawdown_days = trade_times ** 0.75 * 30 / freq
                CONSTRAINT_CONFIG = {"交易次数": trade_times, "累计收益率%": 0, "最大回撤%": 20, "最大回撤修复天数": drawdown_days, }  # , "sharpe比率": 1, "calmar比率": 1

                # 生成回测窗口
                if WINDOW_MODE == "full":
                    logger.info(f"回测模式: 全量回测，1 个窗口 [{TEST_START:%Y-%m-%d %H:%M:%S} ~ {TEST_END:%Y-%m-%d %H:%M:%S})")
                else:
                    logger.info(
                        f"回测模式: 滚动回测，共 {len(TIME_LIST)} 个窗口"
                        f"（每 {STEP_MONTHS} 个月滚动一次，每次回看 {ROLL_MONTHS} 个月）："
                    )
                    for i, (ws, we) in enumerate(TIME_LIST):
                        logger.info(f"  窗口 {i}: {ws} ~ {we}")

                n_codes = len(CODE_IDS)
                for i_code, code_id in enumerate(CODE_IDS):
                    mode_label = "全量回测" if WINDOW_MODE == "full" else "滚动回测"
                    logger.info("=" * 80)
                    logger.info(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {FREQUENCY}  —  {mode_label}")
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
                    for (window_start, window_end) in TIME_LIST:
                        if WINDOW_MODE == "full":
                            window_label = f"{window_start}_{window_end}_full"
                        else:
                            window_label = f"{window_start}_{window_end}_roll"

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
                    else:
                        BACKTEST_CONFIG["jz_mode"] = "d"

                    worker_func = partial(
                        evaluate_single_signal_multi_periods,
                        signal_type=SIGNAL_TYPE,
                        market_df_full=market_df_full,
                        window_periods=window_periods,
                        resample_rule=RESAMPLE_RULE,
                        backtest_config=BACKTEST_CONFIG,
                        constraint_config=CONSTRAINT_CONFIG,
                        score_config=SCORE_CONFIG,
                        cluster_config=CLUSTER_CONFIG,
                        entry_filters=ENTRY_FILTERS,
                        entry_signals=ENTRY_SIGNALS,
                        exit_signals=EXIT_SIGNALS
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
                            for signal_name, signal_params_config in test_signals_dict.items():
                                pool.apply_async(worker_func, args=(signal_name, signal_params_config, direction),
                                                 callback=partial(tianjia),
                                                 error_callback=lambda e: logger.error(f"Error occurred: {e}"), )
                        pool.close()
                        pool.join()
                    else:
                        # 单进程评估
                        for direction, test_signals_dict in TEST_SIGNALS.items():
                            for signal_name, signal_params_config in test_signals_dict.items():
                                progress_bar.set_postfix(direction=direction, signal_name=signal_name)
                                signal_window_metrics = worker_func(
                                    signal_name, signal_params_config, direction)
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
                    all_window_best_df = all_window_best_df.sort_values(by=['window_label', 'direction', 'score'],
                                                                        ascending=True)

                    all_window_path = os.path.join(
                        OUTPUT_DIR,
                        f"{code_id}_{FREQUENCY}_{SIGNAL_TYPE}_全量滚动窗口筛选结果.csv"
                    )
                    all_window_best_df.to_csv(
                        all_window_path, index=False, encoding='utf-8-sig'
                    )
                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  全量滚动窗口筛选结果已保存: {all_window_path}")


                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  回测完成！")


if __name__ == "__main__":

    # ==================== TEST_SIGNALS 信号池配置（直接引用参数定义，可 {**a, **b} 合并） ====================
    # 当前为试验态：long/short 仅用 price_vol 池（对应旧 test_signal_pools 的 [1:2] 裁剪）
    test_signals = {
        # "long": all_params_entry_price_vol,
        # "short": all_params_entry_price_vol,
        # 全量版（原默认）：
        "long": {**all_params_entry_price_long,
                 **all_params_entry_volume_long,
                 **all_params_long_signal,
                 **multi_entry_dict_long
                 # **all_params_entry_price_vol,
                 # **all_params_entry_volume_vol,
                 },
        "short": {**all_params_entry_price_short,
                  **all_params_entry_volume_short,
                  **all_params_short_signal,
                  **multi_entry_dict_short
                  # **all_params_entry_price_vol,
                  # **all_params_entry_volume_vol,
                  },
    }

    # 筛选配置字典
    filter_config = {
        # 基础配置
        "save_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块",
        "use_multiprocessing": True,
        "mp_num_workers": 8,

        # 数据配置
        "code_ids": ["GCmain", "SImain", "CLmain", "HGmain",
                    "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                    "ESmain", "NQmain","HSImain", "HTImain", ][:-2],
        "frequencys": ["15min", "5min","30min", "60min"][:1],

        # 信号配置
        "signal_type": "entries",
        "entry_filters": ["no_filter"],
        "entry_signals": [],
        "exit_signals": ["trailing_stop^60^4"],

        "test_signals": test_signals,

        # 时间配置
        "test_start": datetime(2026, 5, 1),
        "test_end": datetime(2026, 8, 31),
        "buffer_days": 20,
        "window_mode": "rolling",  # "rolling" | "full"

        # 回测配置
        "backtest_config": {
            "ignore_new_entry": True,  # 持仓时是否不更新出场条件
            "fees": 0.0005,  # 交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值计算模式："d":单利, "f":复利, "b":基差单利
        },

        # 打分权重配置
        "score_config": {
            "累计收益率%": 0.25,
            "sharpe比率": 0.25,
            "calmar比率": 0.25,
            "最大回撤修复天数": 0.25
        },

        # 聚类配置
        "cluster_config": {
            "n_clusters": 5,  # 分组数
            "max_clusters": 4,  # 根据打分筛选组数
            "n_per_cluster": 2,  # 每组保留策略数量
            "col_clusters": ["交易次数","均持天数", "交易胜率%", "ln盈亏比", "resample+累计收益率%"],  # 分组依据
        },

        # 参数验证配置
        "upper_warning": 5000,
        "lower_warning": 100,

        # 频率特定配置
        "frequency_configs": {
            "5min": {
                "roll_months": 3,
                "step_months": 1,
                "time_list": [("2026-06-01", "2026-08-31")],
                "resample_rule": "1MS",
                "freq": 3
            },"15min": {
                "roll_months": 4,
                "step_months": 1,
                "time_list": [("2026-05-01", "2026-08-31")],
                "resample_rule": "1MS",
                "freq": 4
            },
            "30min": {
                "roll_months": 5,
                "step_months": 1,
                "time_list": [("2026-03-01", "2026-08-31")],
                "resample_rule": "1MS",
                "freq": 2
            },
            "60min": {
                "roll_months": 6,
                "step_months": 1,
                "time_list": [("2026-02-01", "2026-08-31")],
                "resample_rule": "1MS",
                "freq": 1
            }
        }
    }

    # 主入口（入场信号筛选）
    run_main_evaluate_signals(filter_config)
