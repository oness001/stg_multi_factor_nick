
"""过滤条件函数"""
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import talib
import itertools
from datetime import datetime

from loguru import logger

try:
    from .indicators import *
except ImportError:
    from indicators import *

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
spearmanr = None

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

# 因子工具
if True:

    def expand_params(config: dict) -> list:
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
        - "con": 可选约束，支持两种格式：
             - 单约束: ('N1', 'N2', '*') 或 ['N1', 'N2', '*']
             - 多约束: [('N1', 'N2', '*'), ('N1', 'N3', '*')]
            op 支持 "<" ">" "*"
            "<" / ">": 保留满足 A<B / A>B 的组合
            "*": B 被替换为 A*B，所有组合保留
        - 输出行顺序按 config 中 key 的原始顺序，con 不出现在输出中
        """
        cfg = dict(config)
        # 提取并解析约束
        cfg_con = cfg.pop("con", [])
        if cfg_con and isinstance(cfg_con[0], str):
            cfg_con = [cfg_con]
        # 构建参数范围
        static_params = {}
        dynamic_params = {}
        for k, v in cfg.items():
            if callable(v):
                dynamic_params[k] = v
            elif k.startswith("N") or k.startswith("F"):
                static_params[k] = list(np.arange(*v))
            elif k.startswith("T"):
                static_params[k] = list(v)
            else:
                raise ValueError(f"不支持的参数名: {k}（必须以 N、F 或 T 开头）")
        if not static_params:
            raise ValueError("至少包含一个静态参数")
        static_keys = list(static_params.keys())
        static_ranges = list(static_params.values())
        # 生成所有组合
        meshes = np.meshgrid(*static_ranges, indexing='ij')
        raveled = [m.ravel() for m in meshes]
        df = pd.DataFrame({k: raveled[i] for i, k in enumerate(static_keys)})
        # 应用所有约束（仅对不需要动态参数的部分）
        for a_name, b_name, op in cfg_con:
            if op == "<":
                mask = df[a_name] < df[b_name]
                df = df[mask]
            elif op == ">":
                mask = df[a_name] > df[b_name]
                df = df[mask]
            elif op == "*":
                values = df[a_name] * df[b_name]
                df[b_name] = np.where(values == 0, 0, np.maximum(2, np.round(values)).astype(int))
        # 计算动态参数
        for k, v in dynamic_params.items():
            df[k] = v(df)
        # 去重
        keys = list(cfg.keys())
        result_df = df[keys].drop_duplicates()
        # 浮点数四舍五入
        float_cols = result_df.select_dtypes(include=[np.float64, np.float32]).columns
        result_df[float_cols] = result_df[float_cols].round(4)
        # 转换为 list
        result_list = [list(row) for row in result_df.itertuples(index=False, name=None)]

        return result_list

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



    def no_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([False] * len(market_df))

    def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))


    def no_filter(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))



# new
if True:
    # 多头趋势过滤
    all_params_long_filter = {}
    if True:
        all_params_long_filter['ma_trend_long'] = {'N1': [8, 250, 10], 'N2': [20, 200, 10], "T3": ["SMA", "EMA"]}


        def ma_trend_long(market_df, N1, N2, T3):
            price = market_df['close']
            ma1 = MA(price, N1, T3)
            con0 = (price - ma1 > 0).astype(int)
            con1 = (price.diff(N2) > 0).astype(int)
            con2 = (ma1.diff(N2) > 0).astype(int)
            con = (con1 + con2 + con0)
            return con > 1


        all_params_long_filter['rsi_trend_long'] = {'N1': [8, 250, 10], 'N2': [20, 100, 10]}


        def rsi_trend_long(market_df, N1, N2):
            price = market_df['close']
            ma1 = talib.RSI(price, N1)
            con0 = (ma1 > 50).astype(int)
            con1 = (price.diff(N2) > 0).astype(int)
            con2 = (ma1.diff(N2) > 0).astype(int)
            con = (con1 + con2 + con0)
            return con > 1


        all_params_long_filter['cci_trend_long'] = {'N1': [8, 250, 10], 'N2': [20, 100, 10]}


        def cci_trend_long(market_df, N1, N2):
            price = market_df['close']
            ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
            con0 = (ma1 > 0).astype(int)
            con1 = (price.diff(N2) > 0).astype(int)
            con2 = (ma1.diff(N2) > 0).astype(int)
            con = (con1 + con2 + con0)
            return con > 1


        all_params_long_filter['stgrsi_trend_long'] = {'N1': [8, 250, 10], 'N2': [0.05, 0.2, 0.01], 'N3': [20, 100, 10], "con": ('N1', "N2", "*")}


        def stgrsi_trend_long(market_df, N1, N2, N3):
            price = market_df['close']
            # timeperiod: 14 fastk_period: 5 fastd_period: 3 fastd_matype: 0
            ma1,_ = talib.STOCHRSI(market_df['close'], N1, N2, int(N2 + 2))
            con0 = (ma1 > 50).astype(int)
            con1 = (price.diff(N3) > 0).astype(int)
            con2 = (ma1.diff(N3) > 0).astype(int)
            con = (con1 + con2 + con0)
            return con > 1


        all_params_long_filter['multi_ma_trend_long'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.50, 0.5], 'N3': [1.2, 2.0, 0.3], 'N4': [3, 9, 1], "T4": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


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


        all_params_long_filter['multi_ma_trend_long0'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.0, 0.3], 'N3': [1.2, 3.0, 0.3], "N4": [1, 8, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_ma_trend_long0(market_df, N1, N2, N3, N4, T5):
            price = market_df['close']
            ma1 = MA(price, N1, T5)
            ma2 = MA(price, int(N2), T5)
            ma3 = MA(price, int(N3 * N2), T5)

            con0 = (price.diff(N1) > 0).astype(int)
            con1 = (ma1 > ma2).astype(int)
            con2 = (ma1 > ma3).astype(int)
            con3 = (ma2 > ma3).astype(int)
            con4 = (ma1.diff(N1) > 0).astype(int)
            con5 = (ma2.diff(N1) > 0).astype(int)
            con6 = (ma3.diff(N1) > 0).astype(int)
            con0 = (con0 + con1 + con2 + con3 + con4 + con5 + con6)
            return con0 > N4


        all_params_long_filter['multi_macd_trend_long0'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.0, 0.3], 'N3': [1.2, 3.0, 0.3], "N4": [1, 8, 2], "N5": [3, 11, 1], "con": ('N1', "N2", "*")}


        def multi_macd_trend_long0(market_df, N1, N2, N3, N4, N5):
            price = market_df['close']
            f1, s1, h1 = talib.MACD(price, N1, N2, int(10 * N2))
            f2, s2, h2 = talib.MACD(price, int(N2), int(N2 * N3), int(10 * N2))

            con0 = (price.diff(N4) > 0).astype(int)
            con1 = (f1 > 0).astype(int)
            con2 = (s1 > 0).astype(int)
            con3 = (h1 > 0).astype(int)
            con4 = (f2 > 0).astype(int)
            con5 = (s2 > 0).astype(int)
            con6 = (h2 > 0).astype(int)
            con7 = (f1.diff(N4) > 0).astype(int)
            con8 = (s1.diff(N4) > 0).astype(int)
            con9 = (h1.diff(N4) > 0).astype(int)
            con10 = (f2.diff(N4) > 0).astype(int)
            con11 = (s2.diff(N4) > 0).astype(int)
            con12 = (h2.diff(N4) > 0).astype(int)
            con0 = (con0 + con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8 + con9 + con10 + con11 + con12)

            return con0 > N5


        all_params_long_filter['multi_madiff_trend_long'] = {'N1': [13, 60, 5], 'N2': [1.5, 3.0, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_madiff_trend_long(market_df, N1, N2, N3, N4, T5):
            price = market_df['close']

            ma1 = MA(price, N1, T5)
            ma2 = MA(price, int(N2), T5)
            ma3 = MA(price, int(N3 * N2), T5)

            ma_diff0 = price - ma1
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3

            con1 = (MA(ma_diff0, N1, T5) > 0).astype(int)
            con2 = (MA(ma_diff1, N1, T5) > 0).astype(int)
            con3 = (MA(ma_diff2, N1, T5) > 0).astype(int)
            con4 = (MA(ma_diff3, N1, T5) > 0).astype(int)
            con5 = (ma_diff0 > MA(ma_diff0, N1, T5)).astype(int)
            con6 = (ma_diff1 > MA(ma_diff1, N1, T5)).astype(int)
            con7 = (ma_diff2 > MA(ma_diff2, N1, T5)).astype(int)
            con8 = (ma_diff3 > MA(ma_diff3, N1, T5)).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
            return con0


        all_params_long_filter['multi_madiff_trend_long2'] = {'N1': [13, 60, 5], 'N2': [1.5, 3.0, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_madiff_trend_long2(market_df, N1, N2, N3, N4, T5):
            price = market_df['close']

            ma1 = MA(price, N1, T5)
            ma2 = MA(price, int(N2), T5)
            ma3 = MA(price, int(N3 * N2), T5)

            ma_diff0 = price - ma1
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3

            con1 = (MA(ma_diff0, N1, T5) > 0).astype(int)
            con2 = (MA(ma_diff1, N1, T5) > 0).astype(int)
            con3 = (MA(ma_diff2, N1, T5) > 0).astype(int)
            con4 = (MA(ma_diff3, N1, T5) > 0).astype(int)
            con5 = (MA(ma_diff0, N1, T5).diff(N1) > 0).astype(int)
            con6 = (MA(ma_diff1, N1, T5).diff(N1) > 0).astype(int)
            con7 = (MA(ma_diff2, N1, T5).diff(N1) > 0).astype(int)
            con8 = (MA(ma_diff3, N1, T5).diff(N1) > 0).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
            return con0


        all_params_long_filter['multi_cci_trend_long'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_cci_trend_long(market_df, N1, N2, N3, N4, T5):
            ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
            ma2 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N2))
            ma3 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N3 * N2))
            ma_diff0 = ma1
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3
            con1 = (ma_diff0 > 0).astype(int)
            con2 = (ma_diff1 > 0).astype(int)
            con3 = (ma_diff2 > 0).astype(int)
            con4 = (ma_diff3 > 0).astype(int)
            con5 = (ma_diff0 > MA(ma_diff0, N1, T5)).astype(int)
            con6 = (ma_diff1 > MA(ma_diff1, N1, T5)).astype(int)
            con7 = (ma_diff2 > MA(ma_diff2, N1, T5)).astype(int)
            con8 = (ma_diff3 > MA(ma_diff3, N1, T5)).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
            return con0


        all_params_long_filter['multi_cci_trend_long2'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_cci_trend_long2(market_df, N1, N2, N3, N4, T5):
            ma1 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], N1)
            ma2 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N2))
            ma3 = talib.CCI(market_df['high'], market_df['low'], market_df['close'], int(N3 * N2))

            ma_diff0 = ma1
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3

            con1 = (ma_diff0 > 0).astype(int)
            con2 = (ma_diff1 > 0).astype(int)
            con3 = (ma_diff2 > 0).astype(int)
            con4 = (ma_diff3 > 0).astype(int)
            con5 = (MA(ma_diff0, N1, T5).diff(N1) > 0).astype(int)
            con6 = (MA(ma_diff1, N1, T5).diff(N1) > 0).astype(int)
            con7 = (MA(ma_diff2, N1, T5).diff(N1) > 0).astype(int)
            con8 = (MA(ma_diff3, N1, T5).diff(N1) > 0).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
            return con0


        all_params_long_filter['multi_rsi_trend_long'] = {'N1': [13, 60, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_rsi_trend_long(market_df, N1, N2, N3, N4, T5):
            ma1 = talib.RSI(market_df['close'], N1)
            ma2 = talib.RSI(market_df['close'], int(N2))
            ma3 = talib.RSI(market_df['close'], int(N3 * N2))

            ma_diff0 = ma1 - 50
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3

            con1 = (ma_diff0 > 0).astype(int)
            con2 = (ma_diff1 > 0).astype(int)
            con3 = (ma_diff2 > 0).astype(int)
            con4 = (ma_diff3 > 0).astype(int)
            con5 = (ma_diff0 > MA(ma_diff0, N1, T5)).astype(int)
            con6 = (ma_diff1 > MA(ma_diff1, N1, T5)).astype(int)
            con7 = (ma_diff2 > MA(ma_diff2, N1, T5)).astype(int)
            con8 = (ma_diff3 > MA(ma_diff3, N1, T5)).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4
            return con0


        all_params_long_filter['multi_rsi_trend_long2'] = {'N1': [13, 50, 5], 'N2': [1.5, 3, 0.5], 'N3': [1.5, 2.0, 0.5], 'N4': [3, 7, 1], "T5": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_rsi_trend_long2(market_df, N1, N2, N3, N4, T5):

            ma1 = talib.RSI(market_df['close'], N1)
            ma2 = talib.RSI(market_df['close'], int(N2))
            ma3 = talib.RSI(market_df['close'], int(N3 * N2))

            ma_diff0 = ma1 - 50
            ma_diff1 = ma1 - ma2
            ma_diff2 = ma2 - ma3
            ma_diff3 = ma1 - ma3

            con1 = (ma_diff0 > 0).astype(int)
            con2 = (ma_diff1 > 0).astype(int)
            con3 = (ma_diff2 > 0).astype(int)
            con4 = (ma_diff3 > 0).astype(int)
            con5 = (MA(ma_diff0, N1, T5).diff(N1) > 0).astype(int)
            con6 = (MA(ma_diff1, N1, T5).diff(N1) > 0).astype(int)
            con7 = (MA(ma_diff2, N1, T5).diff(N1) > 0).astype(int)
            con8 = (MA(ma_diff3, N1, T5).diff(N1) > 0).astype(int)
            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8) > N4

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
            ma1,_ = talib.STOCHRSI(market_df['close'], N1, N2, int(N2 + 2))
            con0 = (ma1 < 50).astype(int)
            con1 = (price.diff(N3) < 0).astype(int)
            con2 = (ma1.diff(N3) < 0).astype(int)
            con = (con1 + con2 + con0)
            return con > 1


        all_params_short_filter['multi_ma_trend_short'] = {'N1': [8, 50, 5], 'N2': [1.5, 3.50, 0.5], 'N3': [1.2, 2.0, 0.3], 'N4': [3, 9, 1], "T4": ["SMA", "EMA"], "con": ('N1', "N2", "*")}


        def multi_ma_trend_short(market_df, N1, N2, N3, N4, T4):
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
            con7 = (price < ma1).astype(int)
            con8 = (price < ma2).astype(int)
            con9 = (price < ma3).astype(int)

            con0 = (con1 + con2 + con3 + con4 + con5 + con6 + con7 + con8 + con9)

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
            f1, s1, h1 = talib.MACD(price, N1, N2, int(10 * N2))
            f2, s2, h2 = talib.MACD(price, int(N2), int(N2 * N3), int(10 * N2))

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

            ma_diff0 = ma1 - 50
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

            ma_diff0 = ma1 - 50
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

# 过滤池
if True:

    all_params_filter_price_long = {}
    all_params_filter_price_short = {}
    all_params_filter_price_vol = {}

    all_params_filter_volume_long = {}
    all_params_filter_volume_short = {}
    all_params_filter_volume_vol = {}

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

        all_params_filter_price_vol['tsi_neutral'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [0, 51, 5], 'N4': lambda row: - row['N3'], 'T5': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def tsi_neutral(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 25, N4: float = -25, T5: str = "EMA") -> np.ndarray:
            price = market_df['close'].values
            tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T5)
            return (tsi <= N3) & (tsi > N4)

        all_params_filter_price_vol['tsi_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [0.1, 0.6, 0.1], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def tsi_neutral_bb(market_df: pd.DataFrame, N1: int = 25, N2: int = 13, N3: float = 2.0, T4: str = "EMA") -> np.ndarray:
            price = market_df['close'].values
            tsi = TSI(price, firstperiod=N1, secondperiod=N2, MA_Type=T4)
            upper_band, middle_band, lower_band = talib.BBANDS(tsi, timeperiod=N1, nbdevup=N3, nbdevdn=N3)
            return (tsi <= upper_band) & (tsi > lower_band)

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

        all_params_filter_price_vol['rsi_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [1.5, 4, 0.3]}
        def rsi_neutral_bb(market_df: pd.DataFrame, N1: int, N2: float = 2.0) -> np.ndarray:
            price = market_df['close'].values
            rsi = talib.RSI(price, timeperiod=N1)
            upper_band, middle_band, lower_band = talib.BBANDS(rsi, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return (rsi <= upper_band) & (rsi > lower_band)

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

        all_params_filter_price_vol['stoch_k_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [1.5, 4, 0.3]}
        def stoch_k_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 2.0) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            upper_band, middle_band, lower_band = talib.BBANDS(slowk, timeperiod=N1, nbdevup=N3, nbdevdn=N3)
            return (slowk <= upper_band) & (slowk > lower_band)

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

        all_params_filter_price_vol['stoch_d_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [1.5, 4, 0.3]}
        def stoch_d_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 2.0) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            _, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            upper_band, middle_band, lower_band = talib.BBANDS(slowd, timeperiod=N1, nbdevup=N4, nbdevdn=N4)
            return (slowd <= upper_band) & (slowd > lower_band)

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

        all_params_filter_price_vol['kdj_k_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [1.5, 4, 0.3]}
        def kdj_k_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 2.0) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            upper_band, middle_band, lower_band = talib.BBANDS(k, timeperiod=N1, nbdevup=N3, nbdevdn=N3)
            return (k <= upper_band) & (k > lower_band)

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

        all_params_filter_price_vol['kdj_d_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N2'], 'N4': [1.5, 4, 0.3]}
        def kdj_d_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 2.0) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            _, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            upper_band, middle_band, lower_band = talib.BBANDS(d, timeperiod=N1, nbdevup=N4, nbdevdn=N4)
            return (d <= upper_band) & (d > lower_band)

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

        all_params_filter_price_vol['smi_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [1.5, 4, 0.3], 'T4': ["EMA"]}
        def smi_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 2, T4: str = "EMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T4)
            upper_band, middle_band, lower_band = talib.BBANDS(smi, timeperiod=N1, nbdevup=N3, nbdevdn=N3)
            return (smi <= upper_band) & (smi > lower_band)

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

        all_params_filter_price_vol['smi_d_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': lambda row: row['N1'], 'N4': [1.5, 4, 0.3], 'T6': ["EMA"]}
        def smi_d_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, N4: float = 2.0, T5: str = "EMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            _, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T5)
            upper_band, middle_band, lower_band = talib.BBANDS(slowd, timeperiod=N1, nbdevup=N4, nbdevdn=N4)
            return (slowd <= upper_band) & (slowd > lower_band)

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

        all_params_filter_price_vol['rvi_neutral'] = {'N1': [8, 101, 3], 'N2': [0, 51, 5], 'N3': lambda row: - row['N2'], 'T4': ["EMA", "SMA"]}
        def rvi_neutral(market_df: pd.DataFrame, N1: int = 5, N2: float = 20, N3: float = -20, T4: str = "EMA") -> np.ndarray:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T4)
            return (rvi <= N2) & (rvi > N3)

        all_params_filter_price_vol['rvi_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [1.5, 4, 0.3], 'T3': ["EMA", "SMA"]}
        def rvi_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: float = 2.0, T3: str = "EMA") -> np.ndarray:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            rvi, _ = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=3, MA_Type=T3)
            upper_band, middle_band, lower_band = talib.BBANDS(rvi, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return (rvi <= upper_band) & (rvi > lower_band)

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

        all_params_filter_price_vol['rvi_signal_neutral_bb'] = {'N1': [8, 101, 3], 'N2': [3, 40, 3], 'N3': [1.5, 4, 0.3], 'T4': ["SMA"]}
        def rvi_signal_neutral_bb(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: float = 2.0, T4: str = "EMA") -> np.ndarray:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            _, signal_line = Relative_Vigor_Index(open, high, low, close, firstperiod=N1, secondperiod=N2, MA_Type=T4)
            upper_band, middle_band, lower_band = talib.BBANDS(signal_line, timeperiod=N1, nbdevup=N3, nbdevdn=N3)
            return (signal_line <= upper_band) & (signal_line > lower_band)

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
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            obv_ma = MA(obv, N1, T3)
            obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
            return obv > obv_ma_shift

        all_params_filter_volume_long['obv_ma_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            fast_ma = MA(obv, N1, T3)
            slow_ma = MA(obv, N2, T3)
            return fast_ma > slow_ma

        all_params_filter_volume_long['vpt_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            vpt_ma = MA(vpt, N1, T3)
            vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
            return vpt > vpt_ma_shift

        all_params_filter_volume_long['vpt_ma_fast_higher_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            fast_ma = MA(vpt, N1, T3)
            slow_ma = MA(vpt, N2, T3)
            return fast_ma > slow_ma

        all_params_filter_volume_long['ad_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def ad_higher_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            ad = talib.AD(high, low, close, volume)
            ad_ma = MA(ad, N1, T3)
            ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
            return ad > ad_ma_shift

        all_params_filter_volume_long['adosc_higher0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
        def adosc_higher0(market_df: pd.DataFrame, N1: int, N2: int):
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
            return adosc > 0

        all_params_filter_volume_long['pvi_higher_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def pvi_higher_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            pvi = PVI(close, volume)
            pvi_ma = MA(pvi, N1, T3)
            pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
            return pvi > pvi_ma_shift

        all_params_filter_volume_long['nvi_higher_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def nvi_higher_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            nvi = NVI(close, volume)
            nvi_ma = MA(nvi, N1, T3)
            nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
            return nvi > nvi_ma_shift

        all_params_filter_volume_long['pvi_higher_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def pvi_higher_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            pvi = PVI(close, volume_ma)
            pvi_ma = MA(pvi, N1, T3)
            return pvi > pvi_ma

        all_params_filter_volume_long['nvi_higher_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def nvi_higher_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            nvi = NVI(close, volume_ma)
            nvi_ma = MA(nvi, N1, T3)
            return nvi > nvi_ma

        all_params_filter_volume_long['mfi_higher_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def mfi_higher_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            mfi_ma = MA(mfi, N2, T3)
            return mfi > mfi_ma

        all_params_filter_volume_long['price_higher_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def price_higher_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
            vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
            return close > vwap_shift


    # 空头趋势过滤（量）
    if True:
        all_params_filter_volume_short['obv_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            obv_ma = MA(obv, N1, T3)
            obv_ma_shift = np.concatenate(([np.nan] * N2, obv_ma[:len(close) - N2]))
            return obv <= obv_ma_shift

        all_params_filter_volume_short['obv_ma_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def obv_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            fast_ma = MA(obv, N1, T3)
            slow_ma = MA(obv, N2, T3)
            return fast_ma <= slow_ma

        all_params_filter_volume_short['vpt_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            vpt_ma = MA(vpt, N1, T3)
            vpt_ma_shift = np.concatenate(([np.nan] * N2, vpt_ma[:len(close) - N2]))
            return vpt <= vpt_ma_shift

        all_params_filter_volume_short['vpt_ma_fast_lower_slow'] = {'N1': [8, 101, 3], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vpt_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vpt = VPT(close, volume)
            fast_ma = MA(vpt, N1, T3)
            slow_ma = MA(vpt, N2, T3)
            return fast_ma <= slow_ma

        all_params_filter_volume_short['ad_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def ad_lower_ma(market_df: pd.DataFrame, N1: int = 20, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            ad = talib.AD(high, low, close, volume)
            ad_ma = MA(ad, N1, T3)
            ad_ma_shift = np.concatenate(([np.nan] * N2, ad_ma[:len(close) - N2]))
            return ad <= ad_ma_shift

        all_params_filter_volume_short['adosc_lower0'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], "con": ('N1', 'N2', '*')}
        def adosc_lower0(market_df: pd.DataFrame, N1: int, N2: int):
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            adosc = talib.ADOSC(high, low, close, volume, fastperiod=N1, slowperiod=N2)
            return adosc <= 0

        all_params_filter_volume_short['pvi_lower_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def pvi_lower_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            pvi = PVI(close, volume)
            pvi_ma = MA(pvi, N1, T3)
            pvi_ma_shift = np.concatenate(([np.nan] * N2, pvi_ma[:len(close) - N2]))
            return pvi <= pvi_ma_shift

        all_params_filter_volume_short['nvi_lower_ma'] = {'N1': [8, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def nvi_lower_ma(market_df: pd.DataFrame, N1: int = 255, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            nvi = NVI(close, volume)
            nvi_ma = MA(nvi, N1, T3)
            nvi_ma_shift = np.concatenate(([np.nan] * N2, nvi_ma[:len(close) - N2]))
            return nvi <= nvi_ma_shift

        all_params_filter_volume_short['pvi_lower_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def pvi_lower_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            pvi = PVI(close, volume_ma)
            pvi_ma = MA(pvi, N1, T3)
            return pvi <= pvi_ma

        all_params_filter_volume_short['nvi_lower_ma_2'] = {'N1': [8, 101, 3], 'N2': [2, 50, 2], 'T3': ["EMA", "SMA"]}
        def nvi_lower_ma_2(market_df: pd.DataFrame, N1: int = 255, N2: int = 20, T3: str = "SMA") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N2, T3)
            nvi = NVI(close, volume_ma)
            nvi_ma = MA(nvi, N1, T3)
            return nvi <= nvi_ma

        all_params_filter_volume_short['mfi_lower_ma'] = {'N1': [8, 101, 3], 'N2': [0.2, 1.1, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def mfi_lower_ma(market_df: pd.DataFrame, N1: int = 14, N2: int = 6, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            mfi_ma = MA(mfi, N2, T3)
            return mfi <= mfi_ma

        all_params_filter_volume_short['price_lower_vwap'] = {'N1': [8, 101, 3], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def price_lower_vwap(market_df: pd.DataFrame, N1: int = 14, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T3)
            vwap_shift = np.concatenate(([np.nan] * N2, vwap[:len(close) - N2]))
            return close <= vwap_shift


    # 波动过滤（量）
    if True:
        all_params_filter_volume_vol['volume_higher_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def volume_higher_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N1, T3)
            volume_ma_shift = np.concatenate(([np.nan] * N2, volume_ma[:len(volume) - N2]))
            return volume > volume_ma_shift

        all_params_filter_volume_vol['volume_lower_ma'] = {'N1': [3, 101, 1], 'N2': [0, 0.3, 0.1], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def volume_lower_ma(market_df: pd.DataFrame, N1: int, N2: int = 0, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            volume_ma = MA(volume, N1, T3)
            volume_ma_shift = np.concatenate(([np.nan] * N2, volume_ma[:len(volume) - N2]))
            return volume <= volume_ma_shift

        all_params_filter_volume_vol['volume_ma_fast_higher_slow'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
            fast_ma = MA(volume, N1, T3)
            slow_ma = MA(volume, N2, T3)
            return fast_ma > slow_ma

        all_params_filter_volume_vol['volume_ma_fast_lower_slow'] = {'N1': [3, 101, 1], 'N2': [1.4, 3, 0.2], 'T3': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def volume_ma_fast_lower_slow(market_df: pd.DataFrame, N1: int, N2: int, T3: str = "SMA") -> np.ndarray:
            volume = market_df['volume'].values.astype(np.float64)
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
            volume = market_df['volume'].values.astype(np.float64)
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
            volume = market_df['volume'].values.astype(np.float64)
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
            volume = market_df['volume'].values.astype(np.float64)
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
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return (mfi <= N2) & (mfi > N3)

        all_params_filter_volume_vol['mfi_neutral_bb'] = {'N1': [8, 101, 2], 'N2': [1.5, 4, 0.3]}
        def mfi_neutral_bb(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            upper_band, middle_band, lower_band = talib.BBANDS(mfi, timeperiod=N1, nbdevup=N2, nbdevdn=N2)
            return (mfi <= upper_band) & (mfi > lower_band)

        all_params_filter_volume_long['mfi_overbought'] = {'N1': [8, 101, 2], 'N2': [20, 81, 5]}
        def mfi_overbought(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return mfi > N2

        all_params_filter_volume_short['mfi_oversold'] = {'N1': [8, 101, 2], 'N2': [20, 81, 5]}
        def mfi_oversold(market_df: pd.DataFrame, N1: int, N2: float) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return mfi <= N2

        all_params_filter_volume_vol['vwap_neutral'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vwap_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str="SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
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
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T4)
            atr = talib.ATR(high, low, close, timeperiod=N2)
            upper_channel = vwap + atr * N3
            return close > upper_channel

        all_params_filter_volume_short['vwap_oversold'] = {'N1': [8, 101, 3], 'N2': [0.3, 1.2, 0.2], 'N3': [1.5, 4, 0.3], 'T4': ["EMA", "SMA"], "con": ('N1', 'N2', '*')}
        def vwap_oversold(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str="SMA") -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            vwap = VWAP(high, low, close, volume, timeperiod=N1, MA_Type=T4)
            atr = talib.ATR(high, low, close, timeperiod=N2)
            lower_channel = vwap - atr * N3
            return close <= lower_channel

    # 背离过滤（量）
    if True:
        all_params_filter_volume_long['obv_bullish_divergence'] = {'N1': [3, 101, 1]}
        def obv_bullish_divergence(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return (bullish_divergence_express(close, obv, lookback=N1) == 1) | (bearish_divergence_express(close, obv, lookback=N1) == 1)

        all_params_filter_volume_long['obv_bullish_divergence_2'] = {'N1': [3, 101, 1]}
        def obv_bullish_divergence_2(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return bullish_divergence_express(close, obv, lookback=N1) == 1

        # all_params_filter_volume_long['obv_bullish_divergence_3'] = {'N1': [3, 101, 1]}
        def obv_bullish_divergence_3(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return bearish_divergence_express(close, obv, lookback=N1) == 1

        all_params_filter_volume_long['mfi_bullish_divergence'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bullish_divergence(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return (bullish_divergence_express(close, mfi, lookback=N2) == 1) | (bearish_divergence_express(close, mfi, lookback=N2) == 1)

        all_params_filter_volume_long['mfi_bullish_divergence_2'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bullish_divergence_2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return bullish_divergence_express(close, mfi, lookback=N2) == 1

        # all_params_filter_volume_long['mfi_bullish_divergence_3'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bullish_divergence_3(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return bearish_divergence_express(close, mfi, lookback=N2) == 1

        all_params_filter_volume_short['obv_bearish_divergence'] = {'N1': [3, 101, 1]}
        def obv_bearish_divergence(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return (bullish_divergence_express(close, obv, lookback=N1) == -1) | (bearish_divergence_express(close, obv, lookback=N1) == -1)

        all_params_filter_volume_short['obv_bearish_divergence_2'] = {'N1': [3, 101, 1]}
        def obv_bearish_divergence_2(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return bullish_divergence_express(close, obv, lookback=N1) == -1

        # all_params_filter_volume_short['obv_bearish_divergence_3'] = {'N1': [3, 101, 1]}
        def obv_bearish_divergence_3(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            obv = talib.OBV(close, volume)
            return bearish_divergence_express(close, obv, lookback=N1) == -1

        all_params_filter_volume_short['mfi_bearish_divergence'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bearish_divergence(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return (bullish_divergence_express(close, mfi, lookback=N2) == -1) | (bearish_divergence_express(close, mfi, lookback=N2) == -1)

        all_params_filter_volume_short['mfi_bearish_divergence_2'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bearish_divergence_2(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return bullish_divergence_express(close, mfi, lookback=N2) == -1

        # all_params_filter_volume_short['mfi_bearish_divergence_3'] = {'N1': [3, 101, 1], 'N2': [0.5, 2, 0.3], "con": ('N1', 'N2', '*')}
        def mfi_bearish_divergence_3(market_df: pd.DataFrame, N1: int, N2: int) -> np.ndarray:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64)
            mfi = talib.MFI(high, low, close, volume, timeperiod=N1)
            return bearish_divergence_express(close, mfi, lookback=N2) == -1

    # 量价相关
    if True:
        all_params_filter_volume_vol['price_up_volume_up'] = {'N1': [8, 101, 3], 'N2': [3, 101, 3]}


        def price_up_volume_up(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
            """价格上涨且成交量大于N1日均量，表示量价配合良好"""
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_up = close > talib.SMA(close, N1)
            volume_up = volume > talib.SMA(volume, N2)
            return price_up & volume_up


        all_params_filter_volume_vol['price_down_volume_up'] = {'N1': [8, 101, 3], 'N2': [3, 101, 3]}


        def price_down_volume_up(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
            """价格下跌但成交量大于N1日均量，表示恐慌性抛售"""
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_down = close <= talib.SMA(close, N1)
            volume_up = volume > talib.SMA(volume, N2)
            return price_down & volume_up


        all_params_filter_volume_vol['price_up_volume_down'] = {'N1': [8, 101, 3], 'N2': [3, 101, 3]}


        def price_up_volume_down(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
            """价格上涨但成交量小于N1日均量，表示上涨动能不足"""
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_up = close > talib.SMA(close, N1)
            volume_down = volume <= talib.SMA(volume, N2)
            return price_up & volume_down


        all_params_filter_volume_vol['price_down_volume_down'] = {'N1': [8, 101, 3], 'N2': [3, 101, 3]}


        def price_down_volume_down(market_df: pd.DataFrame, N1: int = 14, N2: int = 14) -> np.ndarray:
            """价格下跌且成交量小于N1日均量，表示下跌动能衰竭"""
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_down = close <= talib.SMA(close, N1)
            volume_down = volume <= talib.SMA(volume, N2)
            return price_down & volume_down


        all_params_filter_volume_vol['price_up_corr_up'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def price_up_corr_up(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            if T2 == "Pearson":
                corr = talib.CORREL(close, volume, timeperiod=N1)
            else:
                arr = market_df[['close', 'volume']].values
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n > 0) & (corr > 0)


        all_params_filter_volume_vol['price_down_corr_up'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def price_down_corr_up(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            if T2 == "Pearson":
                corr = talib.CORREL(close, volume, timeperiod=N1)
            else:
                arr = market_df[['close', 'volume']].values
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n <= 0) & (corr > 0)


        all_params_filter_volume_vol['price_up_corr_down'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def price_up_corr_down(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            if T2 == "Pearson":
                corr = talib.CORREL(close, volume, timeperiod=N1)
            else:
                arr = market_df[['close', 'volume']].values
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n > 0) & (corr <= 0)


        all_params_filter_volume_vol['price_down_corr_down'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def price_down_corr_down(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            if T2 == "Pearson":
                corr = talib.CORREL(close, volume, timeperiod=N1)
            else:
                arr = market_df[['close', 'volume']].values
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n <= 0) & (corr <= 0)


        all_params_filter_volume_vol['return_up_corr_up'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def return_up_corr_up(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            if T2 == "Pearson":
                corr = talib.CORREL(price_change, volume, timeperiod=N1)
            else:
                arr = np.array([price_change, volume]).T
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n > 0) & (corr > 0)


        all_params_filter_volume_vol['return_down_corr_up'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def return_down_corr_up(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            if T2 == "Pearson":
                corr = talib.CORREL(price_change, volume, timeperiod=N1)
            else:
                arr = np.array([price_change, volume]).T
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n <= 0) & (corr > 0)


        all_params_filter_volume_vol['return_up_corr_down'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}

        def return_up_corr_down(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            if T2 == "Pearson":
                corr = talib.CORREL(price_change, volume, timeperiod=N1)
            else:
                arr = np.array([price_change, volume]).T
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n > 0) & (corr <= 0)


        all_params_filter_volume_vol['return_down_corr_down'] = {'N1': [8, 101, 1], 'T2': ["Pearson", ]}


        def return_down_corr_down(market_df: pd.DataFrame, N1: int = 14, T2: str = "Pearson") -> np.ndarray:
            close = market_df['close'].values
            volume = market_df['volume'].values.astype(np.float64).astype(np.float64)
            price_change = np.zeros_like(close)
            price_change[1:] = (close[1:] / close[:-1] - 1)
            if T2 == "Pearson":
                corr = talib.CORREL(price_change, volume, timeperiod=N1)
            else:
                arr = np.array([price_change, volume]).T
                windows = sliding_window_view(arr, window_shape=N1, axis=0)
                corr = np.array([spearmanr(w[0], w[1])[0] for w in windows])
                corr = np.concatenate(([np.nan] * (N1 - 1), corr))
            price_change_n = np.zeros_like(close)
            price_change_n[N1:] = (close[N1:] / close[:-N1] - 1)
            return (price_change_n <= 0) & (corr <= 0)


all_params_filter_comb_long = {}
all_params_filter_comb_short = {}
# 组合过滤
if True:

    # 组合多头过滤
    if True:
        all_params_filter_comb_long['mfi_bullish_divergence_with_stoch_d_neutral'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 1.7, 0.3], 'N4': [0.5, 0.91, 0.2],
            'N5': lambda row: row['N4'], 'N6': [65, 91, 5], 'N7': lambda row: 100 - row['N6'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N3', 'N4', '*')]
        }
        def mfi_bullish_divergence_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: float, N7: float) -> np.ndarray:
            cond1 = mfi_bullish_divergence(market_df, N1=N1, N2=N2)
            cond2 = stoch_d_neutral(market_df, N1=N3, N2=N4, N3=N5, N4=N6, N5=N7)
            return cond1 & cond2
        all_params_filter_comb_long['mfi_bullish_divergence_with_stoch_d_dn'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 1.7, 0.3], 'N4': [0.5, 0.91, 0.2],
            'N5': lambda row: row['N4'], 'N6': [30, 76, 5], 'N7': lambda row: 100 - row['N6'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N3', 'N4', '*')]
        }
        def mfi_bullish_divergence_with_stoch_d_dn(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: float, N7: float) -> np.ndarray:
            cond1 = mfi_bullish_divergence(market_df, N1=N1, N2=N2)
            cond2 = stoch_d_oversold(market_df, N1=N3, N2=N4, N3=N5, N4=N6)

            return cond1 & cond2

        all_params_filter_comb_long['mfi_bullish_divergence_with_smi_d_neutral'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 1.7, 0.3], 'N4': [0.2, 0.9, 0.2],
            'N5': lambda row: row['N3'], 'N6': [5, 21, 5], 'N7': lambda row: - row['N6'], 'T8': ["EMA"],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*')]
        }
        def mfi_bullish_divergence_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: float, N7: float, T8: str) -> np.ndarray:
            cond1 = mfi_bullish_divergence(market_df, N1=N1, N2=N2)
            cond2 = smi_d_neutral(market_df, N1=N3, N2=N4, N3=N5, N4=N6, N5=N7, T6=T8)
            return cond1 & cond2

        all_params_filter_comb_long['smacd_higher_signal_with_stoch_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N5'], 'N7': [60, 81, 10], 'N8': lambda row: 100 - row['N7'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def smacd_higher_signal_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float) -> np.ndarray:
            cond1 = smacd_higher_signal(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = stoch_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8)
            return cond1 & cond2

        all_params_filter_comb_long['smacd_higher_signal_with_smi_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N4'], 'N7': [5, 21, 5], 'N8': lambda row: - row['N7'], 'T9': ["EMA"],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def smacd_higher_signal_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float, T9: str) -> np.ndarray:
            cond1 = smacd_higher_signal(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = smi_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8, T6=T9)
            return cond1 & cond2

        all_params_filter_comb_long['macd_histogram_bullish_divergence_2_with_stoch_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N5'], 'N7': [60, 81, 10], 'N8': lambda row: 100 - row['N7'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N4', 'N5', '*')]
        }
        def macd_histogram_bullish_divergence_2_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float) -> np.ndarray:
            cond1 = macd_histogram_bullish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = stoch_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8)
            return cond1 & cond2

        all_params_filter_comb_long['mfi_bullish_divergence_with_volume_ma_fast_higher_slow'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 2.1, 0.2], 'N4': [1.2, 2.3, 0.2], 'T5': ['SMA'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N3', 'N4', '*')]
        }
        def mfi_bullish_divergence_with_volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, T5: str) -> np.ndarray:
            cond1 = mfi_bullish_divergence(market_df, N1=N1, N2=N2)
            cond2 = volume_ma_fast_higher_slow(market_df, N1=N3, N2=N4, T3=T5)
            return cond1 & cond2

        all_params_filter_comb_long['macd_histogram_bullish_divergence_2_with_volume_ma_fast_higher_slow'] = {
            'N1': [20, 101, 4], 'N2': [1.5, 3.1, 0.5], 'N3': [0.2, 0.9, 0.2],
            'N4': [0.8, 1.5, 0.2], 'N5': [1.4, 2.3, 0.2], 'T6': ['SMA'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N4', 'N5', '*')]
        }
        def macd_histogram_bullish_divergence_2_with_volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, T6: str) -> np.ndarray:
            cond1 = macd_histogram_bullish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = volume_ma_fast_higher_slow(market_df, N1=N4, N2=N5, T3=T6)
            return cond1 & cond2

        all_params_filter_comb_long['smi_overbought_with_volume_in_higher_price'] = {
            'N1': [20, 101, 5], 'N2': [0.2, 0.9, 0.2], 'N3': [-20, 21, 10], 'T4': ["SMA"], 'N5': [0.6, 1.5, 0.2], 'N6': [0.3, 0.71, 0.1],
            "con": [('N1', 'N2', '*'), ('N1', 'N5', '*')]
        }
        def smi_overbought_with_volume_in_higher_price(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str, N5: int, N6: float) -> np.ndarray:
            cond1 = smi_overbought(market_df, N1=N1, N2=N2, N3=N3, T4=T4)
            cond2 = volume_in_higher_price(market_df, N1=N5, N2=N6)
            return cond1 & cond2

        all_params_filter_comb_long['macd_bullish_divergence_2_with_smi_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N4'], 'N7': [5, 21, 5], 'N8': lambda row: - row['N7'], 'T9': ["EMA"],
            'con': [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def macd_bullish_divergence_2_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float, T9: str) -> np.ndarray:
            cond1 = macd_bullish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = smi_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8, T6=T9)
            return cond1 & cond2

    # 组合空头过滤
    if True:
        all_params_filter_comb_short['mfi_bearish_divergence_2_with_stoch_d_neutral'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 1.7, 0.3], 'N4': [0.2, 0.9, 0.2],
            'N5': lambda row: row['N4'], 'N6': [65, 81, 5], 'N7': lambda row: 100 - row['N6'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*')]
        }
        def mfi_bearish_divergence_2_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: float, N7: float) -> np.ndarray:
            cond1 = mfi_bearish_divergence_2(market_df, N1=N1, N2=N2)
            cond2 = stoch_d_neutral(market_df, N1=N3, N2=N4, N3=N5, N4=N6, N5=N7)
            return cond1 & cond2

        all_params_filter_comb_short['mfi_bearish_divergence_2_with_smi_d_neutral'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 1.7, 0.3], 'N4': [0.2, 0.9, 0.2],
            'N5': lambda row: row['N3'], 'N6': [5, 21, 5], 'N7': lambda row: - row['N6'], 'T8': ["EMA"],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*')]
        }
        def mfi_bearish_divergence_2_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: float, N7: float, T8: str) -> np.ndarray:
            cond1 = mfi_bearish_divergence_2(market_df, N1=N1, N2=N2)
            cond2 = smi_d_neutral(market_df, N1=N3, N2=N4, N3=N5, N4=N6, N5=N7, T6=T8)
            return cond1 & cond2

        all_params_filter_comb_short['smacd_lower_signal_with_stoch_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N5'], 'N7': [60, 81, 10], 'N8': lambda row: 100 - row['N7'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def smacd_lower_signal_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float) -> np.ndarray:
            cond1 = smacd_lower_signal(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = stoch_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8)
            return cond1 & cond2

        all_params_filter_comb_short['smacd_lower_signal_with_smi_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N4'], 'N7': [5, 21, 5], 'N8': lambda row: - row['N7'], 'T9': ["EMA"],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def smacd_lower_signal_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float, T9: str) -> np.ndarray:
            cond1 = smacd_lower_signal(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = smi_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8, T6=T9)
            return cond1 & cond2

        all_params_filter_comb_short['macd_histogram_bearish_divergence_2_with_stoch_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N5'], 'N7': [60, 81, 10], 'N8': lambda row: 100 - row['N7'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N4', 'N5', '*')]
        }
        def macd_histogram_bearish_divergence_2_with_stoch_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float) -> np.ndarray:
            cond1 = macd_histogram_bearish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = stoch_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8)
            return cond1 & cond2

        all_params_filter_comb_short['mfi_bearish_divergence_2_with_volume_ma_fast_higher_slow'] = {
            'N1': [20, 101, 4], 'N2': [0.2, 0.9, 0.2], 'N3': [0.4, 2.1, 0.2], 'N4': [1.2, 2.3, 0.2], 'T5': ['SMA'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N3', 'N4', '*')]
        }
        def mfi_bearish_divergence_2_with_volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, T5: str) -> np.ndarray:
            cond1 = mfi_bearish_divergence_2(market_df, N1=N1, N2=N2)
            cond2 = volume_ma_fast_higher_slow(market_df, N1=N3, N2=N4, T3=T5)
            return cond1 & cond2

        all_params_filter_comb_short['macd_histogram_bearish_divergence_2_with_volume_ma_fast_higher_slow'] = {
            'N1': [20, 101, 4], 'N2': [1.5, 3.1, 0.5], 'N3': [0.2, 0.9, 0.2],
            'N4': [0.8, 1.5, 0.2], 'N5': [1.4, 2.3, 0.2], 'T6': ['SMA'],
            "con": [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N4', 'N5', '*')]
        }
        def macd_histogram_bearish_divergence_2_with_volume_ma_fast_higher_slow(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, T6: str) -> np.ndarray:
            cond1 = macd_histogram_bearish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = volume_ma_fast_higher_slow(market_df, N1=N4, N2=N5, T3=T6)
            return cond1 & cond2

        all_params_filter_comb_short['smi_oversold_with_volume_in_higher_price'] = {
            'N1': [20, 101, 5], 'N2': [0.2, 0.9, 0.2], 'N3': [-20, 21, 10], 'T4': ["SMA"], 'N5': [0.6, 1.5, 0.2], 'N6': [0.3, 0.71, 0.1],
            "con": [('N1', 'N2', '*'), ('N1', 'N5', '*')]
        }
        def smi_oversold_with_volume_in_higher_price(market_df: pd.DataFrame, N1: int, N2: int, N3: float, T4: str, N5: int, N6: float) -> np.ndarray:
            cond1 = smi_oversold(market_df, N1=N1, N2=N2, N3=N3, T4=T4)
            cond2 = volume_in_higher_price(market_df, N1=N5, N2=N6)
            return cond1 & cond2

        all_params_filter_comb_short['macd_bearish_divergence_2_with_smi_d_neutral'] = {
            'N1': [20, 101, 5], 'N2': [1.5, 2.6, 0.5], 'N3': [0.2, 0.9, 0.3], 'N4': [0.7, 1.4, 0.3], 'N5': [0.2, 0.9, 0.2],
            'N6': lambda row: row['N4'], 'N7': [5, 21, 5], 'N8': lambda row: - row['N7'], 'T9': ["EMA"],
            'con': [('N1', 'N2', '*'), ('N1', 'N3', '*'), ('N1', 'N4', '*'), ('N1', 'N5', '*')]
        }
        def macd_bearish_divergence_2_with_smi_d_neutral(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, N6: int, N7: float, N8: float, T9: str) -> np.ndarray:
            cond1 = macd_bearish_divergence_2(market_df, N1=N1, N2=N2, N3=N3)
            cond2 = smi_d_neutral(market_df, N1=N4, N2=N5, N3=N6, N4=N7, N5=N8, T6=T9)
            return cond1 & cond2
