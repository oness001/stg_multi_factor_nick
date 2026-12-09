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

            delta = np.diff(close)
            gain = np.where(delta > 0, delta, 0.0)
            loss = np.where(delta < 0, -delta, 0.0)
            gain = np.concatenate(([np.nan], gain))
            loss = np.concatenate(([np.nan], loss))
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
            gain = np.where(delta > 0, delta, 0.0)
            loss = np.where(delta < 0, -delta, 0.0)
            gain = np.concatenate(([np.nan], gain))
            loss = np.concatenate(([np.nan], loss))
            avg_gain = MA(gain, timeperiod, "EMA")
            avg_loss = MA(loss, timeperiod, "EMA")
            avg_gnl = avg_gain + avg_loss
            
            mask = avg_gnl > 1e-11
            cmo = np.zeros_like(avg_gain, dtype=np.float64)
            cmo[mask] = 100 * (avg_gain[mask] - avg_loss[mask]) / avg_gnl[mask]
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
            direction = np.zeros(n, dtype=np.int8)     # 1=多头，-1=空头
            # 初始值（默认从多头开始）
            start = timeperiod - 1
            direction[start] = 1
            supertrend[start] = lower_band[start]
            # 后续值
            for i in range(timeperiod, n):
                if direction[i - 1] == 1:              # 上一个 bar 是多头
                    final_lower = max(lower_band[i], supertrend[i - 1])
                    if close[i] <= final_lower:        # 反转为空头
                        direction[i] = -1
                        supertrend[i] = upper_band[i]
                    else:                              # 保持多头
                        direction[i] = 1
                        supertrend[i] = final_lower
                else:                                  # 上一个 bar 是空头
                    final_upper = min(upper_band[i], supertrend[i - 1])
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
            n = len(close)
            if n < 2:
                return np.full(n, np.nan, dtype=np.float64)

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
            n = len(close)
            if n < timeperiod + 1:
                return np.full(n, np.nan, dtype=np.float64)

            delta_rms = RMS(close, timeperiod, MA_Type)
            # 每 timeperiod 期的收益率
            close_shift_n = np.concatenate(([np.nan] * timeperiod, close[:n-timeperiod]))
            delta_n = close - close_shift_n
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
            direction = np.sign(np.diff(close, prepend=close[:1]))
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
            if v0 in ["100-", "0-", "="]:
                pass
            elif v0 == "arange":
                static_params[k] = list(np.arange(*v[1]))
            elif v0 == "linspace":
                static_params[k] = list(np.linspace(*v[1]))
            elif v0 == "logspace":
                static_params[k] = list(np.logspace(*v[1]))
            elif v0 == "*arange":
                static_params["_"+k] = list(np.arange(*v[2]))
            elif v0 == "*linspace":
                static_params["_"+k] = list(np.linspace(*v[2]))
            elif v0 == "*logspace":
                static_params["_"+k] = list(np.logspace(*v[2]))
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
                values = df[v[1]] * df["_"+k]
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
        upper_channel, middle_channel, _ = KChannels(array, array, array, timeperiod=timeperiod, atr_timeperiod=int((timeperiod+1)/2), multiplier=multiplier)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossover(array, upper_channel)] = 1
        result[crossunder(array, middle_channel)] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, "signal1^upper_channel": upper_channel, "signal1^middle_channel": middle_channel}

    def KC_Short_Period(array: np.ndarray, timeperiod: int, multiplier: float, array_name: str) -> dict:
        _, middle_channel, lower_channel = KChannels(array, array, array, timeperiod=timeperiod, atr_timeperiod=int((timeperiod+1)/2), multiplier=multiplier)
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
        result[crossover(array, array_ma)|(crossover(array, threshold)&(array > array_ma))] = 1
        result[crossunder(array, threshold)|(crossunder(array, array_ma)&(array < threshold))] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == 1, f"signal1^{array_name}": array, f"signal1^{array_name}_ma": array_ma, "signal1^threshold": threshold}

    def MA_Threshold_Short_Period(array: np.ndarray, timeperiod: int, threshold: float, array_name: str) -> dict:
        array_ma = talib.SMA(array, timeperiod)
        result = np.full_like(array, fill_value=np.nan, dtype=np.float16)
        result[crossunder(array, array_ma)|(crossunder(array, threshold)&(array < array_ma))] = -1
        result[crossover(array, threshold)|(crossover(array, array_ma)&(array > threshold))] = 0
        result = ffill_numpy(result)
        result = np.nan_to_num(result, nan=0)
        return {"price^signal_bool": result == -1, f"signal1^{array_name}": array, f"signal1^{array_name}_ma": array_ma, "signal1^threshold": threshold}


    def is_true_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}

    def is_false_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([False] * len(market_df))
        return {"price^signal_bool": result}

# 有界相对振荡过滤池(kdj)
# rvi>stochrsi>smi=stoch
# SMA>EMA
# BB_Long_Period>MA_Threshold_Long_Period>KC_Long_Period
# hist>j>k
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
        _kdj_long_ma_bb['stoch_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_ma_bb['stoch_d_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_dif_bb['stoch_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_hist_0['stoch_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'F6': ["arange", [-2.5, 2.6, 0.5]]}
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
        _kdj_long_hist_bb['stoch_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_ma_bb['smi_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
        def smi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Long_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result

        # _kdj_long_dif_0['smi_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        _kdj_long_dif_0['smi_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': ["arange", [-5, 6, 1]]}
        def smi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F5}

        # _kdj_long_dif_bb['smi_j_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_long_dif_bb['smi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
        def smi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}

        # _kdj_long_hist_0['smi_hist_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-3, 3.1, 0.6]}
        _kdj_long_hist_0['smi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-3, 3.1, 0.6]]}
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
        _kdj_long_hist_bb['smi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_ma_bb['rvi_k_in_bb_long_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_dif_bb['rvi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_hist_0['rvi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-0.5, 0.6, 0.1]]}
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
        _kdj_long_hist_bb['rvi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_ma_bb['stochrsi_k_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
        def stochrsi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        # _kdj_long_dif_0['stochrsi_j_higher_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-6, 6.1, 1.2]}
        _kdj_long_dif_0['stochrsi_j_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-6, 6.1, 1.2]]}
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
        _kdj_long_dif_bb['stochrsi_j_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_long_hist_0['stochrsi_hist_higher_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'F7': ["arange", [-3, 3.1, 0.6]]}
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
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F7}

        # _kdj_long_hist_bb['stochrsi_hist_in_bb_long_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
        _kdj_long_hist_bb['stochrsi_hist_in_bb_long_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F8': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_ma_bb['stoch_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_ma_bb['stoch_d_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_dif_bb['stoch_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_hist_0['stoch_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'F6': ["arange", [-2.5, 2.6, 0.5]]}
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
        _kdj_short_hist_bb['stoch_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N2'], 'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_ma_bb['smi_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
        def smi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Short_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result

        # _kdj_short_dif_0['smi_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        _kdj_short_dif_0['smi_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'F5': ["arange", [-5, 6, 1]]}
        def smi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^threshold": F5}

        # _kdj_short_dif_bb['smi_j_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        _kdj_short_dif_bb['smi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
        def smi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}

        # _kdj_short_hist_0['smi_hist_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['*', 'N1', [0.15, 0.26, 0.025]], 'N3': ['*', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-3, 3.1, 0.6]}
        _kdj_short_hist_0['smi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-3, 3.1, 0.6]]}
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
        _kdj_short_hist_bb['smi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.1, 0.31, 0.05]], 'N3': ['*arange', 'N2', [2, 2.1, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_ma_bb['rvi_k_in_bb_short_period'] = {'N1': ["logspace", [1.2, 2.2, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F5': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_dif_bb['rvi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_hist_0['rvi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-0.5, 0.6, 0.1]]}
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
        _kdj_short_hist_bb['rvi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N2', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_ma_bb['stochrsi_k_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F6': ["arange", [1.2, 3.1, 0.3]]}
        def stochrsi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        # _kdj_short_dif_0['stochrsi_j_lower_threshold'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-6, 6.1, 1.2]}
        _kdj_short_dif_0['stochrsi_j_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': ["arange", [-6, 6.1, 1.2]]}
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
        _kdj_short_dif_bb['stochrsi_j_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F7': ["arange", [1.2, 3.1, 0.3]]}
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
        _kdj_short_hist_0['stochrsi_hist_lower_threshold'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'F7': ["arange", [-3, 3.1, 0.6]]}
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
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma, "signal1^hist": hist, "signal1^threshold": F7}

        # _kdj_short_hist_bb['stochrsi_hist_in_bb_short_period'] = {'N1': [100, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.3, 0.51, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
        _kdj_short_hist_bb['stochrsi_hist_in_bb_short_period'] = {'N1': ["logspace", [1.4, 2.3, 40]], 'N2': ['=', 'N1'], 'N3': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*arange', 'N3', [1.5, 2.6, 0.5]], 'F8': ["arange", [1.2, 3.1, 0.3]]}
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




"""研究方法"""
# 更新止损点研究、无信号出场、移动止损5倍atr
# 波动指标固定三到五个参数组合
# 主图指标、附图指标
# 观察趋势指标、看图风格（不能太滞后，是否适合做入场）、记录均持bar、
# 硬性筛选条件: 持仓稳定性>1 | "持仓比率%"[0.3~0.6] | "均持bars"[50~100]


"""研究结论"""
# 无其他出场干预的情况下,移动止损3.5倍atr一般持仓50-55个bars,移动止损4倍atr一般持仓60-70个bars,移动止损4.5倍atr一般持仓75-85个bars,移动止损5倍atr一般持仓90-110个bars
# ma_higher0 的持仓bars在130-150左右,dif_higher0 的持仓bars在80-100左右,hist_higher0 的持仓bars在65-75左右

# macd 的三个参数中，真正导致区别的是 slowperiod 和 signalperiod
# 同样的参数，持仓bars: k>j>hist

# rsi_dif200^100:
# tsi_dif^140^70    0.95
# aroon_dif^170^85  0.75
# ema_sma_dif^180   0.85
# stoch_j^200^100   0.85
# rvi_j^180^90      0.85
# roc_dif^160^80    0.80
# macd^70           0.80

# rsi_dif100^30:
# cmo_dif^110^33     0.98
# slope_dif^105^32   0.90
# cci_dif^115^35     0.85
# trix_dif^30^32     0.80
# smi_j^115^17^34    0.80
# stochrsi_j^120^36  0.78


"""思考"""
# 忽略新开仓（交易级风控）：
# 更新止损点（信号级风控）：更强调每个信号的质量，尤其适用于研究阶段；在多信号融合时，随着策略风格切换，更新止损点很有必要；可向量化实现，加速运算。
# 无信号出场有止损：筛选入场点
# 有信号出场无止损：筛选过滤条件

# 反转过滤：胜率高盈亏比低，均持bars较低
# 反转（左侧）过滤，趋势（右侧）入场？


if __name__ == "__main__":

    # ==================== 配对配置 ====================

    # 全品种列表
    CODE_ID_ALL = ["GCmain", "SImain", "CLmain", "HGmain",
                   "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZRmain", "ZCmain",
                   "HSImain", "HTImain", "ESmain", "NQmain"]

    # 市场数据频率（对应 market_data/{frequency} 目录名）
    FREQUENCY = "15min"
    # 相关性计算前剔除的预热 bar 数（约覆盖 buffer 10 天的 15min bar 数，剔除指标预热区间）
    WARMUP_BARS = 1000

    # 数据/时间配置
    filter_config = {
        "code_ids": ["GCmain", "SImain", "CLmain", "HGmain",
                    "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                    "HSImain", "HTImain", "ESmain", "NQmain"][:4],
        "test_start": datetime(2026, 1, 1),
        "test_end": datetime(2026, 8, 1),
        "buffer_days": 10,
    }

    # 基准信号：固定参数的完整 signal_id；测试信号：函数名 + 因子名，参数来自 generate_signal_ids 参数网格
    BENCHMARK_SIGNAL = {"signal_id": "stoch_k_higher_threshold^100^30^SMA^50", "factor_key": "signal1^k"}
    TEST_SIGNAL = {"func_name": "stochrsi_k_higher_threshold", "factor_key": "signal1^fastk"}
    # BENCHMARK_SIGNAL = {"signal_id": "stoch_k_higher_threshold^200^100^SMA^50", "factor_key": "signal1^k"}
    # TEST_SIGNAL = {"func_name": "stochrsi_k_higher_threshold", "factor_key": "signal1^fastk"}
    # BENCHMARK_SIGNAL = {"signal_id": "rsi_dif_higher_threshold^100^30^SMA^30^0", "factor_key": "signal1^rsi_dif"}
    # TEST_SIGNAL = {"func_name": "stochrsi_k_higher_threshold", "factor_key": "signal1^k"}
    # BENCHMARK_SIGNAL = {"signal_id": "rsi_dif_higher_threshold^200^100^SMA^100^0", "factor_key": "signal1^rsi_dif"}
    # TEST_SIGNAL = {"func_name": "stochrsi_k_higher_threshold", "factor_key": "signal1^k"}

    # ==================== 相关性配对工具 ====================

    # 以下函数为基准，计算剩余函数的参数相关性配对
    def rsi_ma_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        rsi_ma = MA(rsi, N2, T3)
        true_cond = rsi_ma > F4
        return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma, "signal1^threshold": F4}


    def rsi_ma_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        rsi_ma = MA(rsi, N2, T3)
        false_cond = rsi_ma < F4
        return {"price^signal_bool": false_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma, "signal1^threshold": F4}


    def rsi_dif_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        rsi_first_ma = MA(rsi, N2, T3)
        rsi_second_ma = MA(rsi_first_ma, N4, T3)
        rsi_dif = rsi_first_ma - rsi_second_ma
        true_cond = rsi_dif > F5
        return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma,
                "signal1^rsi_second_ma": rsi_second_ma,
                "signal1^rsi_dif": rsi_dif, "signal1^threshold": F5}


    def rsi_hist_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int,
                                  F6: float) -> dict:
        close = market_df['close'].values
        rsi = talib.RSI(close, timeperiod=N1)
        rsi_first_ma = MA(rsi, N2, T3)
        rsi_second_ma = MA(rsi_first_ma, N4, T3)
        rsi_dif = rsi_first_ma - rsi_second_ma
        rsi_dif_ma = MA(rsi_dif, N5, T3)
        hist = rsi_dif - rsi_dif_ma
        true_cond = hist > F6
        return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_first_ma": rsi_first_ma,
                "signal1^rsi_second_ma": rsi_second_ma,
                "signal1^rsi_dif": rsi_dif, "signal1^rsi_dif_ma": rsi_dif_ma, "signal1^hist": hist,
                "signal1^threshold": F6}


    pool_module = sys.modules[__name__]

    def get_market_data_path(code_id: str, frequency: str) -> str:
        """按品种与频率拼出行情 CSV 路径"""
        MARKET_DATA_PATHS = {
            code_id: rf"D:\lizhaoxu\code\quick_backtest\market_data\{frequency}\comex_{code_id}_{frequency}.csv"
            for code_id in CODE_ID_ALL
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

        # logger.info(market_df.head(3))
        # logger.info(market_df.tail(3))

        return market_df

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

    # ==================== 相关性配对 ====================

    def compute_factor_array(
        market_df: pd.DataFrame,
        signal_id: str,
        factor_key: str,
    ) -> np.ndarray:
        """
        计算单个信号在指定因子名下的序列（不生成 signal_bool，供因子相关性配对使用）
        """
        func_name, *func_params = split_signal_name(signal_id)
        func = getattr(pool_module, func_name, None)
        if func is None:
            raise ValueError(f"Function {func_name} not found")
        return func(market_df, *func_params)[factor_key]

    def find_best_matched_params(
        market_df_full: pd.DataFrame,
        benchmark_factor: np.ndarray,
        test_factor_key: str,
        test_signal_ids: list,
        warmup_bars: int,
    ) -> Tuple[Optional[str], Optional[float]]:
        """
        指标参数相关性配对：遍历测试信号的所有参数组合，
        找出与基准因子序列相关性最高（最大正相关）的一组参数。

        Returns:
            (best_signal_id, best_corr)；若所有组合均无正相关，返回 (None, None)
        """
        benchmark_valid = benchmark_factor[warmup_bars:]
        best_signal_id, best_corr = None, 0.0
        for signal_id in test_signal_ids:
            test_factor = compute_factor_array(market_df_full, signal_id, test_factor_key)
            corr = np.corrcoef(benchmark_valid, test_factor[warmup_bars:])[0, 1]
            if np.isnan(corr):  # 指标预热不足等原因导致空值，跳过该参数组合
                continue
            if corr > best_corr:  # 只取正相关
                best_signal_id, best_corr = signal_id, corr

        if best_signal_id is None:
            return None, None
        return best_signal_id, best_corr

    def main():
        """指标参数相关性配对：为每个品种找出与基准因子最大正相关的测试信号参数"""

        # 展开测试信号的参数网格
        test_signal_ids = generate_signal_ids(TEST_SIGNAL["func_name"], get_all_params_kdj_long()[TEST_SIGNAL["func_name"]])
        logger.info(f"基准信号 [{BENCHMARK_SIGNAL['signal_id']}]")
        logger.info(f"测试信号 [{TEST_SIGNAL['func_name']}] 共 {len(test_signal_ids)} 组参数")

        results = []
        for code_id in filter_config["code_ids"]:
            # 加载行情数据
            market_path = get_market_data_path(code_id, FREQUENCY)
            market_df_full = load_market_data(
                filter_config["test_start"], filter_config["test_end"], market_path, filter_config["buffer_days"],
            )

            # 基准因子序列
            benchmark_factor = compute_factor_array(market_df_full, BENCHMARK_SIGNAL["signal_id"], BENCHMARK_SIGNAL["factor_key"])

            # 遍历参数组合，找出与基准因子最大正相关的一组参数
            best_signal_id, best_corr = find_best_matched_params(
                market_df_full, benchmark_factor,
                TEST_SIGNAL["factor_key"],
                test_signal_ids, WARMUP_BARS,
            )
            results.append({"code_id": code_id, "best_signal_id": best_signal_id, "best_corr": best_corr})
            logger.info(f"[{code_id}] best_corr = {best_corr}, best_signal_id = {best_signal_id}")

        # 汇总配对结果
        result_df = pd.DataFrame(results, columns=["code_id", "best_signal_id", "best_corr"])
        logger.info(f"配对结果汇总:\n{result_df}")

        return result_df

    main()
