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
            atr = talib.ATR(high, low, close,
                            timeperiod=atr_timeperiod)  # ATR(high, low, close, timeperiod=atr_timeperiod)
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
            close_shift_n = np.concatenate(([np.nan] * timeperiod, close[:n - timeperiod]))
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



# 趋势过滤池(trend)
if True:

    """过滤条件函数"""

    _trend_ma = {}
    _trend_dif = {}
    _trend_both = {}


    def get_all_params_trend():
        return {
            **_trend_ma,
            **_trend_dif,
            **_trend_both
        }


    # 趋势过滤（价）
    if True:
        def _hurst_rolling(close: np.ndarray, window: int, max_lag: int = 20) -> np.ndarray:
            """滚动 Hurst 指数（方差图法：std(P_t - P_{t-l}) ∝ l^H，斜率即 H）。"""
            lags = np.arange(2, max_lag + 1)
            log_lags = np.log(lags)

            def _h(x: np.ndarray) -> float:
                tau = np.array([np.std(x[l:] - x[:-l]) for l in lags])
                if np.any(tau <= 0):
                    return np.nan
                return np.polyfit(log_lags, np.log(tau), 1)[0]

            return pd.Series(np.log(close)).rolling(window).apply(_h, raw=True).values


        _trend_ma['adx_higher_threshold'] = {'N1': ["logspace", [1.1, 2.2, 20]], 'F2': ["arange", [5, 31, 5]], 'B3': [True, False]}
        def adx_higher_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            threshold = F2
            if B3:
                true_cond = adx >= threshold
            else:
                true_cond = adx <= threshold
            return {"price^signal_bool": true_cond, "signal1^adx": adx, "signal2^threshold": threshold}

        _trend_dif['adx_dif_higher0'] = {'N1': ["logspace", [1.1, 2.2, 20]], 'N2': ['arange', [20, 61, 10]], 'B3': [True, False]}
        def adx_dif_higher0(market_df: pd.DataFrame, N1: int, N2: int, B3: bool=True) -> dict:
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


        _trend_ma['adx_up_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['arange', [100, 301, 30]], 'F3': [0.4, 0.5, 0.6, 0.7, 0.8], 'B4': [True, False]}
        def adx_up_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool = True) -> dict:
            assert isinstance(B4, bool), 'B4 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            result = Up_High_Period(adx, timeperiod=N2, nup=F3, direction_long=B4, array_name="adx")
            return result

        _trend_ma['aroon_mean_ma_higher_threshold'] = {'N1': ["logspace", [1.2, 2.3, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F3': ["arange", [15, 41, 5]], 'B4': [True, False]}
        def aroon_mean_ma_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool=True) -> dict:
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


        _trend_ma['trend_r2_threshold'] = {'N1': ["logspace", [1.3, 2.0, 8]], 'F2': ["arange", [0.2, 0.61, 0.1]], 'B3': [True, False]}
        def trend_r2_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            """趋势R²：对数价格对时间回归的决定系数。B3=True: >=F2 判趋势市。"""
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            close = market_df['close'].values
            # 一元回归 R² ≡ 与时间的 Pearson 相关系数平方（向量化等价实现）
            log_close = pd.Series(np.log(close))
            c_diff = close.pct_change(N1)*100/N1
            c_ret = close.pct_change()
            t = pd.Series(np.arange(len(close), dtype=float))
            trend_r2 = (log_close.rolling(N1).corr(t) ** 2).values
            trend_r2 *= abs(c_diff).values
            threshold = talib.STDDEV(c_ret,N1)*100
            if B3:
                true_cond = trend_r2 >= threshold
            else:
                true_cond = trend_r2 <= threshold
            return {"price^signal_bool": true_cond, "signal1^trend_r2": trend_r2, "signal1^threshold": threshold}

        _trend_ma['hurst_threshold'] = {'N1': ["logspace", [2.0, 2.5, 6]], 'F2': ["arange", [0.4, 0.61, 0.05]], 'B3': [True, False]}
        def hurst_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            """Hurst 指数。B3=True: >=F2 判持续/趋势；B3=False: <=F2 判均值回归。"""
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            close = market_df['close'].values
            hurst = _hurst_rolling(close, N1)
            threshold = F2
            if B3:
                true_cond = hurst >= threshold
            else:
                true_cond = hurst <= threshold
            return {"price^signal_bool": true_cond, "signal1^hurst": hurst, "signal1^threshold": threshold}

        _trend_ma['choppiness_threshold'] = {'N1': ["logspace", [1.0, 1.7, 8]], 'F2': ["arange", [35, 60.1, 5]], 'B3': [True, False]}
        def choppiness_threshold(market_df: pd.DataFrame, N1: int, F2: float, B3: bool = True) -> dict:
            """Choppiness 震荡指数。B3=True: >=F2 判震荡市；B3=False: <=F2 判趋势市。"""
            assert isinstance(B3, bool), 'B3 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            prev_close = np.roll(close, 1)
            prev_close[0] = np.nan
            tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
            tr_s = pd.Series(tr)
            atr_sum = tr_s.rolling(N1).sum()
            hh = pd.Series(high).rolling(N1).max()
            ll = pd.Series(low).rolling(N1).min()
            rng = (hh - ll).replace(0, np.nan)
            chop = (100 * np.log10(atr_sum / rng) / np.log10(N1)).values
            threshold = F2
            if B3:
                true_cond = chop >= threshold
            else:
                true_cond = chop <= threshold
            return {"price^signal_bool": true_cond, "signal1^choppiness": chop, "signal1^threshold": threshold}

