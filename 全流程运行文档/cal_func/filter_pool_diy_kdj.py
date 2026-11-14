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

    def ffill_numpy(arr: np.ndarray, limit: Optional[int]=None) -> np.ndarray:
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

            co_diff = MA(close-open, fastk_period, MA_Type)
            hl_diff = MA(high-low, fastk_period, MA_Type)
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
            delta_n = np.diff(close, n=timeperiod, prepend=[np.nan]*timeperiod)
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
            {'N1': [10, 85, 5], 'F2': ['*', 'N1', [1.0, 3.0, 0.5]], 'T3': ["MA", "EMA", "WMA"],
                'N4': ['100-', 'N1'], 'N5': ['=', 'N1']}

        - N 开头 key: int 数值，[start, stop, step] 走 np.arange（左闭右开）
        - F 开头 key: float 数值，[start, stop, step] 走 np.arange（左闭右开）
        - T 开头 key: 字符串枚举，直接遍历 list
        - 若参数值首元素为运算符字符串，则表示引用其他参数，按 config 中 key 的书写顺序依次计算：
                - ['*', 'N1', [start, stop, step]]: 基础范围走 np.arange，最终值 = N1 * 基础值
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
            if v0 in ["*"]:
                static_params["_"+k] = list(np.arange(*v[2]))
            elif isinstance(v0, str):
                static_params[k] = list(v)
            else:
                static_params[k] = list(np.arange(*v))
        if not static_params:
            raise ValueError("至少包含一个静态参数")
        static_keys = list(static_params.keys())
        static_ranges = list(static_params.values())
        # 生成所有组合
        meshes = np.meshgrid(*static_ranges, indexing='ij')
        raveled = [m.ravel() for m in meshes]
        df = pd.DataFrame({k: raveled[i] for i, k in enumerate(static_keys)})
        # 应用所有约束
        for k, v in cfg.items():
            v0 = v[0]
            if v0 == "*":
                values = df[v[1]] * df["_"+k]
                if k.startswith("N"):
                    df[k] = np.where(values == 0, 0, np.maximum(2, np.round(values)).astype(int))
                elif k.startswith("F"):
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
        # 浮点数四舍五入
        float_cols = [k for k in cfg.keys() if k.startswith("F")]
        df[float_cols] = df[float_cols].round(4)
        # 转换为 list
        result_list = [list(row) for row in df.itertuples(index=False, name=None)]

        return result_list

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

    def increase(array: np.ndarray, timeperiod: int) -> np.ndarray:
        tp = max(1, round(timeperiod / 20))  # 大概取 13 ~ 21
        shift1 = np.concatenate(([np.nan], array[:-1]))
        shifttp = np.concatenate((np.full(tp, np.nan), array[:-tp]))
        return (array > shift1) & (array >= shifttp)

    def decrease(array: np.ndarray, timeperiod: int) -> np.ndarray:
        tp = max(1, round(timeperiod / 20))  # 大概取 13 ~ 21
        shift1 = np.concatenate(([np.nan], array[:-1]))
        shifttp = np.concatenate((np.full(tp, np.nan), array[:-tp]))
        return (array < shift1) & (array <= shifttp)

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
                "signal1^lower_channel": lower_band, "signal2^macd_line": macd_line, "signal2^signal_line": signal_line, "signal2^histogram": histogram}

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
                "signal1^lower_channel": lower_band, "signal2^macd_line": macd_line, "signal2^signal_line": signal_line, "signal2^histogram": histogram}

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


    def is_true_filter(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}

    def is_true_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}

    def is_false_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([False] * len(market_df))
        return {"price^signal_bool": result}

# kdj 过滤池
# 均持bars 大致在 50-80 左右
# 持仓稳定性 higher_threshold>BB_Long_Period>k_lower_d
# 夏普率 BB_Long_Period>higher_threshold>k_lower_d
# SMA>EMA
# BB_Long_Period_1>BB_Long_Period_2>MA_Threshold_Long_Period=BB_MACD_Long_Period(参数过多)>KC_Long_Period
# rvi>stochrsi>smi>stoch>kdj
# hist>j>k>d
if True:

    """过滤条件函数"""

    all_params_filter_kdj_long = {}
    all_params_filter_kdj_short = {}


    # 多头趋势过滤（价）
    if True:
        all_params_filter_kdj_long['stoch_k_higher_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]]}
        def stoch_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            true_cond = slowk > slowd
            return {"price^signal_bool": true_cond, "signal1^slowk": slowk, "signal1^slowd": slowd}

        all_params_filter_kdj_long['stoch_k_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'F3': [40, 61, 2]}
        def stoch_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            true_cond = slowk > F3
            return {"price^signal_bool": true_cond, "signal1^slowk": slowk, "signal1^channel": F3}

        all_params_filter_kdj_long['stoch_k_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = BB_Long_Period(slowk, timeperiod=N3, nbdev=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_long['stoch_k_in_bb_long_period_2'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_long_period_2(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            upper_band, middle_band, _ = talib.BBANDS(slowk, timeperiod=N3, nbdevup=F4, nbdevdn=F4)
            upper_band = np.clip(upper_band, 20, 80)
            middle_band = np.clip(middle_band, 20, 80)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)
            result[crossover(slowk, upper_band)] = 1
            result[crossunder(slowk, middle_band)] = 0
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == 1, "signal1^upper_channel": upper_band, "signal1^middle_channel": middle_band, "signal1^slowk": slowk}

        # all_params_filter_kdj_long['stoch_k_in_kc_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_kc_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = KC_Long_Period(slowk, timeperiod=N3, multiplier=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_long['stoch_k_in_bb_macd_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_macd_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = BB_MACD_Long_Period(slowk, timeperiod=N3, signalperiod=N4, nbdev=F5, array_name="slowk")
            return result

        # all_params_filter_kdj_long['stoch_k_in_ma_threshold_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [10, 51, 5]}
        def stoch_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = MA_Threshold_Long_Period(slowk, timeperiod=N3, threshold=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_long['stoch_d_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'F4': [40, 61, 2]}
        def stoch_d_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            true_cond = slowd > F4
            return {"price^signal_bool": true_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^channel": F4}

        # all_params_filter_kdj_long['stoch_d_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_d_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            result = BB_Long_Period(slowd, timeperiod=N4, nbdev=F5, array_name="slowd")
            return {**result, **{"signal1^slowk": slowk}}

        all_params_filter_kdj_long['stoch_j_higher_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def stoch_j_higher_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            j_ma = MA(j, N4, "SMA")
            true_cond = j > j_ma
            return {"price^signal_bool": true_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_long['stoch_j_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'F4': [-10, 11, 2]}
        def stoch_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            true_cond = j > F4
            return {"price^signal_bool": true_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F4}

        all_params_filter_kdj_long['stoch_j_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            result = BB_Long_Period(j, timeperiod=N4, nbdev=F5, array_name="j")
            return {**result, **{"signal1^slowk": slowk, "signal1^slowd": slowd}}

        all_params_filter_kdj_long['stoch_hist_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def stoch_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            j_ma = MA(j, N4, "SMA")
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result, **{"signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}

        all_params_filter_kdj_long['kdj_k_higher_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]]}
        def kdj_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            true_cond = k > d
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d}

        all_params_filter_kdj_long['kdj_k_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'F3': [40, 61, 2]}
        def kdj_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            true_cond = k > F3
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^channel": F3}

        all_params_filter_kdj_long['kdj_k_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def kdj_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(k, timeperiod=N3, nbdev=F4, array_name="k")
            return result

        # all_params_filter_kdj_long['kdj_k_in_ma_threshold_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [10, 51, 5]}
        def kdj_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Long_Period(k, timeperiod=N3, threshold=F4, array_name="k")
            return result

        all_params_filter_kdj_long['kdj_j_higher_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def kdj_j_higher_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N4, "EMA")
            true_cond = j > j_ma
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_long['kdj_j_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'F4': [-10, 11, 2]}
        def kdj_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            true_cond = j > F4
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^channel": F4}

        all_params_filter_kdj_long['kdj_j_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def kdj_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            result = BB_Long_Period(j, timeperiod=N4, nbdev=F5, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}

        all_params_filter_kdj_long['kdj_hist_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def kdj_hist_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N4, "EMA")
            hist = j - j_ma
            result = BB_Long_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}

        all_params_filter_kdj_long['smi_k_higher_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.5, 2.6, 0.25]], 'T4': ["SMA"]}
        def smi_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "SMA") -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            true_cond = smi > slowd
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd}

        all_params_filter_kdj_long['smi_k_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'F4': [-10, 11, 2]}
        def smi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            true_cond = smi > F4
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^channel": F4}

        all_params_filter_kdj_long['smi_k_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def smi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Long_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result

        # all_params_filter_kdj_long['smi_k_in_bb_macd_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [2, 2.1, 1]], 'N5': ['*', 'N2', [0.5, 1.6, 0.25]], 'F6': [1.2, 3.1, 0.3]}
        def smi_k_in_bb_macd_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_MACD_Long_Period(smi, timeperiod=N4, signalperiod=N5, nbdev=F6, array_name="smi")
            return result

        # all_params_filter_kdj_long['smi_k_in_ma_threshold_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [-18, 1, 2]}
        def smi_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = MA_Threshold_Long_Period(smi, timeperiod=N4, threshold=F5, array_name="smi")
            return result

        all_params_filter_kdj_long['smi_j_higher_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [0.5, 1.6, 0.25]]}
        def smi_j_higher_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            true_cond = j > j_ma
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_long['smi_j_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        def smi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F5}

        all_params_filter_kdj_long['smi_j_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def smi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}

        all_params_filter_kdj_long['smi_hist_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_long['rvi_k_higher_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]], 'T4': ["SMA"]}
        def rvi_k_higher_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "SMA") -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            true_cond = k > d
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d}

        all_params_filter_kdj_long['rvi_k_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'T3': ["SMA"], 'F4': [-5, 6, 1]}
        def rvi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            true_cond = k > F4
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^channel": F4}

        all_params_filter_kdj_long['rvi_k_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def rvi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Long_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result

        # all_params_filter_kdj_long['rvi_k_in_ma_threshold_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [-9, 1, 1]}
        def rvi_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = MA_Threshold_Long_Period(k, timeperiod=N4, threshold=F5, array_name="k")
            return result

        all_params_filter_kdj_long['rvi_j_higher_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def rvi_j_higher_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            true_cond = j > j_ma
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_long['rvi_j_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-2, 2.1, 0.4]}
        def rvi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            true_cond = j > F5
            return {"price^signal_bool": true_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^channel": F5}

        all_params_filter_kdj_long['rvi_j_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def rvi_j_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            result = BB_Long_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}

        all_params_filter_kdj_long['rvi_hist_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_long['stochrsi_k_higher_d'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['*', 'N3', [0.8, 1.21, 0.1]]}
        def stochrsi_k_higher_d(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            true_cond = fastd > slowd
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd}

        all_params_filter_kdj_long['stochrsi_k_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        def stochrsi_k_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            true_cond = fastd > F5
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^channel": F5}

        all_params_filter_kdj_long['stochrsi_k_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def stochrsi_k_in_bb_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Long_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        # all_params_filter_kdj_long['stochrsi_k_in_ma_threshold_long_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [10, 51, 5]}
        def stochrsi_k_in_ma_threshold_long_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Long_Period(fastd, timeperiod=N5, threshold=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        all_params_filter_kdj_long['stochrsi_j_higher_j_ma'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def stochrsi_j_higher_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            true_cond = j > j_ma
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_long['stochrsi_j_higher_threshold'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-10, 11, 2]}
        def stochrsi_j_higher_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            true_cond = j > F6
            return {"price^signal_bool": true_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F6}

        all_params_filter_kdj_long['stochrsi_j_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_long['stochrsi_hist_in_bb_long_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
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
        all_params_filter_kdj_short['stoch_k_lower_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]]}
        def stoch_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            false_cond = slowk < slowd
            return {"price^signal_bool": false_cond, "signal1^slowk": slowk, "signal1^slowd": slowd}

        all_params_filter_kdj_short['stoch_k_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'F3': [40, 61, 2]}
        def stoch_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            false_cond = slowk < F3
            return {"price^signal_bool": false_cond, "signal1^slowk": slowk, "signal1^channel": F3}

        all_params_filter_kdj_short['stoch_k_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = BB_Short_Period(slowk, timeperiod=N3, nbdev=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_short['stoch_k_in_bb_short_period_2'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_short_period_2(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            _, middle_band, lower_band = talib.BBANDS(slowk, timeperiod=N3, nbdevup=F4, nbdevdn=F4)
            lower_band = np.clip(lower_band, 20, 80)
            middle_band = np.clip(middle_band, 20, 80)
            result = np.full_like(close, fill_value=np.nan, dtype=np.float16)
            result[crossunder(slowk, lower_band)] = -1
            result[crossover(slowk, middle_band)] = 0
            result = ffill_numpy(result)
            result = np.nan_to_num(result, nan=0)
            return {"price^signal_bool": result == -1, "signal1^lower_channel": lower_band, "signal1^middle_channel": middle_band, "signal1^slowk": slowk}

        # all_params_filter_kdj_short['stoch_k_in_kc_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def stoch_k_in_kc_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = KC_Short_Period(slowk, timeperiod=N3, multiplier=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_short['stoch_k_in_bb_macd_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_k_in_bb_macd_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = BB_MACD_Short_Period(slowk, timeperiod=N3, signalperiod=N4, nbdev=F5, array_name="slowk")
            return result

        # all_params_filter_kdj_short['stoch_k_in_ma_threshold_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [10, 51, 5]}
        def stoch_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3)
            result = MA_Threshold_Short_Period(slowk, timeperiod=N3, threshold=F4, array_name="slowk")
            return result

        # all_params_filter_kdj_short['stoch_d_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'F4': [40, 61, 2]}
        def stoch_d_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            false_cond = slowd < F4
            return {"price^signal_bool": false_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^channel": F4}

        # all_params_filter_kdj_short['stoch_d_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_d_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            result = BB_Short_Period(slowd, timeperiod=N4, nbdev=F5, array_name="slowd")
            return {**result, **{"signal1^slowk": slowk}}

        all_params_filter_kdj_short['stoch_j_lower_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def stoch_j_lower_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            j_ma = MA(j, N4, "SMA")
            false_cond = j < j_ma
            return {"price^signal_bool": false_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_short['stoch_j_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'F4': [-10, 11, 2]}
        def stoch_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            false_cond = j < F4
            return {"price^signal_bool": false_cond, "signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F4}

        all_params_filter_kdj_short['stoch_j_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def stoch_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            result = BB_Short_Period(j, timeperiod=N4, nbdev=F5, array_name="j")
            return {**result, **{"signal1^slowk": slowk, "signal1^slowd": slowd}}

        all_params_filter_kdj_short['stoch_hist_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def stoch_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3)
            j = slowk - slowd
            j_ma = MA(j, N4, "SMA")
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result, **{"signal1^slowk": slowk, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}}

        all_params_filter_kdj_short['kdj_k_lower_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]]}
        def kdj_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            false_cond = k < d
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d}

        all_params_filter_kdj_short['kdj_k_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'F3': [40, 61, 2]}
        def kdj_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            false_cond = k < F3
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^channel": F3}

        all_params_filter_kdj_short['kdj_k_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [1.2, 3.1, 0.3]}
        def kdj_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(k, timeperiod=N3, nbdev=F4, array_name="k")
            return result

        # all_params_filter_kdj_short['kdj_k_in_ma_threshold_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['*', 'N2', [1.5, 2.6, 0.5]], 'F4': [10, 51, 5]}
        def kdj_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=3, slowd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Short_Period(k, timeperiod=N3, threshold=F4, array_name="k")
            return result

        all_params_filter_kdj_short['kdj_j_lower_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def kdj_j_lower_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N4, "EMA")
            false_cond = j < j_ma
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_short['kdj_j_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'F4': [-10, 11, 2]}
        def kdj_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            false_cond = j < F4
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^channel": F4}

        all_params_filter_kdj_short['kdj_j_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def kdj_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            result = BB_Short_Period(j, timeperiod=N4, nbdev=F5, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}

        all_params_filter_kdj_short['kdj_hist_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'N4': ['=', 'N2'], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def kdj_hist_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, N4: int, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = talib.STOCH(high, low, close, fastk_period=N1, slowk_period=N2, slowk_matype=talib.MA_Type.EMA, slowd_period=N3, slowd_matype=talib.MA_Type.EMA)
            j = k - d
            j_ma = MA(j, N4, "EMA")
            hist = j - j_ma
            result = BB_Short_Period(hist, timeperiod=N5, nbdev=F6, array_name="hist")
            return {**result, **{"signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}}

        all_params_filter_kdj_short['smi_k_lower_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.5, 2.6, 0.25]], 'T4': ["SMA"]}
        def smi_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "SMA") -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            false_cond = smi < slowd
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd}

        all_params_filter_kdj_short['smi_k_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'F4': [-10, 11, 2]}
        def smi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            false_cond = smi < F4
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^channel": F4}

        all_params_filter_kdj_short['smi_k_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def smi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Short_Period(smi, timeperiod=N4, nbdev=F5, array_name="smi")
            return result

        # all_params_filter_kdj_short['smi_k_in_bb_macd_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [2, 2.1, 1]], 'N5': ['*', 'N2', [0.5, 1.6, 0.25]], 'F6': [1.2, 3.1, 0.3]}
        def smi_k_in_bb_macd_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, N5: int, N6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_MACD_Short_Period(smi, timeperiod=N4, signalperiod=N5, nbdev=N6, array_name="smi")
            return result

        # all_params_filter_kdj_short['smi_k_in_ma_threshold_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [-18, 1, 2]}
        def smi_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, _ = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = MA_Threshold_Short_Period(smi, timeperiod=N4, threshold=F5, array_name="smi")
            return result

        all_params_filter_kdj_short['smi_j_lower_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [0.5, 1.6, 0.25]]}
        def smi_j_lower_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            j_ma = MA(j, N5, T4)
            false_cond = j < j_ma
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_short['smi_j_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'F5': [-5, 6, 1]}
        def smi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^smi": smi, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F5}

        all_params_filter_kdj_short['smi_j_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def smi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            smi, slowd = SMI(high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = smi - slowd
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^smi": smi, "signal1^slowd": slowd}}

        all_params_filter_kdj_short['smi_hist_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.1, 0.41, 0.05]], 'N3': ['*', 'N2', [1.75, 2, 1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_short['rvi_k_lower_d'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['*', 'N2', [0.8, 1.21, 0.1]], 'T4': ["SMA"]}
        def rvi_k_lower_d(market_df: pd.DataFrame, N1: int = 5, N2: int = 3, N3: int = 3, T4: str = "SMA") -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            false_cond = k < d
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d}

        all_params_filter_kdj_short['rvi_k_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'T3': ["SMA"], 'F4': [-5, 6, 1]}
        def rvi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, T3: str, F4: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            false_cond = k < F4
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^channel": F4}

        all_params_filter_kdj_short['rvi_k_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [1.2, 3.1, 0.3]}
        def rvi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = BB_Short_Period(k, timeperiod=N4, nbdev=F5, array_name="k")
            return result

        # all_params_filter_kdj_short['rvi_k_in_ma_threshold_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'T3': ["SMA"], 'N4': ['*', 'N2', [1.5, 2.6, 0.5]], 'F5': [-9, 1, 1]}
        def rvi_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, T3: str, N4: int, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, _ = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=3, MA_Type=T3)
            result = MA_Threshold_Short_Period(k, timeperiod=N4, threshold=F5, array_name="k")
            return result

        all_params_filter_kdj_short['rvi_j_lower_j_ma'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def rvi_j_lower_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            j_ma = MA(j, N5, T4)
            false_cond = j < j_ma
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_short['rvi_j_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.05]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'F5': [-2, 2.1, 0.4]}
        def rvi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            false_cond = j < F5
            return {"price^signal_bool": false_cond, "signal1^k": k, "signal1^d": d, "signal1^j": j, "signal1^channel": F5}

        all_params_filter_kdj_short['rvi_j_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['*', 'N2', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def rvi_j_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            open = market_df['open'].values
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            k, d = Relative_Vigor_Index(open, high, low, close, fastk_period=N1, slowk_period=N2, slowd_period=N3, MA_Type=T4)
            j = k - d
            result = BB_Short_Period(j, timeperiod=N5, nbdev=F6, array_name="j")
            return {**result, **{"signal1^k": k, "signal1^d": d}}

        all_params_filter_kdj_short['rvi_hist_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['*', 'N1', [0.2, 0.61, 0.1]], 'N3': ['=', 'N2'], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_short['stochrsi_k_lower_d'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['*', 'N3', [0.8, 1.21, 0.1]]}
        def stochrsi_k_lower_d(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            false_cond = fastd < slowd
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd}

        all_params_filter_kdj_short['stochrsi_k_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'F5': [40, 61, 2]}
        def stochrsi_k_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, F5: int) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            false_cond = fastd < F5
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^channel": F5}

        all_params_filter_kdj_short['stochrsi_k_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [1.2, 3.1, 0.3]}
        def stochrsi_k_in_bb_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = BB_Short_Period(fastd, timeperiod=N5, nbdev=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        # all_params_filter_kdj_short['stochrsi_k_in_ma_threshold_short_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['*', 'N3', [1.5, 2.6, 0.5]], 'F6': [10, 51, 5]}
        def stochrsi_k_in_ma_threshold_short_period(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            result = MA_Threshold_Short_Period(fastd, timeperiod=N5, threshold=F6, array_name="fastd")
            return {**result, **{"signal1^fastk": fastk}}

        all_params_filter_kdj_short['stochrsi_j_lower_j_ma'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N2', [0.5, 1.6, 0.25]]}
        def stochrsi_j_lower_j_ma(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, N6: int) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            j_ma = MA(j, N6, T4)
            false_cond = j < j_ma
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^j_ma": j_ma}

        all_params_filter_kdj_short['stochrsi_j_lower_threshold'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.05]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'F6': [-10, 11, 2]}
        def stochrsi_j_lower_threshold(market_df: pd.DataFrame, N1: int, N2: int, N3: int, T4: str, N5: int, F6: float) -> dict:
            close = market_df['close'].values
            if T4 == "SMA":
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.SMA)
            else:
                fastk, fastd = talib.STOCHRSI(close, timeperiod=N1, fastk_period=N2, fastd_period=N3, fastd_matype=talib.MA_Type.EMA)
            slowd = MA(fastd, N5, T4)
            j = fastd - slowd
            false_cond = j < F6
            return {"price^signal_bool": false_cond, "signal1^fastk": fastk, "signal1^fastd": fastd, "signal1^slowd": slowd, "signal1^j": j, "signal1^channel": F6}

        all_params_filter_kdj_short['stochrsi_j_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['*', 'N3', [1.5, 2.6, 0.5]], 'F7': [1.2, 3.1, 0.3]}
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

        all_params_filter_kdj_short['stochrsi_hist_in_bb_short_period'] = {'N1': [50, 201, 5], 'N2': ['=', 'N1'], 'N3': ['*', 'N1', [0.2, 0.61, 0.1]], 'T4': ["SMA"], 'N5': ['=', 'N3'], 'N6': ['=', 'N5'], 'N7': ['*', 'N3', [1.5, 2.6, 0.5]], 'F8': [1.2, 3.1, 0.3]}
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



# 忽略新开仓（交易级风控）：
# 更新止损点（信号级风控）：更强调每个信号的质量，尤其适用于研究阶段；在多信号融合时，随着策略风格切换，更新止损点很有必要；可向量化实现，加速运算。

# 无信号出场：因子参数较大，交易次数少持仓周期长，胜率和盈亏比更稳定
# 有信号出场：因子参数较小，交易次数多持仓周期短，胜率和盈亏比波动更大（筛选出的信号风格差异大）

# 小参止损：因子参数较小，交易次数多持仓周期短，
# 大参止损：因子参数较大，交易次数少持仓周期长，



# 过滤指标分类、参数从20开始到200遍历
# 更新止损点研究、无信号出场、移动止损5倍atr（无其他出场干预的情况下一般持仓80-100个bars）
# 观察趋势指标、看图风格（不能太滞后，是否适合做入场）、记录均持bar、
# 波动指标固定三到五个参数组合
# 主图指标、附图指标
# 以参数作为名称




# 改为有信号出场：否则只有移动止损会筛选出参数很小的过滤，这样的过滤其实更像入场点
# 改为无移动止损出场，否则过滤区间很差，但提前移动止损导致无法发现问题
# 持仓稳定性是筛选指标函数是否可用的必要条件（持仓稳定性比平均持续周期更本质，前者无法通过调参消除，后者可以）
# 反转过滤：胜率高盈亏比低，均持bars较低
# 反转（左侧）过滤，趋势（右侧）入场？
