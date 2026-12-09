
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import numpy as np
import pandas as pd
import talib
import itertools
from datetime import datetime

# 🔥 强制设置matplotlib后端，避免多进程冲突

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

# 退出函数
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



    def no_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([False] * len(market_df))

    def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))

    def no_filter(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))


"""信号条件函数（入场和出场）"""

all_params_entry_price_long = {}
all_params_entry_price_short = {}
all_params_entry_price_vol = {}

all_params_entry_volume_long = {}
all_params_entry_volume_short = {}
all_params_entry_volume_vol = {}




# new
if True:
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

