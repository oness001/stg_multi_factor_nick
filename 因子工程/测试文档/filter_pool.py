
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import numpy as np
import pandas as pd
import talib

from loguru import logger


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

def _normalize_numeric_array(value, name: str, expected_length=None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if expected_length is not None and len(array) != expected_length:
        raise ValueError(
            f"{name} length {len(array)} does not match expected length {expected_length}"
        )
    return np.where(np.isinf(array), np.nan, array)


def _validate_same_length(name_to_array: dict) -> int:
    lengths = {name: len(array) for name, array in name_to_array.items()}
    if not lengths:
        return 0
    expected = next(iter(lengths.values()))
    if any(length != expected for length in lengths.values()):
        raise ValueError(f"arrays must have the same length: {lengths}")
    return expected


def _get_market_array(market_df: pd.DataFrame, column: str) -> np.ndarray:
    if not isinstance(market_df, pd.DataFrame):
        raise TypeError("market_df must be a pandas DataFrame")
    if column not in market_df.columns:
        raise KeyError(f"missing market column: {column}")
    return _normalize_numeric_array(market_df[column].to_numpy(), column)


def _get_ohlcv(market_df: pd.DataFrame, columns=("open", "high", "low", "close", "volume")) -> dict:
    arrays = {column: _get_market_array(market_df, column) for column in columns}
    _validate_same_length(arrays)
    return arrays


def _get_factor_array(factor, market_df: pd.DataFrame = None, name: str = "factor") -> np.ndarray:
    if isinstance(factor, str):
        if market_df is None:
            raise ValueError("market_df is required when factor is a column name")
        factor = _get_market_array(market_df, factor)
    return _normalize_numeric_array(factor, name)



# 指标池
if True:


    # 价
    if True:
        def MA(
            array: np.ndarray,
            timeperiod: int,
            MA_Type: str="SMA"
        ) -> np.ndarray:
            if MA_Type == 'SMA':
                return talib.SMA(array, timeperiod=timeperiod)
            elif MA_Type == 'EMA':
                return talib.EMA(array, timeperiod=timeperiod)
            elif MA_Type == 'WMA':
                return talib.WMA(array, timeperiod=timeperiod)
            raise ValueError(f"Unsupported MA_Type: {MA_Type}")


        def EMA_MA_diff(yz, N1: int):
            close_ema = MA(yz, N1, "EMA")
            close_sma = MA(yz, N1, "SMA")
            return close_ema - close_sma

        def MOM(yz, N1: int):
            return talib.MOM(yz, N1)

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
            return talib.ATR(
                np.asarray(high, dtype=np.float64),
                np.asarray(low, dtype=np.float64),
                np.asarray(close, dtype=np.float64),
                timeperiod=timeperiod,
            )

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
            mask = np.isfinite(ma1) & np.isfinite(ma2) & (ma2 > 1e-11)
            ratio = np.full_like(ma1, np.nan, dtype=np.float64)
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
            plus_di = talib.PLUS_DI(high, low, close, timeperiod=timeperiod)
            minus_di = talib.MINUS_DI(high, low, close, timeperiod=timeperiod)
            adx = talib.ADX(high, low, close, timeperiod=timeperiod)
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

            mask = (
                np.isfinite(second_delta)
                & np.isfinite(second_abs_delta)
                & (second_abs_delta > 1e-11)
            )
            tsi = np.full_like(second_delta, np.nan, dtype=np.float64)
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
            rsi = talib.RSI(close, timeperiod=timeperiod)-50
            return rsi
        def TRIX(
            close: np.ndarray,
            timeperiod: int = 14
        ) -> np.ndarray:
            """
            （Triple Index Average, TRIX）
            talib.TRIX(close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            triix = talib.TRIX(close, timeperiod=timeperiod)
            return triix
        def CCI(
            high: np.ndarray,
            low: np.ndarray,
            close: np.ndarray,
            timeperiod: int = 14
        ) -> np.ndarray:
            """商品通道指数（Commodity Channel Index, CCI）。"""
            return talib.CCI(high, low, close, timeperiod=timeperiod)
        def AROONOSC(
            high: np.ndarray,
            low: np.ndarray,
            timeperiod: int = 14
        ) -> np.ndarray:
            """
            （Triple Index Average, TRIX）
            talib.TRIX(close, timeperiod=timeperiod)
            talib 默认使用 RMA
            """
            aroonosc = talib.AROONOSC(high, low, timeperiod=timeperiod)
            return aroonosc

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
            denominator = sum_gain + sum_loss
            cmo = np.full_like(denominator, np.nan, dtype=np.float64)
            valid = np.isfinite(denominator) & (denominator > 1e-11)
            cmo[valid] = 100 * (sum_gain[valid] - sum_loss[valid]) / denominator[valid]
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
            n = len(close)
            if n < slowperiod:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr, arr

            fast_ma = talib.EMA(close, timeperiod=fastperiod)
            slow_ma = talib.EMA(close, timeperiod=slowperiod)
            macd_line = fast_ma - slow_ma
            signal_line = talib.EMA(macd_line, timeperiod=signalperiod)
            histogram = macd_line - signal_line
            """
            macd_line, signal_line, histogram = talib.MACD(close,fastperiod, slowperiod, signalperiod)
            return macd_line, signal_line, histogram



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
            n = len(close)
            if n < fastk_period:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            h_max = talib.MAX(high, timeperiod=fastk_period)
            l_min = talib.MIN(low, timeperiod=fastk_period)
            denominator = h_max - l_min
            rsv = np.full_like(close, np.nan, dtype=np.float64)
            valid = np.isfinite(denominator) & (denominator > 0)
            rsv[valid] = 100 * (close[valid] - l_min[valid]) / denominator[valid]
            slowk = MA(rsv, slowk_period, "EMA")
            slowd = MA(slowk, slowd_period, "EMA")
            """
            slowk, slowd = talib.STOCH( high, low, close,fastk_period ,slowk_period,slowd_period =  slowd_period   )

            return slowk, slowd

        def BSR(
            high: np.ndarray,
            low: np.ndarray,
            close: np.ndarray,
            period: int = 60,
            period2: int = 20,
            MA_Type: str = "SMA"
        ) -> tuple[np.ndarray, np.ndarray]:

            hc = high - close
            lc = close - low
            hc_ma = MA(hc, period, MA_Type)
            lc_ma = MA(lc, period, MA_Type)
            k = MA(lc_ma - hc_ma  , period2, MA_Type)
            d = MA(k, period2, MA_Type)

            return k, d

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
            mask = (
                np.isfinite(slowk_relative_range)
                & np.isfinite(slowk_high_low_range)
                & (slowk_high_low_range > 1e-11)
            )
            smi = np.full_like(slowk_relative_range, np.nan, dtype=np.float64)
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
            0轴对称，

            """
            n = len(close)
            if n < fastk_period:
                arr = np.full(n, np.nan, dtype=np.float64)
                return arr, arr

            co_diff = MA(close-open, fastk_period, MA_Type)
            hl_diff = MA(high-low, fastk_period, MA_Type)
            mask = np.isfinite(co_diff) & np.isfinite(hl_diff) & (hl_diff > 1e-11)
            rvi = np.full_like(co_diff, np.nan, dtype=np.float64)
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

            mask = np.isfinite(delta_skew_ma) & (delta_rms_pow3 > 1e-11)
            delta_skew = np.full_like(delta_skew_ma, np.nan, dtype=np.float64)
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
            delta_n = talib.MOM(close, timeperiod=timeperiod)
            volatility_t = np.sqrt(delta_n ** 2 / timeperiod)
            mask = np.isfinite(volatility_t) & np.isfinite(delta_rms) & (delta_rms > 1e-11)
            convexity = np.full_like(volatility_t, np.nan, dtype=np.float64)
            convexity[mask] = volatility_t[mask] / delta_rms[mask]

            return convexity


        def MACD_f(
            market_df: pd.DataFrame,
            fastperiod: int = 12,
            slowperiod: int = 26,
            signalperiod: int = 9,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            return MACD(close, fastperiod, slowperiod, signalperiod)[0]


        def MACD_fs(
            market_df: pd.DataFrame,
            fastperiod: int = 12,
            slowperiod: int = 26,
            signalperiod: int = 9,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            f,s,_ = MACD(close, fastperiod, slowperiod, signalperiod)
            return f,s


        def MACD_h(
            market_df: pd.DataFrame,
            fastperiod: int = 12,
            slowperiod: int = 26,
            signalperiod: int = 9,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            f,s,h = MACD(close, fastperiod, slowperiod, signalperiod)
            return 3*f - 2*s


        def STOCH_k(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 3,
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            return STOCH(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
            )[0]


        def STOCH_kd(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 3,
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            k, d = STOCH(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
            )
            return k,d


        def STOCH_j(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 3,
        ) -> np.ndarray:

            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            k, d = STOCH(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                )
            return  3*k-2*d


        def SMI_k(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 5,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            return SMI(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )[0]

        def SMI_kd(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 5,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            k,d = SMI(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )
            return k,d


        def SMI_j(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 5,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("high", "low", "close"))
            k,d =SMI(
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )
            return 3*k-2*d


        def RVI_k(
            market_df: pd.DataFrame,
            fastk_period: int,
            slowk_period: int,
            slowd_period: int,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("open", "high", "low", "close"))
            return Relative_Vigor_Index(
                arrays["open"],
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )[0]


        def RVI_kd(
            market_df: pd.DataFrame,
            fastk_period: int,
            slowk_period: int,
            slowd_period: int,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            arrays = _get_ohlcv(market_df, ("open", "high", "low", "close"))
            return Relative_Vigor_Index(
                arrays["open"],
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )


        def RVI_j(
            market_df: pd.DataFrame,
            fastk_period: int,
            slowk_period: int,
            slowd_period: int,
            MA_Type: str = "SMA",
        ) -> np.ndarray:

            arrays = _get_ohlcv(market_df, ("open", "high", "low", "close"))
            k,d =  Relative_Vigor_Index(
                arrays["open"],
                arrays["high"],
                arrays["low"],
                arrays["close"],
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )
            return 3*k-2*d

        def STOCHRSI_k(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            _, k =  talib.STOCHRSI(
                close,
                timeperiod=timeperiod,
                fastk_period=timeperiod,
                fastd_period=fastk_period,
            )
            return k

        def STOCHRSI_kd(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            _, k =  talib.STOCHRSI(
                close,
                timeperiod=timeperiod,
                fastk_period=timeperiod,
                fastd_period=fastk_period,
            )
            d = talib.SMA(k, fastd_period)

            return k,d



        def STOCHRSI_j(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            _, k = talib.STOCHRSI(
                close,
                timeperiod=timeperiod,
                fastk_period=timeperiod,
                fastd_period=fastk_period,
            )
            d = talib.SMA(k, fastd_period)
            return 3*k-2*d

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
        return {"price^signal_bool": cond, f"signal1^{array_name}": array, "signal1^lower_band": lower_band,
                "signal1^upper_band": upper_band}

    def _rolling_pct_rank(x: np.ndarray, window: int) -> np.ndarray:
        """滚动历史分位（0-1）：当前值在过去 window 根中的百分位。"""
        return pd.Series(x).rolling(window).rank(pct=True).values

    def _realized_vol(close: np.ndarray, window: int) -> np.ndarray:
        """已实现波动率（对数收益滚动标准差，未年化——本库全部用于相对比较）。"""
        log_ret = np.diff(np.log(close), prepend=np.nan)
        return talib.STDDEV(log_ret, timeperiod=window, nbdev=1)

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
        if not isinstance(config, dict) or not config:
            raise ValueError("config must be a non-empty dict")
        cfg = dict(config)
        for k, v in cfg.items():
            if not isinstance(k, str) or len(k) < 2 or not k[1:].isdigit():
                raise ValueError(f"invalid parameter name: {k}")
            if not isinstance(v, (list, tuple)) or not v:
                raise ValueError(f"{k} must be a non-empty list or tuple")
            if k[0] == "B" and not all(isinstance(x, (bool, np.bool_)) for x in v):
                raise ValueError(f"{k} must contain only bool values")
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
                if v[1] not in df.columns:
                    raise ValueError(f"{k} references unknown parameter {v[1]}")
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


    def is_true_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}


    def is_false_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([False] * len(market_df))
        return {"price^signal_bool": result}


    # ---------- numpy 工具层 ----------
    def shift_numpy(arr: np.ndarray, n: int = 1,fillna_value=np.nan) -> np.ndarray:
        arr = np.asarray(arr)
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return arr.copy()
        if n >= len(arr):
            return np.full(len(arr), np.nan, dtype=np.float64)
        return np.concatenate((np.full(n, fillna_value, dtype=np.float64), arr[:-n]))


    def diff_numpy(arr: np.ndarray, n: int = 1) -> np.ndarray:
        """
        等长 n 阶差分（基于 np.diff）：返回长度与 arr 一致。
        前 n 个位置（窗口不足）填 0，配合 > 0 判断时自动为 False，不产生信号。
        """
        arr = np.asarray(arr, dtype=float)
        out = np.zeros_like(arr)
        if len(arr) > n:
            out[n:] = np.diff(arr, n)
        return out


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


    def _realized_vol(close: np.ndarray, window: int) -> np.ndarray:
        """已实现波动率（对数收益滚动标准差，未年化——本库全部用于相对比较）。"""
        log_ret = np.diff(np.log(close), prepend=np.nan)
        return talib.STDDEV(log_ret, timeperiod=window, nbdev=1)


    def crossover(array1: np.ndarray, array2: Union[np.ndarray, float, int]) -> np.ndarray:
        array1_shift1 = shift_numpy(array1)
        if isinstance(array2, np.ndarray):
            return (array1 > array2) & (array1_shift1 <= shift_numpy(array2))
        return (array1 > array2) & (array1_shift1 <= array2)


    def crossunder(array1: np.ndarray, array2: Union[np.ndarray, float, int]) -> np.ndarray:
        array1_shift1 = shift_numpy(array1)
        if isinstance(array2, np.ndarray):
            return (array1 < array2) & (array1_shift1 >= shift_numpy(array2))
        return (array1 < array2) & (array1_shift1 >= array2)


    def zoom_to_signal(yz_con, s_type="long") -> np.ndarray:
        yz = np.diff((yz_con).astype(float), prepend=0)
        if s_type == "long":
            yz = np.where(yz > 0, True, False)
        else:
            yz = np.where(yz < 0, True, False)

        return yz

# 因子工具层
if True:

    # 因子工具层
    def _validate_positive_period(name: str, value: int) -> int:
        if not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer: {value}")
        return int(value)

    def signal_func_style_direct(yz, M1, M2) -> np.ndarray:
        return yz

    def signal_func_style_bzh(yz, M1, M2) -> np.ndarray:
        bzh = (yz - talib.MA(yz, M2)) / talib.STDDEV(yz, M2)

        return bzh


    # ---------- 信号层：right=水平比较 / left=cross 穿越 ----------
    def channel_up_dn_np(yz: np.ndarray, up: np.ndarray, dn: np.ndarray,
                             direction="long", side="right") -> np.ndarray:
        if side not in {"right", "left"}:
            raise ValueError(f"unsupported side: {side}")
        if direction not in {"long", "short", 1, -1, True, False}:
            raise ValueError(f"unsupported direction: {direction}")


        signal = np.full(len(yz), np.nan, dtype=np.float64)
        is_long = direction in {"long", 1, True}
        if side == "right":
            if is_long:
                signal[crossover(yz, up)] = 1
                signal[crossunder(yz, dn)] = 0

            else:
                signal[crossunder(yz, dn)] = 1
                signal[crossover(yz, up)] = 0

        else:
            if is_long:
                signal[crossover(yz, up)] = 1
                signal[crossover(yz, dn)] = 1
                signal[crossunder(yz, dn)] = 0
                signal[crossunder(yz, up)] = 0
            else:
                signal[crossunder(yz, dn)] = 1
                signal[crossunder(yz, up)] = 1
                signal[crossover(yz, up)] = 0
                signal[crossover(yz, dn)] = 0

        signal = ffill_numpy(signal)
        signal = np.where(np.isnan(signal), False, signal).astype(bool)

        return signal

    # ---------- 通道层：BB/KC/QT/MM 合并，side 区分左右 ----------
    def channel_up_dn_filter(yz: np.ndarray, T1="", M1=30, M2=2.2,
                      direction='long', side='right',
                      return_dict=0):

        if T1 == "QT":
            q = np.clip(M2 / 10, 0, 1)
            q = max(q, 1 - q)
            yz_s = pd.Series(yz)
            up = yz_s.rolling(M1).quantile(q).to_numpy()
            dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()

            up = shift_numpy(up)
            dn = shift_numpy(dn)

            signal = channel_up_dn_np(yz, up, dn, direction=direction, side=side)
            

        elif T1 == "MAMA":
            M22 = max(int(M1*M2),int(M1))
            M11 = min(int(M1*M2),int(M1))
            up0 = talib.SMA(yz, timeperiod=M11)
            dn0 = talib.SMA(yz, timeperiod=M22)

            up = np.where(up0>dn0, up0, dn0)
            dn = np.where(up0<dn0, up0, dn0)
            up = shift_numpy(up)
            dn = shift_numpy(dn)

            signal = channel_up_dn_np(yz, up, dn, direction=direction, side=side)


        elif T1 == "MAMA_plus":
            M22 = max(int(M1*M2),int(M1))
            M11 = min(int(M1*M2),int(M1))
            up0 = talib.SMA(yz, timeperiod=M11)
            dn0 = talib.SMA(yz, timeperiod=M22)
            std0 = talib.STDDEV(yz, timeperiod=M22)

            up = np.where(up0>dn0, up0, dn0)
            dn = np.where(up0<dn0, up0, dn0)
            up = shift_numpy(up) + std0*0.5
            dn = shift_numpy(dn) - std0*0.5

            signal = channel_up_dn_np(yz, up, dn, direction=direction, side=side)
            
        else:
            raise ValueError(f"unsupported T1: {T1}")
        if return_dict:
            return {
                "price^signal_bool": signal,
                "signal1^up": up,
                "signal1^dn": dn,
                "signal1^yz": yz,
            }
        return signal, up, dn


c_func_list = ["MAMA", "MAMA_plus","QT"]
c_func_param_list = [0.8, 4.2, 0.2]
MOM_right_direct_long={}

if 1:
    MOM_right_direct_long['MOM_right_MACD_H_direct_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_right_MACD_H_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

    MOM_right_direct_long['MOM_right_TSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_TSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_RSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_AROONOSC_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_right_AROONOSC_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_right_direct_long['MOM_right_STOCH_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def MOM_right_STOCH_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_RVI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RVI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_SMI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_SMI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_STOCHRSI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCHRSI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_right_direct_long['MOM_right_STOCH_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCH_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_RVI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RVI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_SMI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_SMI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_long['MOM_right_STOCHRSI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCHRSI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}


c_func_list = ["MAMA", "MAMA_plus","QT"]
c_func_param_list = [0.8, 4.2, 0.2]
MOM_right_direct_short={}

if 1:
    MOM_right_direct_short['MOM_right_MACD_H_direct_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_right_MACD_H_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

    MOM_right_direct_short['MOM_right_TSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_TSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_RSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_AROONOSC_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_right_AROONOSC_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_right_direct_short['MOM_right_STOCH_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def MOM_right_STOCH_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_RVI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RVI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_SMI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_SMI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}


        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_STOCHRSI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCHRSI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_right_direct_short['MOM_right_STOCH_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCH_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_RVI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_RVI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_SMI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_SMI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_right_direct_short['MOM_right_STOCHRSI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_right_STOCHRSI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

c_func_list = ["MAMA", "MAMA_plus","QT"]
c_func_param_list = [0.8, 4.2, 0.2]
MOM_left_direct_long={}

if 1:
    MOM_left_direct_long['MOM_left_MACD_H_direct_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_left_MACD_H_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

    MOM_left_direct_long['MOM_left_TSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_TSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_RSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_AROONOSC_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_left_AROONOSC_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_left_direct_long['MOM_left_STOCH_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def MOM_left_STOCH_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_RVI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RVI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_SMI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_SMI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_STOCHRSI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCHRSI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_left_direct_long['MOM_left_STOCH_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCH_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_RVI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RVI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_SMI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_SMI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_long['MOM_left_STOCHRSI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCHRSI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="long", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}


c_func_list = ["MAMA", "MAMA_plus","QT"]
c_func_param_list = [0.8, 4.2, 0.2]
MOM_left_direct_short={}

if 1:
    MOM_left_direct_short['MOM_left_MACD_H_direct_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_left_MACD_H_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

    MOM_left_direct_short['MOM_left_TSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_TSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_RSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_AROONOSC_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def MOM_left_AROONOSC_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_left_direct_short['MOM_left_STOCH_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def MOM_left_STOCH_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_RVI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RVI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_SMI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_SMI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_STOCHRSI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCHRSI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    MOM_left_direct_short['MOM_left_STOCH_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCH_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_RVI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_RVI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_SMI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_SMI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    MOM_left_direct_short['MOM_left_STOCHRSI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def MOM_left_STOCHRSI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_filter(yz, T2, N3, F4, direction="short", side="left", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}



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
        demo_std['std_std_threshold'] = {'N1':  [60,90,150,200], 'N2': ["=", "N1"], 'F3': [0.4], 'B4': [True, False]}  # F2:0.4-0.5, 1-1.5
        def std_std_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool=True) -> dict:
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

        _std_ma['std_rv_pct_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["=", "N1"], 'F3':  [0.5], 'B4': [True, False]}
        demo_std['std_rv_pct_threshold'] = {'N1': [60,90,150,200], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}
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

        _std_ma['std_parkinson_pct_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["*arange", "N1", [2, 4.1, 1]], 'F3':  [0.5], 'B4': [True, False]}
        demo_std['std_parkinson_pct_threshold'] = {'N1': [60,90,150,200], 'N2': ["=", "N1"], 'F3': [0.5], 'B4': [True, False]}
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
        demo_std['std_std_dif0'] = {'N1': [90,150,200,300,400], 'N2': ['*', "N1", 0.2], 'B3': [True, False]}
        def std_std_dif0(market_df: pd.DataFrame, N1: int, N2: int, B3: bool=True) -> dict:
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

        _std_dif['std_vol_ratio_threshold'] = {'N1': ["logspace", [1.4, 2.4, 20]], 'N2': ["*arange", "N1", [2, 6.1, 1]], 'F3':[50], 'B4': [True, False]}
        demo_std['std_vol_ratio_threshold'] = {'N1': [60,90,150,200], 'N2': ['*', "N1", 2], 'F3': [50], 'B4': [True, False]}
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
        demo_std['std_std_up_high'] = {'N1': [60,90,150,200,300], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}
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
        demo_std['std_std_dn_high'] = {'N1': [60,90,150,200,300], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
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
        demo_trend['trend_adx_threshold'] = {'N1': [30,40,60,90,150], 'N2': ["=", "N1"], 'F3': [0.4], 'B4': [True, False]}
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
        demo_trend['trend_adx_dif0'] = {'N1': [90,150,200,300,400], 'N2': ['*', "N1", 0.2], 'B3': [True, False]}
        def trend_adx_dif0(market_df: pd.DataFrame, N1: int, N2: int, B3: bool=True) -> dict:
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
        demo_trend['trend_adx_up_high'] = {'N1': [60,90,150,200,300], 'N2': ['=', "N1"], 'F3': [0.6], 'F4': [0.3], 'B5': [True, False]}
        def trend_adx_up_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            result = Up_High_Period(adx, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="adx")
            return result

        _trend_both['trend_adx_dn_high'] = {'N1': ["logspace", [1.3, 2.6, 30]], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        demo_trend['trend_adx_dn_high'] = {'N1': [60,90,150,200,300], 'N2': ['=', "N1"], 'F3': [0.8], 'F4': [0.3], 'B5': [True, False]}
        def trend_adx_dn_high(market_df: pd.DataFrame, N1: int, N2: int, F3: float, F4: float, B5: bool = True) -> dict:
            assert isinstance(B5, bool), 'B5 参数必须为 bool 类型'
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            adx = talib.ADX(high, low, close, timeperiod=N1)
            result = Up_High_Period(adx, timeperiod=N2, upper_quantile=F3, lower_quantile=F4, direction_long=B5, array_name="adx")
            return result

        _trend_ma['trend_aroon_mean_ma_threshold'] = {'N1': ["logspace", [1.2, 2.3, 20]], 'N2': ['*arange', 'N1', [0.2, 0.61, 0.1]], 'F3': ["arange", [40, 56, 5]], 'B4': [True, False]}
        demo_trend['trend_aroon_mean_ma_threshold'] = {'N1': [60,90,150,200,300], 'N2': ['*', "N1", 0.2], 'F3': [50], 'B4': [True, False]}
        def trend_aroon_mean_ma_threshold(market_df: pd.DataFrame, N1: int, N2: int, F3: float, B4: bool=True) -> dict:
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
        demo_trend['trend_trend_r2_threshold'] = {'N1': [90,150,200,300], 'F2': [0.3], 'B3': [True, False]}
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
        demo_trend['trend_choppiness_threshold'] = {'N1': [60,90,150,200,300], 'F2': [50], 'B3': [True, False]}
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

# 成交量过滤池(vol)
if True:

    """过滤条件函数"""

    _vol_ma = {}
    _vol_dif = {}
    _vol_both = {}
    demo_vol = {}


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


    demo_vol["volume_trend_slope"] = {"N1": [50, 100, 160], "N2": [150], "F3": [0.5], "B4": [True, False]}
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

    demo_vol["volume_ratio_1"] = {"N1": [50, 100, 160], "N2": [150], "F3": [0.5], "B4": [True, False]}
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

    demo_vol["volume_ratio_2"] = {"N1": [50, 100, 160], "N2": ["*", "N1", 2], "N3": [150], "F4": [0.5], "B5": [True, False]}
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

    demo_vol["volume_ma_alignment"] = {"N1": [20,30,40], "N2": ["*", "N1", 3], "N3": ["*", "N1", 6], "B4": [True, False]}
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



    demo_vol["volume_price_elasticity"] = {"N1": [50, 100, 160], "N2": [200], "F3": [0], "B4": [True, False]}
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

    demo_vol["volume_obv_trend_filter"] = {"N1": [50, 100, 160], "N2": ["*", "N1", 3], "B3": [True, False]}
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

# 动量过滤池(mom)
if True:

    """过滤条件函数"""
    MOM_long_dict = {}
    MOM_short_dict = {}
    
    demo_new_MOM_long = {}
    demo_new_MOM_short = {}

    if True:

        # 无界相对振荡
        MOM_long_dict['MOM_max_long'] = {'N1': ["linspace", [20, 201, 10]],'N2': ["linspace", [2, 21, 2]]}
        demo_new_MOM_long['MOM_max_long'] = {'N1': [30,50,80,120,160]}
        def MOM_max_long(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            sma = talib.MAX(close, timeperiod=N1)
            sma = shift_numpy(sma, N2)
            true_cond = close - sma
            return {"price^signal_bool": true_cond>0, "signal1^price_gt_sma": true_cond}

        # 无界相对振荡
        MOM_long_dict['MOM_sma_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_sma_long'] = {'N1': [30,50,80,120,160]}
        def MOM_sma_long(market_df: pd.DataFrame, N1: int, is_inverse: bool = False) -> dict:

            close = market_df['close'].values
            sma = talib.SMA(close, timeperiod=N1)
            con_int = close - sma
            true_cond = con_int > 0
            if is_inverse:
                true_cond = ~true_cond
            return {"price^signal_bool": true_cond, "signal1^price_gt_sma": con_int}

        MOM_long_dict['MOM_cci_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_cci_long'] = {'N1': [30,50,80,120,160]}
        def MOM_cci_long(market_df: pd.DataFrame, N1: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            true_cond = cci > 0
            return {"price^signal_bool": true_cond, "signal1^cci": cci}

        # 无界相对振荡
        MOM_long_dict['MOM_rsi_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_rsi_long'] = {'N1': [30,50,80,120,160]}
        def MOM_rsi_long(market_df: pd.DataFrame, N1: int) -> dict:

            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            true_cond = rsi > 50
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi}

        # 无界相对振荡
        MOM_long_dict['MOM_cci_ma_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_cci_ma_long'] = {'N1': [30,50,80,120,160]}
        def MOM_cci_ma_long(market_df: pd.DataFrame, N1: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            ccima = talib.SMA(cci, timeperiod=N1)
            true_cond = cci > ccima
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^ccima": ccima}
        # 无界相对振荡
        MOM_long_dict['MOM_rsi_ma_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_rsi_ma_long'] = {'N1': [30,50,80,120,160]  }
        def MOM_rsi_ma_long(market_df: pd.DataFrame, N1: int) -> dict:

            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = talib.SMA(rsi, timeperiod=N1)
            true_cond = rsi > rsi_ma
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma}

        # 无界动量强度
        MOM_long_dict['MOM_roc_ma_long'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_long['MOM_roc_ma_long'] = {'N1': [30,50,80,120,160]}
        def MOM_roc_ma_long(market_df: pd.DataFrame, N1: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = talib.SMA(roc, N1)
            true_cond = roc > roc_ma
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma}

    if True:
        # 无界相对振荡
        MOM_short_dict['MOM_max_short'] = {'N1': ["linspace", [20, 201, 10]], 'N2': ["linspace", [2, 21, 2]]}
        demo_new_MOM_short['MOM_max_short'] = {'N1': [30, 50, 80, 120, 160]}
        def MOM_max_short(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            sma = talib.MIN(close, timeperiod=N1)
            sma = shift_numpy(sma, N2)

            true_cond = close - sma
            return {"price^signal_bool": true_cond < 0, "signal1^price_gt_sma": true_cond}
        # 无界相对振荡
        MOM_short_dict['MOM_min_short'] = {'N1': ["linspace", [20, 201, 10]],'N2': ["linspace", [2, 21, 2]]}
        demo_new_MOM_short['MOM_min_short'] = {'N1': [30,50,80,120,160]}
        def MOM_min_short(market_df: pd.DataFrame, N1: int, N2: int) -> dict:
            close = market_df['close'].values
            sma = talib.MIN(close, timeperiod=N1)
            sma = shift_numpy(sma, N2)

            true_cond = close - sma          
            return {"price^signal_bool": true_cond<0, "signal1^price_gt_sma": true_cond}
        MOM_short_dict['MOM_sma_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_sma_short'] = {'N1': [30,50,80,120,160]}
        def MOM_sma_short(market_df: pd.DataFrame, N1: int) -> dict:

            close = market_df['close'].values
            sma = talib.SMA(close, timeperiod=N1)
            true_cond = close - sma
            return {"price^signal_bool": true_cond<0, "signal1^price_gt_sma": true_cond}
        # 无界相对振荡
        MOM_short_dict['MOM_cci_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_cci_short'] = {'N1': [30,50,80,120,160]}
        def MOM_cci_short(market_df: pd.DataFrame, N1: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            true_cond = cci < 0
            return {"price^signal_bool": true_cond, "signal1^cci": cci}

        # 无界相对振荡
        MOM_short_dict['MOM_rsi_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_rsi_short'] = {'N1': [30,50,80,120,160]}
        def MOM_rsi_short(market_df: pd.DataFrame, N1: int) -> dict:

            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            true_cond = rsi < 50
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi}

        # 无界相对振荡
        MOM_short_dict['MOM_cci_ma_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_cci_ma_short'] = {'N1': [30,50,80,120,160]}
        def MOM_cci_ma_short(market_df: pd.DataFrame, N1: int) -> dict:
            high = market_df['high'].values
            low = market_df['low'].values
            close = market_df['close'].values
            cci = talib.CCI(high, low, close, timeperiod=N1)
            ccima = talib.SMA(cci, timeperiod=N1)
            true_cond = cci < ccima
            return {"price^signal_bool": true_cond, "signal1^cci": cci, "signal1^ccima": ccima}
        # 无界相对振荡
        MOM_short_dict['MOM_rsi_ma_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_rsi_ma_short'] = {'N1': [30,50,80,120,160]  }
        def MOM_rsi_ma_short(market_df: pd.DataFrame, N1: int) -> dict:

            close = market_df['close'].values
            rsi = talib.RSI(close, timeperiod=N1)
            rsi_ma = talib.SMA(rsi, timeperiod=N1)
            true_cond = rsi < rsi_ma
            return {"price^signal_bool": true_cond, "signal1^rsi": rsi, "signal1^rsi_ma": rsi_ma}

        # 无界动量强度
        MOM_short_dict['MOM_roc_ma_short'] = {'N1': ["linspace", [20, 201, 10]]}
        demo_new_MOM_short['MOM_roc_ma_short'] = {'N1': [30,50,80,120,160]}
        def MOM_roc_ma_short(market_df: pd.DataFrame, N1: int) -> dict:
            close = market_df['close'].values
            roc = talib.ROC(close, timeperiod=N1)
            roc_ma = talib.SMA(roc, N1)
            true_cond = roc < roc_ma
            return {"price^signal_bool": true_cond, "signal1^roc": roc, "signal1^roc_ma": roc_ma}




# ---------------- 调用示例 ----------------
if __name__ == "__main__":

    # Pandas 显示配置
    pd.set_option('display.max_rows', 10000)
    pd.set_option('display.max_columns', 10000)
    pd.set_option('display.width', 10000)
    pd.set_option('display.max_colwidth', 1500)
    pd.set_option('display.unicode.ambiguous_as_wide', True)
    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('expand_frame_repr', False)
    pd.set_option('display.float_format', lambda x: '%.4f' % x)

    # df = pd.read_csv(r"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel_long-10month\15min\entries_results\GCmain_15min_entries_20260701_20261020_4_1_全量滚动窗口筛选结果.csv")
    # df['s_name'] = df['策略名称'].apply(lambda x: x.split('&')[1])
    # df['f_name'] = df['s_name'].apply(lambda x: x.split('^')[0])
    # df['c_name'] = df['s_name'].apply(lambda x: x.split('^')[2])
    # df['s_type_name'] = df['f_name'].apply(lambda x: "_".join(x.split('_')[-2:]))
    # print(df.tail())
    # for k, df0 in df.groupby(['s_type_name','f_name']):
    #     # print(k)
    #     for k2, v in df0.groupby('c_name'):
    #         if "KC" not in k2:continue
    #         print(k,k2)
    #         print(v.describe([0.95]).iloc[:,:5])
    #

    # exit()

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

        def max_consecutive(cond):
            if not np.any(cond):
                return 0
            padded = np.concatenate(([False], cond, [False]))
            diff = np.diff(padded.astype(int))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            lengths = ends - starts
            return int(lengths.max()) if len(lengths) > 0 else 0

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
        # total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
        total_days = pd.Timedelta(datetime_arr[-1] - datetime_arr[0]).total_seconds() / (24 * 3600)

        time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
        days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
        if total_days <= 10:
            annualized_return = -1.0 if total_return <= -1 else (1 + total_return) ** 36 - 1
        else:
            annualized_return = -1.0 if total_return <= -1 else (1 + total_return) ** (1 + total_return) ** (365 / total_days) - 1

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
                    "first_bar": str(datetime_arr[0]),
                    "end_bar": str(datetime_arr[-1]),
                },
                **metrics,
            }
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

        return jz_arr, metrics


    import pandas as pd
    import numpy as np
    from pyecharts import options as opts
    from pyecharts.commons.utils import JsCode
    from pyecharts.charts import Grid, Line, Kline
    from pyecharts.globals import ThemeType



    def resample_market_data(
            market_df: pd.DataFrame,
            inv: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        if inv == "15min":
            market_df_new = market_df
        else:
            market_df["candle_begin_time"] = pd.to_datetime(market_df["candle_begin_time"], utc=True)
            market_df_new = market_df.resample(rule=inv, on="candle_begin_time", label='left', closed='left').agg(
                {
                    'open': 'first',
                    'high': 'max',
                    'low': 'min',
                    'close': 'last',
                    'volume': 'sum',
                })
            market_df_new.dropna(subset=["close"], inplace=True)
            market_df_new.reset_index(drop=False, inplace=True)

        return market_df_new

    def parse_params_to_types(params: List[str]) -> List[Any]:
        """将字符串参数转换为正确的类型（int, float, str），用于函数调用"""
        converted = []
        for param in params:
            # if isinstance(param, str) and not param.isdigit():
            #     converted.append(param)  # 保持字符串不变
            # elif isinstance(param, str) and param.isdigit():
            #     if float( param).is_integer():
            #         converted.append(int(param))
            #     else:
            #         converted.append(float(param))
            if param in ['True', "False"]:
                if param == "True":
                    converted.append(True)  # 保持字符串不变
                else:
                    converted.append(False)  # 保持字符串不变


            elif "." in param:
                converted.append(round(float(param), 5))
            elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                converted.append(int(param))
            else:
                converted.append(param)  # 保持字符串不变

        return converted


    def plot_stock_chart(df: pd.DataFrame, sub_dict: dict, signal_col: str = 'price^signal_bool',
                         title_name: str = '量化交易图表展示', subtitle_name: str = '主图 K线 & 副图指标') -> Grid:
        """
        使用 pyecharts 绘制主图(K线+信号高亮)和副图(多个指标)，共用时间轴。
        - 图例：左侧纵向排列
        - 副图 Y 轴：右侧带有独立的垂直缩放滑块 (Slider) 与内嵌鼠标缩放 (Inside)
        - 提示框：主副图统一联动合并显示
        """
        # 0. 数据清洗：将 DataFrame 和 Dict 中的 NaN/Inf 全部转为 None (JSON 的 null)
        df = df.replace([np.inf, -np.inf], np.nan)

        cleaned_sub_dict = {}
        for k, v in sub_dict.items():
            if isinstance(v, (list, np.ndarray, pd.Series)):
                v_list = list(v)
                cleaned_sub_dict[k] = [
                    x if (x is not None and not pd.isna(x) and not (isinstance(x, float) and np.isnan(x))) else None
                    for x in v_list
                ]
            else:
                cleaned_sub_dict[k] = v

        # 确保时间格式为干净的字符串，自动去除 +00:00 等时区后缀
        time_list = pd.to_datetime(df['candle_begin_time']).dt.strftime('%Y-%m-%d %H:%M:%S').tolist()

        # 1. 准备 K 线数据 [open, close, low, high]，过滤 NaN
        raw_kline = df[['open', 'close', 'low', 'high']].values
        kline_data = []
        for row in raw_kline:
            if any(pd.isna(x) for x in row):
                kline_data.append([None, None, None, None])
            else:
                kline_data.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])

        # 2. 创建主图：Kline (图例在左侧)
        kline = (
            Kline()
            .add_xaxis(time_list)
            .add_yaxis(
                series_name="K线",
                y_axis=kline_data,
                itemstyle_opts=opts.ItemStyleOpts(color="#ef232a", color0="#14b143"),
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(
                    title=title_name,
                    subtitle=subtitle_name,
                    title_textstyle_opts=opts.TextStyleOpts(color="#ffffff"),
                    subtitle_textstyle_opts=opts.TextStyleOpts(color="#aaaaaa")
                ),
                # 主图图例：左侧纵向排列
                legend_opts=opts.LegendOpts(
                    is_show=True,
                    orient="vertical",
                    pos_top="8%",
                    pos_left="1%",
                    textstyle_opts=opts.TextStyleOpts(color="#cccccc")
                ),
                xaxis_opts=opts.AxisOpts(
                    type_="category",
                    is_scale=True,
                    boundary_gap=True,
                    axislabel_opts=opts.LabelOpts(is_show=False),
                    splitline_opts=opts.SplitLineOpts(is_show=False),
                ),
                yaxis_opts=opts.AxisOpts(
                    is_scale=True,
                    splitline_opts=opts.SplitLineOpts(is_show=True, linestyle_opts=opts.LineStyleOpts(color="#222222")),
                    axislabel_opts=opts.LabelOpts(color="#aaaaaa"),
                ),
            )
        )

        # 3. 处理主图的信号区域高亮
        mark_areas = []
        in_signal = False
        start_idx = 0

        if signal_col in df.columns:
            signal_series = df[signal_col].values
            for i, val in enumerate(signal_series):
                if val and not pd.isna(val) and not in_signal:
                    in_signal = True
                    start_idx = i
                elif (not val or pd.isna(val)) and in_signal:
                    in_signal = False
                    mark_areas.append(opts.MarkAreaItem(x=(time_list[start_idx], time_list[i - 1]),
                                                        itemstyle_opts=opts.ItemStyleOpts(color="rgba(255, 255, 0, 0.12)")))
            if in_signal:
                mark_areas.append(opts.MarkAreaItem(x=(time_list[start_idx], time_list[-1]),
                                                    itemstyle_opts=opts.ItemStyleOpts(color="rgba(255, 255, 0, 0.12)")))

            if mark_areas:
                kline.set_series_opts(markarea_opts=opts.MarkAreaOpts(data=mark_areas))

        # 4. 创建副图：Line (图例在左侧下方)
        sub_line = Line().add_xaxis(time_list)

        for key, values in cleaned_sub_dict.items():
            sub_line.add_yaxis(
                series_name=key,
                y_axis=values,
                is_smooth=True,
                is_symbol_show=False,
                linestyle_opts=opts.LineStyleOpts(width=1.5),
            )

        sub_line.set_global_opts(
            # 副图图例：左侧下方纵向排列
            legend_opts=opts.LegendOpts(
                is_show=True,
                orient="vertical",
                pos_top="52%",
                pos_left="1%",
                textstyle_opts=opts.TextStyleOpts(color="#cccccc")
            ),
            xaxis_opts=opts.AxisOpts(
                type_="category",
                is_scale=True,
                boundary_gap=True,
                grid_index=1,
                axislabel_opts=opts.LabelOpts(is_show=True, color="#aaaaaa"),
                splitline_opts=opts.SplitLineOpts(is_show=False),
            ),
            yaxis_opts=opts.AxisOpts(
                grid_index=1,
                is_scale=True,
                splitline_opts=opts.SplitLineOpts(is_show=True, linestyle_opts=opts.LineStyleOpts(color="#222222")),
                axislabel_opts=opts.LabelOpts(color="#aaaaaa"),
            ),
            datazoom_opts=[
                # 1. 内部 X 轴联动缩放
                opts.DataZoomOpts(
                    is_show=True, type_="inside", xaxis_index=[0, 1],
                    range_start=50, range_end=100,
                ),
                # 2. 底部 X 轴滑动条
                opts.DataZoomOpts(
                    is_show=True, type_="slider", xaxis_index=[0, 1],
                    pos_top="93%", range_start=50, range_end=100,
                ),
                # 3. 副图 Y 轴内部鼠标滚轮缩放
                # opts.DataZoomOpts(
                #     is_show=True, type_="inside", yaxis_index=0,
                #     range_start=0, range_end=100,
                # ),
                # # 4. 新增：副图 Y 轴独立的垂直滑动条，显示在右侧
                # opts.DataZoomOpts(
                #     is_show=True, type_="slider", yaxis_index=0,
                #     orient="vertical", pos_right="5.5%", pos_top="8%",
                #     range_start=0, range_end=100,),
                # ),# 3. 副图 Y 轴内部鼠标滚轮缩放
                opts.DataZoomOpts(
                    is_show=True, type_="inside", yaxis_index=1,
                    range_start=0, range_end=100,
                ),
                # 4. 新增：副图 Y 轴独立的垂直滑动条，显示在右侧
                opts.DataZoomOpts(
                    is_show=True, type_="slider", yaxis_index=1,
                    orient="vertical", pos_right="5.5%", pos_top="54%",
                    range_start=0, range_end=100,
                ),
            ]
        )

        # 5. Grid 组合：左侧留出空间给纵向图例 (pos_left="14%")，右侧留出空间给副图 Y 轴滑块 (pos_right="8%")
        grid = Grid(
            init_opts=opts.InitOpts(
                width="1800px",
                height="1300px",
                theme=ThemeType.DARK,
                bg_color="#101010"
            )
        )
        grid.add(kline, grid_opts=opts.GridOpts(pos_left="14%", pos_right="8%", pos_top="8%", height="42%"))
        grid.add(sub_line, grid_opts=opts.GridOpts(pos_left="14%", pos_right="8%", pos_top="54%", height="34%"))

        # 6. 原生配置注入（联动光标与单浮窗合并提示）
        grid.options["axisPointer"] = {
            "link": [{"xAxisIndex": "all"}],
            "label": {"backgroundColor": "#555"},
        }

        tooltip_formatter = JsCode(
            """
            function(params) {
                if (!params || params.length === 0) return '';
                var idx = params[0].dataIndex;
                var html = '<div style="font-weight:bold;margin-bottom:4px;">' + params[0].axisValue + '</div>';

                var container = document.querySelector('.chart-container');
                if (!container) return html;
                var chartInstance = echarts.getInstanceByDom(container);
                if (!chartInstance) return html;

                var opt = chartInstance.getOption();
                if (!opt || !opt.series) return html;

                opt.series.forEach(function(s) {
                    if (!s.data || s.data.length <= idx) return;
                    var v = s.data[idx];
                    if (v === undefined || v === null || v === 'NaN') return;

                    var marker = '';
                    for (var i = 0; i < params.length; i++) {
                        if (params[i].seriesName === s.name && params[i].marker) {
                            marker = params[i].marker;
                            break;
                        }
                    }

                    if (s.type === 'candlestick') {
                        if (Array.isArray(v) && v.length >= 4) {
                            html += marker + '<b>' + s.name + '</b>&nbsp;开:' + v[0] + ' 收:' + v[1]
                                  + ' 低:' + v[2] + ' 高:' + v[3] + '<br/>';
                        }
                    } else {
                        html += marker + '<b>' + s.name + '</b>: ' + v + '<br/>';
                    }
                });
                return html;
            }
            """
        )

        grid.options["tooltip"] = {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "backgroundColor": "rgba(30, 30, 30, 0.9)",
            "borderColor": "#444",
            "borderWidth": 1,
            "textStyle": {"color": "#ffffff"},
            "formatter": tooltip_formatter,
        }

        return grid


    df = pd.read_csv(r"D:\贵金属_data\comex_15min\comex_GCmain_15min.csv")
    df['candle_begin_time'] = pd.to_datetime(df['candle_begin_time'], utc=True)
    df = df[df['candle_begin_time'] >= pd.to_datetime('2026-06-01', utc=True)]
    df = resample_market_data(df,"2h")

    # res = right_SMI_J_hist_short(df, 80, 150, 0.4, 'stdma', 'short')
    stg_name = 'MOM_right_SMI_K_direct_short^80^MAMA_plus^104^4.0'
    func_name = stg_name.split('^')[0]
    params = stg_name.split('^')[1:]

    params = parse_params_to_types(params)
    res = eval(func_name)(df, *params)
    print("返回的指标 keys:", res.keys())
    for k, v in res.items():
        print(k)
        print(v)
    df['price^signal_bool'] = res.pop('price^signal_bool')
    df['candle_begin_time'] = pd.to_datetime(df['candle_begin_time'], utc=True)
    df['price^signal_bool'] = df['price^signal_bool'].astype(int).shift(1).fillna(0)
    print(df.tail())
    # df["jz"], met = basic_metrics_future(df['price^signal_bool'].to_numpy(),
    #                                      df['close'].to_numpy(), df['open'].to_numpy(),
    #                                      df['candle_begin_time'].to_numpy(),
    #                                      "strategy_name", 0.0000, 0, jz_mode="d"
    #                                      )
    # print(met)

    chart = plot_stock_chart(
        df, res,
        title_name="贵金属 GCmain 15min",
        subtitle_name=stg_name,
    )
    chart.render("stock_indicator_chart.html")
    print("图表已成功生成并保存，图例在左侧，副图右侧已加上独立的 Y 轴缩放滑块！")
