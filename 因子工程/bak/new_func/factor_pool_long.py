
"""过滤条件函数"""
from typing import Dict, List, Tuple, Set, Union, Any, Optional
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd
import talib

# 数据层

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
            denominator = h_max - l_min
            rsv = np.full_like(close, np.nan, dtype=np.float64)
            valid = np.isfinite(denominator) & (denominator > 0)
            rsv[valid] = 100 * (close[valid] - l_min[valid]) / denominator[valid]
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


        def MACD_s(
            market_df: pd.DataFrame,
            fastperiod: int = 12,
            slowperiod: int = 26,
            signalperiod: int = 9,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            return MACD(close, fastperiod, slowperiod, signalperiod)[1]


        def MACD_h(
            market_df: pd.DataFrame,
            fastperiod: int = 12,
            slowperiod: int = 26,
            signalperiod: int = 9,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            return MACD(close, fastperiod, slowperiod, signalperiod)[2]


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


        def STOCH_d(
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
            )[1]


        def STOCH_j(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 3,
        ) -> np.ndarray:
            return STOCH_k(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
            ) - STOCH_d(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
            )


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


        def SMI_d(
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
            )[1]


        def SMI_j(
            market_df: pd.DataFrame,
            fastk_period: int = 9,
            slowk_period: int = 3,
            slowd_period: int = 5,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            return SMI_k(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            ) - SMI_d(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )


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


        def RVI_d(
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
            )[1]


        def RVI_j(
            market_df: pd.DataFrame,
            fastk_period: int,
            slowk_period: int,
            slowd_period: int,
            MA_Type: str = "SMA",
        ) -> np.ndarray:
            return RVI_k(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            ) - RVI_d(
                market_df,
                fastk_period,
                slowk_period,
                slowd_period,
                MA_Type,
            )


        def STOCHRSI_k(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            return talib.STOCHRSI(
                close,
                timeperiod=timeperiod,
                fastk_period=fastk_period,
                fastd_period=fastd_period,
            )[0]


        def STOCHRSI_d(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            close = _get_market_array(market_df, "close")
            return talib.STOCHRSI(
                close,
                timeperiod=timeperiod,
                fastk_period=fastk_period,
                fastd_period=fastd_period,
            )[1]


        def STOCHRSI_j(
            market_df: pd.DataFrame,
            timeperiod: int = 14,
            fastk_period: int = 5,
            fastd_period: int = 3,
        ) -> np.ndarray:
            return STOCHRSI_k(
                market_df,
                timeperiod,
                fastk_period,
                fastd_period,
            ) - STOCHRSI_d(
                market_df,
                timeperiod,
                fastk_period,
                fastd_period,
            )


        STOCH_K = STOCH_k
        STOCH_D = STOCH_d
        STOCH_J = STOCH_j
        SMI_K = SMI_k
        SMI_D = SMI_d
        SMI_J = SMI_j
        RVI_K = RVI_k
        RVI_D = RVI_d
        RVI_J = RVI_j
        STOCHRSI_K = STOCHRSI_k
        STOCHRSI_D = STOCHRSI_d
        STOCHRSI_J = STOCHRSI_j


    # 量
    if True:
        def vol_fn1(
            volume: np.ndarray,
            N1: int=100,
            N2: int = 205,
            F3: int = 49,
            B4: bool = True,
        ) -> np.ndarray:
            v_ind = np.log(volume) / MA(np.log(volume), N1)
            v_ind = np.where(v_ind > 0, v_ind, 0)
            v_ind = rolling_func(v_ind,N2,"rank_pct")

            if B4:
                trade_con = np.where(v_ind > F3/100, True, False)
            else:
                trade_con = np.where(v_ind < F3/100, True, False)

            return trade_con
        def vol_fn2(
            volume: np.ndarray,
            N1: int = 50,
            N2: int = 205,
            F3: int = 49,
            B4: bool = True,
        ) -> np.ndarray:
            v_ind = MA(np.log(volume), N1)/MA(np.log(volume), N2)
            v_ind = np.where(v_ind > 0, v_ind, 0)
            v_ind = rolling_func(v_ind,N2,"rank_pct")
            if B4:
                trade_con = np.where(v_ind > F3/100, True, False)
            else:
                trade_con = np.where(v_ind < F3/100, True, False)

            return trade_con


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
                if v[1] not in df.columns:
                    raise ValueError(f"{k} references unknown parameter {v[1]}")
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


    def is_true_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([True] * len(market_df))
        return {"price^signal_bool": result}

    def is_false_signal(market_df: pd.DataFrame) -> dict:
        result = np.array([False] * len(market_df))
        return {"price^signal_bool": result}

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

    def _rolling_pct_rank(x: np.ndarray, window: int) -> np.ndarray:
        """滚动历史分位（0-1）：当前值在过去 window 根中的百分位。"""
        # return pd.Series(x).rolling(window).rank(pct=True).values
        return rolling_func(x, window, "rank_pct", nan_safe=True)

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


if True:

    def one_line_to_signal(yz, *para, line_style="stdma", return_dict=False):
        yz = _get_factor_array(yz, name="yz")
        if line_style == "stdma":
            if len(para) != 3:
                raise ValueError("stdma requires N1, N2 and F3")
            N1, N2, F3 = para
            one_line0 = signal_func_style_stdma(yz, N1, N2)
            one_line = F3 * one_line0
            signal_con = yz > one_line
        elif line_style == "sma":
            if len(para) != 1:
                raise ValueError("sma requires a period or a precomputed line")
            period_or_line = para[0]
            if np.isscalar(period_or_line):
                one_line = MA(yz, int(period_or_line), "SMA")
            else:
                one_line = _get_factor_array(period_or_line, name="one_line")
                _validate_same_length({"yz": yz, "one_line": one_line})
            signal_con = yz > one_line
        elif line_style == "rank_pct":
            if len(para) != 2:
                raise ValueError("rank_pct requires n1 and f2")
            n1, f2 = para
            one_line = rolling_func(yz, n1, "rank_pct", nan_safe=True)
            signal_con = one_line > f2
        elif line_style == "quantile":
            if len(para) != 2:
                raise ValueError("quantile requires n1 and f2")
            n1, f2 = para
            one_line = rolling_func(yz, n1, "quantile", nan_safe=True, q=f2)
            signal_con = yz > one_line
        else:
            raise ValueError(
                "line_style must be one of: stdma, sma, rank_pct, quantile"
            )
        signal_con = signal_con.astype(bool)

        if return_dict:
            return {
                "price^signal_bool": signal_con,
                "signal1^yz": yz,
                "signal1^c": one_line,
            }
        return signal_con, one_line


    # ---------- 信号层：right=水平比较 / left=cross 穿越 ----------
    def channel_to_signal_np(yz: np.ndarray, up: np.ndarray, dn: np.ndarray,
                             direction="long", side="right") -> np.ndarray:
        if side not in {"right", "left"}:
            raise ValueError(f"unsupported side: {side}")
        if direction not in {"long", "short", 1, -1, True, False}:
            raise ValueError(f"unsupported direction: {direction}")

        yz = _get_factor_array(yz, name="yz")
        up = _get_factor_array(up, name="up")
        dn = _get_factor_array(dn, name="dn")
        _validate_same_length({"yz": yz, "up": up, "dn": dn})

        signal = np.full(len(yz), np.nan, dtype=np.float64)
        is_long = direction in {"long", 1, True}
        if side == "right":
            if is_long:
                signal[yz > up] = 1
                signal[yz < dn] = 0
            else:
                signal[yz < dn] = 1
                signal[yz > up] = 0
        elif is_long:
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
        return np.where(np.isnan(signal), False, signal).astype(bool)

    # ---------- 通道层：BB/KC/QT/MM 合并，side 区分左右 ----------
    def channel_up_dn(yz: np.ndarray, T1="", M1=30, M2=2.2,
                      direction='long', side='right', return_dict=False):
        if T1 not in {"BB", "BB2", "BB3", "KC", "QT", "MM"}:
            raise ValueError(f"unsupported channel type: {T1}")
        M1 = _validate_positive_period("M1", M1)
        if not np.isscalar(M2) or not np.isfinite(M2):
            raise ValueError(f"M2 must be finite: {M2}")

        yz = _get_factor_array(yz, name="yz")
        if T1 == "BB":
            up, dn, _ = talib.BBANDS(yz, M1, M2, M2)
        elif T1 == "BB2":
            _, up, dn = talib.BBANDS(yz, M1, M2, M2)
        elif T1 == "BB3":
            up, _, dn = talib.BBANDS(yz, M1, M2, M2)
        elif T1 == "KC":
            atr0 = talib.ATR(talib.MAX(yz, 3), talib.MIN(yz, 3), yz, timeperiod=M1)
            up = yz + atr0 * M2
            dn = yz - atr0 * M2
        elif T1 == "QT":
            q = np.clip(M2 / 10, 0, 1)
            q = max(q, 1 - q)
            yz_s = pd.Series(yz)
            up = yz_s.rolling(M1).quantile(q).to_numpy()
            dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()
        else:
            up = talib.MAX(yz, timeperiod=M1)
            dn = talib.MIN(yz, timeperiod=M1)

        up = shift_numpy(up)
        dn = shift_numpy(dn)
        signal = channel_to_signal_np(yz, up, dn, direction=direction, side=side)

        if return_dict:
            return {
                "price^signal_bool": signal,
                "signal1^up": up,
                "signal1^dn": dn,
                "signal1^yz": yz,
            }
        return signal, up, dn


    def channel_me(yz: np.ndarray, T1="", M1=30, M2=2.2, direction='long', side='right'):
        if T1 == "MA":
            me = talib.SMA(yz, M1)
        elif T1 == "QT":
            q = np.clip(M2 / 10, 0, 1)       # rolling 无法 numpy 平替，此分支保留 pandas
            yz_s = pd.Series(yz)
            me = yz_s.rolling(M1).quantile(q).to_numpy()

        me = shift_numpy(me)
        return  me


right_long={}
if True:
# 通道信号 ["BB","KC","QT","MM"]
    right_long['right_MA_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],"T5":['right'],'T6':['long']}
    def right_MA_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MA(market_df['close'].to_numpy(),N1,"SMA")
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_EMA_MA_diff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_EMA_MA_diff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = EMA_MA_diff(close,N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_MOM_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MOM_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MOM(market_df['close'].to_numpy(),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_TSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = TSI(close, firstperiod=N1, secondperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz0, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz0}

    right_long['right_TRIX_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TRIX_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = TRIX(market_df['close'].to_numpy(), N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_CCI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_CCI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz = CCI(high, low, close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_AROONOSC_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_AROONOSC_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz = AROONOSC(high, low, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    right_long['right_SLOPE_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],'T6': ['long']}
    def right_SLOPE_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        close = market_df['close'].values
        _, yz = EMA_SLOPE(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCH_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N1*0.1))
        yz = STOCH_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCH_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCH_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RVI_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RVI_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    right_long['right_STOCHRSI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_k(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCHRSI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_j(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)

        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}
    right_long['right_MACD_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MACD_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MACD_f(market_df, N1, N3, 9)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_MACD_H_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_MACD_H_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MACD_h(market_df, N1, N3, 9)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_SMI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_SMI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_SMI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_SMI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

left_long={}
if True:
# 通道信号 ["BB","KC","QT","MM"]
    left_long['left_MA_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],"T5":['left'],'T6':['long']}
    def left_MA_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        yz = MA(market_df['close'].to_numpy(),N1,"SMA")
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_EMA_MA_diff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_EMA_MA_diff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = EMA_MA_diff(close,N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_MOM_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_MOM_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        yz = MOM(market_df['close'].to_numpy(),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_TSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = TSI(close, firstperiod=N1, secondperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_RSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz0, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz0}

    left_long['left_TRIX_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TRIX_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        yz = TRIX(market_df['close'].to_numpy(), N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_CCI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_CCI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz = CCI(high, low, close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_AROONOSC_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_AROONOSC_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz = AROONOSC(high, low, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    left_long['left_SLOPE_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['left'],'T6': ['long']}
    def left_SLOPE_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        close = market_df['close'].values
        _, yz = EMA_SLOPE(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_STOCH_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N1*0.1))
        yz = STOCH_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_STOCH_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCH_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_RVI_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_RVI_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    left_long['left_MACD_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_MACD_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        yz = MACD_f(market_df, N1, N3, 9)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_MACD_H_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['left'],'T6':['long']}
    def left_MACD_H_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        yz = MACD_h(market_df, N1, N3, 9)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_SMI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['left'],'T6':['long']}
    def left_SMI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_SMI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['left'],'T6':['long']}
    def left_SMI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_STOCHRSI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['left'],'T6':['long']}
    def left_STOCHRSI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_k(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_long['left_STOCHRSI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['left'],'T6':['long']}
    def left_STOCHRSI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_j(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)

        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


right_long_with_fn={}
if True:
# 通道信号 ["BB","KC","QT","MM"]
    right_long_with_fn['right_MA_long_with_fn'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],"T5":['right'],'T6':['long'],"T7":['vol_fn1','vol_fn2']}
    def right_MA_long_with_fn(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long',T7:str='vol_fn1') -> dict:
        yz = MA(market_df['close'].to_numpy(),N1,"SMA")
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        with_fn = T7
        if with_fn:
            signal_con1 = eval(with_fn)(market_df['volume'].values,N1=N1,N2=N3,F3=49,B4=True,)
            signal_con = np.all([signal_con,signal_con1],axis=0)

        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_EMA_MA_diff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_EMA_MA_diff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = EMA_MA_diff(close,N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_MOM_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MOM_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MOM(market_df['close'].to_numpy(),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_TSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz = TSI(close, firstperiod=N1, secondperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RSI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RSI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz0, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz0}

    right_long['right_TRIX_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TRIX_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = TRIX(market_df['close'].to_numpy(), N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_CCI_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_CCI_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz = CCI(high, low, close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_AROONOSC_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_AROONOSC_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz = AROONOSC(high, low, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    right_long['right_SLOPE_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],'T6': ['long']}
    def right_SLOPE_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        close = market_df['close'].values
        _, yz = EMA_SLOPE(close, timeperiod=N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCH_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N1*0.1))
        yz = STOCH_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCH_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCH_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RVI_K_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_RVI_J_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = RVI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    right_long['right_STOCHRSI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_k(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_STOCHRSI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = STOCHRSI_j(market_df, N1, N1, N2)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)

        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}
    right_long['right_MACD_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MACD_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MACD_f(market_df, N1, N3, 9)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_MACD_H_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["QT","MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_MACD_H_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        yz = MACD_h(market_df, N1, N3, 9)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_SMI_K_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_SMI_K_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_k(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_long['right_SMI_J_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB","KC","QT","MM"], 'N3': ['*arange', 'N1', [0.8, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]]  , "T5":['right'],'T6':['long']}
    def right_SMI_J_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz = SMI_j(market_df, N1, N2, 3)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

# 因子工具层
def _validate_positive_period(name: str, value: int) -> int:
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer: {value}")
    return int(value)


def identity(yz) -> np.ndarray:
    return _get_factor_array(yz, name="yz").copy()

def signal_func_style_2madiff(yz0, M1, M2) -> np.ndarray:
    yz0 = _get_factor_array(yz0, name="yz0")
    M1 = _validate_positive_period("M1", M1)
    M2 = _validate_positive_period("M2", M2)
    return talib.MA(yz0, M1) - talib.MA(yz0, M2)


def signal_func_style_hist(yz0, M1, M2, M3=10) -> np.ndarray:
    M3 = _validate_positive_period("M3", M3)
    yz1 = signal_func_style_2madiff(yz0, M1, M2)
    return yz1 - talib.SMA(yz1, M3)


def signal_func_style_stdma(yz0, N1, N2) -> np.ndarray:
    yz0 = _get_factor_array(yz0, name="yz0")
    N1 = _validate_positive_period("N1", N1)
    N2 = _validate_positive_period("N2", N2)
    yz_std = talib.STDDEV(yz0, N2)
    return talib.SMA(yz_std, N1)

# 2ma_diff_bb
right_2ma_diff_long={}
if True:

    right_2ma_diff_long['right_MA_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],
                                   "T5": ['right'], 'T6': ['long']}
    def right_MA_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MA(market_df['close'].to_numpy(),N1,"SMA")
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_EMA_MA_diff_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"],
                                                         'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_EMA_MA_diff_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        close = market_df['close'].values

        yz0 = EMA_MA_diff(close,N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_MOM_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MOM_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        yz0 = MOM(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    right_2ma_diff_long['right_TSI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_RSI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_TRIX_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TRIX_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        yz0 = talib.TRIX(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_CCI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_CCI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = CCI(high, low, close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_AROONOSC_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_AROONOSC_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_SLOPE_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SLOPE_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        close = market_df['close'].values
        _, yz0 = EMA_SLOPE(close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_STOCH_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_STOCH_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_RVI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = RVI_k(market_df, N1, N2, 3)

        yz = signal_func_style_2madiff(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_RVI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_STOCHRSI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = STOCHRSI_k(market_df, N1, N1, N2)

        yz = signal_func_style_2madiff(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_STOCHRSI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))

        yz0 = STOCHRSI_j(market_df, N1, N1, N2)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_MACD_2madiff_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],
                                     'T6': ['long']}
    def right_MACD_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MACD_f(market_df, N1, N3, 9)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_MACD_H_2madiff_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],
                                     'T6': ['long']}
    def right_MACD_H_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_SMI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SMI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_2ma_diff_long['right_SMI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SMI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

# 2ma_diff_bb
left_2ma_diff_long={}
if True:

    left_2ma_diff_long['left_MA_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],
                                   "T5": ['left'], 'T6': ['long']}
    def left_MA_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MA(market_df['close'].to_numpy(),N1,"SMA")
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_EMA_MA_diff_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"],
                                                         'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_EMA_MA_diff_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        close = market_df['close'].values

        yz0 = EMA_MA_diff(close,N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_MOM_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_MOM_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        yz0 = MOM(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


    left_2ma_diff_long['left_TSI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_RSI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_TRIX_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TRIX_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        yz0 = talib.TRIX(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_CCI_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_CCI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = CCI(high, low, close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_AROONOSC_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_AROONOSC_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_SLOPE_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SLOPE_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        close = market_df['close'].values
        _, yz0 = EMA_SLOPE(close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_STOCH_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_STOCH_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_RVI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = RVI_k(market_df, N1, N2, 3)

        yz = signal_func_style_2madiff(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_RVI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_STOCHRSI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCHRSI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = STOCHRSI_k(market_df, N1, N1, N2)

        yz = signal_func_style_2madiff(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_STOCHRSI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCHRSI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))

        yz0 = STOCHRSI_j(market_df, N1, N1, N2)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_MACD_2madiff_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['left'],
                                     'T6': ['long']}
    def left_MACD_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MACD_f(market_df, N1, N3, 9)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_MACD_H_2madiff_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['left'],
                                     'T6': ['long']}
    def left_MACD_H_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_SMI_K_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SMI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_2ma_diff_long['left_SMI_J_2madiff_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SMI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, 3)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

# 2ma hist bb
right_hist_long ={}
if True:
    right_hist_long['right_MA_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],
                                   "T5": ['right'], 'T6': ['long']}
    def right_MA_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MA(market_df['close'].to_numpy(),N1,"SMA")
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_EMA_MA_diff_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_EMA_MA_diff_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        close = market_df['close'].values

        yz0 = EMA_MA_diff(close,N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_MOM_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_MOM_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        yz0 = MOM(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_TSI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TSI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_RSI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RSI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_TRIX_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_TRIX_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        yz0 = talib.TRIX(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_CCI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_CCI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = CCI(high, low, close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_AROONOSC_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_AROONOSC_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_SLOPE_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SLOPE_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6='long') -> dict:
        close = market_df['close'].values
        _, yz0 = EMA_SLOPE(close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_STOCH_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_STOCH_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCH_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N3 = max(5,N3)

        yz0 = STOCH_j(market_df, N1, N3, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_RVI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = RVI_k(market_df, N1, N2, 3)

        yz = signal_func_style_hist(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_RVI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_RVI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_STOCHRSI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_STOCHRSI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = STOCHRSI_k(market_df, N1, N1, N2)

        yz = signal_func_style_hist(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_STOCHRSI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}

    right_hist_long['right_MACD_hist_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],
                                     'T6': ['long']}
    def right_MACD_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MACD_f(market_df, N1, N3, 9)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_MACD_H_hist_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['right'],
                                     'T6': ['long']}
    def right_MACD_H_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'right', T6: str = 'long') -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_SMI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SMI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    right_hist_long['right_SMI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['right'],'T6':['long']}
    def right_SMI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    def right_STOCHRSI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='right',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N1, N2)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

left_hist_long ={}
if True:
    left_hist_long['left_MA_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]],
                                   "T5": ['left'], 'T6': ['long']}
    def left_MA_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MA(market_df['close'].to_numpy(),N1,"SMA")
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_EMA_MA_diff_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_EMA_MA_diff_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        close = market_df['close'].values

        yz0 = EMA_MA_diff(close,N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_MOM_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_MOM_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        yz0 = MOM(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_TSI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TSI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_RSI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RSI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_TRIX_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_TRIX_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        yz0 = talib.TRIX(market_df['close'].to_numpy(), N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_CCI_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_CCI_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = CCI(high, low, close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_AROONOSC_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_AROONOSC_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_SLOPE_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SLOPE_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6='long') -> dict:
        close = market_df['close'].values
        _, yz0 = EMA_SLOPE(close, timeperiod=N1)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_STOCH_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_STOCH_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCH_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N3 = max(5,N3)

        yz0 = STOCH_j(market_df, N1, N3, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_RVI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = RVI_k(market_df, N1, N2, 3)

        yz = signal_func_style_hist(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_RVI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_RVI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_STOCHRSI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_STOCHRSI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz1 = STOCHRSI_k(market_df, N1, N1, N2)

        yz = signal_func_style_hist(yz1,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_STOCHRSI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}

    left_hist_long['left_MACD_hist_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['left'],
                                     'T6': ['long']}
    def left_MACD_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MACD_f(market_df, N1, N3, 9)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_MACD_H_hist_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]], "T5": ['left'],
                                     'T6': ['long']}
    def left_MACD_H_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float, T5: str = 'left', T6: str = 'long') -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)

        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_SMI_K_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SMI_K_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    left_hist_long['left_SMI_J_hist_long'] = {'N1': ["linspace", [20, 281, 20]], 'T2': ["BB", "BB2", "KC", "QT", "MM"], 'N3': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F4': ["arange", [1.0, 3.1, 0.2]] , "T5":['left'],'T6':['long']}
    def left_SMI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, 3)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}

    def left_STOCHRSI_J_hist_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float,T5:str='left',T6:str='long') -> dict:
        N2 = max(5,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N1, N2)
        yz = signal_func_style_hist(yz0,int(N1*0.5),N1)
        signal_con, up, dn = channel_up_dn(yz, T2, N3, F4, direction=T6, side=T5)
        return {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn, "signal1^yz": yz}


# higher line
right_higher_long ={}
if True:
    right_higher_long['right_MACD_stdma_long'] = {'N1': ["linspace", [20, 151, 10]],  'N2': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F3': [-1,0,1]}
    def right_MACD_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        yz = MACD_f(market_df, N1, N2, 9)
        signal_line = MACD_s(market_df, N1, N2, 9)
        signal_con, one_line = one_line_to_signal(yz, signal_line, line_style="sma")
        return {"price^signal_bool": signal_con,  "signal1^yz": yz, "signal1^c": one_line}

    right_higher_long['right_MACD_H_stdma_long'] = {'N1': ["linspace", [20, 101, 10]],  'N2': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F3': [-1,0,1]}
    def right_MACD_H_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        yz = MACD_h(market_df, N1, N2, 9)
        signal_con, one_line = one_line_to_signal(
            yz, N1, N2, F3, line_style="stdma"
        )
        return {"price^signal_bool": signal_con,  "signal1^yz": yz, "signal1^c": one_line}

    right_higher_long['right_EMA_MA_diff_stdma_long'] = {'N1': ["linspace", [20, 101, 10]],  'N2': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F3': [-1,0,1]}
    def right_EMA_MA_diff_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        close = market_df['close'].values

        yz = EMA_MA_diff(close,N1)

        signal_con, one_line = one_line_to_signal(
            yz, N1, N2, F3, line_style="stdma"
        )
        return {"price^signal_bool": signal_con,  "signal1^yz": yz, "signal1^c": one_line}



    right_higher_long['right_TSI_stdma_long'] = {'N1': ["linspace", [20, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F3': [-1, 0, 1]}
    def right_TSI_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)

        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}

    right_higher_long['right_RSI_stdma_long'] = {'N1': ["linspace", [20, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F3': [-1, 0, 1]}
    def right_RSI_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}

    right_higher_long['right_AROONOSC_stdma_long'] = {'N1': ["linspace", [30, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F3': [-1, 0, 1]}
    def right_AROONOSC_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        close = market_df['close'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)

        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}
    right_higher_long['right_STOCH_K_stdma_long'] = {'N1': ["linspace", [30, 101, 10]],  'N2': ['*arange', 'N1', [0.8, 2.01, 0.2]], 'F3': [-1,0,1]}
    def right_STOCH_K_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        yz0 = STOCH_k(market_df, N1, N2, 3)
        # AUDIT FIX: compare the centered oscillator to its centered volatility threshold.
        yz_centered = yz0 - 50.0
        signal_con, one_line = one_line_to_signal(
            yz_centered, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}


    right_higher_long['right_STOCH_J_stdma_long'] = {'N1': ["linspace", [30, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.22]], 'F3': [-1, 0, 1]}
    def right_STOCH_J_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:

        yz0 = STOCH_j(market_df, N1, N2, 3)
        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}

    right_higher_long['right_SMI_J_stdma_long'] = {'N1': ["linspace", [20, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.22]], 'F3': [-1, 0, 1]}
    def right_SMI_J_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:

        yz0 = SMI_j(market_df, N1, N2, 3)
        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}

    right_higher_long['right_RVI_J_stdma_long'] = {'N1': ["linspace", [20, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.22]], 'F3': [-1, 0, 1]}
    def right_RVI_J_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        yz0 = RVI_j(market_df, N1, N2, 3)
        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )

        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}

    right_higher_long['right_STOCHRSI_J_stdma_long'] = {'N1': ["linspace", [20, 101, 10]], 'N2': ['*arange', 'N1', [0.8, 2.01, 0.22]], 'F3': [-1, 0, 1]}
    def right_STOCHRSI_J_stdma_long(market_df: pd.DataFrame, N1: int, N2: int, F3: float) -> dict:
        yz0 = STOCHRSI_j(market_df, N1, N1, N2)
        signal_con, one_line = one_line_to_signal(
            yz0, N1, N2, F3, line_style="stdma"
        )
        return {"price^signal_bool": signal_con, "signal1^yz": yz0, "signal1^c": one_line}
