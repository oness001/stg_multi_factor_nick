
"""过滤条件函数"""
import warnings
from typing import Dict, List, Tuple, Set, Union, Any, Optional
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
    def shift_numpy(arr: np.ndarray, n: int = 1) -> np.ndarray:
        arr = np.asarray(arr)
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return arr.copy()
        if n >= len(arr):
            return np.full(len(arr), np.nan, dtype=np.float64)
        return np.concatenate((np.full(n, np.nan, dtype=np.float64), arr[:-n]))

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
        """z-score 标准化；STDDEV 接近 0（横盘）时返回 NaN，避免 inf 污染下游。"""
        yz = _get_factor_array(yz, name="yz")
        ma = talib.SMA(yz, M2)
        std = talib.STDDEV(yz, M2)
        out = np.full_like(yz, np.nan, dtype=np.float64)
        valid = np.isfinite(std) & (std > 1e-11)
        out[valid] = (yz[valid] - ma[valid]) / std[valid]
        return out

    def signal_func_style_2madiff(yz0, M1, M2) -> np.ndarray:
        yz0 = _get_factor_array(yz0, name="yz0")
        M1 = _validate_positive_period("M1", M1)
        M2 = _validate_positive_period("M2", M2)
        return talib.SMA(yz0, M1) - talib.SMA(yz0, M2)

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
                signal[crossover(yz, up)] = 1
                signal[crossunder(yz, dn)] = 0

            else:
                signal[crossunder(yz, dn)] = 1
                signal[crossover(yz, up)] = 0
                # signal[yz < dn] = 1
                # signal[yz > up] = 0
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

        # signal = ffill_numpy(signal)
        return np.where(np.isnan(signal), False, signal).astype(bool)


    # ---------- 通道层：BB/KC/QT/MM 合并，side 区分左右 ----------
    def channel_up_dn_k(yz: np.ndarray, T1="", M1=30, M2=2.2,
                      direction='long', side='right',
                      return_dict=0):

        M1 = _validate_positive_period("M1", M1)
        if not np.isscalar(M2) or not np.isfinite(M2):
            raise ValueError(f"M2 must be finite: {M2}")

        yz = _get_factor_array(yz, name="yz")
        signal = np.full(len(yz), np.nan, dtype=np.float64)
        log_dict ={}
        if T1 == "BB":
            r_N= 200
            yz_50_quantile = pd.Series(yz).rolling(r_N).quantile(0.5)
            yz_50_quantile = yz_50_quantile.values
            yz_90_quantile = pd.Series(yz).rolling(r_N).quantile(0.9)
            yz_90_quantile = yz_90_quantile.values
            yz_10_quantile = pd.Series(yz).rolling(r_N).quantile(0.1)
            yz_10_quantile = yz_10_quantile.values

            log_dict['signal1^90qtl'] = yz_90_quantile
            log_dict['signal1^10qtl'] = yz_10_quantile
            log_dict['signal1^50qtl'] = yz_50_quantile
            if direction == 'long':
                up, dn, _ = talib.BBANDS(yz, M1, M2, M2)
                up = shift_numpy(up)
                dn = shift_numpy(dn)
                up_con_up = up < yz_90_quantile
                signal[crossover(yz, up)&up_con_up] = 1
                signal[crossover(yz, dn)&(dn>yz_50_quantile) ] = 1

            elif direction == 'short':
                _,up, dn = talib.BBANDS(yz, M1, M2, M2)
                up = shift_numpy(up)
                dn = shift_numpy(dn)
                dn_con_dn = dn > yz_10_quantile

                signal[crossunder(yz, dn)& dn_con_dn] = 1
                signal[crossunder(yz, up) & (up < yz_50_quantile)] = 1

        elif T1 == "BB_pro":
            r_N= 200
            yz_50_quantile = pd.Series(yz).rolling(r_N).quantile(0.5)
            yz_50_quantile = yz_50_quantile.values
            yz_90_quantile = pd.Series(yz).rolling(r_N).quantile(0.9)
            yz_90_quantile = yz_90_quantile.values
            yz_10_quantile = pd.Series(yz).rolling(r_N).quantile(0.1)
            yz_10_quantile = yz_10_quantile.values

            log_dict['signal1^90qtl'] = yz_90_quantile
            log_dict['signal1^10qtl'] = yz_10_quantile
            log_dict['signal1^50qtl'] = yz_50_quantile
            up_con = yz < yz_90_quantile
            dn_con = yz > yz_10_quantile
            yzstd = talib.STDDEV(yz,M1)
            yzme = talib.SMA(yz,M1)
            with np.errstate(divide='ignore', invalid='ignore'):

                yz = (yz -yzme)/yzstd

            up = talib.MAX(yz,M1)
            dn = talib.MIN(yz,M1)
            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':

                signal[crossover(yz, up)&up_con&dn_con] = 1
                signal[crossover(yz, dn) & (up > yz_50_quantile)] = 1

            elif direction == 'short':

                signal[crossunder(yz, up)& (dn < yz_50_quantile) ] = 1
                signal[crossunder(yz, dn) & up_con & dn_con] = 1

        elif T1 == "QT":
            yzme = talib.SMA(yz, M1)
            q = np.clip(M2 / 10, 0, 1)
            q = max(q, 1 - q)
            yz_s = pd.Series(yz)
            up = yz_s.rolling(M1).quantile(q).to_numpy()
            dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()

            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':
                signal[crossover(yz, up) &(diff_numpy(yzme,5)>0) ] = 1
                signal[crossover(yz, dn) &(yz>yzme)&(diff_numpy(yzme,5)>0)] = 1

            elif direction == 'short':
                signal[crossunder(yz, dn) &(diff_numpy(yzme,5)<0)] = 1
                signal[crossunder(yz, up) &(yz<yzme)&(diff_numpy(yzme,5)<0)] = 1

        elif T1 == "QT_pro":
            yzq = pd.Series(yz)
            upraw = yzq.rolling(M1).quantile(0.9).to_numpy()
            dnraw = yzq.rolling(M1).quantile(0.1).to_numpy()
            up_con = yz<upraw
            dn_con = yz>dnraw

            yzstd = talib.STDDEV(yz, M1)
            yzme = talib.SMA(yz, M1)
            with np.errstate(divide='ignore', invalid='ignore'):

                yz_std = (yz - yzme) / yzstd

            q = np.clip(M2 / 10, 0, 1)
            q = max(q, 1 - q)
            yz_s = pd.Series(yz_std)
            up = yz_s.rolling(M1).quantile(q).to_numpy()
            dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()

            up = shift_numpy(up)
            dn = shift_numpy(dn)

            if direction == 'long':
                signal[crossover(yz_std, up) &(diff_numpy(yz,5)>0) &up_con] = 1
                signal[crossover(yz_std, dn) &(yz>yzme)&(diff_numpy(yz,5)>0)] = 1

            elif direction == 'short':
                signal[crossunder(yz_std, dn) &(diff_numpy(yz,5)<0)&dn_con ] = 1
                signal[crossunder(yz_std, up) &(yz<yzme)&(diff_numpy(yz,5)<0)] = 1

        elif T1 == "MAMA":
            M22 = max(int(M1*M2),int(M1))
            M11 = min(int(M1*M2),int(M1))
            up0 = talib.SMA(yz, timeperiod=M11)
            dn0 = talib.SMA(yz, timeperiod=M22)

            up = np.where(up0>dn0, up0, dn0)
            dn = np.where(up0<dn0, up0, dn0)
            up = shift_numpy(up)
            dn = shift_numpy(dn)
            yz_80_quantile = pd.Series(yz).rolling(200).quantile(0.9)
            yz_80_quantile = yz_80_quantile.values
            yz_20_quantile = pd.Series(yz).rolling(200).quantile(0.1)
            yz_20_quantile = yz_20_quantile.values

            yz_con_up = yz <= yz_80_quantile
            yz_con_dn = yz >= yz_20_quantile
            log_dict['signal1^80qtl'] = yz_80_quantile
            log_dict['signal1^20qtl'] = yz_20_quantile

            if direction == 'long':

                signal = np.full(len(yz), np.nan, dtype=np.float64)
                signal[crossover(yz, up)&(yz_con_up)] = 1
                signal[crossover(up0, dn0)&(yz_con_up)] = 1
                signal[crossover(yz, dn) & (yz_con_dn)] = 1

            if direction == 'short':

                signal = np.full(len(yz), np.nan, dtype=np.float64)
                signal[crossunder(yz, dn)&(yz_con_dn)] = 1
                signal[crossunder(up0, dn0)&(yz_con_dn)] = 1
                signal[crossunder(yz, up) &(yz_con_up)] = 1

        elif T1 == "MAMA_pro":
            M22 = max(int(M1*M2),int(M1))
            M11 = min(int(M1*M2),int(M1))
            up0 = talib.SMA(yz, timeperiod=M11)
            dn0 = talib.SMA(yz, timeperiod=M22)

            up = np.where(up0>dn0, up0, dn0)
            dn = np.where(up0<dn0, up0, dn0)
            up = shift_numpy(up)
            dn = shift_numpy(dn)
            yz_80_quantile = pd.Series(yz).rolling(200).quantile(0.9)
            yz_80_quantile = yz_80_quantile.values
            yz_20_quantile = pd.Series(yz).rolling(200).quantile(0.1)
            yz_20_quantile = yz_20_quantile.values

            yz_con_up = yz <= yz_80_quantile
            yz_con_dn = yz >= yz_20_quantile
            log_dict['signal1^80qtl'] = yz_80_quantile
            log_dict['signal1^20qtl'] = yz_20_quantile
            # log_dict['signal1^80-20qtl'] = yz_80_quantile-yz_20_quantile
            # log_dict['signal1^2k-d-qtl'] = 2*yz_20_quantile-yz_80_quantile
            # # log_dict['signal1^3k-2d-qtl'] = 3*yz_20_quantile-2*yz_80_quantile
            if direction == 'long':

                long_con = up0 >dn0
                signal = np.full(len(yz), np.nan, dtype=np.float64)
                signal[crossover(yz, up)&long_con] = 1
                signal[crossover(yz, dn) & (yz_con_dn)&long_con] = 1

            if direction == 'short':
                short_con = up0 <dn0
                signal = np.full(len(yz), np.nan, dtype=np.float64)
                signal[crossunder(yz, dn)&short_con] = 1
                signal[crossunder(yz, up) &(yz_con_up)&short_con] = 1

        elif T1 == "KC":
            yz_80_quantile = pd.Series(yz).rolling(200).quantile(0.9)
            yz_80_quantile = yz_80_quantile.values
            yz_20_quantile = pd.Series(yz).rolling(200).quantile(0.1)
            yz_20_quantile = yz_20_quantile.values
            yz_con_up = yz <= yz_80_quantile
            yz_con_dn = yz >= yz_20_quantile

            atr0 = talib.ATR(talib.MAX(yz, 3), talib.MIN(yz, 3), yz, timeperiod=M1)
            up = yz + atr0 * M2
            dn = yz - atr0 * M2

            up = shift_numpy(up)
            dn = shift_numpy(dn)

            if direction == 'long':
                signal[crossover(yz, up)&(yz_con_up)] = 1
                signal[crossover(yz, dn) & (yz_con_dn)] = 1
            elif direction == 'short':

                signal[crossunder(yz, up)&(yz_con_up)] = 1
                signal[crossunder(yz, dn)&(yz_con_dn)] = 1

        elif T1 == "BB_plus2":
            r_N = 200
            q05 = pd.Series(yz).rolling(r_N).quantile(0.05).to_numpy()
            q10 = pd.Series(yz).rolling(r_N).quantile(0.10).to_numpy()
            q50 = pd.Series(yz).rolling(r_N).quantile(0.50).to_numpy()
            q90 = pd.Series(yz).rolling(r_N).quantile(0.90).to_numpy()
            q95 = pd.Series(yz).rolling(r_N).quantile(0.95).to_numpy()
            yz_std = talib.STDDEV(yz, M1)
            std_rank = pd.Series(yz_std).rolling(r_N, min_periods=r_N).rank(pct=True, method='average').to_numpy()
            required = 0.1 + 0.4 * std_rank

            log_dict['signal1^q05'] = q05
            log_dict['signal1^q10'] = q10
            log_dict['signal1^q50'] = q50
            log_dict['signal1^q90'] = q90
            log_dict['signal1^q95'] = q95
            log_dict['signal1^std_rank'] = std_rank
            log_dict['signal1^required'] = required

            if direction == 'long':
                # long: up = upper band, dn = middle band（沿用原版语义）
                up, dn, _ = talib.BBANDS(yz, M1, M2, M2)
                up = shift_numpy(up)
                dn = shift_numpy(dn)
                with np.errstate(divide='ignore', invalid='ignore'):
                    breakout_z = (yz - up) / yz_std
                log_dict['signal1^breakout_z'] = breakout_z
                # 触发1：突破型。位置信息已内含于 breakout_z，不再额外一票否决
                signal[crossover(yz, up) & (breakout_z > required)] = 1
                # 触发2：回调型，趋势内上穿中轨
                signal[crossover(yz, dn) & (dn > q50)] = 1

            elif direction == 'short':
                # short: up = middle band, dn = lower band（沿用原版语义）
                _, up, dn = talib.BBANDS(yz, M1, M2, M2)
                up = shift_numpy(up)
                dn = shift_numpy(dn)
                with np.errstate(divide='ignore', invalid='ignore'):
                    breakout_z = (dn - yz) / yz_std
                log_dict['signal1^breakout_z'] = breakout_z
                # 触发1：突破型。位置过滤用下轨自身位置（防低位追空），与 BB 原版一致
                signal[crossunder(yz, dn) & (breakout_z > required) & (dn > q10)] = 1
                # 触发2：回调型，趋势内下穿中轨
                signal[crossunder(yz, up) & (up < q50)] = 1
        else:
            raise ValueError(f"unsupported T1: {T1}")


        signal = np.where(np.isnan(signal), False, signal).astype(bool)
        if return_dict:
            return {
                "price^signal_bool": signal,
                "signal1^up": up,
                "signal1^dn": dn,
                "signal1^yz": yz,
                **log_dict
            }
        return signal, up, dn

    # ---------- 通道层：BB/KC/QT/MM 合并，side 区分左右 ----------
    def channel_up_dn_j0(yz: np.ndarray,
                         yz2: np.ndarray,
                        T1="", M1=30, M2=2.2,
                      direction='long', side='right',
                      return_dict=False):

        M1 = _validate_positive_period("M1", M1)
        if not np.isscalar(M2) or not np.isfinite(M2):
            raise ValueError(f"M2 must be finite: {M2}")

        yz = _get_factor_array(yz, name="yz")
        signal = np.full(len(yz), np.nan, dtype=np.float64)

        dn_10_quantile = pd.Series(yz2).rolling(200).quantile(0.1)
        dn_10_quantile = dn_10_quantile.values
        dn_con = yz2 >= dn_10_quantile

        up_90_quantile = pd.Series(yz2).rolling(200).quantile(0.9)
        up_90_quantile = up_90_quantile.values
        up_con = yz2<= up_90_quantile

        if T1 == "BB":
            up,  _,dn = talib.BBANDS(yz, M1, M2, M2)

            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':
                signal[crossover(yz, up) &up_con ] = 1
                signal[crossover(yz, dn) &dn_con] = 1

            elif direction == 'short':
                signal[crossunder(yz, up) & dn_con] = 1
                signal[crossunder(yz, dn) & up_con] = 1

        elif T1 == "QT":

            q = np.clip(M2 / 10, 0, 1)
            q = max(q, 1 - q)
            yz_s = pd.Series(yz)
            up = yz_s.rolling(M1).quantile(q).to_numpy()
            dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()

            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':
                signal[crossover(yz, up) &up_con&dn_con ] = 1
                signal[crossover(yz, dn) &up_con&dn_con] = 1

            elif direction == 'short':
                signal[crossunder(yz, up) &up_con&dn_con] = 1
                signal[crossunder(yz, dn) &up_con&dn_con] = 1

        elif T1 == "BB_pro":
            up,  _,dn = talib.BBANDS(yz, M1, M2, M2)

            if direction == 'long':
                dn = talib.MAX(dn, 20)
                signal[crossover(yz, up) &up_con&dn_con ] = 1
                signal[crossover(yz, dn) &dn_con&up_con] = 1

            elif direction == 'short':

                up = talib.MIN(up, 20)
                signal[crossunder(yz, up) & up_con&dn_con] = 1
                signal[crossunder(yz, dn) &  dn_con&up_con] = 1

        elif T1 == "KC":
            atr0 = talib.ATR(talib.MAX(yz, 3), talib.MIN(yz, 3), yz, timeperiod=M1)
            up = yz + atr0 * M2
            dn = yz - atr0 * M2

            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':

                signal[crossover(yz, up) & (up_con)] = 1
                signal[crossover(yz, dn)&dn_con] = 1
            elif direction == 'short':

                signal[crossunder(yz, up)&dn_con] = 1
                signal[crossunder(yz, dn) & (up_con)] = 1

        elif T1 == "MAMA":
            M22 = max(int(M1*M2),int(M1))
            M11 = min(int(M1*M2),int(M1))
            up0 = talib.SMA(yz, timeperiod=M11)
            dn0 = talib.SMA(yz, timeperiod=M22)

            up = np.where(up0>dn0, up0, dn0)
            dn = np.where(up0<dn0, up0, dn0)
            up = shift_numpy(up)
            dn = shift_numpy(dn)
            if direction == 'long':

                signal[crossover(yz, up)&up_con] = 1
                signal[crossover(yz, dn)&up_con&dn_con] = 1

            elif direction == 'short':

                signal[crossunder(yz, dn)&dn_con] = 1
                signal[crossunder(yz, up)&dn_con&up_con] = 1

        else:
            raise ValueError(f"unsupported T1: {T1}")
            up = talib.MAX(yz, timeperiod=M1)
            dn = talib.MIN(yz, timeperiod=M1)

        signal = np.where(np.isnan(signal), False, signal).astype(bool)

        if return_dict:
            return {
                "price^signal_bool": signal,
                "signal1^up": up,
                "signal1^dn": dn,
                "signal1^yz": yz,
            }
        return signal, up, dn


def channel_up_dn_real(yz, close, T1="QT", M1=30, M2=2.2,
                       direction='long',
                       pos_max=0.8, return_dict=False):
    """
    通道层：主因子 yz + 真实价格位置 REAL_POS 作为辅助

    yz      : 主因子（决定时机）
    close   : 真实价格（决定价格状态）
    pos_n   : REAL_POS 的区间窗口（默认 20 根）
    pos_max : 位置阈值（默认 ±0.7）
    """

    def real_position(close, N=20):
        """价格在 N 根区间的位置，值域 [-1, +1]"""
        high_n = talib.MAX(close, N)
        low_n = talib.MIN(close, N)
        rng = high_n - low_n
        pos = np.full(len(close), np.nan, dtype=np.float64)
        valid = np.isfinite(rng) & (rng > 1e-11)
        pos[valid] = (2 * close[valid] - high_n[valid] - low_n[valid]) / rng[valid]
        return pos

    yz = _get_factor_array(yz, name="yz")
    close = _get_factor_array(close, name="close")
    pos_n = max(20, M1 // 4)  # 约为通道周期的 1/5

    # 真实价格位置
    pos = real_position(close, N=pos_n)
    up_con = pos <= pos_max  # 不在顶部
    dn_con = pos >= -pos_max  # 不在底部

    # 通道计算（沿用现有逻辑）
    if T1 == "QT":
        q = np.clip(M2 / 10, 0, 1)
        q = max(q, 1 - q)
        yz_s = pd.Series(yz)
        up = yz_s.rolling(M1).quantile(q).to_numpy()
        dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "BB":
        up, _, dn = talib.BBANDS(yz, M1, M2, M2)
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "MAMA":
        M22 = max(int(M1 * M2), int(M1))
        M11 = min(int(M1 * M2), int(M1))
        up0 = talib.SMA(yz, timeperiod=M11)
        dn0 = talib.SMA(yz, timeperiod=M22)
        up = shift_numpy(np.where(up0 > dn0, up0, dn0))
        dn = shift_numpy(np.where(up0 < dn0, up0, dn0))
    else:
        raise ValueError(f"unsupported T1: {T1}")

    signal = np.full(len(yz), np.nan, dtype=np.float64)
    if direction == 'long':
        # 追势（穿 up）：怕顶部 → up_con
        signal[crossover(yz, up) & up_con] = 1
        # 反弹（穿 dn）：价格在中位 → up_con & dn_con
        signal[crossover(yz, dn) & up_con & dn_con] = 1
    elif direction == 'short':
        # 追势（穿 dn）：怕底部 → dn_con
        signal[crossunder(yz, dn) & dn_con] = 1
        # 反弹（穿 up）：价格在中位 → up_con & dn_con
        signal[crossunder(yz, up) & up_con & dn_con] = 1

    signal = np.where(np.isnan(signal), False, signal).astype(bool)

    if return_dict:
        return {
            "price^signal_bool": signal,
            "signal1^up": up,
            "signal1^dn": dn,
            "signal1^yz": yz,
            "aux^real_pos": pos,
        }
    return signal, up, dn



def channel_up_dn_exhaustion(yz, high, low, close,
                             T1="QT", M1=30, M2=2.2,
                             direction='long',
                             N_er=20, N_ma=200, N_atr=14,
                             q_threshold=0.7,
                             return_dict=False):
    """
    通道层：主因子 yz + 价格疲惫度作为辅助
    疲惫度 = 偏离度 × (1 - ER) → 走远 + 震荡 = 疲惫，拒绝入场
    """

    def trend_exhaustion(close, high, low, N_er=20, N_ma=200, N_atr=14):
        n = len(close)
        # 效率比
        net_move = np.abs(close - shift_numpy(close, N_er))
        abs_move = np.abs(np.diff(close, prepend=np.nan))
        path_sum = (
            pd.Series(abs_move)
            .rolling(N_er, min_periods=N_er)
            .sum()
            .to_numpy()
        )
        er = np.full(n, np.nan, dtype=np.float64)
        valid_er = np.isfinite(net_move) & np.isfinite(path_sum) & (path_sum > 1e-11)
        er[valid_er] = np.clip(net_move[valid_er] / path_sum[valid_er], 0, 1)

        # 趋势偏离度
        ma = talib.SMA(close, N_ma)
        atr = talib.ATR(high, low, close, N_atr)
        atr_safe = np.where(atr > 1e-11, atr, np.nan)
        dist = np.abs(close - ma) / atr_safe

        exhaustion = np.full(n, np.nan, dtype=np.float64)
        valid = np.isfinite(dist) & np.isfinite(er)
        exhaustion[valid] = dist[valid] * (1 - er[valid])
        return exhaustion, er, dist

    yz = _get_factor_array(yz, name="yz")
    high = _get_factor_array(high, name="high")
    low = _get_factor_array(low, name="low")
    close = _get_factor_array(close, name="close")

    exhaustion, er, dist = trend_exhaustion(close, high, low, N_er, N_ma, N_atr)
    q_val = (
        pd.Series(exhaustion)
        .rolling(200, min_periods=200)
        .quantile(q_threshold)
        .to_numpy()
    )
    not_exhausted = exhaustion < q_val

    if T1 == "QT":
        q = np.clip(M2 / 10, 0, 1)
        q = max(q, 1 - q)
        yz_s = pd.Series(yz)
        up = yz_s.rolling(M1).quantile(q).to_numpy()
        dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "BB":
        up, _, dn = talib.BBANDS(yz, M1, M2, M2)
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "MAMA":
        M22 = max(int(M1 * M2), int(M1))
        M11 = min(int(M1 * M2), int(M1))
        up0 = talib.SMA(yz, timeperiod=M11)
        dn0 = talib.SMA(yz, timeperiod=M22)
        up = shift_numpy(np.where(up0 > dn0, up0, dn0))
        dn = shift_numpy(np.where(up0 < dn0, up0, dn0))
    else:
        raise ValueError(f"unsupported T1: {T1}")

    signal = np.full(len(yz), np.nan, dtype=np.float64)
    if direction == 'long':
        signal[crossover(yz, up) & not_exhausted] = 1
        signal[crossover(yz, dn) & not_exhausted] = 1
    elif direction == 'short':
        signal[crossunder(yz, up) & not_exhausted] = 1
        signal[crossunder(yz, dn) & not_exhausted] = 1

    signal = np.where(np.isnan(signal), False, signal).astype(bool)

    if return_dict:
        return {
            "price^signal_bool": signal,
            "signal1^up": up,
            "signal1^dn": dn,
            "signal1^yz": yz,
            "aux^exhaustion": exhaustion,
            "aux^er": er,
            "aux^dist": dist,
            "aux^not_exhausted": not_exhausted.astype(np.float64),
        }
    return signal, up, dn


def channel_up_dn_adxr(yz, high, low, close,
                       T1="QT", M1=30, M2=2.2,
                       direction='long',
                       N_adx=30, 
                       N_rank=200,
                       rank_threshold=0.7,
                       slope_window=5,
                       return_dict=False):
    """
    通道层：主因子 yz + ADXR 疲惫度作为辅助
    ADXR 高位 + 下降 → 拒绝入场（多空中立）
    """

    def adxr_exhaustion(high, low, close, N_adx=14, N_rank=500,
                        rank_threshold=0.7, slope_window=5):
        adxr = talib.ADXR(high, low, close, timeperiod=N_adx)
        adxr_rank = (
            pd.Series(adxr)
            .rolling(N_rank, min_periods=N_rank)
            .rank(pct=True)
            .to_numpy()
        )
        adxr_slope = diff_numpy(adxr, slope_window)

        is_exhausted = (adxr_rank > rank_threshold) & (adxr_slope < 0)
        is_exhausted = np.where(
            np.isfinite(adxr_rank) & np.isfinite(adxr_slope),
            is_exhausted,
            False
        )
        return is_exhausted.astype(bool), adxr, adxr_rank, adxr_slope

    yz = _get_factor_array(yz, name="yz")
    high = _get_factor_array(high, name="high")
    low = _get_factor_array(low, name="low")
    close = _get_factor_array(close, name="close")

    is_exhausted, adxr, adxr_rank, adxr_slope = adxr_exhaustion(
        high, low, close, N_adx, N_rank, rank_threshold, slope_window
    )
    not_exhausted = ~is_exhausted

    if T1 == "QT":
        q = np.clip(M2 / 10, 0, 1)
        q = max(q, 1 - q)
        yz_s = pd.Series(yz)
        up = yz_s.rolling(M1).quantile(q).to_numpy()
        dn = yz_s.rolling(M1).quantile(1 - q).to_numpy()
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "BB":
        up, _, dn = talib.BBANDS(yz, M1, M2, M2)
        up = shift_numpy(up)
        dn = shift_numpy(dn)
    elif T1 == "MAMA":
        M22 = max(int(M1 * M2), int(M1))
        M11 = min(int(M1 * M2), int(M1))
        up0 = talib.SMA(yz, timeperiod=M11)
        dn0 = talib.SMA(yz, timeperiod=M22)
        up = shift_numpy(np.where(up0 > dn0, up0, dn0))
        dn = shift_numpy(np.where(up0 < dn0, up0, dn0))
    else:
        raise ValueError(f"unsupported T1: {T1}")

    signal = np.full(len(yz), np.nan, dtype=np.float64)
    if direction == 'long':
        signal[crossover(yz, up) & not_exhausted] = 1
        signal[crossover(yz, dn) & not_exhausted] = 1
    elif direction == 'short':
        signal[crossunder(yz, up) & not_exhausted] = 1
        signal[crossunder(yz, dn) & not_exhausted] = 1

    signal = np.where(np.isnan(signal), False, signal).astype(bool)

    if return_dict:
        return {
            "price^signal_bool": signal,
            "signal1^up": up,
            "signal1^dn": dn,
            "signal1^yz": yz,
            "aux^adxr": adxr,
            "aux^adxr_rank": adxr_rank,
            "aux^adxr_slope": adxr_slope,
            "aux^not_exhausted": not_exhausted.astype(np.float64),
        }
    return signal, up, dn



def channel_up_dn_dual_rsi(yz_main, close,
                            T1="QT", M1=30, M2=2.2,
                            direction='long',
                            overbought=80.0, oversold=20.0,
                            return_dict=False):
    """
    通道层：双因子双向触发（RSI 做辅助）
    - 主触发：yz_main 穿 up/dn，且 RSI 不在极端区
    - 辅助触发：RSI 穿 50，且 yz_main 在中位以上/以下
    """
    def compute_rsi_aux(close, M1=14,overbought=85.0, oversold=15.0, mid=50.0):
        """
        close 转 RSI，产出两套信号：

        返回：
            long_filter_ok : bool，RSI < overbought（不在超买区，允许 long 主触发）
            short_filter_ok: bool，RSI > oversold（不在超卖区，允许 short 主触发）
            rsi_break_up   : bool，RSI 上穿 mid（从弱转强，long 辅助触发）
            rsi_break_dn   : bool，RSI 下穿 mid（从强转弱，short 辅助触发）
            rsi            : RSI 序列
        """
        N_rsi = np.clip(int(M1 // 4), 20, 50)

        close = _get_factor_array(close, name="close")
        rsi = talib.RSI(close, timeperiod=N_rsi)
        rsi = pd.Series(rsi)
        rsi_up = rsi.rolling(200).quantile(overbought/100)
        rsi_dn = rsi.rolling(200).quantile(oversold/100)

        # 过滤：不在极端区
        long_filter_ok = (rsi < overbought)|(rsi < rsi_up)
        short_filter_ok = (rsi > oversold)|(rsi >rsi_dn)

        # 触发：多空分界穿越
        rsi_break_up = crossover(rsi, mid)
        rsi_break_dn = crossunder(rsi, mid)

        # 预热期不触发、不过滤
        warmup = np.isfinite(rsi)
        long_filter_ok = long_filter_ok & warmup
        short_filter_ok = short_filter_ok & warmup
        rsi_break_up = rsi_break_up & warmup
        rsi_break_dn = rsi_break_dn & warmup

        return long_filter_ok, short_filter_ok, rsi_break_up, rsi_break_dn, rsi
    
    yz_main = _get_factor_array(yz_main, name="yz_main")

    # RSI 辅助信号
    long_filter_ok, short_filter_ok, rsi_break_up, rsi_break_dn, rsi = compute_rsi_aux(
        close, M1=M1, overbought=overbought, oversold=oversold
    )

    # ---------- 主因子通道 ----------
    q = np.clip(M2 / 10, 0, 1)
    q = max(q, 1 - q)
    up_main = pd.Series(yz_main).rolling(M1).quantile(q).to_numpy()
    dn_main = pd.Series(yz_main).rolling(M1).quantile(1 - q).to_numpy()
    up_main = shift_numpy(up_main)
    dn_main = shift_numpy(dn_main)
    if T1 == "QT":
        pass
    elif T1 == "BB":
        up_main, _, dn_main = talib.BBANDS(yz_main, M1, M2, M2)
        up_main = shift_numpy(up_main)
        dn_main = shift_numpy(dn_main)
    elif T1 == "MAMA":
        M22 = max(int(M1 * M2), int(M1))
        M11 = min(int(M1 * M2), int(M1))
        up0 = talib.SMA(yz_main, timeperiod=M11)
        dn0 = talib.SMA(yz_main, timeperiod=M22)
        atr_updn = talib.SMA(up0-dn0,M22)
        up_main = shift_numpy(np.where(up0 > dn0, up0, dn0))+atr_updn
        dn_main = shift_numpy(np.where(up0 < dn0, up0, dn0))-atr_updn
    else:
        raise ValueError(f"unsupported T1: {T1}")


    main_above_mid = yz_main > up_main
    main_below_mid = yz_main < dn_main

    # ---------- 双向触发 ----------
    signal = np.full(len(yz_main), np.nan, dtype=np.float64)
    if direction == 'long':
        # 主触发：yz_main 穿 up_main，且 RSI 不在超买区
        signal[crossover(yz_main, up_main) & long_filter_ok] = 1
        # 辅助触发：RSI 从弱转强，且 yz_main 在中位以上
        signal[rsi_break_up & (main_above_mid|~short_filter_ok)] = 1
    elif direction == 'short':
        signal[crossunder(yz_main, dn_main) & short_filter_ok] = 1
        signal[rsi_break_dn & (main_below_mid|~long_filter_ok)] = 1

    signal = np.where(np.isnan(signal), False, signal).astype(bool)

    if return_dict:
        return {
            "price^signal_bool": signal,
            "signal1^up_main": up_main,
            "signal1^dn_main": dn_main,
            "signal1^yz_main": yz_main,
            "aux^rsi": rsi,
            # "aux^rsi_long_ok": long_filter_ok.astype(np.float64),
            # "aux^rsi_short_ok": short_filter_ok.astype(np.float64),
            # "aux^rsi_break_up": rsi_break_up.astype(np.float64),
            # "aux^rsi_break_dn": rsi_break_dn.astype(np.float64),
        }
    return signal, up_main, dn_main

c_func_list = ["BB", "MAMA", "QT"]
c_func_param_list = [0.8, 4.2, 0.2]
right_direct_rsi_long_test = {}
if 1:

    right_direct_rsi_long_test['right_MACD_H_direct_rsi_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_rsi_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_rsi_long_test['right_STOCH_K_direct_rsi_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_rsi_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_long_test['right_RVI_K_direct_rsi_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_rsi_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_long_test['right_SMI_K_direct_rsi_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_rsi_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_long_test['right_STOCHRSI_K_direct_rsi_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_rsi_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_rsi_short_test = {}
if 1:

    right_direct_rsi_short_test['right_MACD_H_direct_rsi_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_rsi_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_rsi_short_test['right_STOCH_K_direct_rsi_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_rsi_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_short_test['right_RVI_K_direct_rsi_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_rsi_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_short_test['right_SMI_K_direct_rsi_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_rsi_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_rsi_short_test['right_STOCHRSI_K_direct_rsi_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_rsi_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_dual_rsi(yz, close, T2, N3, F4, direction="short",return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_real_long_test = {}
if 1:

    right_direct_real_long_test['right_MACD_H_direct_real_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_real_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_real_long_test['right_STOCH_K_direct_real_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_real_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_long_test['right_RVI_K_direct_real_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_real_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_long_test['right_SMI_K_direct_real_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_real_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_long_test['right_STOCHRSI_K_direct_real_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_real_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="long",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_real_short_test = {}
if 1:

    right_direct_real_short_test['right_MACD_H_direct_real_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_real_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_real_short_test['right_STOCH_K_direct_real_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_real_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_short_test['right_RVI_K_direct_real_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_real_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_short_test['right_SMI_K_direct_real_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_real_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_real_short_test['right_STOCHRSI_K_direct_real_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_real_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        res = channel_up_dn_real(yz, close, T2, N3, F4, direction="short",return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




right_direct_exhaustion_long_test = {}
if 1:

    right_direct_exhaustion_long_test['right_MACD_H_direct_exhaustion_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_exhaustion_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_exhaustion_long_test['right_STOCH_K_direct_exhaustion_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_exhaustion_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_long_test['right_RVI_K_direct_exhaustion_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_exhaustion_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_long_test['right_SMI_K_direct_exhaustion_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_exhaustion_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_long_test['right_STOCHRSI_K_direct_exhaustion_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_exhaustion_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_exhaustion_short_test = {}
if 1:

    right_direct_exhaustion_short_test['right_MACD_H_direct_exhaustion_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_exhaustion_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_exhaustion_short_test['right_STOCH_K_direct_exhaustion_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_exhaustion_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_short_test['right_RVI_K_direct_exhaustion_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_exhaustion_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_short_test['right_SMI_K_direct_exhaustion_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_exhaustion_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_exhaustion_short_test['right_STOCHRSI_K_direct_exhaustion_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_exhaustion_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_exhaustion(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_adx_long_test = {}
if 1:

    right_direct_adx_long_test['right_MACD_H_direct_adx_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_adx_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_adx_long_test['right_STOCH_K_direct_adx_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_adx_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_long_test['right_RVI_K_direct_adx_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_adx_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_long_test['right_SMI_K_direct_adx_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_adx_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_long_test['right_STOCHRSI_K_direct_adx_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_adx_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

right_direct_adx_short_test = {}
if 1:

    right_direct_adx_short_test['right_MACD_H_direct_adx_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_adx_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                  return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}




    right_direct_adx_short_test['right_STOCH_K_direct_adx_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list], }
    def right_STOCH_K_direct_adx_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_short_test['right_RVI_K_direct_adx_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_RVI_K_direct_adx_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_short_test['right_SMI_K_direct_adx_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}


    def right_SMI_K_direct_adx_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_direct_adx_short_test['right_STOCHRSI_K_direct_adx_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_STOCHRSI_K_direct_adx_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5, int(N3 * 0.1))
        N22 = max(3, int(N3 * 0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        close = market_df['close'].to_numpy()
        high = market_df['high'].to_numpy()
        low = market_df['low'].to_numpy()
        res = channel_up_dn_adxr(yz, high, low, close, T2, N3, F4, direction="short",
                                       return_dict=True)
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}



c_func_list = ["BB", "BB_pro", "MAMA","QT","QT_pro" ]
c_func_list = ["BB", "BB_plus2" ]
c_func_param_list = [0.8, 4.2, 0.2]
right_direct_long={}
if 0:

    right_direct_long['right_MACD_H_direct_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_long['right_TSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_TSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_long['right_RSI_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RSI_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_long['right_AROONOSC_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_AROONOSC_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    right_direct_long['right_STOCH_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def right_STOCH_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_long['right_RVI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_long['right_SMI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_long['right_STOCHRSI_K_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_K_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    right_direct_long['right_STOCH_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCH_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_long['right_RVI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_long['right_SMI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_long['right_STOCHRSI_J_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_J_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

right_direct_short={}
if 0:

    right_direct_short['right_MACD_H_direct_short'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_short['right_TSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_TSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    # right_direct_short['right_RSI_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RSI_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_AROONOSC_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_AROONOSC_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    right_direct_short['right_STOCH_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def right_STOCH_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_RVI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_SMI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_STOCHRSI_K_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_K_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {**res, "signal1^yz": yz, "signal1^yz0": yz0}

    right_direct_short['right_STOCH_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCH_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_RVI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_SMI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}
    right_direct_short['right_STOCHRSI_J_direct_short'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_J_direct_short(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_k(yz, T2, N3, F4, direction="short", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz, "signal1^yz0": yz0,**res}

c_func_list = ["BB", "BB_pro", "MAMA", "QT"]
if 0:
    right_direct_long['right_STOCH_J0_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCH_J0_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz1,yz2 = STOCH_kd(market_df, N1, N2, N22)
        yz0 = yz1-yz2
        yz = signal_func_style_direct(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz,yz1, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return { "signal1^yz": yz,"signal1^yz1": yz1,"signal1^yz2": yz2,**res}
    right_direct_long['right_RVI_J0_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_J0_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz1, yz2 = RVI_kd(market_df, N1, N2, N22)
        yz0 = yz1 - yz2
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        res = channel_up_dn_j0(yz,yz1, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz1": yz1, "signal1^yz2": yz2, **res}

    right_direct_long['right_SMI_J0_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_J0_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz1, yz2 = SMI_kd(market_df, N1, N2, N22)
        yz0 = yz1 - yz2
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        res = channel_up_dn_j0(yz, yz1,T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz1": yz1, "signal1^yz2": yz2, **res}
    right_direct_long['right_STOCHRSI_J0_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_J0_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz1, yz2 = STOCHRSI_kd(market_df, N1, N2, N22)
        yz0 = yz1 - yz2
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        res = channel_up_dn_j0(yz, yz1, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz1": yz1, "signal1^yz2": yz2, **res}
    right_direct_long['right_MACD_J0_direct_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_MACD_J0_direct_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        yz1, yz2 = MACD_fs(market_df, N1, N3, 9)
        yz0 = yz1 - yz2
        yz = signal_func_style_direct(yz0, int(N1 * 0.5), N1)
        res = channel_up_dn_j0(yz, yz1, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz1": yz1, "signal1^yz2": yz2, **res}

c_func_list = ["BB", "BB_pro", "MAMA","QT"]
c_func_param_list = [0.8, 4.2, 0.2]
right_2madiff_long={}
if 0:

    right_2madiff_long['right_MACD_H_2madiff_long'] = {'N1': ["linspace", [20, 101, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [1.1, 2.31, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_MACD_H_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        yz0 = MACD_h(market_df, N1, N3, 9)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

    right_2madiff_long['right_TSI_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_TSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = TSI(close, firstperiod=N1, secondperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}

    right_2madiff_long['right_RSI_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RSI_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:

        close = market_df['close'].values
        yz0 = RSI(close, timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_AROONOSC_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list]}
    def right_AROONOSC_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        high = market_df['high'].values
        low = market_df['low'].values
        yz0 = talib.AROONOSC(high, low,  timeperiod=N1)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_STOCH_K_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] ,}
    def right_STOCH_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_k(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_RVI_K_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_k(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_SMI_K_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_k(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_STOCHRSI_K_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_K_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_k(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_STOCH_J_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCH_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCH_j(market_df, N1, N2, N22)

        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_RVI_J_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_RVI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = RVI_j(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_SMI_J_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_SMI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = SMI_j(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}


    right_2madiff_long['right_STOCHRSI_J_2madiff_long'] = {'N1': ["arange", [20, 201, 10]], 'T2': c_func_list, 'N3': ['*arange', 'N1', [0.5, 2.01, 0.2]], 'F4': ["arange", c_func_param_list] }
    def right_STOCHRSI_J_2madiff_long(market_df: pd.DataFrame, N1: int, T2: str, N3: int, F4: float) -> dict:
        N2 = max(5,int(N3*0.1))
        N22 = max(3,int(N3*0.1))
        yz0 = STOCHRSI_j(market_df, N1, N2, N22)
        yz = signal_func_style_2madiff(yz0,int(N1*0.5),N1)
        res = channel_up_dn_j0(yz, yz0, T2, N3, F4, direction="long", side="right", return_dict=True)
        if not isinstance(res, dict):
            signal_con, up, dn = res
            res = {"price^signal_bool": signal_con, "signal1^up": up, "signal1^dn": dn}
        return {"signal1^yz": yz, "signal1^yz0": yz0, **res}
