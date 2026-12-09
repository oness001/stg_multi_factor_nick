import numpy as np
import pandas as pd
import talib

import matplotlib as mpl
mpl.use('tkAgg')  # 必须在 pyplot 之前设置 backend
mpl.rcParams['font.family'] = 'SimHei'  # 显示中文
mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
import matplotlib.pyplot as plt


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
    plt.show()


# 价
if True:
    def MA(
        array: np.ndarray,
        timeperiod: int,
        MA_Type: str
    ) -> np.ndarray:
        # 确保数组是 float64 类型，避免 talib 错误
        array = np.asarray(array, dtype=np.float64)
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

