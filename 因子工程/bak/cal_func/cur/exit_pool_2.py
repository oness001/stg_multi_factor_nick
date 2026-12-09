from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import talib
from numba import njit

# ============== 综合出场 ==============

all_params_exit = {}
if True:
    @njit
    def _exit_signals_numba(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            upper_band_for_raise_stop_loss: np.ndarray,
            lower_band_for_raise_stop_loss: np.ndarray,
            stop_loss_pct: float,
            take_profit_pct: float,
            ignore_new_entry=True,
            hold_bars_limit: int = 9999,
    ) -> np.ndarray:
        """
        综合出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        current_stop = 0.0  # 当前止损价
        entry_price = 0.0  # 入场价
        activation_price = 0.0  # 触发价
        stop_loss_price = 0.0
        take_profit_price = 0.0
        entry_idx = -1  # 入场时的 bar 序号

        # 预计算因子
        sl_factor_long = 1 - stop_loss_pct / 100
        sl_factor_short = 1 + stop_loss_pct / 100
        tp_factor_long = 1 + take_profit_pct / 100
        tp_factor_short = 1 - take_profit_pct / 100

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            exit_cond1 = (i - entry_idx) >= hold_bars_limit  # 固定持仓周期

            # --- 出场判断 ---
            if current_position == 1:
                current_stop = max(lower_band[i], current_stop)
                exit_cond2 = current_price <= stop_loss_price or current_price >= take_profit_price  # 固定百分比止盈止损
                exit_cond3 = current_price <= current_stop  # 移动止损
                if exit_cond1 or exit_cond2 or exit_cond3:
                    current_position = 0
                    exit_signals[i] = True

                # def on_bar_01(current_price,entry_price,current_stop):
                #     if current_price >= activation_price:
                #         current_stop = max(entry_price, current_stop)
                #     return current_stop

                elif current_price >= activation_price:
                    current_stop = max(entry_price, current_stop)
                    # if close.pct(1)>0.2:
                    #     entry_price = entry_price*(1+ close.pct(1)*0.1)
                    #     current_stop = max(entry_price, current_stop)
            elif current_position == -1:
                current_stop = min(upper_band[i], current_stop)
                exit_cond2 = current_price >= stop_loss_price or current_price <= take_profit_price  # 固定百分比止盈止损
                exit_cond3 = current_price >= current_stop  # 移动止损
                if exit_cond1 or exit_cond2 or exit_cond3:
                    current_position = 0
                    exit_signals[i] = True
                elif current_price <= activation_price:
                    current_stop = min(entry_price, current_stop)

            # --- 入场判断 ---
            if current_signal == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
                entry_price = current_price
                activation_price = upper_band_for_raise_stop_loss[i]
                stop_loss_price = current_price * sl_factor_long
                take_profit_price = current_price * tp_factor_long
                entry_idx = i
            elif current_signal == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]
                activation_price = lower_band_for_raise_stop_loss[i]
                entry_price = current_price
                stop_loss_price = current_price * sl_factor_short
                take_profit_price = current_price * tp_factor_short
                entry_idx = i

        return exit_signals


    def _compute_trailing_stop_bounds(
            atr_arr: np.ndarray,
            close_arr: np.ndarray,
            price_for_compute_upper: np.ndarray,
            price_for_compute_lower: np.ndarray,
            atr_mult: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算移动止损价和抬升止损价的激活价格
        """
        # 计算 ATR
        # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
        price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
        price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
        # 计算移动止损价
        upper_band = price_for_compute_upper + atr_arr * atr_mult
        lower_band = price_for_compute_lower - atr_arr * atr_mult
        # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
        isnan_atr = np.isnan(atr_arr)
        isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
        isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
        upper_band[isnan_atr_or_upper] = np.inf
        lower_band[isnan_atr_or_lower] = -np.inf

        return upper_band, lower_band


    def _compute_trailing_stop_bounds_2(
            atr_arr: np.ndarray,
            close_arr: np.ndarray,
            price_for_compute_upper: np.ndarray,
            price_for_compute_lower: np.ndarray,
            atr_mult: float,
            atr_mult2: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算移动止损价和抬升止损价的激活价格
        """
        # 计算 ATR
        # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
        price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
        price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
        # 计算移动止损价
        upper_band = price_for_compute_upper + atr_arr * atr_mult
        lower_band = price_for_compute_lower - atr_arr * atr_mult2
        # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
        isnan_atr = np.isnan(atr_arr)
        isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
        isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
        upper_band[isnan_atr_or_upper] = np.inf
        lower_band[isnan_atr_or_lower] = -np.inf

        return upper_band, lower_band


    def _compute_trailing_stop_bounds_for_raise_stop_loss(
            atr_arr: np.ndarray,
            close_arr: np.ndarray,
            fixed_pct_for_raise_stop_loss: Optional[float] = None,
            atr_mult_for_raise_stop_loss: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算移动止损价和抬升止损价的激活价格
        """

        # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
        # 计算抬升止损价的激活价格
        if fixed_pct_for_raise_stop_loss is not None:
            upper_band_for_raise_stop_loss = close_arr * (1 + fixed_pct_for_raise_stop_loss / 100)
            lower_band_for_raise_stop_loss = close_arr * (1 - fixed_pct_for_raise_stop_loss / 100)
        elif atr_mult_for_raise_stop_loss is not None:
            upper_band_for_raise_stop_loss = close_arr + atr_arr * atr_mult_for_raise_stop_loss
            lower_band_for_raise_stop_loss = close_arr - atr_arr * atr_mult_for_raise_stop_loss
            isnan_atr = np.isnan(atr_arr)
            upper_band_for_raise_stop_loss[isnan_atr] = np.inf
            lower_band_for_raise_stop_loss[isnan_atr] = -np.inf
        else:
            upper_band_for_raise_stop_loss = np.full_like(close_arr, np.inf, dtype=np.float64)
            lower_band_for_raise_stop_loss = np.full_like(close_arr, -np.inf, dtype=np.float64)

        return upper_band_for_raise_stop_loss, lower_band_for_raise_stop_loss


    all_params_exit['trail_multiple_exit_1'] = {'N1': [30, 80, 20], 'N2': [3.0, 4.1, 0.5], 'N3': [20, 81, 20], 'N4': [1.50, 3.1, 1], 'T5': ["SMA"], }


    def trail_multiple_exit_1(
            market_df: pd.DataFrame,
            N1: int = 34,  # hold_bars_limit
            N2: float = 3.5,  # close_atr_mult
            N3: float = 10.0,  # stop_loss_pct
            N4: int = 3,  # close_atr_length
            T5: str = "EMA",  # ma_type
    ) -> np.ndarray:
        """
        计算综合出场


        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            exit_parameters: 出场规则列表，例如 ["fixed_bars^10", "stop_loss^0.02", "trailing_stop^21^2.5"]
            exit_param = ["close_trailing_stop^34^3.5^^1.0", "ma_trailing_stop^21^EMA^21^2.0^1.0^", "min_trailing_stop^34^34^1.0^^", "fixed_pct_sl_and_tp^2.0^3.0", "fixed_bars^1000"]

        返回：exit_signals，一维数组，满足任一出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        # 初始化 upper_band 和 lower_band
        upper_band = np.full_like(entry_signal_arr, np.inf, dtype=np.float64)
        lower_band = np.full_like(entry_signal_arr, -np.inf, dtype=np.float64)
        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult=N2
        )
        upper_band = np.min([ub, upper_band], axis=0)
        lower_band = np.max([lb, lower_band], axis=0)
        # ma_trailing_stop
        if T5 == "SMA":
            ma_arr = talib.SMA(close_arr, timeperiod=N3)
        elif T5 == "EMA":
            ma_arr = talib.EMA(close_arr, timeperiod=N3)
        elif T5 == "WMA":
            ma_arr = talib.WMA(close_arr, timeperiod=N3)
        else:
            ma_arr = talib.SMA(close_arr, timeperiod=N3)

        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=ma_arr,
            price_for_compute_lower=ma_arr,
            atr_mult=1
        )
        upper_band = np.min([ub, upper_band], axis=0)
        lower_band = np.max([lb, lower_band], axis=0)

        # min_trailing_stop
        max_arr = talib.MAX(market_df['close'], timeperiod=N1).shift(1).values
        min_arr = talib.MIN(market_df['close'], timeperiod=N1).shift(1).values


        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=max_arr,
            price_for_compute_lower=min_arr,
            atr_mult=0.5
        )
        upper_band = np.min([ub, upper_band], axis=0)
        lower_band = np.max([lb, lower_band], axis=0)
        # min_trailing_stop
        max_arr = talib.MAX(market_df['close'], timeperiod=N1).shift(20).values
        min_arr = talib.MIN(market_df['close'], timeperiod=N1).shift(20).values

        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=max_arr,
            price_for_compute_lower=min_arr,
            atr_mult=0.0
        )
        upper_band = np.min([ub, upper_band], axis=0)
        lower_band = np.max([lb, lower_band], axis=0)

        # 计算抬升止损价的激活价格
        upper_band_activation, lower_band_activation = _compute_trailing_stop_bounds_for_raise_stop_loss(
            atr_arr=atr_arr,
            close_arr=close_arr,
            atr_mult_for_raise_stop_loss=N4
        )

        # 综合出场
        exit_signals = _exit_signals_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            stop_loss_pct=N2,
            take_profit_pct=N3,
            upper_band=upper_band,
            lower_band=lower_band,
            upper_band_for_raise_stop_loss=upper_band_activation,
            lower_band_for_raise_stop_loss=lower_band_activation,
            ignore_new_entry=True,
        )
        return exit_signals

# ============== 移动止损出场 ==============
if True:
    @njit
    def _ts_numba_base(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        移动止损出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        current_stop = 0.0  # 当前止损价

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
            if current_position == 1:
                current_stop = max(lower_band[i], current_stop)
                if current_price <= current_stop:
                    current_position = 0
                    exit_signals[i] = True

            elif current_position == -1:
                current_stop = min(upper_band[i], current_stop)
                if current_price >= current_stop:
                    current_position = 0
                    exit_signals[i] = True


            # --- 入场判断 ---
            if current_signal >0 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
            elif current_signal <0 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]

        return exit_signals


    @njit
    def _ts_numba(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            upper_band_for_raise_stop_loss: np.ndarray,
            lower_band_for_raise_stop_loss: np.ndarray,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        移动止损出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        current_stop = 0.0  # 当前止损价
        entry_price = 0.0  # 入场价
        activation_price = 0.0  # 触发价

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
            if current_position == 1:
                current_stop = max(lower_band[i], current_stop)
                if current_price <= current_stop:
                    current_position = 0
                    exit_signals[i] = True
                elif current_price >= activation_price:
                    current_stop = max(entry_price, current_stop)
                # if (current_price >= activation_price) and (close.pct(1)>0.2):
                #     entry_price = entry_price*(1+ close.pct(1)*0.1)
                #     current_stop = max(entry_price, current_stop)
            elif current_position == -1:
                current_stop = min(upper_band[i], current_stop)
                if current_price >= current_stop:
                    current_position = 0
                    exit_signals[i] = True
                elif current_price <= activation_price:
                    current_stop = min(entry_price, current_stop)

            # --- 入场判断 ---
            if current_signal == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
                entry_price = current_price
                activation_price = upper_band_for_raise_stop_loss[i]
            elif current_signal == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]
                entry_price = current_price
                activation_price = lower_band_for_raise_stop_loss[i]

        return exit_signals


    @njit
    def _ts_numba_base_stop_profit(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        移动止损出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        current_stop_dn = 0.0  # 当前止损价
        current_stop_up = 0.0  # 当前止损价

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                current_stop_dn = max(lower_band[i], current_stop_dn)
                current_stop_up = min(upper_band[i], current_stop_up)

                if (current_price <= current_stop_dn) or (current_price >= current_stop_up):
                    current_position = 0
                    exit_signals[i] = True

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]


        return exit_signals



    @njit
    def _ts_numba_base_stop_profit_pro(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        移动止损出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        current_stop_dn = 0.0  # 当前止损价
        current_stop_dn0 = 0.0  # 当前止损价
        current_stop_up = 0.0  # 当前止损价
        current_stop_up0 = 0.0  # 当前止损价
        shift_current_price = close_arr[0]
        open_price = close_arr[0]

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                current_stop_dn = max(lower_band[i], current_stop_dn)
                current_stop_up = min(upper_band[i], current_stop_up)

                if (current_price <= current_stop_dn):
                    current_position = 0
                    exit_signals[i] = True
                if  (current_price >= current_stop_up):
                    current_position = 0
                    exit_signals[i] = True

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
                open_price = current_price

            if current_position >0 and  (current_stop_dn-current_stop_dn0>0):
                current_stop_up =  current_stop_up + abs(current_stop_dn-current_stop_dn0)*2

            #
            # if current_position >0 and ( (current_price-shift_current_price>0)):
            #     current_stop_dn = current_stop_dn + abs(current_price - shift_current_price) * 0.1

            shift_current_price = current_price
            current_stop_dn0 = current_stop_dn
            current_stop_up0 = current_stop_up

        return exit_signals



    all_params_exit['trailing_stop'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5]}
    def trailing_stop(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult=N2
        )


        exit_signals = _ts_numba_base(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            ignore_new_entry=True
        )

        return exit_signals


    all_params_exit['trailing_stop_profit'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5], 'N3': [2.0, 4.1, 0.5]}
    def trailing_stop_profit(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
            N3: float = 3.5,  # atr_mult
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds_2(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult=N2,
            atr_mult2=N3,
        )


        exit_signals = _ts_numba_base_stop_profit(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            ignore_new_entry=True
        )

        return exit_signals

    all_params_exit['trailing_stop_profit_pro'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5], 'N3': [2.0, 4.1, 0.5]}
    def trailing_stop_profit_pro(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
            N3: float = 3.5,  # atr_mult
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds_2(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult=N2,
            atr_mult2=N3,
        )


        exit_signals = _ts_numba_base_stop_profit_pro(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            ignore_new_entry=True
        )

        return exit_signals

    all_params_exit['trail_close_atr_stop_base'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5]}
    def trail_close_atr_stop_base(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_length=N1,
            atr_mult=N2
        )


        exit_signals = _ts_numba_base(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            ignore_new_entry=True
        )

        return exit_signals

    all_params_exit['trail_close_stop_1'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5], 'N3': [0.5, 2.1, 0.5]}
    def trail_close_stop_1(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
            N3: float = 1.0,  # fixed_pct_for_raise_stop_loss
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_length=N1,
            atr_mult=N2
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=N3,
            atr_length_for_raise_stop_loss=None,
            atr_mult_for_raise_stop_loss=None
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=True
        )

        return exit_signals  # , ub, lb


    all_params_exit['trail_close_stop_2'] = {'N1': [30, 100, 30], 'N2': [2.0, 4.1, 0.5], 'N3': [0.5, 2.1, 0.5]}


    def trail_close_stop_2(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            N2: float = 3.5,  # atr_mult
            N3: float = 1.0,  # atr_mult_for_raise_stop_loss
            B4: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            atr_length: ATR 计算长度
            atr_mult: ATR 乘数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_length=N1,
            atr_mult=N2
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=None,
            atr_length_for_raise_stop_loss=N1,
            atr_mult_for_raise_stop_loss=N3
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=B4
        )

        return exit_signals  # , ub, lb


    all_params_exit['trail_ma_stop_1'] = {'N1': [8, 21, 6], 'T2': ["EMA"], 'N3': [30, 100, 30], 'N4': [1.0, 3.1, 0.5], 'N5': [0.5, 2.1, 0.5]}


    def trail_ma_stop_1(
            market_df: pd.DataFrame,
            N1: int = 8,  # ma_length
            T2: str = "EMA",  # ma_type
            N3: int = 34,  # atr_length
            N4: float = 2.5,  # atr_mult
            N5: float = 1.0,  # fixed_pct_for_raise_stop_loss
            B6: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        if T2 == "SMA":
            ma_arr = talib.SMA(close_arr, timeperiod=N1)
        elif T2 == "EMA":
            ma_arr = talib.EMA(close_arr, timeperiod=N1)
        else:
            raise ValueError(f"Invalid ma_type: {T2}")
        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=ma_arr,
            price_for_compute_lower=ma_arr,
            atr_length=N3,
            atr_mult=N4
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=N5,
            atr_length_for_raise_stop_loss=None,
            atr_mult_for_raise_stop_loss=None
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=B6
        )

        return exit_signals  # , ub, lb


    all_params_exit['trail_ma_stop_2'] = {'N1': [8, 21, 6], 'T2': ["EMA"], 'N3': [30, 100, 30], 'N4': [1.0, 3.1, 0.5], 'N5': [0.5, 2.1, 0.5]}


    def trail_ma_stop_2(
            market_df: pd.DataFrame,
            N1: int = 8,  # ma_length
            T2: str = "EMA",  # ma_type
            N3: int = 34,  # atr_length
            N4: float = 2.5,  # atr_mult
            N5: float = 1.0,  # atr_mult_for_raise_stop_loss
            B6: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        if T2 == "SMA":
            ma_arr = talib.SMA(close_arr, timeperiod=N1)
        elif T2 == "EMA":
            ma_arr = talib.EMA(close_arr, timeperiod=N1)
        else:
            raise ValueError(f"Invalid ma_type: {T2}")
        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=ma_arr,
            price_for_compute_lower=ma_arr,
            atr_length=N3,
            atr_mult=N4
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=None,
            atr_length_for_raise_stop_loss=N3,
            atr_mult_for_raise_stop_loss=N5
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=B6
        )

        return exit_signals  # , ub, lb


    all_params_exit['trail_min_stop_1'] = {'N1': [10, 31, 10], 'N2': [30, 100, 30], 'N3': [0.0, 2.1, 0.5], 'N4': [0.5, 2.1, 0.5]}


    def trail_min_stop_1(
            market_df: pd.DataFrame,
            N1: int = 21,  # min_length
            N2: int = 21,  # atr_length
            N3: float = 1.0,  # atr_mult
            N4: float = 1.0,  # fixed_pct_for_raise_stop_loss
            B5: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        min_arr = talib.MIN(close_arr, timeperiod=N1)
        max_arr = talib.MAX(close_arr, timeperiod=N1)
        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=max_arr,
            price_for_compute_lower=min_arr,
            atr_length=N2,
            atr_mult=N3
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=N4,
            atr_length_for_raise_stop_loss=None,
            atr_mult_for_raise_stop_loss=None
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=B5,
        )

        return exit_signals  # , ub, lb


    all_params_exit['trail_min_stop_2'] = {'N1': [10, 31, 10], 'N2': [30, 100, 30], 'N3': [0.0, 2.1, 0.5], 'N4': [0.5, 2.1, 0.5]}


    def trail_min_stop_2(
            market_df: pd.DataFrame,
            N1: int = 21,  # min_length
            N2: int = 21,  # atr_length
            N3: float = 1.0,  # atr_mult
            N4: float = 1.0,  # atr_mult_for_raise_stop_loss
            B5: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算移动止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        min_arr = talib.MIN(close_arr, timeperiod=N1)
        max_arr = talib.MAX(close_arr, timeperiod=N1)
        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            price_for_compute_upper=max_arr,
            price_for_compute_lower=min_arr,
            atr_length=N2,
            atr_mult=N3
        )
        # 计算抬升止损价的激活价格
        ub_rsl, lb_rsl = _compute_trailing_stop_bounds_for_raise_stop_loss(
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            fixed_pct_for_raise_stop_loss=None,
            atr_length_for_raise_stop_loss=N2,
            atr_mult_for_raise_stop_loss=N4
        )

        exit_signals = _ts_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            upper_band_for_raise_stop_loss=ub_rsl,
            lower_band_for_raise_stop_loss=lb_rsl,
            ignore_new_entry=B5
        )

        return exit_signals  # , ub, lb

# ============== 固定百分比止盈止损出场 ==============

if True:
    @njit
    def _sl_and_tp_numba(
            entry_signal_arr: np.ndarray,
            close_arr: np.ndarray,
            stop_loss_pct: float,
            take_profit_pct: float,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        固定百分比止盈止损出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        stop_loss_price = 0.0
        take_profit_price = 0.0

        # 预计算因子
        sl_factor_long = 1 - stop_loss_pct / 100
        sl_factor_short = 1 + stop_loss_pct / 100
        tp_factor_long = 1 + take_profit_pct / 100
        tp_factor_short = 1 - take_profit_pct / 100

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
            if current_position == 1:
                if current_price <= stop_loss_price or current_price >= take_profit_price:
                    current_position = 0
                    exit_signals[i] = True
            elif current_position == -1:
                if current_price >= stop_loss_price or current_price <= take_profit_price:
                    current_position = 0
                    exit_signals[i] = True

            # --- 入场判断 ---
            if current_signal == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                stop_loss_price = current_price * sl_factor_long
                take_profit_price = current_price * tp_factor_long
            elif current_signal == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                stop_loss_price = current_price * sl_factor_short
                take_profit_price = current_price * tp_factor_short

        return exit_signals


    all_params_exit['trail_fixed_pct_sl_and_tp'] = {'N1': [2.0, 5.1, 1.0], 'T2': [2.0, 5.1, 1.0]}


    def trail_fixed_pct_sl_and_tp(
            market_df: pd.DataFrame,
            N1: float = 3.0,  # stop_loss_pct
            N2: float = 5.0,  # take_profit_pct
            B3: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算固定百分比止盈止损出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            high_arr: 最高价，一维数组
            low_arr: 最低价，一维数组
            close_arr: 收盘价，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            stop_loss_pct: 止损百分比(正数)，例如 3 表示亏损 3%
            take_profit_pct: 止盈百分比(正数)，例如 3 表示盈利 3%

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values

        if N1 <= 0 or N2 <= 0:
            raise ValueError("止损和止盈百分比必须为正数")

        exit_signals = _sl_and_tp_numba(
            entry_signal_arr=entry_signal_arr,
            close_arr=close_arr,
            stop_loss_pct=N1,
            take_profit_pct=N2,
            ignore_new_entry=B3,
        )

        return exit_signals

# ============== 固定持有 Bars 出场 ==============

if True:
    @njit
    def _mhb_numba(
            entry_signal_arr: np.ndarray,
            hold_bars_limit: int,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        固定持有 Bars 出场
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓
        entry_idx = -1  # 入场时的 bar 序号

        for i in range(len_array):
            current_signal = entry_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0 and (i - entry_idx) >= hold_bars_limit:
                current_position = 0
                exit_signals[i] = True

            # --- 入场判断 ---
            if current_signal == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                entry_idx = i
            elif current_signal == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                entry_idx = i

        return exit_signals


    all_params_exit['trail_max_hold_bars'] = {'N1': [20, 61, 20]}


    def trail_max_hold_bars(
            market_df: pd.DataFrame,
            N1: int = 21,  # hold_bars_limit
            B2: bool = True,  # ignore_new_entry
    ) -> np.ndarray:
        """
        计算固定持有 Bars 出场

        参数说明：
            entry_signal_arr: 入场信号，一维数组
            ignore_new_entry: 当存在持仓时，是否根据同向新开仓条件更新出场条件
            hold_bars: 持有 Bars 数

        返回：exit_signals，一维数组，满足出场条件时为 True，否则为 False
        """
        entry_signal_arr = market_df['entry_signal'].values

        exit_signals = _mhb_numba(
            entry_signal_arr=entry_signal_arr,
            hold_bars_limit=N1,
            ignore_new_entry=B2,
        )

        return exit_signals

if __name__ == "__main__":

    import matplotlib as mpl

    mpl.use('tkAgg')  # 必须在 pyplot 之前设置 backend
    mpl.rcParams['font.family'] = 'SimHei'  # 显示中文
    mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
    import matplotlib.pyplot as plt

    # 定义参数
    exit_param = [
        ("close_trailing_stop", [34, 3.5, None, 1.0]),  # atr_length, atr_mult, fixed_pct_for_raise_stop_loss, atr_mult_for_raise_stop_loss
        ("ma_trailing_stop", [8, 'EMA', 34, 2.0, 1.0, None]),  # ma_length, ma_type, atr_length, atr_mult, fixed_pct_for_raise_stop_loss, atr_mult_for_raise_stop_loss
        ("min_trailing_stop", [34, 34, 1.0, None, None]),  # min_length, atr_length, atr_mult, fixed_pct_for_raise_stop_loss, atr_mult_for_raise_stop_loss
        ("fixed_pct_sl_and_tp", [2.0, 2.5]),  # stop_loss_pct, take_profit_pct
        ("max_hold_bars", [55]),  # hold_bars_limit
        ("multiple_exit_1", [55, 2.0, 2.5, 34, 3.5, 8, 'EMA', 34, 2.0, 34, 34, 1.0, None, 34, 1.5])
    ][5]
    # 回测区间
    start_index = 0
    end_index = 4000


    def generate_random_entry_signal(
            length: int = 10000,
            zero_ratio: float = 0.8,  # 0 的比例
            long_short_ratio: float = 0.5,  # 1 和 -1 的比例（0.5表示各占一半）
            random_seed: Optional[int] = None
    ) -> np.ndarray:
        """
        生成随机的 entry_signal 数组

        参数说明：
            length: 数组长度
            zero_ratio: 0 的比例（0-1之间），默认0.8表示80%是0
            long_short_ratio: 在多空信号中，多头(1)的比例，0.5表示多空各半
            random_seed: 随机种子，用于复现结果

        返回：
            entry_signal: 包含 -1, 0, 1 的一维数组
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        # 计算各元素数量
        n_zeros = int(length * zero_ratio)
        n_signals = length - n_zeros

        # 计算多空信号数量
        n_long = int(n_signals * long_short_ratio)
        n_short = n_signals - n_long

        # 创建数组
        entry_signal = np.zeros(length, dtype=np.int8)

        # 随机选择位置放置信号
        signal_positions = np.random.choice(length, n_signals, replace=False)

        # 在多空信号位置中分配
        if n_long > 0:
            long_positions = np.random.choice(signal_positions, n_long, replace=False)
            entry_signal[long_positions] = 1

        # 剩余信号位置为空头
        short_positions = np.setdiff1d(signal_positions, long_positions)
        if len(short_positions) > 0:
            entry_signal[short_positions] = -1

        return entry_signal


    def plot_entry_exit_signals(
            entry_signal: np.ndarray,
            exit_signals: np.ndarray,
            upper_band: Optional[np.ndarray] = None,
            lower_band: Optional[np.ndarray] = None,
            close_price: Optional[np.ndarray] = None,
            title: str = "入场和出场信号可视化",
            figsize: Tuple[int, int] = (15, 8),
    ) -> None:
        """
        绘制入场信号和出场信号的可视化图表

        参数说明：
            entry_signal: 入场信号数组 (-1, 0, 1)
            exit_signals: 出场信号数组 (True/False)
            close_price: 收盘价数组（可选，用于绘制价格曲线）
            title: 图表标题
            figsize: 图表大小
            show_stats: 是否显示统计信息
            save_path: 保存路径（可选）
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
        if upper_band is not None:
            ax1.plot(x, upper_band, 'r-', alpha=0.6, linewidth=1, label='Upper Band')
            ax1.plot(x, lower_band, 'g-', alpha=0.6, linewidth=1, label='Lower Band')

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
        current_pos = 0
        for i in range(length):
            if exit_signals[i]:
                current_pos = 0
            if entry_signal[i] != 0:
                current_pos = entry_signal[i]
            position[i] = current_pos
        position = np.concatenate(([0], position[:-1]))

        # 绘制持仓状态
        ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == 1), color='green', alpha=0.2, label='Long Position')
        ax1.fill_between(x, close_price.min(), close_price.max(), where=(position == -1), color='red', alpha=0.2, label='Short Position')

        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.set_xlabel('Time Index')
        ax1.set_ylabel('Price')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)

        plt.show()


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

    # 生成随机的 entry_signal
    entry_signal = generate_random_entry_signal(
        length=len_data,
        zero_ratio=0.99,
        long_short_ratio=0.5,
        random_seed=42
    )
    unique, counts = np.unique(entry_signal, return_counts=True)
    print(f"元素分布: {dict(zip(unique, counts))}")
    print(f"比例: {counts / len_data}")

    mkt_data['entry_signal'] = entry_signal

    # 测试基本功能
    exit_name, exit_param = exit_param
    exit_func = globals().get(exit_name)
    if exit_name in ["fixed_pct_sl_and_tp", "max_hold_bars"]:
        exit_signals = exit_func(
            mkt_data,
            *exit_param
        )
        upper_band = None
        lower_band = None
    else:
        exit_signals, upper_band, lower_band = exit_func(
            mkt_data,
            *exit_param
        )
        upper_band[np.isinf(upper_band)] = np.nan
        lower_band[np.isinf(lower_band)] = np.nan

    # 绘图
    print(upper_band[-5:])
    plot_entry_exit_signals(
        entry_signal=entry_signal,
        exit_signals=exit_signals,
        upper_band=upper_band,
        lower_band=lower_band,
        close_price=mkt_data["close"].values,
        title=exit_name,
    )
