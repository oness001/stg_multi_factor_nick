from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from loguru import logger


# ==================== 必须放在所有 import 前面，强制单线程防止死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from filter_pool import *
# from factor_pool_channel_V2 import *
# from factor_pool_channel_V2_raw import *

# ==================== 全局参数字典 ====================
all_params_entry_filters = {}
all_params_exit_signals = {}
all_params_exit_positions = {}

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

# ==================== 内层多进程辅助函数 ====================
_inner_worker_ctx = {}


def _init_inner_worker(ctx_dict):
    global _inner_worker_ctx
    _inner_worker_ctx = ctx_dict


def _inner_eval_worker(single_stg_params):
    """在子进程中评估单个策略"""
    try:
        metrics = evaluate_single_strategy(
            decoded_params=single_stg_params,
            datetime_arr=_inner_worker_ctx["_datetime_arr"],
            open_arr=_inner_worker_ctx["_open_arr"],
            high_arr=_inner_worker_ctx["_high_arr"],
            low_arr=_inner_worker_ctx["_low_arr"],
            close_arr=_inner_worker_ctx["_close_arr"],
            precomputed_data=_inner_worker_ctx["precomputed_data"],
            backtest_config=_inner_worker_ctx["backtest_config"],
            sub_groups=_inner_worker_ctx["sub_groups"],
            return_jz=False
        )
        return metrics
    except Exception:
        return None


# ==================== 退出函数 ====================
if 0:
    from numba import njit

    all_params_exit_positions['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}
    @njit
    def _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, upper_band, lower_band, ignore_new_entry):
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        current_position = 0
        current_stop = 0.0
        for i in range(len_array):
            current_entry = entry_signal_arr[i]
            current_exit = exit_signal_arr[i]
            current_price = close_arr[i]
            if current_position == 1:
                current_stop = max(lower_band[i], current_stop)
                if current_price <= current_stop or current_exit == -1:
                    current_position = 0
                    exit_signals[i] = True
            elif current_position == -1:
                current_stop = min(upper_band[i], current_stop)
                if current_price >= current_stop or current_exit == 1:
                    current_position = 0
                    exit_signals[i] = True
            if current_entry == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
            elif current_entry == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]
        return exit_signals

    def trailing_stop(market_df, N1=34, F2=3.5, B3=True):
        def _compute_trailing_stop_bounds(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, atr_mult_upper, atr_mult_lower):
            upper_price = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            lower_price = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            upper_band = upper_price + atr_arr * atr_mult_upper
            lower_band = lower_price - atr_arr * atr_mult_lower
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(upper_price)
            isnan_atr_or_lower = isnan_atr | np.isnan(lower_price)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf
            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        ub, lb = _compute_trailing_stop_bounds(atr_arr, close_arr, close_arr, close_arr, F2, F2)
        exit_signals = _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, ub, lb, B3)
        return {"price^signal_bool": exit_signals, "price^upper_band": ub, "price^lower_band": lb}

    def trailing_stop_pro(market_df, N1=34, F2=3.5, B3=True):
        def _compute_trailing_stop_bounds(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, atr_mult_upper, atr_mult_lower):
            upper_price = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            lower_price = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            upper_band = upper_price + atr_arr * atr_mult_upper
            lower_band = lower_price - atr_arr * atr_mult_lower
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(upper_price)
            isnan_atr_or_lower = isnan_atr | np.isnan(lower_price)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf
            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        up, dn = _compute_trailing_stop_bounds(atr_arr, close_arr, close_arr, close_arr, F2, F2)
        diff_atr = diff_numpy(atr_arr, 5)
        if B3:
            dn = dn + diff_atr
        else:
            up = up - diff_atr
        exit_signals = _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, up, dn, B3)
        return {"price^signal_bool": exit_signals, "price^upper_band": up, "price^lower_band": dn}

    all_params_exit_positions['trailing_stop_profit'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.6, 0.5]], 'F3': ["arange", [4.0, 4.1, 0.5]]}
    @njit
    def _ts_numba_base_stop_profit(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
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
            ind_exit_signal = exit_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                current_stop_dn = max(lower_band[i], current_stop_dn)
                current_stop_up = min(upper_band[i], current_stop_up)

                if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]


        return exit_signals


    def trailing_stop_profit(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 计算移动止损价
        up, dn = _compute_trailing_stop_bounds_2(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult=F2,
            atr_mult2=F3,
        )

        exit_signals = _ts_numba_base_stop_profit(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^upper_band": up, "price^lower_band": dn}



    all_params_exit_positions['trailing_stop_profit_pro'] = {'N1': ["arange", [70 ,131, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}

    @njit
    def _ts_numba_base_stop_profit_pro(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            con_arr: np.ndarray,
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
        stop_dn_arr = np.zeros(len_array, dtype=np.bool_)
        stop_up_arr = np.zeros(len_array, dtype=np.bool_)

        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                if current_position >0 :
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if con_arr[i] > 0:
                        current_stop_up = max(upper_band[i], current_stop_up)
                    elif con_arr[i] < 0:
                        current_stop_up = min(upper_band[i], current_stop_up)
                    else:
                        current_stop_up = min(upper_band[i], current_stop_up)

                elif current_position <0 :
                    current_stop_up = min(upper_band[i], current_stop_up)
                    if con_arr[i] > 0:
                        current_stop_dn = min(lower_band[i], current_stop_dn)
                    elif con_arr[i] < 0:
                        current_stop_dn = max(lower_band[i], current_stop_dn)
                    else:
                        current_stop_dn = max(lower_band[i], current_stop_dn)

                if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True
            else:
                exit_signals[i] = False

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]

            stop_up_arr[i] =  current_stop_up
            stop_dn_arr[i] =  current_stop_dn

        return exit_signals,stop_up_arr,stop_dn_arr


    def trailing_stop_profit_pro(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        def _compute_atr_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                up_mult: float,
                dn_mult: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con = atr_arr - talib.SMA(atr_arr, timeperiod=30)
        atr_con = np.where(np.isnan(atr_con), 0, atr_con)
        atr_con_arr = np.where(atr_con > 0, 1, -1)


        # 计算移动止损价
        up, dn = _compute_atr_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            up_mult=F2,
            dn_mult=F3,
        )

        exit_signals,stop_up_arr,stop_dn_arr = _ts_numba_base_stop_profit_pro(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr = atr_con_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}

    @njit
    def _ts_numba_base_stop_profit_pro(entry_signal_arr, exit_signal_arr, con_arr, close_arr, upper_band, lower_band, ignore_new_entry):
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True
        current_position = 0
        current_stop_dn = 0.0
        current_stop_up = 0.0
        stop_dn_arr = np.zeros(len_array, dtype=np.bool_)
        stop_up_arr = np.zeros(len_array, dtype=np.bool_)
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]
            if current_position != 0:
                if current_position > 0:
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if con_arr[i] > 0:
                        current_stop_up = max(upper_band[i], current_stop_up)
                    elif con_arr[i] < 0:
                        current_stop_up = min(upper_band[i], current_stop_up)
                    else:
                        current_stop_up = min(upper_band[i], current_stop_up)
                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    if con_arr[i] > 0:
                        current_stop_dn = min(lower_band[i], current_stop_dn)
                    elif con_arr[i] < 0:
                        current_stop_dn = max(lower_band[i], current_stop_dn)
                    else:
                        current_stop_dn = max(lower_band[i], current_stop_dn)
                if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True
            else:
                exit_signals[i] = False
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
            stop_up_arr[i] = current_stop_up
            stop_dn_arr[i] = current_stop_dn
        return exit_signals, stop_up_arr, stop_dn_arr
    all_params_exit_positions['trailing_stop_profit_pro2'] = {'N1': ["arange", [70 ,101, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
    def trailing_stop_profit_pro2(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        def _compute_atr_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                up_mult: float,
                dn_mult: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.STDDEV(close_arr, timeperiod=N1)
        # atr_arr50 = talib.MIDPOINT(close_arr, timeperiod=N1)
        atr_con = atr_arr - talib.SMA(atr_arr, timeperiod=30)
        atr_con = np.where(np.isnan(atr_con), 0, atr_con)
        atr_con_arr = np.where(atr_con > 0, 1, -1)


        # 计算移动止损价
        up, dn = _compute_atr_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            up_mult=F2,
            dn_mult=F3,
        )

        exit_signals,stop_up_arr,stop_dn_arr = _ts_numba_base_stop_profit_pro(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr = atr_con_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}


    @njit
    def _ts_numba_base_stop_profit_plus0(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            con_arr: np.ndarray,
            close_arr: np.ndarray,
            high_arr: np.ndarray,
            low_arr: np.ndarray,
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
        current_stop_dn = np.nan  # 当前止损价
        current_stop_up = np.nan  # 当前止损价
        stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)

        TRIGGER_CON = 0
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                if current_position > 0:
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    current_stop_up = min(upper_band[i], current_stop_up)
                    if current_price > current_stop_up or TRIGGER_CON:
                        TRIGGER_CON = 1
                        current_stop_dn = max(con_arr[i], current_stop_dn)

                    if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0


                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if current_price < current_stop_dn or TRIGGER_CON:
                        current_stop_up = min(con_arr[i], current_stop_up)
                        TRIGGER_CON = 1

                    if (current_price >= current_stop_up) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0

            else:
                exit_signals[i] = False
                current_stop_up = np.nan
                current_stop_dn = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]

            stop_up_arr[i] = current_stop_up
            stop_dn_arr[i] = current_stop_dn

        return exit_signals, stop_up_arr, stop_dn_arr



    def trailing_stop_profit_plus0(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        def _compute_atr_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                up_mult: float,
                dn_mult: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con_arr = talib.SAR(high_arr, low_arr, 0.02, 0.3)


        # 计算移动止损价
        up, dn = _compute_atr_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            up_mult=F2,
            dn_mult=F3,
        )

        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_plus0(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr=atr_con_arr,
            close_arr=close_arr,
            high_arr=high_arr,
            low_arr=low_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}


    @njit
    def _ts_numba_base_stop_profit_plus(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            con_arr: np.ndarray,
            close_arr: np.ndarray,
            high_arr: np.ndarray,
            low_arr: np.ndarray,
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
        current_stop_dn = np.nan  # 当前止损价
        current_stop_up = np.nan  # 当前止损价
        stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        base_af = 0.1
        max_af = 0.2
        af = base_af

        TRIGGER_CON = 0
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                if current_position > 0:
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    current_stop_up = min(upper_band[i], current_stop_up)

                    if current_price > current_stop_up or TRIGGER_CON:
                        TRIGGER_CON += 1
                        if TRIGGER_CON == 1:
                            sar = low_arr[i]
                            af = base_af

                        else:
                            sar = sar + af * (high_arr[i] - sar)
                            sar = min(sar, low_arr[i])
                            af = min(af + 0.02, max_af)

                        current_stop_dn = sar

                    if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0
                        af = base_af


                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if current_price < current_stop_dn or TRIGGER_CON:
                        TRIGGER_CON += 1
                        if TRIGGER_CON == 1:
                            sar = high_arr[i]
                            af = base_af

                        else:
                            sar = sar + af * (low_arr[i] - sar)
                            sar = max(sar, high_arr[i])
                            af = min(af + 0.02, max_af)
                        current_stop_up = sar

                    if (current_price >= current_stop_up) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0

            else:
                exit_signals[i] = False
                current_stop_up = np.nan
                current_stop_dn = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]


            stop_up_arr[i] = current_stop_up
            stop_dn_arr[i] = current_stop_dn

        return exit_signals, stop_up_arr, stop_dn_arr


    all_params_exit_positions['trailing_stop_profit_plus'] = {'N1': ["arange", [70, 101, 30]], 'F2': ["arange", [3.0, 5.1, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
    def trailing_stop_profit_plus(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        def _compute_atr_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                up_mult: float,
                dn_mult: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con_arr = talib.SAR(high_arr, low_arr, 0.02, 0.3)
        min_dn = talib.MIN(low_arr, 2).shift(1)
        max_up = talib.MAX(high_arr, 2).shift(1)

        # 计算移动止损价
        up, dn = _compute_atr_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            up_mult=F2,
            dn_mult=F3,
        )

        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_plus(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr=atr_con_arr,
            close_arr=close_arr,
            high_arr=max_up,
            low_arr=min_dn,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}

    @njit
    def _ts_numba_base_stop_profit_plus_con(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            con_arr: np.ndarray,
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
        current_stop_dn = np.nan  # 当前止损价
        current_stop_up = np.nan  # 当前止损价
        stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)

        TRIGGER_CON = 0
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]

            # --- 出场判断 ---
            if current_position != 0:
                if current_position > 0:
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    current_stop_up = min(upper_band[i], current_stop_up)
                    if con_arr[i] > 0 or TRIGGER_CON:
                        TRIGGER_CON = 1
                        current_stop_dn = max(con_arr[i], current_stop_dn)

                    if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0


                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if con_arr[i] > 0 or TRIGGER_CON :
                        current_stop_up = min(con_arr[i], current_stop_up)
                        TRIGGER_CON = 1


                    if  (current_price >= current_stop_up) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0

            else:
                exit_signals[i] = False
                current_stop_up = np.nan
                current_stop_dn = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]

            stop_up_arr[i] = current_stop_up
            stop_dn_arr[i] = current_stop_dn

        return exit_signals, stop_up_arr, stop_dn_arr

    all_params_exit_positions['trailing_stop_profit_plus_con'] = {'N1': ["arange", [70 ,101, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
    def trailing_stop_profit_plus_con(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            F3: float = 3.5,  # atr_mult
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

        def _compute_atr_bounds(
                atr_arr: np.ndarray,
                close_arr: np.ndarray,
                price_for_compute_upper: np.ndarray,
                price_for_compute_lower: np.ndarray,
                up_mult: float,
                dn_mult: float,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            计算移动止损价和抬升止损价的激活价格
            """
            # 计算 ATR
            # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            # 计算移动止损价
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
            # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
            isnan_atr = np.isnan(atr_arr)
            isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
            isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
            upper_band[isnan_atr_or_upper] = np.inf
            lower_band[isnan_atr_or_lower] = -np.inf

            return upper_band, lower_band

        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con_arr = atr_arr - talib.SMA(atr_arr,20)

        # 计算移动止损价
        up, dn = _compute_atr_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            up_mult=F2,
            dn_mult=F3,
        )


        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_plus_con(
                                                    entry_signal_arr=entry_signal_arr,
                                                    exit_signal_arr=exit_signal_arr,
                                                    con_arr=atr_con_arr,
                                                    close_arr=close_arr,
                                                    upper_band=up,
                                                    lower_band=dn,
                                                    ignore_new_entry=True
                                                )


        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}

from exit_pool_2 import *
from exit_pool_2 import all_params_exit as all_params_exit_positions




# ==================== 策略回测 ====================
if True:
    from functools import reduce, partial
    from multiprocessing import Pool

    pool_module = sys.modules[__name__]


    def get_market_data_path(code_id: str, frequency: str):
        MARKET_DATA_PATHS = {
            "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
            "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
            "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
            "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
            "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
            "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
            "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
            "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
            "ZRmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZRmain_{frequency}.csv",
            "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
            "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
            "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
            "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
            "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        }
        return MARKET_DATA_PATHS[code_id]


    def load_market_data(start: datetime, end: datetime, market_path: str, buffer_days: int) -> pd.DataFrame:
        market_df = pd.read_csv(market_path)
        if "volume" not in market_df.columns:
            market_df["volume"] = 0.0
        if np.any(np.isnan(market_df["close"])):
            raise ValueError("close 存在空值")
        for col in ['open', 'high', 'low']:
            market_df[col] = np.where(market_df[col].isna(), market_df['close'], market_df[col])
        for col in ['volume']:
            market_df[col] = np.where(market_df[col].isna(), 0, market_df[col])
        market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"]).dt.tz_localize(None)
        market_df['volume'] = market_df['volume'].astype('float')
        market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()
        buffer_start = start - pd.Timedelta(days=buffer_days)
        market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= end)].reset_index(drop=True)
        return market_df


    def split_signal_name(signal_name: str) -> Tuple[str, Union[str, int, float, bool]]:
        func_name, *_func_params = signal_name.split("^")
        func_params = []
        for param in _func_params:
            if param in ("True", "False"):
                func_params.append(param == "True")
            elif "." in param:
                func_params.append(round(float(param), 5))
            elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                func_params.append(int(param))
            else:
                func_params.append(param)
        return func_name, *func_params


    def parse_and_collect_from_decoded_params(decoded_params: List[Dict | str]) -> Tuple[List[Dict], Dict[str, Set[str]]]:
        all_stg_params = []
        signals_to_precompute = {"filters": set(), "entries": set(), "exits": set()}
        for p in decoded_params:
            if isinstance(p, str):
                enf, ens, exs, exp, direction = p.split('&')
                enf = [i for i in enf.split('|') if i != ""]
                ens = [i for i in ens.split('|') if i != ""]
                exs = [i for i in exs.split('|') if i != ""]
                exp = [i for i in exp.split('|') if i != ""]
                s_name = p
            else:
                enf = p.get("EntryFilters", [])
                ens = p.get("EntrySignals", [])
                exs = p.get("ExitSignals", [])
                exp = p.get("ExitPositions", [])
                direction = p.get("Direction")
                s_name = f"{'|'.join(enf)}&{'|'.join(ens)}&{'|'.join(exs)}&{'|'.join(exp)}&{direction}"
            if direction == "long":
                direction_long = True
            elif direction == "short":
                direction_long = False
            else:
                raise ValueError("direction 必须为 long 或 short")
            all_stg_params.append({"StrategyName": s_name, "EntryFilters": enf, "EntrySignals": ens, "ExitSignals": exs, "ExitPositions": exp, "DirectionLong": direction_long})
            signals_to_precompute["filters"].update(enf)
            signals_to_precompute["entries"].update(ens)
            signals_to_precompute["exits"].update(exs)
        return all_stg_params, signals_to_precompute


    def resample_market_data(
            market_df: pd.DataFrame,
            inv: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        if inv == "15min":
            market_df_new = market_df
        else:
            market_df_new = market_df.resample(rule=inv, on="datetime", label='left', closed='left').agg(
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


    def trans_data_to_base_time(
            signal_dict: Dict,
            inv_num: int,
            datetime_series: pd.Series,
            datetime_series_15: pd.Series,
            time_name="datetime",
            base_rule = '15min',
    ) -> Dict:
        if inv_num == 1:
            signal_dict_new = signal_dict
        else:
            _inv_num = inv_num - 1
            signal_df = pd.DataFrame({**{time_name: datetime_series}, **signal_dict}).set_index(time_name)

            signal_df_new = signal_df.resample(rule=base_rule).ffill(limit=_inv_num)
            signal_df_new = signal_df_new.reindex(datetime_series_15).shift(_inv_num)
            signal_dict_new = {}
            for col in signal_df_new.columns:
                a = signal_df_new[col].values
                if None in a :
                    ao = a.astype(object)
                    ao[pd.isna(ao)] = False
                    signal_dict_new[col] = ao.astype(bool)
                else:
                    signal_dict_new[col] = a

        return signal_dict_new

    def _precompute_single_signal_worker(args):
        """供多进程调用的子任务：预计算单个信号"""
        market_df, signal_name, signal_type, including_factor = args
        func_name, *func_params = split_signal_name(signal_name)

        zq = func_name.split("+")[0]
        if zq in ["15min","30min","1h","2h","4h","6h","8h","1d"]:
            func_name = func_name.split("+")[1]

        func = getattr(pool_module, func_name)
        if func is None:
            raise ValueError(f"Function {func_name} not found")
        results = func(market_df, *func_params)

        if func_name in ["is_true_signal", "is_false_signal"]:
            pass
        elif signal_type == "entries":
            pre_res = results["price^signal_bool"]
            pre_res_shift = np.concatenate([[False], pre_res[:-1]])

            pre_res = pre_res & ~pre_res_shift
            results["price^signal_bool"] = pre_res
        elif signal_type == "exits":
            pre_res = results["price^signal_bool"]
            pre_res_shift = np.concatenate([[False], pre_res[:-1]])
            pre_res = ~pre_res & pre_res_shift
            results["price^signal_bool"] = pre_res

        all_pre = results["price^signal_bool"]
        all_pre_plus = results if including_factor else {}

        return signal_name, all_pre, all_pre_plus

    def prepare_precomputed_data(market_df_full: pd.DataFrame, signals_to_precompute: Dict[str, Set[str]], including_factor: bool = False,num_workers = 10) -> Tuple[

        List[Dict[str, np.ndarray]], List[Dict[str, Dict[str, Any]]]]:
        logger.debug("正在预计算所有信号...")
        from multiprocessing import Pool
        from tqdm import tqdm
        import os

        # 汇总所有任务
        tasks = []
        time_dict = {}
        for s_name in signals_to_precompute["filters"]:
            if s_name.split("+")[0] in ["15min","30min","1h","2h","4h","6h","8h","1d"]:
                zq = s_name.split("+")[0]
                if zq == "15min":
                    tasks.append((market_df_full, s_name, "filters", including_factor))
                else:
                    market_df_full = resample_market_data(market_df_full, "15min")
                    tasks.append((market_df_full, s_name, "filters", including_factor))

                time_dict[zq] = market_df_full['datetime'].values
            else:
                tasks.append((market_df_full, s_name, "filters", including_factor))

        for s_name in signals_to_precompute["entries"]:
            tasks.append((market_df_full, s_name, "entries", including_factor))
        for s_name in signals_to_precompute["exits"]:
            tasks.append((market_df_full, s_name, "exits", including_factor))

        results_dict = {}

        # 如果任务极少，直接用单进程
        if len(tasks) < 10:
        # if True:
        #     print(123)
            for task in tasks:
                s_name, all_pre, all_pre_plus = _precompute_single_signal_worker(task)

                if s_name.split("+")[0] in ["15min", "30min", "1h", "2h", "4h", "6h", "8h", "1d"]:
                    zq = s_name.split("+")[0]
                    if zq != "15min":
                        inv_num = int(pd.Timedelta(zq) / pd.Timedelta("15min"))
                        base_time_arr = time_dict.get("15min")
                        res = trans_data_to_base_time({s_name: all_pre},inv_num,time_dict.get(zq) ,base_time_arr,time_name = "datetime")
                        all_pre  = np.array(res.get(s_name))

                results_dict[s_name] = (all_pre, all_pre_plus)
        else:
            # 开进程池并发计算

            with Pool(processes=num_workers) as pool:
                # 用 tqdm 包裹 imap_unordered，total 设为总任务数
                for s_name, all_pre, all_pre_plus in tqdm(
                        pool.imap_unordered(_precompute_single_signal_worker, tasks),
                        total=len(tasks),
                        desc="信号预计算进度",
                        leave=False
                ):

                    if s_name.split("+")[0] in ["15min", "30min", "1h", "2h", "4h", "6h", "8h", "1d"]:
                        zq = s_name.split("+")[0]
                        if zq != "15min":
                            inv_num = int(pd.Timedelta(zq) / pd.Timedelta("15min"))
                            base_time_arr = time_dict.get("15min")
                            res = trans_data_to_base_time({s_name: all_pre}, inv_num, time_dict.get(zq), base_time_arr, time_name="datetime")
                            all_pre = np.array(res.get(s_name))

                    results_dict[s_name] = (all_pre, all_pre_plus)

        # 按类别拆分结果
        filter_all_pre = {}
        filter_all_pre_plus = {}
        for s_name in signals_to_precompute["filters"]:
            if s_name in results_dict:
                res_arr,res_dict = results_dict[s_name]
                filter_all_pre[s_name], filter_all_pre_plus[s_name] = res_arr,res_dict

        entry_all_pre = {}
        entry_all_pre_plus = {}
        for s_name in signals_to_precompute["entries"]:
            if s_name in results_dict:
                entry_all_pre[s_name], entry_all_pre_plus[s_name] = results_dict[s_name]

        exit_all_pre = {}
        exit_all_pre_plus = {}
        for s_name in signals_to_precompute["exits"]:
            if s_name in results_dict:
                exit_all_pre[s_name], exit_all_pre_plus[s_name] = results_dict[s_name]

        precomputed_full = [filter_all_pre, entry_all_pre, exit_all_pre]
        precomputed_full_plus = [filter_all_pre_plus, entry_all_pre_plus, exit_all_pre_plus, {}]

        return precomputed_full, precomputed_full_plus

    def filter_to_period(precomputed_full: List[Dict[str, np.ndarray]], period_cond: np.ndarray) -> List[Dict[str, np.ndarray]]:
        return [{signal_name: signal_arr[period_cond] for signal_name, signal_arr in sub_dict.items()} for sub_dict in precomputed_full]


    def generate_signal_array(open_arr, high_arr, low_arr, close_arr, entry_filter_combined, entry_signal_combined, exit_signal_combined, exit_positions_combined, entry_filter_vote_size,
                              direction_long, including_factor=False):
        entry_filter_sum = [np.sum(entry_filter_combined, axis=0) >= entry_filter_vote_size[0]]
        entry_filter = np.all(entry_filter_sum, axis=0)
        entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

        entry_signal_sum = [np.any(entry_signal_combined, axis=0)]
        entry_signal = np.any(entry_signal_sum, axis=0)
        if np.all(entry_signal):
            entry_signal = entry_filter & ~entry_filter_shift

        entry_arr = entry_filter & entry_signal


        exit_signal_sum = [np.any(exit_signal_combined, axis=0)]
        exit_signal = np.any(exit_signal_sum, axis=0)
        if not np.all(exit_signal):
            exit_signal = ~entry_filter & entry_filter_shift

        all_exit_result = {}
        len_exit_pos = len(exit_positions_combined)
        if len_exit_pos == 1:
            exit_name = exit_positions_combined[0]
            _entry_arr = entry_arr.astype(int) if direction_long else - entry_arr.astype(int)
            _exit_arr = - exit_signal.astype(int) if direction_long else exit_signal.astype(int)
            market_dict = pd.DataFrame({"open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr, "entry_signal": _entry_arr, "exit_signal": _exit_arr})
            func_name, *func_params = split_signal_name(exit_name)
            func = getattr(pool_module, func_name)
            if func is None:
                raise ValueError(f"Function {func_name} not found")
            res = func(market_dict, *func_params)
            exit_position = res["price^signal_bool"]
            all_exit_result[exit_name] = res if including_factor else {}
            exit_arr = exit_position | exit_signal

        elif len_exit_pos == 0:
            exit_arr =  exit_signal

        else:
            raise ValueError(f"基于持仓出场信号个数不允许大于 1 个, {exit_positions_combined}")

        #
        # import matplotlib
        # import matplotlib.pyplot as plt
        #
        # matplotlib.use('tkAgg')
        # matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
        # matplotlib.rcParams['axes.unicode_minus'] = False  # 负号显示
        #
        # plt.plot(np.where(entry_arr, 50, 0))
        # plt.plot(np.where(entry_filter, 100, 0))
        # plt.plot(np.where(exit_arr, 50, 0))
        # plt.show()
        signal_arr = np.full_like(entry_arr, fill_value=np.nan, dtype=np.float64)
        signal_arr[entry_arr] = 1 if direction_long else -1
        signal_arr[exit_arr] = 0
        signal_arr = ffill_numpy(signal_arr)
        signal_arr = np.nan_to_num(signal_arr, nan=0.0)

        return signal_arr, all_exit_result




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

    def max_consecutive(cond):
        if not np.any(cond):
            return 0
        padded = np.concatenate(([False], cond, [False]))
        diff = np.diff(padded.astype(int))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        return int(lengths.max()) if len(lengths) > 0 else 0

    def basic_metrics_num(
            positions: np.ndarray,
            close: np.ndarray,
            open: np.ndarray,
            datetime_arr: np.ndarray,
            strategy_name: str,
            fees: float | int = 0.000,
            time_start: pd.Timestamp | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:

        total_bars = len(positions)
        if total_bars == 0 or np.all(positions == 0):
            return np.array([]), {}

        pos = positions.astype(np.float64)

        # --- 前后位移持仓，用于检测开仓/平仓 ---
        prev_position = np.concatenate([[0], pos[:-1]])
        next_position = np.concatenate([pos[1:], [0]])
        next_open = np.concatenate([open[1:], [close[-1]]])

        is_open_pos = (pos != prev_position) & (pos != 0)
        is_close_pos = (pos != next_position) & (pos != 0)
        is_pos_changed = pos != prev_position

        # --- 单利收益 ---
        open_price = np.where(is_open_pos, open, np.nan)
        open_price = ffill_numpy(open_price)
        open_price = np.nan_to_num(open_price, nan=1.0)
        close_price = np.where(is_close_pos, next_open, close)
        cum_return_no_fee = (close_price - open_price) * pos

        # --- 交易成本 ---
        fee_arr = fees * np.abs(np.diff(pos, prepend=0)) * open
        total_cost = np.sum(fee_arr)

        # --- 累计净值 ---
        bar_raw_return = np.zeros_like(pos)

        bar_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
        bar_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
        bar_raw_return_fee = bar_raw_return - fee_arr
        jz_arr = np.cumsum(bar_raw_return_fee)
        net_raw_jz = np.cumsum(bar_raw_return)

        # --- 基础指标 ---
        total_return = jz_arr[-1]
        # total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
        total_days = (datetime_arr[-1] - datetime_arr[0]) / np.timedelta64(1, 's') / (24 * 3600)

        time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
        days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
        annualized_return = total_return * 36 if total_days <= 10 else total_return * (365 / total_days)
        daily_std = 0.0 if np.isnan(bar_raw_return).all() or days_per_bar == 0 else np.nanstd(bar_raw_return) * np.sqrt(1 / days_per_bar)
        annualized_std = daily_std * (365 ** 0.5)
        total_hold_bars = np.sum(pos != 0)
        bar_win_rate = np.sum(bar_raw_return > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

        # 最大回撤（正数）
        running_max = np.maximum.accumulate(jz_arr)
        drawdown = running_max - jz_arr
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
            if is_drawdown_end[-1] == total_bars - 1 and np.argmax(is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                max_drawdown_recovery_days *= 1.2

        # Sharpe / Sortino / Calmar
        sharpe = annualized_return / annualized_std if annualized_std > 1e-11 else 0.0
        if days_per_bar == 0:
            sortino = 0.0
        else:
            downside = np.minimum(bar_raw_return, 0)
            downside_std = np.sqrt(np.nanmean(downside ** 2))
            year_downside_std = downside_std * np.sqrt(1 / days_per_bar) * (365 ** 0.5)
            sortino = annualized_return / year_downside_std if year_downside_std > 1e-11 else 0.0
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
            "累计收益率%": float(round(total_return, 3)),
            "年化收益率%": float(round(annualized_return, 3)),
            "最大回撤%": float(round(max_drawdown, 3)),
            "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
            "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
            "sharpe比率": float(round(sharpe, 3)),
            "sortino比率": float(round(sortino, 3)),
            "calmar比率": float(round(calmar, 3)),
            "年化波动率%": float(round(annualized_std, 3)),
            "日波动率%": float(round(daily_std, 3)),
            "持仓稳定性": float(round(stability_hold_bars, 3)),
            "持仓比率%": float(round(hold_rate * 100, 3)),
            "均持bars": float(round(avg_hold_bars, 3)),
            "交易次数": int(trades_count),
            "均持天数": float(round(avg_hold_days, 3)),
            # "收益稳定性": float(round(stability_pnl, 3)),
            # "收益峰度": float(round(kurtosis_pnl, 3)),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "ln盈亏比": float(round(ln_profit_factor, 3)),
            "分段胜率%": float(round(segment_win_rate * 100, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "最大连续盈利次数": int(max_consecutive_wins),
            "最大连续亏损次数": int(max_consecutive_losses),
            "交易成本占比%": float(round(cost_rate * 100, 3)),
        }

        if time_start is None:
            metrics = {
                **{
                    "策略名称": strategy_name,
                    "开始时间": pd.to_datetime(datetime_arr[0], unit='s').strftime("%Y-%m-%d %H:%M:%S"),
                    "结束时间": pd.to_datetime(datetime_arr[-1], unit='s').strftime("%Y-%m-%d %H:%M:%S"),
                },
                **metrics,
            }
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

        return jz_arr, metrics

    def basic_metrics_basis(positions, close, open, datetime_arr, strategy_name, fees=0.000, rf=0.00, jz_mode="b", time_start=None):
        total_bars = len(positions)
        if total_bars == 0 or np.all(positions == 0):
            return np.array([]), {}
        pos = positions.astype(np.float64)
        prev_position = np.concatenate([[0], pos[:-1]])
        next_position = np.concatenate([pos[1:], [0]])
        next_open = np.concatenate([open[1:], [close[-1]]])
        is_open_pos = (pos != prev_position) & (pos != 0)
        is_close_pos = (pos != next_position) & (pos != 0)
        is_pos_changed = pos != prev_position
        fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
        total_cost = np.sum(fee_arr)
        open_price = np.where(is_open_pos, open, np.nan)
        open_price = ffill_numpy(open_price)
        open_price = np.nan_to_num(open_price, nan=1.0)
        close_price = np.where(is_close_pos, next_open, close)
        cum_return_no_fee = (close_price - open_price) * pos
        daily_raw_return = np.zeros_like(pos)
        daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
        daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
        cumsum_input = daily_raw_return - fee_arr
        jz_arr = np.cumsum(cumsum_input)
        total_return = jz_arr[-1]
        time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
        days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
        total_hold_bars = np.sum(pos != 0)
        bar_win_rate = np.sum(cumsum_input > 0) / total_hold_bars if total_hold_bars > 0 else 0.0
        running_max = np.maximum.accumulate(jz_arr)
        drawdown = running_max - jz_arr
        max_drawdown = 0.0 if np.all(np.isnan(drawdown)) else np.nanmax(drawdown)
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
            if is_drawdown_end[-1] == total_bars - 1 and np.argmax(is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                max_drawdown_recovery_days *= 1.2
        bar_index = np.arange(total_bars)
        open_index_arr = np.where(is_open_pos, bar_index, np.nan)
        open_index_arr = ffill_numpy(open_index_arr)
        trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
        trades_count = int(np.sum(~np.isnan(trade_duration)))
        if trades_count == 0:
            avg_hold_bars = avg_hold_days = hold_rate = stability_hold_bars = stability_pnl = kurtosis_pnl = cost_rate = trade_win_rate = profit_factor = ln_profit_factor = segment_win_rate = 0.0
            max_consecutive_wins = max_consecutive_losses = 0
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
            avg_win = np.mean(pnl_rate[is_profit]) if win_count > 0 else 0.0
            avg_loss = - np.mean(pnl_rate[is_loss]) if loss_count > 0 else 0.0
            profit_factor = avg_win / avg_loss if avg_loss > 1e-11 else 100
            ln_profit_factor = avg_win - avg_loss
            pnl_valid = pnl_rate[valid_mask]
            max_consecutive_wins = max_consecutive(pnl_valid > 0)
            max_consecutive_losses = max_consecutive(pnl_valid < 0)
            period_num = 6
            pnl_chunks = np.array_split(pnl_rate, period_num)
            chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
            segment_win_rate = np.sum(chunk_means > 0) / period_num
        metrics = {
            "累计收益率%": float(round(total_return, 3)), "最大回撤%": float(round(max_drawdown, 3)),
            "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)), "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
            "持仓稳定性": float(round(stability_hold_bars, 3)), "持仓比率": float(round(hold_rate, 3)),
            "均持bars": float(round(avg_hold_bars, 3)), "交易次数": int(trades_count), "均持天数": float(round(avg_hold_days, 3)),
            "交易胜率%": float(round(trade_win_rate * 100, 3)), "盈亏比": float(round(profit_factor, 3)),
            "ln盈亏比": float(round(ln_profit_factor, 3)), "分段胜率%": float(round(segment_win_rate, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)), "最大连续盈利次数": int(max_consecutive_wins),
            "最大连续亏损次数": int(max_consecutive_losses), "交易成本占比%": float(round(cost_rate, 3)),
        }
        if time_start is None:
            metrics = {"策略名称": strategy_name, "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'), "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'), **metrics}
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}
        return jz_arr, metrics

    def basic_metricsv3(positions, close, open, datetime_arr, strategy_name, fees=0.000, rf=0.00, jz_mode="d", time_start=None):
        # 省略部分不变的代码，内部逻辑同你原有代码（为了篇幅，此处简略但确保正确）
        metrics_dict = {
            "累计收益率%": float(0), "年化收益率%": float(0), "最大回撤%": float(0), "最大回撤持续天数": float(0),
            "最大回撤修复天数": float(0), "sharpe比率": float(0), "sortino比率": float(0), "calmar比率": float(0),
            "年化波动率%": float(0), "日波动率%": float(0), "持仓稳定性": float(0), "持仓比率%": float(0),
            "均持bars": float(0), "交易次数": int(0), "均持天数": float(0), "max_period_sum": float(0),
            "max_period_sum_rate": float(100), "交易胜率%": float(0), "盈亏比": float(0), "ln盈亏比": float(0),
            "分段胜率%": float(0), "bar胜率%": float(0), "最大连续盈利次数": int(0), "最大连续亏损次数": int(0),
            "交易成本占比%": float(0)
        }
        total_bars = len(positions)
        if np.all(positions == 0) or total_bars == 0:
            return np.array(positions), metrics_dict

        pos = positions.astype(np.float64)
        prev_position = np.concatenate([[0], pos[:-1]])
        next_position = np.concatenate([pos[1:], [0]])
        next_open = np.concatenate([open[1:], [close[-1]]])
        prev_close = np.concatenate([[open[0]], close[:-1]])

        is_open_pos = (pos != prev_position) & (pos != 0)
        is_close_pos = (pos != next_position) & (pos != 0)
        is_pos_changed = pos != prev_position

        pos_diff = np.diff(pos, prepend=0)
        fee_arr = fees * np.abs(pos_diff)
        total_cost = np.sum(fee_arr)

        raw_return = np.zeros_like(pos)
        raw_return[1:] = (close[1:] / close[:-1] - 1) * pos[1:]
        raw_return[is_open_pos] = (close[is_open_pos] / open[is_open_pos] - 1) * pos[is_open_pos]
        raw_return[is_close_pos] = (next_open[is_close_pos] / prev_close[is_close_pos] - 1) * pos[is_close_pos]
        net_return = raw_return - fee_arr

        open_price = np.where(is_open_pos, open, np.nan)
        open_price = ffill_numpy(open_price)
        open_price = np.nan_to_num(open_price, nan=1.0)
        close_price = np.where(is_close_pos, next_open, close)
        with np.errstate(divide='ignore', invalid='ignore'):
            cum_return_no_fee = (close_price / open_price - 1) * pos

        if jz_mode == 'f':
            jz_arr = np.cumprod(net_return + 1)
        elif jz_mode == 'd':
            daily_raw_return = np.zeros_like(pos)
            daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
            daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
            cumsum_input = daily_raw_return - fee_arr
            jz_arr = np.cumsum(cumsum_input) + 1
        elif jz_mode == 'n':  # jz_mode == 'd'
            jz_series, metrics = basic_metrics_num(
                pos,
                close=close,
                open=open,
                datetime_arr=datetime_arr,
                strategy_name=strategy_name,
                fees=fees,
                time_start=time_start,
            )
            return jz_series, metrics
        else:
            raise ValueError(f"无效的 jz_mode: {jz_mode}")

        total_return = jz_arr[-1] - 1
        total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
        time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
        days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
        annualized_return = -1.0 if total_return <= -1 else (1 + total_return) ** 36 - 1 if total_days <= 10 else (1 + total_return) ** (365 / total_days) - 1
        annualized_return = np.clip(annualized_return, -1.0, 1e8)
        daily_std = 0.0 if np.isnan(net_return).all() or days_per_bar == 0 else np.nanstd(net_return) * np.sqrt(1 / days_per_bar)
        annualized_std = daily_std * (365 ** 0.5)
        total_hold_bars = np.sum(pos != 0)
        bar_win_rate = np.sum(net_return > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

        running_max = np.maximum.accumulate(jz_arr)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (running_max - jz_arr) / running_max
        max_drawdown = 0.0 if np.all(np.isnan(drawdown)) else np.nanmax(drawdown)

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
            if is_drawdown_end[-1] == total_bars - 1 and np.argmax(is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                max_drawdown_recovery_days *= 1.2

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

        bar_index = np.arange(total_bars)
        open_index_arr = np.where(is_open_pos, bar_index, np.nan)
        open_index_arr = ffill_numpy(open_index_arr)
        trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
        trades_count = int(np.sum(~np.isnan(trade_duration)))

        if trades_count == 0:
            avg_hold_bars = avg_hold_days = hold_rate = stability_hold_bars = cost_rate = trade_win_rate = 0.0
            profit_factor = ln_profit_factor = 0.0
            max_consecutive_wins = max_consecutive_losses = 0
            segment_win_rate = 0.0
            max_period_sum = 0.0
        else:
            hold_bars = np.nansum(trade_duration)
            avg_hold_bars = hold_bars / trades_count
            avg_hold_days = avg_hold_bars * days_per_bar
            hold_rate = hold_bars / total_bars
            std_hold_bars = np.nanstd(trade_duration)
            stability_hold_bars = avg_hold_bars / std_hold_bars if std_hold_bars > 1e-11 else 0.0
            pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
            valid_mask = ~np.isnan(pnl_rate)
            mean_pnl = np.nanmean(pnl_rate)
            std_pnl = np.nanstd(pnl_rate)
            cost_rate = total_cost / (np.nansum(pnl_rate) + total_cost) if mean_pnl > 0 else 1
            is_profit = (pnl_rate > 0) & valid_mask
            is_loss = (pnl_rate <= 0) & valid_mask
            win_count = int(np.sum(is_profit))
            loss_count = int(np.sum(is_loss))
            trade_win_rate = win_count / trades_count
            avg_win = np.mean(pnl_rate[is_profit]) if win_count > 0 else 0.0
            avg_loss = - np.mean(pnl_rate[is_loss]) if loss_count > 0 else 0.0
            profit_factor = avg_win / avg_loss if avg_loss > 1e-11 else 100
            ln_profit_factor = avg_win - avg_loss
            pnl_valid = pnl_rate[valid_mask]
            max_consecutive_wins = max_consecutive(pnl_valid > 0)
            max_consecutive_losses = max_consecutive(pnl_valid < 0)
            period_num = 10
            pnl_chunks = np.array_split(pnl_rate, period_num)
            chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
            chunk_sum = np.array([0 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])
            max_period_sum = np.max(chunk_sum)
            segment_win_rate = np.sum(chunk_means > 0) / period_num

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
            "持仓比率%": float(round(hold_rate * 100, 3)),
            "均持bars": float(round(avg_hold_bars, 3)),
            "交易次数": int(trades_count),
            "均持天数": float(round(avg_hold_days, 3)),
            "max_period_sum": float(round(max_period_sum, 3)),
            "max_period_sum_rate": float(round(100 * max_period_sum / total_return if total_return != 0 else 100, 3)),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "ln盈亏比": float(round(ln_profit_factor, 3)),
            "分段胜率%": float(round(segment_win_rate * 100, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "最大连续盈利次数": int(max_consecutive_wins),
            "最大连续亏损次数": int(max_consecutive_losses),
            "交易成本占比%": float(round(cost_rate * 100, 3)),
        }

        if time_start is None:
            metrics = {"策略名称": strategy_name,
                       "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                       "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                       **metrics}
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}
        return jz_arr, metrics

    def compute_strategy_metrics(pos_arr, datetime_arr, close_arr, open_arr, strategy_name, fees, rf, jz_mode, sub_groups):
        if jz_mode in ["d", "f"]:
            basic_metrics = basic_metricsv3
        elif jz_mode == "b":
            basic_metrics = basic_metrics_basis
        else:
            raise ValueError(f"Invalid jz_mode: {jz_mode}")
        jz_arr, all_metrics = basic_metrics(pos_arr, close_arr, open_arr, datetime_arr, strategy_name, fees, rf, jz_mode)
        if not all_metrics:
            return jz_arr, all_metrics
        for time_start, indices in sub_groups:
            _, sub_metrics = basic_metrics(pos_arr[indices], close_arr[indices], open_arr[indices], datetime_arr[indices], strategy_name, fees, rf, jz_mode, time_start)
            if sub_metrics:
                all_metrics.update(sub_metrics)
        return jz_arr, all_metrics

    def evaluate_single_strategy(decoded_params, datetime_arr, open_arr, high_arr, low_arr, close_arr, precomputed_data, backtest_config, sub_groups, return_jz=False, including_factor=False):
        strategy_name = decoded_params["StrategyName"]
        direction_long = decoded_params["DirectionLong"]
        entry_filter_combined = [precomputed_data[0][name] for name in decoded_params["EntryFilters"]]
        entry_signal_combined = [precomputed_data[1][name] for name in decoded_params["EntrySignals"]]
        exit_signal_combined = [precomputed_data[2][name] for name in decoded_params["ExitSignals"]]
        exit_positions_combined = decoded_params["ExitPositions"]
        signal_arr, all_exit_result = generate_signal_array(
            open_arr, high_arr, low_arr, close_arr, entry_filter_combined, entry_signal_combined,
            exit_signal_combined, exit_positions_combined, [len(decoded_params["EntryFilters"])],
            direction_long, including_factor
        )
        pos_arr = np.concatenate(([0], signal_arr[:-1]))
        jz_arr, metrics = compute_strategy_metrics(
            pos_arr, datetime_arr, close_arr, open_arr, strategy_name, backtest_config.get("fees"),
            backtest_config.get("rf"), backtest_config.get("jz_mode"), sub_groups
        )
        if return_jz:
            jz_arr_out = np.ones(len(datetime_arr)) if not metrics else jz_arr
            return metrics, signal_arr, jz_arr_out, all_exit_result
        return metrics

    def compute_subperiod_groups(datetime_arr, resample_rule='1MS'):
        ts = pd.Series(np.arange(len(datetime_arr)), index=pd.DatetimeIndex(datetime_arr))
        sub_groups = []
        if resample_rule:
            for time_start, group in ts.resample(resample_rule, closed="left", label="left"):
                if len(group) > 0:
                    sub_groups.append((time_start, group.values.astype(np.intp)))
        return sub_groups[-3:]


    # ==================== 主程序 Worker 全局上下文 ====================
    _worker_context = {}


    def _init_worker(ctx_dict):
        global _worker_context
        _worker_context = ctx_dict


    def _run_single_strategy_task(single_stg_params):
        strategy_name = single_stg_params.get("StrategyName", "")
        try:
            metrics, signal_arr, jz_arr, exit_result = evaluate_single_strategy(
                decoded_params=single_stg_params,
                datetime_arr=_worker_context["datetime_arr"],
                open_arr=_worker_context["open_arr"],
                high_arr=_worker_context["high_arr"],
                low_arr=_worker_context["low_arr"],
                close_arr=_worker_context["close_arr"],
                precomputed_data=_worker_context["precomputed_data"],
                backtest_config=_worker_context["backtest_config"],
                sub_groups=_worker_context["sub_groups"],
                return_jz=True, including_factor=True
            )
            return strategy_name, metrics, signal_arr, jz_arr, exit_result, ""
        except Exception:
            return strategy_name, None, None, None, None, traceback.format_exc()



    # ==================== 修改后的：过滤信号多窗口评估函数 (内层开多进程 + tqdm进度条) ====================
    def evaluate_single_signal_multi_periods(signal_name, signal_id_list, direction, signal_type):
        from tqdm import tqdm  # 确保在这里引入了 tqdm

        market_df_full = _worker_context["market_df_full"]
        window_periods = _worker_context["window_periods"]
        resample_rule = _worker_context["resample_rule"]
        backtest_config = _worker_context["backtest_config"]
        constraint_config = _worker_context["constraint_config"]
        score_config = _worker_context["score_config"]
        cluster_config = _worker_context["cluster_config"]
        entry_filters = _worker_context["entry_filters"]
        entry_signals = _worker_context["entry_signals"]
        exit_signals = _worker_context["exit_signals"]
        exit_positions = _worker_context["exit_positions"]
        MP_WORKERS = _worker_context.get("MP_WORKERS", 1)

        dt_arr = market_df_full["datetime"].values
        open_arr = market_df_full["open"].values
        high_arr = market_df_full["high"].values
        low_arr = market_df_full["low"].values
        close_arr = market_df_full["close"].values

        decoded_params = []
        if signal_type == "filters":
            for signal_id in signal_id_list:
                decoded_params.append({"EntryFilters": [signal_id] + entry_filters, "EntrySignals": entry_signals,
                                       "ExitSignals": exit_signals, "ExitPositions": exit_positions, "Direction": direction})
        else:
            _entry_filters = []
            for func_name in entry_filters:
                if func_name in all_params_entry_filters.keys():
                    _entry_filters.extend(generate_signal_ids(func_name, all_params_entry_filters[func_name]))
                else:
                    _entry_filters.append(func_name)

            _exit_positions = []
            for func_name in exit_positions:
                if func_name in all_params_exit_positions.keys():
                    _exit_positions.extend(generate_signal_ids(func_name, all_params_exit_positions[func_name]))
                else:
                    _exit_positions.append(func_name)

            for signal_id in signal_id_list:
                for entry_filter_id in _entry_filters:
                    for exit_position_id in _exit_positions:
                        decoded_params.append({"EntryFilters": [entry_filter_id],
                                               "EntrySignals": [signal_id] + entry_signals,
                                               "ExitSignals": exit_signals,
                                               "ExitPositions": [exit_position_id],
                                               "Direction": direction})


        logger.info(' 遍历准备...完成')
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        logger.info(f' 开始预计算信号数据-{MP_WORKERS}')
        precomputed_full, _ = prepare_precomputed_data(
            market_df_full=market_df_full,
            signals_to_precompute=signals_to_precompute,
            num_workers=MP_WORKERS
        )
        logger.info(f' 预计算-完成！-{MP_WORKERS}')
        signal_window_metrics = []

        for window_label, window_indices in window_periods.items():
            if window_indices is None or len(window_indices) == 0:
                continue
            _datetime_arr = dt_arr[window_indices]
            _open_arr = open_arr[window_indices]
            _high_arr = high_arr[window_indices]
            _low_arr = low_arr[window_indices]
            _close_arr = close_arr[window_indices]
            precomputed_data = filter_to_period(precomputed_full, window_indices)
            sub_groups = compute_subperiod_groups(
                datetime_arr=_datetime_arr,
                resample_rule=resample_rule,
            )
            _col_clusters = []
            for col in cluster_config.get("col_clusters"):
                if "resample" in col:
                    c = col.split("+")[-1]
                    _col_clusters.extend([f"{i[0]:%Y-%m-%d}+{c}" for i in sub_groups])
                else:
                    _col_clusters.append(col)

            window_eval_metrics = []

            # 准备子进程的上下文
            inner_ctx = {
                "_datetime_arr": _datetime_arr,
                "_open_arr": _open_arr,
                "_high_arr": _high_arr,
                "_low_arr": _low_arr,
                "_close_arr": _close_arr,
                "precomputed_data": precomputed_data,
                "backtest_config": backtest_config,
                "sub_groups": sub_groups,
            }

            # 核心修改：在这里开内层多进程，并加上进度条
            MP_WORKERS0 = int(MP_WORKERS*0.95)
            if MP_WORKERS0 > 1 and len(all_stg_params) > 1000:
                logger.info(f"Using {MP_WORKERS0} processes to evaluate {len(all_stg_params)} strategies...")
                from multiprocessing import Pool
                with Pool(processes=MP_WORKERS0, initializer=_init_inner_worker, initargs=(inner_ctx,)) as pool:
                    # 使用 tqdm 包裹 imap_unordered，这里能看到精准的进度
                    desc_str = f"{signal_name} [{window_label}]"
                    for metrics in tqdm(pool.imap_unordered(_inner_eval_worker, all_stg_params),
                                        total=len(all_stg_params),
                                        desc=desc_str,
                                        leave=False):  # leave=False 跑完后清除进度条，防止刷屏
                        if metrics:
                            window_eval_metrics.append(metrics)
            else:
                logger.info(f"Using 1 process to evaluate {len(all_stg_params)} strategies...")
                # 单进程
                _init_inner_worker(inner_ctx)
                for single_stg_params in all_stg_params:
                    metrics = _inner_eval_worker(single_stg_params)
                    if metrics:
                        window_eval_metrics.append(metrics)

            if len(window_eval_metrics) == 0:
                continue
            print(pd.DataFrame(window_eval_metrics).sort_values(by='累计收益率%', ascending=1).tail())
            # 往结果里补全策略信息
            valid_metrics = []
            for i, m in enumerate(window_eval_metrics):
                signal_id = all_stg_params[i].get("EntryFilters")[0] if signal_type == "filters" else all_stg_params[i].get("EntrySignals")[0]
                m["signal_id"] = signal_id
                m["signal_func"] = signal_name
                signal_param = signal_id.split("^")[1:]
                for idx, value in enumerate(signal_param):
                    m[f"param_{idx}"] = value
                m['window_label'] = window_label
                m['direction'] = direction
                valid_metrics.append(m)

            window_eval_metrics = pd.DataFrame(valid_metrics)
            metrics_df = evaluate_signals(window_eval_metrics, constraint_config, score_config)
            if metrics_df.empty:
                continue

            group_best = find_cluster_structure(
                metrics_df=metrics_df,
                n_clusters=cluster_config.get('n_clusters'),
                max_clusters=cluster_config.get('max_clusters'),
                n_per_cluster=cluster_config.get('n_per_cluster'),
                col_clusters=_col_clusters,
                is_plot=False
            )
            if group_best.empty:
                continue
            # print(group_best)
            signal_window_metrics.append(group_best)
        return signal_window_metrics

    # ==================== 辅助函数 ====================
    from sklearn.cluster import KMeans



    def winsorize(data, qrange=(0.01, 0.99)):
        data = np.asarray(data)
        data_clean = np.where(np.isinf(data), np.nan, data)
        lower = np.nanpercentile(data_clean, qrange[0] * 100, axis=0)
        upper = np.nanpercentile(data_clean, qrange[1] * 100, axis=0)
        return np.clip(data, lower, upper)


    def standardize(data):
        data = np.asarray(data)
        mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0)
        if isinstance(std, np.ndarray):
            std = np.where(std < 1e-12, 1, std)
        elif std < 1e-12:
            std = 1
        return (data - mean) / std


    def evaluate_signals(results_df, constraint_config, score_config):
        cond_list = [pd.Series([True] * len(results_df), index=results_df.index, name=0)]
        for obj_config in constraint_config:
            column_name = obj_config['name']
            column_threshold = obj_config["threshold"]
            column_direction = obj_config["direction"]
            if column_direction == -1:
                cond_series = results_df[column_name] <= column_threshold
            elif column_direction == 1:
                cond_series = results_df[column_name] >= column_threshold
            else:
                raise ValueError("direction 必须为 1 或 -1")
            cond_list.append(cond_series)
        filter_cond = pd.DataFrame(cond_list).all(axis=0)
        _results_df = results_df[filter_cond].reset_index(drop=True)
        if _results_df.empty:
            return _results_df
        rank_list = [pd.Series([0] * len(_results_df), index=_results_df.index, name=0)]
        for column_name, column_weight in score_config.items():
            if column_name.endswith("交易次数"):
                ori_series = np.sqrt(_results_df[column_name])
            else:
                ori_series = _results_df[column_name]
            rank_values = standardize(winsorize(ori_series.values, qrange=(0.001, 0.999)))
            rank_series = pd.Series(rank_values, index=ori_series.index, name=ori_series.name) * column_weight
            rank_list.append(rank_series)
        _results_df['score'] = pd.DataFrame(rank_list).sum(axis=0)
        return _results_df


    def find_cluster_structure(metrics_df, n_clusters, max_clusters, n_per_cluster, col_clusters, is_plot=False):
        _metrics_df = metrics_df.copy()
        _df = _metrics_df[col_clusters]
        _col_clusters = _df.columns[np.all(np.isfinite(_df), axis=0)]
        _df = _metrics_df[_col_clusters]
        _n_clusters = min(len(np.unique(_df, axis=0)), n_clusters)
        scaled_features = standardize(_df.values)
        kmeans = KMeans(n_clusters=_n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_features)
        _metrics_df['cluster'] = clusters
        clusters_list = (_metrics_df.groupby('cluster')['score'].mean().nlargest(max_clusters).index.tolist())
        results_df = (_metrics_df[_metrics_df['cluster'].isin(clusters_list)].sort_values(['score'], ascending=False).groupby('cluster').head(n_per_cluster))
        return results_df


    # ==================== 主流程函数 ====================
    def run_main_evaluate_signals(filter_config):
        SAVE_DIR = filter_config["save_dir"]
        MP_NUM_WORKERS = filter_config["mp_num_workers"]
        CODE_IDS = filter_config["code_ids"]
        FREQUENCYS = filter_config["frequencys"]
        SIGNAL_TYPE = filter_config["signal_type"]
        ENTRY_FILTERS = filter_config["entry_filters"]
        ENTRY_SIGNALS = filter_config["entry_signals"]
        EXIT_SIGNALS = filter_config["exit_signals"]
        EXIT_POSITIONS = filter_config["exit_positions"]
        TEST_START = filter_config["test_start"]
        TEST_END = filter_config["test_end"]
        BUFFER_DAYS = filter_config["buffer_days"]
        BACKTEST_CONFIG = filter_config["backtest_config"]
        SCORE_CONFIG = filter_config["score_config"]
        CLUSTER_CONFIG = filter_config["cluster_config"]

        TEST_SIGNALS = {
            _d: {k : [inv0+"+"+i for i in generate_signal_ids(k, v) for inv0 in  ["1h","2h"] ] for k, v in _srcs.items()}
            for _d, _srcs in filter_config["test_signals"].items()
        }

        # exit()

        for FREQUENCY in FREQUENCYS:
            freq_config = filter_config["frequency_configs"].get(FREQUENCY)
            if not freq_config:
                continue
            ROLL_MONTHS = freq_config["roll_months"]
            STEP_MONTHS = freq_config["step_months"]
            TIME_LIST = freq_config["time_list"][-1:]
            RESAMPLE_RULE = freq_config["resample_rule"]
            CONSTRAINT_CONFIG = freq_config["constraint_config"]

            WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{ROLL_MONTHS}_{STEP_MONTHS}"
            OUTPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_results"
            os.makedirs(OUTPUT_DIR, exist_ok=True)

            def generate_backtest_windows(start, end, roll_months, step_months, time_list=None):
                start_ts = pd.Timestamp(start)
                end_ts = pd.Timestamp(end)
                if time_list:
                    return [(pd.Timestamp(i), pd.Timestamp(j)) for i, j in time_list]
                windows = []
                current = start_ts
                while current < end_ts:
                    window_end = current + pd.DateOffset(months=roll_months)
                    if window_end > end_ts: break
                    windows.append((current, window_end))
                    current = current + pd.DateOffset(months=step_months)
                return windows

            backtest_windows = generate_backtest_windows(TEST_START, TEST_END, ROLL_MONTHS, STEP_MONTHS, TIME_LIST)

            for i_code, code_id in enumerate(CODE_IDS):
                market_path = get_market_data_path(code_id, FREQUENCY)
                market_df_full = load_market_data(TEST_START, TEST_END, market_path, BUFFER_DAYS)
                dt_arr = market_df_full["datetime"].values

                window_periods = {}
                for window_start, window_end in backtest_windows:
                    window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"
                    window_indices = np.where((dt_arr >= np.datetime64(window_start)) & (dt_arr < np.datetime64(window_end)))[0]
                    if len(window_indices) > 0:
                        window_periods[window_label] = window_indices

                all_signal_window_metrics = []
                tasks = []
                for direction, test_signals_dict in TEST_SIGNALS.items():
                    for signal_name, signal_id_list in test_signals_dict.items():
                        tasks.append((signal_name, signal_id_list, direction, SIGNAL_TYPE))

                logger.info(f"品种: {code_id} {FREQUENCY} — 共 {len(tasks)} 个信号种类待评估")

                current_ctx = {
                    "market_df_full": market_df_full,
                    "window_periods": window_periods,
                    "resample_rule": RESAMPLE_RULE,
                    "backtest_config": BACKTEST_CONFIG,
                    "constraint_config": CONSTRAINT_CONFIG,
                    "score_config": SCORE_CONFIG,
                    "cluster_config": CLUSTER_CONFIG,
                    "entry_filters": ENTRY_FILTERS,
                    "entry_signals": ENTRY_SIGNALS,
                    "exit_signals": EXIT_SIGNALS,
                    "exit_positions": EXIT_POSITIONS,
                    "MP_WORKERS": MP_NUM_WORKERS,  # 把工人数传进去，给内层使用
                }

                # 外层不需要开 Pool，也不需要 tqdm，直接串行遍历，把多进程任务交给内层
                _init_worker(current_ctx)
                all_window_path = os.path.join(OUTPUT_DIR, f"{code_id}_{FREQUENCY}_{SIGNAL_TYPE}_{WINDOWS_LABEL}_全量滚动窗口筛选结果.csv")
                for idx, task in enumerate(tasks):
                    signal_name = task[0]
                    direction = task[2]
                    logger.info(f"{code_id}-[{idx + 1}/{len(tasks)}] 开始评估信号: {signal_name} | 方向: {direction}")

                    result_list = evaluate_single_signal_multi_periods(*task)
                    if len(result_list) == 0:
                        logger.warning(f"品种: {code_id} {FREQUENCY} — {signal_name} 无任何结果，跳过保存")
                        continue
                    all_best_df = pd.concat(result_list, join='outer', ignore_index=True)
                    all_best_df.to_csv(all_window_path, header=True if not os.path.exists(all_window_path) else False, index=False, encoding='utf-8-sig', mode='a')
                    logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  全量滚动窗口筛选结果已保存: {all_window_path}")

                if os.path.exists(all_window_path):
                    df = pd.read_csv(all_window_path)
                    df = df[df['direction'] != 'direction']
                    df = df.sort_values(by=['direction', 'calmar比率'], ascending=True)
                    df.to_csv(all_window_path, header=True if not os.path.exists(all_window_path) else False, index=False, encoding='utf-8-sig', mode='a')

                logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  全量滚动窗口筛选结果已保存: {all_window_path}")


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    from tqdm import tqdm

    test_signals = {
        "long": {
            **MOM_direct_long

        },
        "short": {
            # **right_bzh_short,
            **MOM_direct_short,
            # **right_2madiff_short,
            # **{k:v for k,v in right_direct_short.items() if  "MACD_J0" in k},

        },
    }
    code_ids = ["GCmain","CLmain", "SImain",  "HGmain", "NQmain", "ZSmain", "ZMmain", "ZLmain", "ZWmain"][:1]#"ESmain",
    save_dir = r"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-filter-NEW"
    os.makedirs(save_dir, exist_ok=True)

    filter_config = {
        "save_dir": save_dir,
        "mp_num_workers": 15,
        "code_ids": code_ids,
        "frequencys": ["15min", "5min", "30min", "60min"][:1],
        "signal_type": "filters",
        "entry_filters": [],
        "entry_signals": ["is_true_signal"],
        "exit_signals": ["is_false_signal"],
        "exit_positions": [],
        "test_signals": test_signals,
        "test_start": datetime(2026, 7, 1), "test_end": datetime(2026, 10, 30), "buffer_days": 10,
        "frequency_configs": {
            "15min": {"roll_months": 4, "step_months": 1,
                      "time_list": [("2026-07-01", "2026-10-30")],
                      "resample_rule": "1MS",
                "per_trade_times": 4,
                "constraint_config": [
                    {"name": "calmar比率", "threshold": 1, "direction": 1},
                    {"name": "最大回撤%", "threshold": 15, "direction": -1},
                    {"name": "交易次数", "threshold": 20, "direction": 1},
                    {"name": "交易成本占比%", "threshold": 40, "direction": -1},
                ]
            },
        },
        "backtest_config": {"fees": 0.0005, "rf": 0.00, "jz_mode": "d"},
        "score_config": {"sortino比率": 1 / 6,
                         "calmar比率": 1 / 6,
                         "分段胜率%": 1 / 3,
                         "最大回撤修复天数": -1 / 3},
        "cluster_config": {"n_clusters": 7, "max_clusters": 7, "n_per_cluster": 2,
                           "col_clusters": ["交易次数", "均持天数", "交易胜率%", "ln盈亏比", "分段胜率%", "bar胜率%", "最大连续盈利次数", "最大连续亏损次数"]},
        "upper_warning": 10000, "lower_warning": 300,
    }

    if 1:

        run_main_evaluate_signals(filter_config)
        exit()


    from 因子工程.bak.run_single_stg_v2 import *

    all_params_entry_filters = {}
    all_params_exit_signals = {}

    backtest_config = {
        "fees": 0.0005,  # 单边交易成本
        "rf": 0.00,  # 无风险利率
        "start_date": '2026-01-01',
        "end_date": '2026-10-30',
        "jz_mode": "d",
    }

    stg_path_dir = rf"{save_dir}\15min"
    raw_path = rf"{stg_path_dir}\entries_results"
    os.makedirs(raw_path, exist_ok=True)
    save_path = rf"{stg_path_dir}\results"
    os.makedirs(save_path, exist_ok=True)
    save_pool_path = rf"{stg_path_dir}\results_new_pool"
    os.makedirs(save_pool_path, exist_ok=True)


    if 1:
        for code_id in code_ids:
            try:
                stg_path = rf"{raw_path}\{code_id}_15min_entries_20260701_20261030_4_1_全量滚动窗口筛选结果.csv"
                stg_path0 = rf"{save_path}\{code_id}_res_metrics.csv"
                if not os.path.exists(stg_path):
                    continue

                market_df_path = get_market_data_path(code_id=code_id, frequency='15min')
                market_df_full = pd.read_csv(market_df_path)
                all_filter_list = []
                for k, cfg00 in {**demo_mom_short, **demo_mom_long, **demo_trend, **demo_std, **demo_vol}.items():
                    all_filter_list.extend(generate_signal_ids(k, cfg00))

                all_signal_window_metrics = with_f_single_stg_run(
                    stg_path=stg_path,
                    filer_list=all_filter_list,
                    market_df_full=market_df_full,
                    backtest_config=backtest_config,
                    MP_NUM_WORKERS=20  # 你原来设置的20
                )

                df_metrics = pd.DataFrame(all_signal_window_metrics)
                if not df_metrics.empty:
                    df_metrics = df_metrics[(df_metrics['累计收益率%'] > 5) & (df_metrics['calmar比率'] > 1.5) & (df_metrics['sharpe比率'] > 1.25)& (df_metrics['max_period_sum_rate']  <65)]
                    print(df_metrics.tail())
                    df_metrics.to_csv(stg_path0, index=False)
            except Exception as e:
                print(traceback.format_exc())
                print(f"Failed on {code_id}")

    if 1:
        NS = 3
        for code_id in code_ids:
            all_df_list = []
            stg_path = rf'{save_path}\{code_id}_res_metrics.csv'
            stg_path0 = rf'{save_pool_path}\{code_id}_res_metrics_filter.csv'
            try:
                if not os.path.exists(stg_path):
                    print(code_id, stg_path, '文件不存在！')
                    continue
                df = pd.read_csv(stg_path)

                df['策略名称'] = df['策略名称'].fillna('')
                df = df[df['策略名称'] != ""].copy()
                df['no_trade'] = df['策略名称'].apply(lambda x: True if (("higher" in str(x).split("&")[0]) & ("short" in str(x).split("&")[-1])) |
                                                                        (("lower" in str(x).split("&")[0]) & ("long" in str(x).split("&")[-1])) else False)

                df = df[(df['no_trade'] == False)].copy()
                # print(df[(df['no_trade']==True)&(df['策略名称'].str.startswith('mom'))].describe())
                # exit()
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_dif_higher_threshold','mom_tsi_dif_higher_threshold') if str(x).startswith('tsi_dif_higher_threshold') else x)
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_ma_higher_threshold','mom_tsi_ma_higher_threshold') if str(x).startswith('tsi_ma_higher_threshold') else x)
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_hist_higher_threshold','mom_tsi_hist_higher_threshold') if str(x).startswith('tsi_hist_higher_threshold') else x)

                df["策略名称_raw"] = df['策略名称'].copy()
                df["策略名称"] = df['策略名称_raw'].apply(lambda x: "&".join(x.split("&")[:-1]) if x.endswith('long') | x.endswith('short') else x)
                df['direction'] = df['策略名称_raw'].apply(lambda x: x.split("&")[-1]) if "direction" not in df.columns else df['direction']
                df['s_name'] = df['策略名称_raw'].apply(lambda x: (x.split("&")[1]).split("^")[0]) if "s_name" not in df.columns else df['s_name']

                df['f_name'] = df['策略名称_raw'].apply(lambda x: x.split("&")[0]) if "f_name" not in df.columns else df['f_name']
                df['f_func_name'] = df['f_name'].apply(lambda x: x.split("^")[0]) if "f_name_period" not in df.columns else df['f_name_period']
                df['f_name_period'] = df['f_name'].apply(lambda x: x.split("^")[1]) if "f_name_period" not in df.columns else df['f_name_period']
                df['f_name_style'] = df['f_name'].apply(lambda x: x.split("^")[-1]) if "f_name_style" not in df.columns else df['f_name_style']

                # df = df[df['累计收益率%'] > max(8, df['累计收益率%'].quantile(0.6))]
                # df = df[df['sharpe比率'] > max(1.5, df['sharpe比率'].quantile(0.6))]
                df = df[df['max_period_sum_rate'] < min(60, df['max_period_sum_rate'].quantile(0.6))]
                # df = df[df['最大回撤%'] < min(7, df['累计收益率%'].quantile(0.4))]
                # df = df[df['最大回撤持续天数'] < 60]
                # df = df[['策略名称', 'first_bar', 'end_bar', '累计收益率%', '年化收益率%']]

                df = df.sort_values(['累计收益率%', 's_name'], ascending=True)
                for dr, df0 in df.groupby(['direction']):

                    if dr[0] == 'long':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(10, df0['calmar比率'].quantile(0.5))]
                        df0 = df0[df0['交易次数'] > 30]
                        df0 = df0[df0['交易胜率%'] > 45]
                        df0 = df0[df0['最大回撤持续天数'] < max(85, df0['最大回撤持续天数'].quantile(0.6))]
                        df0 = df0[df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))]
                    elif dr[0] == 'short':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(10, df0['calmar比率'].quantile(0.5))]
                        df0 = df0[df0['最大回撤持续天数'] < max(85, df0['最大回撤持续天数'].quantile(0.6))]
                        df0 = df0[df0['交易次数'] > 30]
                        df0 = df0[df0['交易胜率%'] > 45]
                        df0 = df0[df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))]

                    ls_list = []
                    for gg, _df00 in df0.groupby(['f_func_name', 'f_name_style', ]):  # 'f_name_period',
                        df00 = _df00.reset_index(drop=True)
                        df00 = df00.drop_duplicates(['s_name'], keep='last')
                        df00 = df00.tail(NS)
                        ls_list.append(df00)

                    all_df_list.extend(ls_list)

                dfall = pd.concat(all_df_list)
                dfall = dfall.reset_index(drop=True)
                dfall['symbol'] = code_id

                dfall.to_csv(stg_path0)
                for gg, df0 in dfall.groupby(['direction']):
                    print(code_id, gg)
                    print(df0.describe())
                print(stg_path0,"done!")
            except Exception as e:
                print(traceback.format_exc())
                print(stg_path)
                print(code_id)
                # input()