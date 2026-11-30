from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from loguru import logger
from functools import reduce, partial
from multiprocessing import Pool
from tqdm import tqdm

# ==================== 强制底层库单线程，防止多进程死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# from factor_pool_channel import *
# from factor_pool_channel_pro import *
from factor_pool_channel_V2 import *
from nick_filter_pool import *  # demo_mom_short,demo_mom_long,expand_params,demo_trend,demo_std,demo_vol

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")  # INFO, DEBUG

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


# ==================== 函数式管道辅助函数 ====================
def pipeline(data, *funcs):
    return reduce(lambda acc, f: f(acc), funcs, data)


def compose(*funcs):
    def composed(data):
        return pipeline(data, *funcs)

    return composed


def curry(func, *args):
    if len(args) >= func.__code__.co_argcount:
        return func(*args)
    return partial(func, *args)


def merge_configs(*config_dicts):
    result = {}
    for config_dict in config_dicts:
        result.update(config_dict)
    return result


def save_config_to_json(config_dict, file_path):
    import json
    from datetime import datetime as dt
    def json_serializer(obj):
        if isinstance(obj, dt):
            return obj.isoformat()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        else:
            return str(obj)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False, default=json_serializer)
        logger.info(f"配置已保存到: {file_path}")
        return True
    except Exception as e:
        logger.error(f"保存配置失败: {e}")
        return False


def load_config_from_json(file_path):
    import json
    from datetime import datetime
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        def datetime_converter(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, str) and 'T' in value:
                        try:
                            obj[key] = datetime.fromisoformat(value)
                        except ValueError:
                            pass
            return obj

        return datetime_converter(config)
    except Exception as e:
        logger.error(f"加载配置失败: {e}")
        return None


# ==================== 退出函数 ====================
if True:
    from numba import njit

    all_params_exit_positions = {}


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


    @njit
    def _ts_numba_base_stop_profit(entry_signal_arr, exit_signal_arr, close_arr, upper_band, lower_band, ignore_new_entry):
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True
        current_position = 0
        current_stop_dn = 0.0
        current_stop_up = 0.0
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]
            if current_position != 0:
                current_stop_dn = max(lower_band[i], current_stop_dn)
                current_stop_up = min(upper_band[i], current_stop_up)
                if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
        return exit_signals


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


    def _compute_trailing_stop_bounds_2(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, atr_mult, atr_mult2):
        price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
        price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
        upper_band = price_for_compute_upper + atr_arr * atr_mult
        lower_band = price_for_compute_lower - atr_arr * atr_mult2
        isnan_atr = np.isnan(atr_arr)
        isnan_atr_or_upper = isnan_atr | np.isnan(price_for_compute_upper)
        isnan_atr_or_lower = isnan_atr | np.isnan(price_for_compute_lower)
        upper_band[isnan_atr_or_upper] = np.inf
        lower_band[isnan_atr_or_lower] = -np.inf
        return upper_band, lower_band


    all_params_exit_positions['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}


    def trailing_stop(market_df, N1=34, F2=3.5, B3=True):
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        ub, lb = _compute_trailing_stop_bounds(atr_arr, close_arr, close_arr, close_arr, F2, F2)
        exit_signals = _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, ub, lb, B3)
        return {"price^signal_bool": exit_signals, "price^upper_band": ub, "price^lower_band": lb}


    all_params_exit_positions = {}
    all_params_exit_positions['trailing_stop_profit'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.6, 0.5]], 'F3': ["arange", [4.0, 4.1, 0.5]]}


    def trailing_stop_profit(market_df, N1=34, F2=3.5, F3=3.5):
        high_arr = market_df['high'].values
        low_arr = market_df['low'].values
        close_arr = market_df['close'].values
        entry_signal_arr = market_df['entry_signal'].values
        exit_signal_arr = market_df['exit_signal'].values
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        up, dn = _compute_trailing_stop_bounds_2(atr_arr, close_arr, close_arr, close_arr, F2, F3)
        exit_signals = _ts_numba_base_stop_profit(entry_signal_arr, exit_signal_arr, close_arr, up, dn, True)
        return {"price^signal_bool": exit_signals, "price^upper_band": up, "price^lower_band": dn}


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
    def trailing_stop_profit_pro(market_df, N1=34, F2=3.5, F3=3.5):
        def _compute_atr_bounds(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, up_mult, dn_mult):
            price_for_compute_upper = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
            price_for_compute_lower = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
            upper_band = price_for_compute_upper + atr_arr * up_mult
            lower_band = price_for_compute_lower - atr_arr * dn_mult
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
        up, dn = _compute_atr_bounds(atr_arr, close_arr, close_arr, close_arr, F2, F3)
        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_pro(entry_signal_arr, exit_signal_arr, atr_con_arr, close_arr, up, dn, True)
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
                    if high_arr[i] > current_stop_up or TRIGGER_CON:
                        TRIGGER_CON = 1
                        current_stop_dn = max(con_arr[i], current_stop_dn)

                    if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0


                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if low_arr[i]<current_stop_dn or TRIGGER_CON :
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

    all_params_exit_positions['trailing_stop_profit_plus'] = {'N1': ["arange", [70 ,101, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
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
        atr_con_arr = talib.SAR(high_arr,low_arr, 0.02,0.3)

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
            high_arr=high_arr,
            low_arr=low_arr,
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
                                                    high_arr=high_arr,
                                                    low_arr=low_arr,
                                                    upper_band=up,
                                                    lower_band=dn,
                                                    ignore_new_entry=True
                                                )

        return {"price^signal_bool": exit_signals, "price^stop_up": stop_up_arr, "price^stop_dn": stop_dn_arr}

# ==================== 策略回测 ====================
if True:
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

        logger.info(market_df.head(3))
        logger.info(market_df.tail(3))
        return market_df


    # ==================== Layer 1: 参数解析与编解码 ====================
    if True:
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

    # ==================== Layer 2: 信号预计算 ====================
    if True:
        def precompute_all_signals(market_df: pd.DataFrame, signal_names: Set[str], signal_type: str, including_factor: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
            all_pre = {}
            all_pre_plus = {}
            for signal_name in signal_names:
                func_name, *func_params = split_signal_name(signal_name)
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
                all_pre[signal_name] = results["price^signal_bool"]
                all_pre_plus[signal_name] = results if including_factor else {}
            return all_pre, all_pre_plus


        def prepare_precomputed_data(market_df_full: pd.DataFrame, signals_to_precompute: Dict[str, Set[str]], including_factor: bool = False) -> Tuple[
            List[Dict[str, np.ndarray]], List[Dict[str, Dict[str, Any]]]]:
            logger.debug("正在预计算所有信号...")
            filter_all_pre, filter_all_pre_plus = precompute_all_signals(market_df_full, signals_to_precompute["filters"], "filters", including_factor)
            entry_all_pre, entry_all_pre_plus = precompute_all_signals(market_df_full, signals_to_precompute["entries"], "entries", including_factor)
            exit_all_pre, exit_all_pre_plus = precompute_all_signals(market_df_full, signals_to_precompute["exits"], "exits", including_factor)
            precomputed_full = [filter_all_pre, entry_all_pre, exit_all_pre]
            precomputed_full_plus = [filter_all_pre_plus, entry_all_pre_plus, exit_all_pre_plus, {}]
            return precomputed_full, precomputed_full_plus


        def filter_to_period(precomputed_full: List[Dict[str, np.ndarray]], period_cond: np.ndarray) -> List[Dict[str, np.ndarray]]:
            return [{signal_name: signal_arr[period_cond] for signal_name, signal_arr in sub_dict.items()} for sub_dict in precomputed_full]

    # ==================== Layer 3: 回测评估 ====================
    if True:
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
            if np.all(exit_signal):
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
            elif len_exit_pos == 0:
                exit_position = np.zeros_like(entry_arr, dtype=bool)
            else:
                raise ValueError(f"基于持仓出场信号个数不允许大于 1 个, {exit_positions_combined}")

            exit_arr = exit_position | exit_signal

            signal_arr = np.full_like(entry_arr, fill_value=np.nan, dtype=np.float64)
            signal_arr[entry_arr] = 1 if direction_long else -1
            signal_arr[exit_arr] = 0
            signal_arr = ffill_numpy(signal_arr)
            signal_arr = np.nan_to_num(signal_arr, nan=0.0)

            return signal_arr, all_exit_result


        def max_consecutive(cond):
            if not np.any(cond):
                return 0
            padded = np.concatenate(([False], cond, [False]))
            diff = np.diff(padded.astype(int))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            lengths = ends - starts
            return int(lengths.max()) if len(lengths) > 0 else 0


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
                open_arr=open_arr, high_arr=high_arr, low_arr=low_arr, close_arr=close_arr,
                entry_filter_combined=entry_filter_combined, entry_signal_combined=entry_signal_combined,
                exit_signal_combined=exit_signal_combined, exit_positions_combined=exit_positions_combined,
                entry_filter_vote_size=[len(decoded_params["EntryFilters"])], direction_long=direction_long,
                including_factor=including_factor
            )

            pos_arr = np.concatenate(([0], signal_arr[:-1]))

            jz_arr, metrics = compute_strategy_metrics(
                pos_arr=pos_arr, datetime_arr=datetime_arr, close_arr=close_arr, open_arr=open_arr,
                strategy_name=strategy_name, fees=backtest_config.get("fees"), rf=backtest_config.get("rf"),
                jz_mode=backtest_config.get("jz_mode"), sub_groups=sub_groups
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

    # ==================== 多进程 Worker 全局上下文 ====================
    _worker_context: Dict[str, Any] = {}


    def _init_worker(precomputed_data, datetime_arr, open_arr, high_arr, low_arr, close_arr, backtest_config, sub_groups):
        _worker_context["precomputed_data"] = precomputed_data
        _worker_context["datetime_arr"] = datetime_arr
        _worker_context["open_arr"] = open_arr
        _worker_context["high_arr"] = high_arr
        _worker_context["low_arr"] = low_arr
        _worker_context["close_arr"] = close_arr
        _worker_context["backtest_config"] = backtest_config
        _worker_context["sub_groups"] = sub_groups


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
                return_jz=True,
                including_factor=True
            )
            return strategy_name, metrics, signal_arr, jz_arr, exit_result, ""
        except Exception:
            return strategy_name, None, None, None, None, traceback.format_exc()


    def with_f_single_stg_run(stg_path, filer_list, market_df_full, backtest_config, MP_NUM_WORKERS=10):
        market_df_full["candle_begin_time"] = pd.to_datetime(market_df_full["candle_begin_time"], utc=True)
        market_df_full = market_df_full.sort_values(by="candle_begin_time")
        market_df_full = market_df_full[market_df_full['candle_begin_time'] >= backtest_config['start_date']]
        market_df_full = market_df_full[market_df_full['candle_begin_time'] <= backtest_config['end_date']]
        market_df_full = market_df_full.reset_index(drop=True)

        dt_arr = market_df_full["candle_begin_time"].values
        open_arr = market_df_full["open"].values
        high_arr = market_df_full["high"].values
        low_arr = market_df_full["low"].values
        close_arr = market_df_full["close"].values

        decoded_params = []
        df_stg = pd.read_csv(stg_path)
        con = (df_stg['累计收益率%'] >= 5) & (df_stg['最大回撤%'] <= 11) & (df_stg['calmar比率'] >= 1)
        df_stg00 = df_stg[con]
        all_df_list = []
        Nss = 30
        for dr in ['long', 'short']:
            df_stg = df_stg00[df_stg00['direction'] == dr]
            for col0 in ['累计收益率%', 'calmar比率', 'sortino比率', '最大连续亏损次数', '持仓稳定性', '最大连续盈利次数', "交易胜率%", '分段胜率%', 'bar胜率%', '盈亏比']:
                df_stg0 = df_stg.drop_duplicates(subset=[col0], keep='last')
                df_stg1 = df_stg0[df_stg0[col0] > df_stg0[col0].quantile(0.6)]
                df_stg2 = df_stg0[df_stg0[col0] < df_stg0[col0].quantile(0.4)]
                all_df_list.append(df_stg1.sort_values(by=col0, ascending=True).tail(Nss))
                all_df_list.append(df_stg2.sort_values(by=col0, ascending=True).tail(Nss))
            for col0 in ['最大回撤%', '日波动率%', '最大连续亏损次数']:
                df_stg0 = df_stg.drop_duplicates(subset=[col0], keep='last')
                df_stg1 = df_stg0[df_stg0[col0] > df_stg0[col0].quantile(0.6)]
                df_stg2 = df_stg0[df_stg0[col0] < df_stg0[col0].quantile(0.4)]
                all_df_list.append(df_stg1.sort_values(by=col0, ascending=False).tail(Nss))
                all_df_list.append(df_stg2.sort_values(by=col0, ascending=False).tail(Nss))

        df_stg = pd.concat(all_df_list).drop_duplicates(subset=['策略名称'], keep='last')
        print(f"待筛选策略数量: {df_stg.shape[0]}")


        mask = (
                (df_stg['最大回撤%'] < 8) &
                (df_stg['累计收益率%'] > 6) &
                (df_stg['calmar比率'] > 1.5) &
                (df_stg['累计收益率%'] > df_stg['累计收益率%'].quantile(0.4)) &
                (df_stg['calmar比率'] < df_stg['calmar比率'].quantile(0.7))
        )
        filtered_df = df_stg[mask]

        # 3. 向量化拆分策略名称（极其重要，比 apply 还快）

        split_cols = filtered_df['策略名称'].str.split('&', n=4, expand=True)
        s_col = split_cols[1]
        e1_col = split_cols[2]
        e2_col = split_cols[3]
        d_col = split_cols[4]

        # 4. 使用极速的列表推导 + zip 完成组合拼装
        decoded_params = []
        for f in filer_list:
            # 使用 zip 把 4 列同时迭代，避免 dataframe 的慢速索引
            for s, e1, e2, d in zip(s_col, e1_col, e2_col, d_col):
                decoded_params.append({
                    "EntryFilters": [f],
                    "EntrySignals": [s],
                    "ExitSignals": [e1],
                    "ExitPositions": [e2],
                    "Direction": d
                })
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        precomputed_full, _ = prepare_precomputed_data(market_df_full=market_df_full, signals_to_precompute=signals_to_precompute)
        sub_groups = compute_subperiod_groups(datetime_arr=dt_arr, resample_rule='1MS')

        test_signals_num = len(all_stg_params)
        print(f"实际回测任务数量: {test_signals_num}")

        all_signal_window_metrics = []
        progress_bar = tqdm(total=test_signals_num, desc="回测进度")

        if MP_NUM_WORKERS > 1:
            print('开始多进程优化。')

            # 回调函数不再接收大数组，且用 try 保护，防止进度条报错导致死锁
            def collect_result(result):
                strategy_name, metrics, signal_arr, jz_arr, exit_result, err_str = result
                if err_str:
                    print(f"策略 {strategy_name} 报错: {err_str}")
                elif metrics:
                    all_signal_window_metrics.append(metrics)
                progress_bar.update(1)

            # 关键修改：使用 initializer 注入全局数据，apply_async 只传轻量参数
            with Pool(
                    processes=MP_NUM_WORKERS,
                    initializer=_init_worker,
                    initargs=(precomputed_full, dt_arr, open_arr, high_arr, low_arr, close_arr, backtest_config, sub_groups)
            ) as pool:
                for single_stg_params in all_stg_params:
                    pool.apply_async(_run_single_strategy_task, args=(single_stg_params,), callback=collect_result)
                pool.close()
                pool.join()
        else:
            print('开始单进程优化。')
            for single_stg_params in all_stg_params:
                try:
                    metrics, _, _, _ = evaluate_single_strategy(
                        decoded_params=single_stg_params, datetime_arr=dt_arr, open_arr=open_arr,
                        high_arr=high_arr, low_arr=low_arr, close_arr=close_arr, precomputed_data=precomputed_full,
                        backtest_config=backtest_config, sub_groups=sub_groups, return_jz=True
                    )
                    if metrics: all_signal_window_metrics.append(metrics)
                    progress_bar.update(1)
                except Exception:
                    logger.error(f"存在报错，跳过{traceback.format_exc()}")
                    progress_bar.update(1)

        progress_bar.close()
        return all_signal_window_metrics

if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()  # Windows 下多进程必须

    all_params_entry_filters = {}
    all_params_exit_signals = {}
    code_ids = [ "GCmain", "SImain","CLmain", "HGmain", "ZSmain", "ZMmain", "ZLmain", "ZWmain", "NQmain", "ESmain"][2:3]

    backtest_config = {
        "fees": 0.0005,
        "rf": 0.00,
        "start_date": '2026-01-01',
        "end_date": '2026-10-30',
        "jz_mode": "d",
    }

    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-trailing_stop-NEW\15min"
    raw_path = rf"{stg_path_dir}\entries_results"
    save_path = rf"{stg_path_dir}\results"
    save_pool_path = rf"{stg_path_dir}\results_new_pool"

    os.makedirs(raw_path, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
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
                print(df_metrics.describe())

                if not df_metrics.empty:
                    df_metrics = df_metrics[(df_metrics['累计收益率%'] > 5) & (df_metrics['calmar比率'] > 1.5) & (df_metrics['sharpe比率'] > 1.25)& (df_metrics['max_period_sum_rate']  < 65)]
                    print(df_metrics.describe())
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


                df = df[df['max_period_sum_rate'] < min(60, df['max_period_sum_rate'].quantile(0.6))]

                df = df.sort_values(['累计收益率%', 's_name'], ascending=True)
                for dr, df0 in df.groupby(['direction']):
                    print(code_id,dr,"raw")
                    print(df.describe())
                    if dr[0] == 'long':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(8.0, df0['calmar比率'].quantile(0.4))]
                        df0 = df0[df0['交易次数'] > 30]
                        df0 = df0[df0['交易胜率%'] > 45]
                        df0 = df0[df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))]
                    elif dr[0] == 'short':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(8.0, df0['calmar比率'].quantile(0.4))]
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