from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import talib
from numba import njit

# ============== 综合出场 ==============

all_params_exit = {}
if True:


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

    def _unpack_exit_df(market_df, with_open=False):
        """【B1 取数样板统一】出场函数公共取数: 返回 (high, low, close, entry_signal, exit_signal) 数组;
        with_open=True 时在最前额外返回 open(by_trend 系用次根开盘价记账)。下划线开头不进信号注册表。"""
        cols = tuple(market_df[c].values for c in ('high', 'low', 'close', 'entry_signal', 'exit_signal'))
        if with_open:
            return (market_df['open'].values,) + cols
        return cols

# ============== 移动止损出场 ==============
if True:

    all_params_exit['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}
    @njit
    def _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, upper_band, lower_band, ignore_new_entry):
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        current_position = 0
        current_stop = 0.0
        current_stop_dn_arr = np.array([np.nan] * len_array, dtype=np.float64)
        current_stop_up_arr = np.array([np.nan] * len_array, dtype=np.float64)

        for i in range(len_array):
            current_entry = entry_signal_arr[i]
            current_exit = exit_signal_arr[i]
            current_price = close_arr[i]
            if current_position == 1:
                current_stop = max(lower_band[i], current_stop)
                if current_price <= current_stop or current_exit == -1:
                    current_position = 0
                    exit_signals[i] = True
                current_stop_dn_arr[i] = current_stop

            elif current_position == -1:
                current_stop = min(upper_band[i], current_stop)
                if current_price >= current_stop or current_exit == 1:
                    current_position = 0
                    exit_signals[i] = True
                current_stop_up_arr[i] = current_stop

            if current_entry == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
                current_stop_dn_arr[i] = current_stop

            elif current_entry == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]
                current_stop_up_arr[i] = current_stop

        return exit_signals,current_stop_up_arr,current_stop_dn_arr

    def trailing_stop(market_df, N1=34, F2=3.5, B3=True):
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        # 带构造(内联): close ± ATR×乘数; 原局部 helper 的"自定义锚价钳制"在锚=close时恒为空操作, 已随 multiple_exit_1 删除
        ub = close_arr + atr_arr * F2
        lb = close_arr - atr_arr * F2
        nan_mask = np.isnan(atr_arr)  # ATR warmup: NaN→±inf, 防 numba 崩溃且让 max/min 单调化失效
        ub[nan_mask], lb[nan_mask] = np.inf, -np.inf
        exit_signals,current_stop_up_arr,current_stop_dn_arr = _ts_numba_base(entry_signal_arr, exit_signal_arr, close_arr, ub, lb, B3)
        return {"price^signal_bool": exit_signals,  "price^current_stop_up": current_stop_up_arr, "price^current_stop_dn": current_stop_dn_arr}


    all_params_exit['trailing_stop_profit'] = {'N1': ["arange", [70, 101, 30]], 'F2': ["arange", [3.5, 4.6, 0.5]], 'F3': ["arange", [4.0, 4.1, 0.5]]}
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

        current_stop_dn = np.nan
        current_stop_up = np.nan
        current_stop_dn_arr = np.array([np.nan] * len_array, dtype=np.float64)
        current_stop_up_arr = np.array([np.nan] * len_array, dtype=np.float64)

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
                current_stop_dn_arr[i] = current_stop_dn
                current_stop_up_arr[i] = current_stop_up
            else:
                exit_signals[i] = False
                current_stop_dn = np.nan
                current_stop_up = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
                current_stop_dn_arr[i] = current_stop_dn
                current_stop_up_arr[i] = current_stop_up


        return exit_signals, current_stop_dn_arr, current_stop_up_arr


    def trailing_stop_profit(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # 上轨 atr_mult(止盈侧)
            F3: float = 3.5,  # 下轨 atr_mult(止损侧)
    ) -> np.ndarray:
        """
        计算移动止损出场: close + ATR×F2 为上轨(多头止盈/出场线), close − ATR×F3 为下轨(多头移动止损线)
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        # 带构造(内联): 上下不对称乘数; ATR warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

        exit_signals, current_stop_dn_arr, current_stop_up_arr = _ts_numba_base_stop_profit(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_dn": current_stop_dn_arr, "price^stop_up": current_stop_up_arr}

    all_params_exit['trailing_stop_profit2'] = {'N1': ["arange", [70, 101, 30]], 'F2': ["arange", [3.5, 4.6, 0.5]], 'F3': ["arange", [0.4,1.0,0.1]]}

    def trailing_stop_profit2(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # 上轨 atr_mult(止盈侧)
            F3: float = 0.5,  # 下轨 atr_mult(止损侧)
    ) -> np.ndarray:
        """
        计算移动止损出场: close + ATR×F2 为上轨(多头止盈/出场线), close − ATR×F3 为下轨(多头移动止损线)
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        # 带构造(内联): 上下不对称乘数; ATR warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F2*F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

        exit_signals, current_stop_dn_arr, current_stop_up_arr = _ts_numba_base_stop_profit(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_dn": current_stop_dn_arr, "price^stop_up": current_stop_up_arr}



    all_params_exit['trailing_stop_profit_pro'] = {'N1': ["arange", [100 ,131, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}

    @njit
    def _ts_numba_base_stop_profit_pro2_pro(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            con_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            ignore_new_entry: bool,
    ) -> np.ndarray:
        """
        【pro2_pro 统一 kernel(最新版)】pro(ATR口径) 与 pro2(STDDEV口径) 的循环逻辑逐字相同,
        2026-12-15 合并为一份 —— 两个 wrapper 仅波动度量不同, 共用本 kernel。
        移动止损出场: 多头 stop_dn 照常只升; stop_up 更新方向受 con_arr 控制(>0 放松 / 否则收紧)。
        """
        # 初始化出场信号 exit_signals 和状态变量
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)
        exit_signals[0] = True  # 初始化第一个时间点的 exit_signals 为 True
        current_position = 0  # 当前持仓

        current_stop_dn = np.nan
        current_stop_up = np.nan
        current_stop_up_arr = np.array([np.nan] * len_array, dtype=np.float64)
        current_stop_dn_arr = np.array([np.nan] * len_array, dtype=np.float64)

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
                    current_stop_up_arr[i] = current_stop_up
                    current_stop_dn_arr[i] = current_stop_dn
                elif current_position <0 :
                    current_stop_up = min(upper_band[i], current_stop_up)
                    if con_arr[i] > 0:
                        current_stop_dn = min(lower_band[i], current_stop_dn)
                    elif con_arr[i] < 0:
                        current_stop_dn = max(lower_band[i], current_stop_dn)
                    else:
                        current_stop_dn = max(lower_band[i], current_stop_dn)
                    current_stop_up_arr[i] = current_stop_up
                    current_stop_dn_arr[i] = current_stop_dn
                else:
                    pass

                if (current_price <= current_stop_dn) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True

            else:
                exit_signals[i] = False
                current_stop_dn = np.nan
                current_stop_up = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
                current_stop_up_arr[i] = current_stop_up
                current_stop_dn_arr[i] = current_stop_dn



        return exit_signals,current_stop_up_arr,current_stop_dn_arr


    def trailing_stop_profit_pro(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult(上轨)
            F3: float = 3.5,  # atr_mult(下轨)
    ) -> np.ndarray:
        """
        计算移动止损出场(ATR口径): 波动扩张(con>0)时放松上轨让利润跑, 收缩时收紧
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con = atr_arr - talib.SMA(atr_arr, timeperiod=30)
        atr_con = np.where(np.isnan(atr_con), 0, atr_con)
        atr_con_arr = np.where(atr_con > 0, 1, -1)

        # 带构造(内联): close ± ATR×乘数; ATR warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

        exit_signals,current_stop_up_arr,current_stop_dn_arr = _ts_numba_base_stop_profit_pro2_pro(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr = atr_con_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": current_stop_up_arr, "price^stop_dn": current_stop_dn_arr}


    all_params_exit['trailing_stop_profit_pro2'] = {'N1': ["arange", [100 ,101, 30]], 'F2': ["arange", [3.5, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
    def trailing_stop_profit_pro2(
            market_df: pd.DataFrame,
            N1: int = 34,  # 波动度量长度(STDDEV)
            F2: float = 3.5,  # 上轨乘数
            F3: float = 3.5,  # 下轨乘数
    ) -> np.ndarray:
        """
        计算移动止损出场(STDDEV口径): 与 pro 逻辑相同, 仅波动度量从 ATR 换成收盘价标准差;
        kernel 已合并为 _ts_numba_base_stop_profit_pro2_pro(2026-12-15)
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)  # high/low 本口径未用

        atr_arr = talib.STDDEV(close_arr, timeperiod=N1)
        atr_con = atr_arr - talib.SMA(atr_arr, timeperiod=30)
        atr_con = np.where(np.isnan(atr_con), 0, atr_con)
        atr_con_arr = np.where(atr_con > 0, 1, -1)

        # 带构造(内联): close ± STDDEV×乘数; warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

        exit_signals,current_stop_up_arr,current_stop_dn_arr = _ts_numba_base_stop_profit_pro2_pro(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr = atr_con_arr,
            close_arr=close_arr,
            upper_band=up,
            lower_band=dn,
            ignore_new_entry=True
        )

        return {"price^signal_bool": exit_signals, "price^stop_up": current_stop_up_arr, "price^stop_dn": current_stop_dn_arr}


    @njit
    def _ts_numba_base_stop_profit_plus2(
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
        open_price =  np.nan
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
                        current_stop_dn = max(con_arr[i], open_price)

                    if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0
                    stop_up_arr[i] = current_stop_up
                    stop_dn_arr[i] = current_stop_dn

                elif current_position < 0:
                    current_stop_up = min(upper_band[i], current_stop_up)
                    current_stop_dn = max(lower_band[i], current_stop_dn)
                    if current_price < current_stop_dn or TRIGGER_CON:
                        current_stop_up = min(con_arr[i], open_price)
                        TRIGGER_CON = 1

                    if (current_price >= current_stop_up) or (ind_exit_signal != 0):
                        current_position = 0
                        exit_signals[i] = True
                        TRIGGER_CON = 0
                    stop_up_arr[i] = current_stop_up
                    stop_dn_arr[i] = current_stop_dn
            else:
                exit_signals[i] = False
                current_stop_up = np.nan
                current_stop_dn = np.nan

            # --- 入场判断 ---
            if current_signal != 0 and (current_position != current_signal or not ignore_new_entry):
                open_price = close_arr[i]
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
                stop_up_arr[i] = current_stop_up
                stop_dn_arr[i] = current_stop_dn

        return exit_signals, stop_up_arr, stop_dn_arr

    all_params_exit['trailing_stop_profit_plus2'] = {'N1': ["arange", [100, 101, 30]], 'F2': ["arange", [4.0, 5.6, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}

    def trailing_stop_profit_plus2(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult(上轨)
            F3: float = 3.5,  # atr_mult(下轨)
    ) -> np.ndarray:
        """
        计算移动止损出场: 触发后一步收紧到 max(ATR带上的SAR线, 开仓价) 保本
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con_arr = talib.SAR(high_arr+atr_arr, low_arr-atr_arr, 0.01, 0.3)

        # 带构造(内联): close ± ATR×乘数; ATR warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_plus2(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            con_arr=atr_con_arr,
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
                            sar = max(sar, low_arr[i])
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
                            sar = min(sar, high_arr[i])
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

    all_params_exit['trailing_stop_profit_plus'] = {'N1': ["arange", [100, 101, 30]], 'F2': ["arange", [3.5, 5.1, 0.5]], 'F3': ["arange", [4.0, 4.6, 0.5]]}
    def trailing_stop_profit_plus(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult(上轨)
            F3: float = 3.5,  # atr_mult(下轨)
    ) -> np.ndarray:
        """
        计算移动止损出场: 触发后内嵌 SAR 加速器(af 0.1→0.2)从延迟极值起步渐进追价
        """
        high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
        atr_con_arr = talib.SAR(high_arr, low_arr, 0.02, 0.3)
        min_dn = talib.MIN(low_arr, 2)
        min_dn = shift_numpy(min_dn, 1)
        max_up = talib.MAX(high_arr, 2)
        max_up = shift_numpy(max_up, 1)

        # 带构造(内联): close ± ATR×乘数; ATR warmup NaN→±inf
        up = close_arr + atr_arr * F2
        dn = close_arr - atr_arr * F3
        nan_mask = np.isnan(atr_arr)
        up[nan_mask], dn[nan_mask] = np.inf, -np.inf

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
    def _ts_numba_base_stop_profit_by_trend1(
            entry_signal_arr: np.ndarray,
            exit_signal_arr: np.ndarray,
            open_arr: np.ndarray,
            close_arr: np.ndarray,
            upper_band: np.ndarray,
            lower_band: np.ndarray,
            upper_stop: np.ndarray,
            lower_stop: np.ndarray,
            ignore_new_entry: bool,
    ):
        """
        移动止损出场（单标的、单仓位、可反手）。

        语义说明：
        - 多头：current_stop_dn 是移动止损线（只上移），current_stop_up 是保护触发线（只下移）。
          收盘价突破 current_stop_up 后，把止损线收紧到 max(lower_stop, 当前止损, 开仓价)。
          收盘价跌破 current_stop_dn 或外部 exit_signal 触发 → 平多。
        - 空头：current_stop_up 是移动止损线（只下移），current_stop_dn 是保护触发线（只上移）。
          收盘价跌破 current_stop_dn 后，把止损线收紧到 min(upper_stop, 当前止损, 开仓价)。
          收盘价突破 current_stop_up 或外部 exit_signal 触发 → 平空。
        - 反手：同一 bar 先平旧仓（exit_signals=True），再按新信号开新仓。
        - 保护触发当 bar 就参与出场判断（原语义，若需延迟到下一 bar 请自行调整）。
        - 开仓价 = open_arr[i+1]：bar i 收盘决策，bar i+1 开盘成交（如实模拟跳空）。
          注意初始止损线仍基于 bar i 的 lower_band/upper_band，跳空时初始止损距离
          会有 ±跳空 的偏差；1min 上可忽略，如需严格可用成交 bar 的 ATR 通道重算。

        参数：
            entry_signal_arr : 1 = 开多, -1 = 开空, 0 = 无信号
            exit_signal_arr  : 非 0 触发强制出场
            open_arr         : 开盘价
            close_arr        : 收盘价
            upper_band       : 移动止损上轨（多头保护触发线 / 空头移动止损线）
            lower_band       : 移动止损下轨（多头移动止损线 / 空头保护触发线）
            upper_stop       : 收紧后上轨（空头保本止损用）
            lower_stop       : 收紧后下轨（多头保本止损用）
            ignore_new_entry : True → 同向信号不更新出场条件；False → 同向信号重置止损与开仓价

        返回：
            exit_signals : bool 数组，True 表示该 bar 出场（含反手平旧仓）
            stop_up_arr  : 每 bar 的空头止损线（无仓/未 warmup 为 NaN）
            stop_dn_arr  : 每 bar 的多头止损线（无仓/未 warmup 为 NaN）
        """
        len_array = len(entry_signal_arr)
        exit_signals = np.zeros(len_array, dtype=np.bool_)

        current_position = 0  # 当前持仓：1 多 / -1 空 / 0 无
        current_stop_dn = np.nan  # 多头移动止损线
        current_stop_up = np.nan  # 空头移动止损线
        current_stop_up_pro = np.nan  # 循环外初始化
        current_stop_dn_pro = np.nan  # 循环外初始化

        open_price = np.nan  # 最近一次开仓价（用于保本止损）

        stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
        t_g = 0
        for i in range(len_array):
            current_signal = entry_signal_arr[i]
            current_price = close_arr[i]
            ind_exit_signal = exit_signal_arr[i]

            # ==================== 出场判断 ====================
            if current_position > 0:
                # 移动止损只上移
                current_stop_dn = max(lower_band[i], current_stop_dn)
                # 保护触发线只下移
                current_stop_up = min(upper_band[i], current_stop_up)

                # 价格突破保护触发线 → 收紧止损并保本
                if current_price > current_stop_up:
                    t_g = 1

                if t_g ==1:
                    current_stop_dn = max(lower_stop[i], current_stop_dn, open_price)
                    if np.isnan(current_stop_up_pro):
                        current_stop_up_pro = upper_stop[i]  # 触发后第一根 bar，直接赋值
                    else:
                        # current_stop_up_pro = min(upper_stop[i], current_stop_up_pro)
                        current_stop_up_pro = min(upper_stop[i], upper_stop[i-1])


                if (current_price >= current_stop_up_pro)or (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True

            elif current_position < 0:
                # 移动止损只下移
                current_stop_up = min(upper_band[i], current_stop_up)
                # 保护触发线只上移
                current_stop_dn = max(lower_band[i], current_stop_dn)

                # 价格跌破保护触发线 → 收紧止损并保本
                if current_price < current_stop_dn:
                    t_g = 1
                if t_g == 1:
                    current_stop_up = min(upper_stop[i], current_stop_up, open_price)
                    if np.isnan(current_stop_dn_pro):
                        current_stop_dn_pro = lower_stop[i]
                    else:
                        # current_stop_dn_pro = max(lower_stop[i], current_stop_dn_pro)
                        current_stop_dn_pro = max(lower_stop[i], lower_stop[i-1])

                if (current_price <= current_stop_dn_pro) or(current_price >= current_stop_up) or (ind_exit_signal != 0):
                    current_position = 0
                    exit_signals[i] = True

            else:
                # 无仓：输出 NaN，避免下游画图出现 ±inf
                current_stop_up = np.nan
                current_stop_dn = np.nan
                current_stop_up_pro = np.nan
                current_stop_dn_pro = np.nan
                t_g = 0

            # ==================== 入场 / 反手判断 ====================
            if (
                    current_signal != 0
                    and i + 1 < len_array
                    and np.isfinite(lower_band[i])
                    and np.isfinite(upper_band[i])
                    and (current_position != current_signal or not ignore_new_entry)
            ):
                # 反手：先记录旧仓出场，再开新仓
                if current_position != 0 and current_position != current_signal:
                    exit_signals[i] = True
                    current_position = 0

                # 开新仓 / 同向重置；开仓价 = bar i+1 开盘（bar i 决策，下一 bar 成交）
                current_position = current_signal
                current_stop_dn = lower_band[i]
                current_stop_up = upper_band[i]
                current_stop_dn_pro = np.nan
                current_stop_up_pro = np.nan
                open_price = open_arr[i + 1]
                t_g = 0


            # 记录本 bar 的止损线（无仓时为 NaN，由上面无仓分支置 NaN）
            stop_dn_arr[i] = current_stop_dn
            stop_up_arr[i] = current_stop_up

        return exit_signals, stop_up_arr, stop_dn_arr


    all_params_exit['trailing_stop_profit_by_trend1'] = {
        'N1': ["arange", [100, 101, 30]],
        'F2': ["arange", [3.5, 5.6, 0.5]],
        'F3': [0.30,0.5, 0.71],
    }


    def trailing_stop_profit_by_trend1(
            market_df: pd.DataFrame,
            N1: int = 34,  # ATR 长度
            F2: float = 3.5,  # 移动止损通道的 ATR 乘数
            F3: float = 3.5,  # 保本收紧止损的 ATR 乘数
    ) -> dict:
        """
        ATR 通道移动止损 + 盈利保护 + 外部信号出场 + 可反手。

        返回：
            {
                "price^signal_bool": exit_signals (bool),
                "price^stop_up"    : 空头止损线,
                "price^stop_dn"    : 多头止损线,
            }
        """
        open_arr, high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df, with_open=True)

        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 初始移动止损带
        up_con = close_arr + F2 * atr_arr
        dn_con = close_arr - F2 * atr_arr
        # 保护触发后收紧的止损带
        up_stop = close_arr + F3*F2 * atr_arr
        dn_stop = close_arr - F3*F2 * atr_arr

        # ATR warmup：用 ±inf 让 max/min 自动失效，配合内层 finite 检查禁入场
        atr_nan_mask = np.isnan(atr_arr)
        up_con[atr_nan_mask], dn_con[atr_nan_mask] = np.inf, -np.inf
        up_stop[atr_nan_mask], dn_stop[atr_nan_mask] = np.inf, -np.inf

        exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_profit_by_trend1(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            open_arr=open_arr,
            close_arr=close_arr,
            upper_band=up_con,
            lower_band=dn_con,
            upper_stop=up_stop,
            lower_stop=dn_stop,
            ignore_new_entry=True,
        )

        # 清理 warmup 期持仓可能留下的 ±inf
        stop_up_arr[np.isinf(stop_up_arr)] = np.nan
        stop_dn_arr[np.isinf(stop_dn_arr)] = np.nan

        return {
            "price^signal_bool": exit_signals,
            "price^stop_up": stop_up_arr,
            "price^stop_dn": stop_dn_arr,
        }

@njit
def _ts_numba_base_stop_by_trend2(
        entry_signal_arr: np.ndarray,
        exit_signal_arr: np.ndarray,
        open_arr: np.ndarray,
        close_arr: np.ndarray,
        upper_band: np.ndarray,
        lower_band: np.ndarray,
        mid_ratio: float,
        ignore_new_entry: bool,
):
    """
    移动止损出场（单标的、单仓位、可反手）。

    语义：
    - 触发前（多头）：current_stop_dn = max(lower_band[i], 累积值)，即 F2 下轨移动止损；
      current_stop_up = min(upper_band[i], 累积值)，即 F2 上轨保护触发线（只下移）。
    - 触发条件（多头）：close > current_stop_up → 进入触发态 t_g=1。
    - 触发后（多头）：current_stop_dn 改为 max(中轨, 累积止损, 开仓价)，
      其中 中轨 = open_price + mid_ratio * (close_i - open_price)。
      mid_ratio=0.5 即 (close + open)/2 的严格中轨；mid_ratio<0.5 更紧，>0.5 更松。
      中轨随 close 上移而累积上移，且永不跌破开仓价（保本下限）。
    - 出场（多头）：close <= current_stop_dn 或 exit_signal。
    - 空头对称：触发后 current_stop_up = min(中轨, 累积止损, 开仓价)，涨破中轨止损。
    - 反手：同一 bar 先平旧仓（exit_signals=True），再开新仓。
    - 开仓价 = open_arr[i+1]：bar i 收盘决策，bar i+1 开盘成交（如实模拟跳空）。

    参数：
        entry_signal_arr : 1 = 开多, -1 = 开空, 0 = 无信号
        exit_signal_arr  : 非 0 触发强制出场
        open_arr, close_arr
        upper_band       : F2 上轨（多头保护触发线）
        lower_band       : F2 下轨（多头移动止损线）
        mid_ratio        : 触发后中轨比例，0.5 = 严格中轨
        ignore_new_entry : True → 同向信号不更新出场条件；False → 同向信号重置

    返回：
        exit_signals : bool 数组
        stop_up_arr  : 每 bar 的空头止损线
        stop_dn_arr  : 每 bar 的多头止损线
    """
    len_array = len(entry_signal_arr)
    exit_signals = np.zeros(len_array, dtype=np.bool_)

    current_position = 0
    current_stop_dn = np.nan
    current_stop_up = np.nan
    open_price = np.nan
    t_g = 0

    stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
    stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)

    for i in range(len_array):
        current_signal = entry_signal_arr[i]
        current_price = close_arr[i]
        ind_exit_signal = exit_signal_arr[i]

        # ==================== 出场判断 ====================
        if current_position > 0:
            # 保护触发线：只下移（用于触发判断 + 可视化）
            current_stop_up = min(upper_band[i], current_stop_up)

            if t_g == 0:
                # 触发前：F2 下轨移动止损
                current_stop_dn = max(lower_band[i], current_stop_dn)
                if current_price > current_stop_up:
                    t_g = 1

            if t_g == 1:
                # 触发后：中轨移动止损（只上移，且不低于开仓价）
                mid = open_price + mid_ratio * (current_price - open_price)
                current_stop_dn = max(mid, current_stop_dn, open_price)

            if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        elif current_position < 0:
            # 空头的保护触发线是 lower_band（只上移）
            current_stop_dn = max(lower_band[i], current_stop_dn)

            if t_g == 0:
                # 触发前：F2 上轨移动止损
                current_stop_up = min(upper_band[i], current_stop_up)
                if current_price < current_stop_dn:
                    t_g = 1

            if t_g == 1:
                # 触发后：中轨移动止损（只下移，且不高于开仓价）
                mid = open_price + mid_ratio * (current_price - open_price)
                current_stop_up = min(mid, current_stop_up, open_price)

            if (current_price >= current_stop_up) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        else:
            current_stop_up = np.nan
            current_stop_dn = np.nan
            t_g = 0

        # ==================== 入场 / 反手判断 ====================
        if (
                current_signal != 0
                and i + 1 < len_array
                and np.isfinite(lower_band[i])
                and np.isfinite(upper_band[i])
                and (current_position != current_signal or not ignore_new_entry)
        ):
            if current_position != 0 and current_position != current_signal:
                exit_signals[i] = True
                current_position = 0

            current_position = current_signal
            current_stop_dn = lower_band[i]
            current_stop_up = upper_band[i]
            open_price = open_arr[i + 1]
            t_g = 0

        stop_dn_arr[i] = current_stop_dn
        stop_up_arr[i] = current_stop_up

    return exit_signals, stop_up_arr, stop_dn_arr


all_params_exit['trailing_stop_profit_by_trend2'] = {
    'N1': ["arange", [100, 101, 30]],
    'F2': ["arange", [4.0, 5.6, 0.5]],
    'F3':  [0.2,0.3, 0.5, 0.7, 1.0],   # mid_ratio：0.5 是严格中轨
}

def trailing_stop_profit_by_trend2(
        market_df: pd.DataFrame,
        N1: int = 34,     # ATR 长度
        F2: float = 3.5,  # 触发线（F2 通道）的 ATR 乘数
        F3: float = 0.5,  # 触发后中轨比例，0.5 = 严格中轨
) -> dict:
    """
    ATR 通道触发 + 中轨移动止损 + 外部信号出场 + 可反手。

    返回：
        {
            "price^signal_bool": exit_signals (bool),
            "price^stop_up"    : 空头止损线,
            "price^stop_dn"    : 多头止损线,
        }
    """
    open_arr, high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df, with_open=True)

    atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

    up_con = close_arr + F2 * atr_arr
    dn_con = close_arr - F2 * atr_arr

    # ATR warmup：±inf 让 max/min 自动失效，配合 finite 检查禁入场
    atr_nan_mask = np.isnan(atr_arr)
    up_con[atr_nan_mask] = np.inf
    dn_con[atr_nan_mask] = -np.inf

    exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_by_trend2(
        entry_signal_arr=entry_signal_arr,
        exit_signal_arr=exit_signal_arr,
        open_arr=open_arr,
        close_arr=close_arr,
        upper_band=up_con,
        lower_band=dn_con,
        mid_ratio=F3,
        ignore_new_entry=True,
    )

    # 清理 warmup 期持仓可能留下的 ±inf
    stop_up_arr[np.isinf(stop_up_arr)] = np.nan
    stop_dn_arr[np.isinf(stop_dn_arr)] = np.nan

    return {
        "price^signal_bool": exit_signals,
        "price^stop_up": stop_up_arr,
        "price^stop_dn": stop_dn_arr,
    }


# ============== trend_pro: by_trend1 + by_trend2 合并版 ==============

@njit
def _ts_numba_base_stop_trend_pro(
        entry_signal_arr: np.ndarray,
        exit_signal_arr: np.ndarray,
        open_arr: np.ndarray,
        close_arr: np.ndarray,
        upper_band: np.ndarray,
        lower_band: np.ndarray,
        upper_stop: np.ndarray,
        lower_stop: np.ndarray,
        mid_ratio: float,
        ignore_new_entry: bool,
):
    """
    【trend_pro = trend1 + trend2 合并 kernel(2026-12-15)】触发后三条下限取最紧, 参数退化即可还原父函数:
    - 触发前(两父函数共同前段): stop_dn 跟 F2 下轨(只升); stop_up 跟 F2 上轨(只降, 保护触发线)。
    - 触发(close 破 stop_up, t_g=1)后: stop_dn = max( 保本open_price, trend1线, trend2线 ):
        trend1线 = max(lower_stop[i], 累积, 开仓价)   —— 收紧带(close − F3×F2×ATR, 只升)
        trend2线 = max(中轨, 累积, 开仓价), 中轨 = 开仓价 + mid_ratio×(close−开仓价) —— 比例锁定(累积后 ≡ E+F4×MFE)
      F4=0 → trend2线塌缩为保本 ≡ 纯 trend1; F3 极大 → trend1线沉底 ≡ 纯 trend2。
    - 二次出场线(trend1 特有): 触发后 stop_up_pro = min(upper_stop[i], upper_stop[i-1]),
      close ≥ stop_up_pro 也出场(F3 极大时该线极高, 等效关闭)。
    - 出场: close ≤ stop_dn 或 close ≥ stop_up_pro 或 exit_signal; 反手同 bar 记账; 开仓价 = open[i+1]。
    """
    len_array = len(entry_signal_arr)
    exit_signals = np.zeros(len_array, dtype=np.bool_)

    current_position = 0
    current_stop_dn = np.nan
    current_stop_up = np.nan
    current_stop_up_pro = np.nan
    current_stop_dn_pro = np.nan
    open_price = np.nan

    stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
    stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
    t_g = 0
    for i in range(len_array):
        current_signal = entry_signal_arr[i]
        current_price = close_arr[i]
        ind_exit_signal = exit_signal_arr[i]

        # ==================== 出场判断 ====================
        if current_position > 0:
            # 触发线(无条件, 只下移)
            current_stop_up = min(upper_band[i], current_stop_up)
            if t_g == 0:
                # 宽带止损(仅触发前累积; 触发时冻结 —— trend2 语义。trend1 语义下触发后由收紧带支配, 冻结无影响)
                current_stop_dn = max(lower_band[i], current_stop_dn)
                if current_price > current_stop_up:
                    t_g = 1

            if t_g == 1:
                # trend1 线: 收紧带 + 保本
                line1 = max(lower_stop[i], current_stop_dn, open_price)
                # trend2 线: 中轨比例锁定
                mid = open_price + mid_ratio * (current_price - open_price)
                line2 = max(mid, current_stop_dn, open_price)
                current_stop_dn = max(line1, line2)
                if np.isnan(current_stop_up_pro):
                    current_stop_up_pro = upper_stop[i]
                else:
                    current_stop_up_pro = min(upper_stop[i], upper_stop[i - 1])

            if (current_price >= current_stop_up_pro) or (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        elif current_position < 0:
            # 触发线(无条件, 只上移)
            current_stop_dn = max(lower_band[i], current_stop_dn)
            if t_g == 0:
                current_stop_up = min(upper_band[i], current_stop_up)
                if current_price < current_stop_dn:
                    t_g = 1
            if t_g == 1:
                line1 = min(upper_stop[i], current_stop_up, open_price)
                mid = open_price + mid_ratio * (current_price - open_price)
                line2 = min(mid, current_stop_up, open_price)
                current_stop_up = min(line1, line2)
                if np.isnan(current_stop_dn_pro):
                    current_stop_dn_pro = lower_stop[i]
                else:
                    current_stop_dn_pro = max(lower_stop[i], lower_stop[i - 1])

            if (current_price <= current_stop_dn_pro) or (current_price >= current_stop_up) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        else:
            current_stop_up = np.nan
            current_stop_dn = np.nan
            current_stop_up_pro = np.nan
            current_stop_dn_pro = np.nan
            t_g = 0

        # ==================== 入场 / 反手判断 ====================
        if (
                current_signal != 0
                and i + 1 < len_array
                and np.isfinite(lower_band[i])
                and np.isfinite(upper_band[i])
                and (current_position != current_signal or not ignore_new_entry)
        ):
            if current_position != 0 and current_position != current_signal:
                exit_signals[i] = True
                current_position = 0

            current_position = current_signal
            current_stop_dn = lower_band[i]
            current_stop_up = upper_band[i]
            current_stop_dn_pro = np.nan
            current_stop_up_pro = np.nan
            open_price = open_arr[i + 1]
            t_g = 0

        stop_dn_arr[i] = current_stop_dn
        stop_up_arr[i] = current_stop_up

    return exit_signals, stop_up_arr, stop_dn_arr


all_params_exit['trailing_stop_profit_trend_pro'] = {
    'N1': ["arange", [100, 101, 30]],
    'F2': ["arange", [3.5, 5.6, 0.5]],
    'F3': [0.30, 0.5, 0.7],          # trend1 模式收紧比例(收紧带宽 = F3×F2×ATR)
}

def trailing_stop_profit_trend_pro(
        market_df: pd.DataFrame,
        N1: int = 34,    # ATR 长度
        F2: float = 3.5,  # 初始带宽/触发线 ATR 乘数
        F3: float = 0.5,  # trend1 模式: 收紧带比例(带宽 = F3×F2×ATR)
) -> dict:
    """
    by_trend1 + by_trend2 合并版: 触发后 stop = max(保本, 收紧带, 中轨锁定) 取最紧。
    F4=0 退化为纯 trend1; F3 极大退化为纯 trend2; 两者都适中时谁紧听谁的。
    """
    open_arr, high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df, with_open=True)

    atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

    up_con = close_arr + F2 * atr_arr
    dn_con = close_arr - F2 * atr_arr
    up_stop = close_arr + F3 * F2 * atr_arr
    dn_stop = close_arr - F3 * F2 * atr_arr

    # ATR warmup: ±inf 让 max/min 自动失效, 配合内层 finite 检查禁入场
    atr_nan_mask = np.isnan(atr_arr)
    up_con[atr_nan_mask], dn_con[atr_nan_mask] = np.inf, -np.inf
    up_stop[atr_nan_mask], dn_stop[atr_nan_mask] = np.inf, -np.inf

    exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_trend_pro(
        entry_signal_arr=entry_signal_arr,
        exit_signal_arr=exit_signal_arr,
        open_arr=open_arr,
        close_arr=close_arr,
        upper_band=up_con,
        lower_band=dn_con,
        upper_stop=up_stop,
        lower_stop=dn_stop,
        mid_ratio=F3,
        ignore_new_entry=True,
    )

    # 清理 warmup 期持仓可能留下的 ±inf
    stop_up_arr[np.isinf(stop_up_arr)] = np.nan
    stop_dn_arr[np.isinf(stop_dn_arr)] = np.nan

    return {
        "price^signal_bool": exit_signals,
        "price^stop_up": stop_up_arr,
        "price^stop_dn": stop_dn_arr,
    }


# ============== sar_pro: 自定义 SAR(双起点线性加速版, 2026-12-15) ==============
# 线性加速步长已参数化为 F3(慢0.3/中0.5/快0.8 三档, 2026-12-15 用户确认可优化)

@njit
def _ts_numba_base_stop_sar_pro(
        entry_signal_arr: np.ndarray,
        exit_signal_arr: np.ndarray,
        open_arr: np.ndarray,
        close_arr: np.ndarray,
        atr_arr: np.ndarray,
        upper_band: np.ndarray,
        lower_band: np.ndarray,
        step_mult: float,
        ignore_new_entry: bool,
):
    """
    【自定义 SAR —— 线性加速版】按用户规格(2026-12-15):
    - 触发前: stop 跟 F2 宽带(触发前累积, 触发时冻结); 触发线 = F2 上轨 ratchet。
    - 触发瞬间从两个起点各起一条线性加速线(每根 bar 上移 step_mult×ATR, 只升不降):
        sar_A 从开仓价 open_price 起 —— 保本下限的保证(该线永不低于开仓价);
        sar_B 从当时的止损线(触发时刻已累积的保护位)起 —— 从当前保护位继续加速。
    - 触发后 stop = max(sar_A, sar_b)(空头对称取 min) —— 两线同速, 起点高者主导;
      步长恒定 → 限时必追上价格(横盘单必然被推出, 时间硬约束)。
    - 触发当根即走第一步; 出场: close ≤ stop(多头) 或 exit_signal; 反手同 bar 记账; 开仓价 = open[i+1]。
    """
    len_array = len(entry_signal_arr)
    exit_signals = np.zeros(len_array, dtype=np.bool_)

    current_position = 0
    current_stop_dn = np.nan
    current_stop_up = np.nan
    sar_a = np.nan
    sar_b = np.nan
    open_price = np.nan

    stop_dn_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
    stop_up_arr = np.full_like(entry_signal_arr, np.nan, dtype=np.float64)
    t_g = 0
    for i in range(len_array):
        current_signal = entry_signal_arr[i]
        current_price = close_arr[i]
        ind_exit_signal = exit_signal_arr[i]

        # ==================== 出场判断 ====================
        if current_position > 0:
            # 触发线(无条件, 只下移)
            current_stop_up = min(upper_band[i], current_stop_up)
            if t_g == 0:
                # 宽带止损(仅触发前累积)
                current_stop_dn = max(lower_band[i], current_stop_dn)
                if current_price > current_stop_up:
                    t_g = 1
                    sar_a = open_price          # 第1条: 从开仓价起加速
                    sar_b = current_stop_dn     # 第2条: 从当时的止损线起加速
            if t_g == 1:
                step = step_mult * atr_arr[i]
                sar_a = sar_a + step
                sar_b = sar_b + step
                current_stop_dn = max(sar_a, sar_b)

            if (current_price <= current_stop_dn) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        elif current_position < 0:
            # 触发线(无条件, 只上移)
            current_stop_dn = max(lower_band[i], current_stop_dn)
            if t_g == 0:
                current_stop_up = min(upper_band[i], current_stop_up)
                if current_price < current_stop_dn:
                    t_g = 1
                    sar_a = open_price
                    sar_b = current_stop_up
            if t_g == 1:
                step = step_mult * atr_arr[i]
                sar_a = sar_a - step
                sar_b = sar_b - step
                current_stop_up = min(sar_a, sar_b)

            if (current_price >= current_stop_up) or (ind_exit_signal != 0):
                current_position = 0
                exit_signals[i] = True

        else:
            current_stop_up = np.nan
            current_stop_dn = np.nan
            sar_a = np.nan
            sar_b = np.nan
            t_g = 0

        # ==================== 入场 / 反手判断 ====================
        if (
                current_signal != 0
                and i + 1 < len_array
                and np.isfinite(lower_band[i])
                and np.isfinite(upper_band[i])
                and (current_position != current_signal or not ignore_new_entry)
        ):
            if current_position != 0 and current_position != current_signal:
                exit_signals[i] = True
                current_position = 0

            current_position = current_signal
            current_stop_dn = lower_band[i]
            current_stop_up = upper_band[i]
            sar_a = np.nan
            sar_b = np.nan
            open_price = open_arr[i + 1]
            t_g = 0

        stop_dn_arr[i] = current_stop_dn
        stop_up_arr[i] = current_stop_up

    return exit_signals, stop_up_arr, stop_dn_arr


all_params_exit['trailing_stop_profit_sar_pro'] = {
    'N1': ["arange", [100, 101, 30]],
    'F2': ["arange", [3.5, 5.1, 0.5]],
    'F3': [0.3, 0.5, 0.8],  # 线性加速步长(ATR倍数/bar): 慢/中/快 三档, 控制触发后限时出场的松紧
}

def trailing_stop_profit_sar_pro(
        market_df: pd.DataFrame,
        N1: int = 34,      # ATR 长度
        F2: float = 3.5,   # 初始带宽/触发线 ATR 乘数
        F3: float = 0.5,   # 线性加速步长(ATR倍数/bar)
) -> dict:
    """
    自定义 SAR 出场: 触发后从(开仓价 / 当时止损线)两个起点线性加速(每根 F3×ATR), 取 max 为止损。
    """
    open_arr, high_arr, low_arr, close_arr, entry_signal_arr, exit_signal_arr = _unpack_exit_df(market_df, with_open=True)

    atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)
    up_con = close_arr + F2 * atr_arr
    dn_con = close_arr - F2 * atr_arr

    # ATR warmup: ±inf 让 max/min 自动失效, 配合内层 finite 检查禁入场
    atr_nan_mask = np.isnan(atr_arr)
    up_con[atr_nan_mask], dn_con[atr_nan_mask] = np.inf, -np.inf

    exit_signals, stop_up_arr, stop_dn_arr = _ts_numba_base_stop_sar_pro(
        entry_signal_arr=entry_signal_arr,
        exit_signal_arr=exit_signal_arr,
        open_arr=open_arr,
        close_arr=close_arr,
        atr_arr=atr_arr,
        upper_band=up_con,
        lower_band=dn_con,
        step_mult=F3,
        ignore_new_entry=True,
    )

    stop_up_arr[np.isinf(stop_up_arr)] = np.nan
    stop_dn_arr[np.isinf(stop_dn_arr)] = np.nan

    return {
        "price^signal_bool": exit_signals,
        "price^stop_up": stop_up_arr,
        "price^stop_dn": stop_dn_arr,
    }


# ============== 固定百分比止盈止损出场 ==============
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

