
from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib,numba
from datetime import datetime
from loguru import logger
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from factor_pool_channel import *
from factor_pool_channel_pro import *
from nick_filter_pool import  * # demo_mom_short,demo_mom_long,expand_params,demo_trend,demo_std,demo_vol
# from 因子工程.nick_filter_pool import demo_mom_short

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
    """
    函数式管道，将数据依次通过多个函数处理

    Args:
        data: 初始数据
        *funcs: 处理函数序列

    Returns:
        经过所有函数处理后的最终数据

    Examples:
        # 等价于: result = func3(func2(func1(data)))
        result = pipeline(data, func1, func2, func3)

        # 或者用lambda
        result = pipeline(
            data,
            lambda x: filter_data(x, condition),
            lambda x: transform_data(x, params),
            lambda x: save_results(x, path)
        )
    """
    from functools import reduce
    return reduce(lambda acc, f: f(acc), funcs, data)

def compose(*funcs):
    """
    函数组合，返回一个新的组合函数

    Args:
        *funcs: 要组合的函数序列

    Returns:
        组合后的函数

    Examples:
        # 创建组合函数
        process = compose(filter_func, transform_func, save_func)

        # 使用组合函数
        result = process(data)
    """

    def composed(data):
        return pipeline(data, *funcs)

    return composed

def curry(func, *args):
    """
    简单的柯里化支持

    Args:
        func: 要柯里化的函数
        *args: 已提供的参数

    Returns:
        如果参数不足，返回部分应用的函数；否则调用原函数
    """
    from functools import partial

    # 如果参数已足够，直接调用
    if len(args) >= func.__code__.co_argcount:
        return func(*args)

    # 否则返回部分应用的函数
    return partial(func, *args)

def merge_configs(*config_dicts):
    """
    合并多个配置字典，后面的覆盖前面的

    Args:
        *config_dicts: 配置字典序列

    Returns:
        合并后的配置字典
    """
    result = {}
    for config_dict in config_dicts:
        result.update(config_dict)
    return result

def save_config_to_json(config_dict, file_path):
    """将配置保存到JSON文件"""
    import json
    from datetime import datetime as dt

    def json_serializer(obj):
        """JSON序列化处理器"""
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
    """从JSON文件加载配置"""
    import json
    from datetime import datetime

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # 转换datetime字符串回datetime对象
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



# 退出函数
if True:
    from numba import njit

    all_params_exit_positions = {}


    @njit
    def _ts_numba_base(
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
        current_position = 0  # 当前持仓
        current_stop = 0.0  # 当前止损价

        for i in range(len_array):
            current_entry = entry_signal_arr[i]
            current_exit = exit_signal_arr[i]
            current_price = close_arr[i]

            # --- 出场判断 ---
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

            # --- 入场判断 ---
            if current_entry == 1 and (current_position != 1 or not ignore_new_entry):
                current_position = 1
                current_stop = lower_band[i]
            elif current_entry == -1 and (current_position != -1 or not ignore_new_entry):
                current_position = -1
                current_stop = upper_band[i]

        return exit_signals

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


    def _compute_trailing_stop_bounds(
            atr_arr: np.ndarray,
            close_arr: np.ndarray,
            price_for_compute_upper: np.ndarray,
            price_for_compute_lower: np.ndarray,
            atr_mult_upper: float,
            atr_mult_lower: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算移动止损价
        """
        # 修正移动止损价（确保第一根入场bar不会立马触发移动止损）
        upper_price = np.where(price_for_compute_upper < close_arr, close_arr, price_for_compute_upper)
        lower_price = np.where(price_for_compute_lower > close_arr, close_arr, price_for_compute_lower)
        # 计算移动止损价
        upper_band = upper_price + atr_arr * atr_mult_upper
        lower_band = lower_price - atr_arr * atr_mult_lower
        # 填充 ATR 计算初期的 NaN 值，避免由于 np.nan 导致的 numba 加速失败
        isnan_atr = np.isnan(atr_arr)
        isnan_atr_or_upper = isnan_atr | np.isnan(upper_price)
        isnan_atr_or_lower = isnan_atr | np.isnan(lower_price)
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

    all_params_exit_positions['trailing_stop'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.1, 0.5]]}
    def trailing_stop(
            market_df: pd.DataFrame,
            N1: int = 34,  # atr_length
            F2: float = 3.5,  # atr_mult
            B3: bool = True,  # ignore_new_entry
    ) -> dict:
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
        exit_signal_arr = market_df['exit_signal'].values

        # 计算 ATR
        atr_arr = talib.ATR(high_arr, low_arr, close_arr, timeperiod=N1)

        # 计算移动止损价
        ub, lb = _compute_trailing_stop_bounds(
            atr_arr=atr_arr,
            close_arr=close_arr,
            price_for_compute_upper=close_arr,
            price_for_compute_lower=close_arr,
            atr_mult_upper=F2,
            atr_mult_lower=F2
        )

        exit_signals = _ts_numba_base(
            entry_signal_arr=entry_signal_arr,
            exit_signal_arr=exit_signal_arr,
            close_arr=close_arr,
            upper_band=ub,
            lower_band=lb,
            ignore_new_entry=B3
        )

        return {"price^signal_bool": exit_signals, "price^upper_band": ub, "price^lower_band": lb}


    all_params_exit_positions={}
    all_params_exit_positions['trailing_stop_profit'] = {'N1': ["arange", [40, 101, 30]], 'F2': ["arange", [3.5, 4.6, 0.5]], 'F3': ["arange", [4.0, 4.1, 0.5]]}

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



# 策略回测
if True:
    from functools import reduce
    from functools import partial
    from multiprocessing import Pool

    pool_module = sys.modules[__name__]

    # ==================== 数据加载 ====================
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


    def load_market_data(
            start: datetime,
            end: datetime,
            market_path: str,
            buffer_days: int,
    ) -> pd.DataFrame:
        """
        加载并准备市场数据

        读取 CSV 数据，移除时区，裁剪到 [start - buffer_days, end) 范围。

        Args:
            start: 测试起始时间
            end: 测试结束时间
            market_path: CSV 路径映射
            buffer_days: 历史数据缓冲天数（用于指标预热）

        Returns:
            包含 datetime/open/high/low/close/volume 的 DataFrame
        """
        market_df = pd.read_csv(market_path)
        if "volume" not in market_df.columns:
            market_df["volume"] = 0.0
        if np.any(np.isnan(market_df["close"])):
            raise ValueError("close 存在空值")
        if np.any(np.isnan(market_df["open"])):
            logger.warning("open 存在空值，填充为 close")
        if np.any(np.isnan(market_df["high"])):
            logger.warning("high 存在空值，填充为 close")
        if np.any(np.isnan(market_df["low"])):
            logger.warning("low 存在空值，填充为 close")
        if np.any(np.isnan(market_df["volume"])):
            logger.warning("volume 存在空值，填充为 0")
        for col in ['open', 'high', 'low']:
            market_df[col] = np.where(market_df[col].isna(), market_df['close'], market_df[col])
        for col in ['volume']:
            market_df[col] = np.where(market_df[col].isna(), 0, market_df[col])

        market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"]).dt.tz_localize(None)
        market_df['volume'] = market_df['volume'].astype('float')  # talib 要求 volume 格式为 float64
        market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()

        buffer_start = start - pd.Timedelta(days=buffer_days)
        market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= end)].reset_index(
            drop=True)

        logger.info(market_df.head(3))
        logger.info(market_df.tail(3))

        return market_df


    # ==================== Layer 1: 参数解析与编解码 ====================
    if True:

        def split_signal_name(signal_name: str) -> Tuple[str, Union[str, int, float, bool]]:
            """
            解析信号名称为 (函数名, 参数1, 参数2, ...)
            将字符串参数列表转换为正确的类型（int / float / bool / str）
            """
            func_name, *_func_params = signal_name.split("^")

            # 将信号参数由字符串类型转换为 int 或 float 或 bool 类型
            func_params = []
            for param in _func_params:
                if param in ("True", "False"):
                    func_params.append(param == "True")
                elif "." in param:
                    func_params.append(round(float(param), 5))
                elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                    func_params.append(int(param))
                else:
                    func_params.append(param)  # 保持字符串类型不变
            return func_name, *func_params

        def parse_and_collect_from_decoded_params(decoded_params: List[Dict | str]) -> Tuple[
            List[Dict], Dict[str, Set[str]]]:
            """
            统一解析策略参数列表，并收集所有需要预计算的信号名称。
            输入支持字符串和字典两种输入格式。
            返回标准化的策略参数列表和需要预计算的信号名称字典
            """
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

                all_stg_params.append(
                    {"StrategyName": s_name, "EntryFilters": enf, "EntrySignals": ens, "ExitSignals": exs,
                     "ExitPositions": exp, "DirectionLong": direction_long})

                signals_to_precompute["filters"].update(enf)
                signals_to_precompute["entries"].update(ens)
                signals_to_precompute["exits"].update(exs)

            return all_stg_params, signals_to_precompute

    # ==================== Layer 2: 信号预计算 ====================
    if True:

        def precompute_all_signals(
                market_df: pd.DataFrame,
                signal_names: Set[str],
                signal_type: str,
                including_factor: bool = False
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
            """
            预计算所有信号。
            内置出场信号（trailing_stop, fixed_bars, stop_loss, take_profit）跳过预计算。
            """
            all_pre = {}
            all_pre_plus = {}
            for signal_name in signal_names:
                func_name, *func_params = split_signal_name(signal_name)
                func = getattr(pool_module, func_name)
                if func is None:
                    raise ValueError(f"Function {func_name} not found")
                results = func(market_df, *func_params)
                if func_name in ["is_true_signal", "is_false_signal"]:  # 确保 is_true_signal 和 is_false_signal 不会修正为离散值
                    pass
                elif signal_type == "entries":  # 取连续值的第一个值
                    pre_res = results["price^signal_bool"]
                    pre_res_shift = np.concatenate([[False], pre_res[:-1]])
                    pre_res = pre_res & ~pre_res_shift
                    results["price^signal_bool"] = pre_res
                elif signal_type == "exits":  # 取连续值的最后一个值
                    pre_res = results["price^signal_bool"]
                    pre_res_shift = np.concatenate([[False], pre_res[:-1]])
                    pre_res = ~pre_res & pre_res_shift
                    results["price^signal_bool"] = pre_res
                all_pre[signal_name] = results["price^signal_bool"]
                all_pre_plus[signal_name] = results if including_factor else {}

            return all_pre, all_pre_plus


        def prepare_precomputed_data(
                market_df_full: pd.DataFrame,
                signals_to_precompute: Dict[str, Set[str]],
                including_factor: bool = False
        ) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, Dict[str, Any]]]]:
            """
            在完整数据上预计算信号
            """
            logger.debug("正在预计算所有信号...")
            filter_all_pre, filter_all_pre_plus = precompute_all_signals(
                market_df=market_df_full,
                signal_names=signals_to_precompute["filters"],
                signal_type="filters",
                including_factor=including_factor
            )
            entry_all_pre, entry_all_pre_plus = precompute_all_signals(
                market_df=market_df_full,
                signal_names=signals_to_precompute["entries"],
                signal_type="entries",
                including_factor=including_factor
            )
            exit_all_pre, exit_all_pre_plus = precompute_all_signals(
                market_df=market_df_full,
                signal_names=signals_to_precompute["exits"],
                signal_type="exits",
                including_factor=including_factor
            )
            precomputed_full = [filter_all_pre, entry_all_pre, exit_all_pre]
            precomputed_full_plus = [filter_all_pre_plus, entry_all_pre_plus, exit_all_pre_plus, {}]

            return precomputed_full, precomputed_full_plus


        def filter_to_period(
                precomputed_full: List[Dict[str, np.ndarray]],
                period_cond: np.ndarray
        ) -> List[Dict[str, np.ndarray]]:
            """
            将预计算信号按时间条件过滤到目标回测区间
            """
            return [{signal_name: signal_arr[period_cond] for signal_name, signal_arr in sub_dict.items()} for
                    sub_dict in precomputed_full]

    # ==================== Layer 3: 回测评估 ====================
    if True:

        def generate_signal_array(
                open_arr: np.ndarray,
                high_arr: np.ndarray,
                low_arr: np.ndarray,
                close_arr: np.ndarray,
                entry_filter_combined: List[np.ndarray],
                entry_signal_combined: List[np.ndarray],
                exit_signal_combined: List[np.ndarray],
                exit_positions_combined: List[str],
                entry_filter_vote_size: List[int],
                direction_long: bool,
                including_factor: bool = False
        ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
            """
            从过滤器和信号生成持仓序列

            Returns:
                np.ndarray: 持仓列
            """
            # 入场过滤
            entry_filter_sum = [np.sum(entry_filter_combined, axis=0) >= entry_filter_vote_size[0]]
            entry_filter = np.all(entry_filter_sum, axis=0)
            entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

            # 入场信号
            entry_signal_sum = [np.any(entry_signal_combined, axis=0)]
            entry_signal = np.any(entry_signal_sum, axis=0)
            if np.all(entry_signal):
                entry_signal = entry_filter & ~entry_filter_shift

            # 整合入场条件
            entry_arr = entry_filter & entry_signal

            # 出场信号
            exit_signal_sum = [np.any(exit_signal_combined, axis=0)]
            exit_signal = np.any(exit_signal_sum, axis=0)
            if np.all(exit_signal):
                exit_signal = ~entry_filter & entry_filter_shift

            # 基于持仓出场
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
            # 整合出场
            exit_arr = exit_position | exit_signal

            # 生成持仓序列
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

            metrics_dict = {
                "累计收益率%": float(round(0 * 100, 3)),
                "年化收益率%": float(round(0 * 100, 3)),
                "最大回撤%": float(round(0 * 100, 3)),
                "最大回撤持续天数": float(round(0, 3)),
                "最大回撤修复天数": float(round(0, 3)),
                "sharpe比率": float(round(0, 3)),
                "sortino比率": float(round(0, 3)),
                "calmar比率": float(round(0, 3)),
                "年化波动率%": float(round(0 * 100, 3)),
                "日波动率%": float(round(0 * 100, 3)),
                "持仓稳定性": float(round(0, 3)),
                "持仓比率%": float(round(0 * 100, 3)),
                "均持bars": float(round(0, 3)),
                "交易次数": int(0),
                "均持天数": float(round(0, 3)),
                "max_period_sum": float(round(0, 3)),
                "max_period_sum_rate": float(round(100, 3)),
                "交易胜率%": float(round(0 * 100, 3)),
                "盈亏比": float(round(0, 3)),
                "ln盈亏比": float(round(0, 3)),
                "分段胜率%": float(round(0 * 100, 3)),
                "bar胜率%": float(round(0 * 100, 3)),
                "最大连续盈利次数": int(0),
                "最大连续亏损次数": int(0),
                "交易成本占比%": float(round(0 * 100, 3)),
            }
            total_bars = len(positions)
            if np.all(positions == 0):
                return np.array(positions), metrics_dict
            if total_bars == 0:
                if np.all(positions == 0):
                    return np.array([]), metrics_dict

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
            # fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
            pos_diff = np.diff(pos, prepend=0)
            fee_arr = fees * np.abs(pos_diff)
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
            total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
            time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
            days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
            annualized_return = -1.0 if total_return <= -1 else (1 + total_return) ** 36 - 1 if total_days <= 10 else (1 + total_return) ** (365 / total_days) - 1
            annualized_return = np.clip(annualized_return, -1.0, 1e8)
            daily_std = 0.0 if np.isnan(net_return).all() or days_per_bar == 0 else np.nanstd(net_return) * np.sqrt(1 / days_per_bar)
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
                if is_drawdown_end[-1] == total_bars - 1 and np.argmax(is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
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
                valid_mask = ~np.isnan(pnl_rate)
                # pnl_rate_notnan = pnl_rate[valid_mask]
                # max_sort = np.sort(pnl_rate_notnan)
                # max12_pnl = max_sort[-2:] if len(max_sort) > 1 else max_sort[-1:]
                # max_pnl = np.sum(max12_pnl)

                mean_pnl = np.nanmean(pnl_rate)
                std_pnl = np.nanstd(pnl_rate)
                # stability_pnl = mean_pnl / std_pnl if std_pnl > 1e-11 else 0.0
                # kurtosis_pnl = np.nanmean(((pnl_rate - mean_pnl) / std_pnl) ** 4) - 3 if trades_count > 3 and std_pnl > 1e-11 else 0.0
                cost_rate = total_cost / (np.nansum(pnl_rate) + total_cost) if mean_pnl > 0 else 1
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
                period_num = 10
                pnl_chunks = np.array_split(pnl_rate, period_num)
                chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
                chunk_sum = np.array([0 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])
                max_period_sum = np.max(chunk_sum)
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
                "持仓比率%": float(round(hold_rate * 100, 3)),
                "均持bars": float(round(avg_hold_bars, 3)),
                "交易次数": int(trades_count),
                "均持天数": float(round(avg_hold_days, 3)),
                "max_period_sum": float(round(max_period_sum, 3)),
                "max_period_sum_rate": float(round(100 * max_period_sum / total_return, 3)),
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
                        "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                        "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                    },
                    **metrics,
                }
            else:
                metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

            return jz_arr, metrics


        def basic_metricsv3(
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

            metrics_dict = {
                "累计收益率%": float(round(0 * 100, 3)),
                "年化收益率%": float(round(0 * 100, 3)),
                "最大回撤%": float(round(0 * 100, 3)),
                "最大回撤持续天数": float(round(0, 3)),
                "最大回撤修复天数": float(round(0, 3)),
                "sharpe比率": float(round(0, 3)),
                "sortino比率": float(round(0, 3)),
                "calmar比率": float(round(0, 3)),
                "年化波动率%": float(round(0 * 100, 3)),
                "日波动率%": float(round(0 * 100, 3)),
                "持仓稳定性": float(round(0, 3)),
                "持仓比率%": float(round(0 * 100, 3)),
                "均持bars": float(round(0, 3)),
                "交易次数": int(0),
                "均持天数": float(round(0, 3)),
                "max_period_sum": float(round(0, 3)),
                "max_period_sum_rate": float(round(100, 3)),
                "交易胜率%": float(round(0 * 100, 3)),
                "盈亏比": float(round(0, 3)),
                "ln盈亏比": float(round(0, 3)),
                "分段胜率%": float(round(0 * 100, 3)),
                "bar胜率%": float(round(0 * 100, 3)),
                "最大连续盈利次数": int(0),
                "最大连续亏损次数": int(0),
                "交易成本占比%": float(round(0 * 100, 3)),
            }
            total_bars = len(positions)
            if np.all(positions == 0):
                return np.array(positions), metrics_dict
            if total_bars == 0:
                if np.all(positions == 0):
                    return np.array([]), metrics_dict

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
            # fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
            pos_diff = np.diff(pos, prepend=0)
            fee_arr = fees * np.abs(pos_diff)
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

            # --- 基础指标 ---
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
                if is_drawdown_end[-1] == total_bars - 1 and np.argmax(is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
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
                valid_mask = ~np.isnan(pnl_rate)
                # pnl_rate_notnan = pnl_rate[valid_mask]
                # max_sort = np.sort(pnl_rate_notnan)
                # max12_pnl = max_sort[-2:] if len(max_sort) > 1 else max_sort[-1:]
                # max_pnl = np.sum(max12_pnl)

                mean_pnl = np.nanmean(pnl_rate)
                std_pnl = np.nanstd(pnl_rate)
                # stability_pnl = mean_pnl / std_pnl if std_pnl > 1e-11 else 0.0
                # kurtosis_pnl = np.nanmean(((pnl_rate - mean_pnl) / std_pnl) ** 4) - 3 if trades_count > 3 and std_pnl > 1e-11 else 0.0
                cost_rate = total_cost / (np.nansum(pnl_rate) + total_cost) if mean_pnl > 0 else 1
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
                period_num = 10
                pnl_chunks = np.array_split(pnl_rate, period_num)
                chunk_means = np.array([0 if np.isnan(chunk).all() else np.nanmean(chunk) for chunk in pnl_chunks])
                chunk_sum = np.array([0 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])
                max_period_sum = np.max(chunk_sum)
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
                metrics = {
                    **{
                        "策略名称": strategy_name,
                        "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                        "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                    },
                    **metrics,
                }
            else:
                metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

            return jz_arr, metrics


        def basic_metrics_basis(
                positions: np.ndarray,
                close: np.ndarray,
                open: np.ndarray,
                datetime_arr: np.ndarray,
                strategy_name: str,
                fees: float | int = 0.000,
                rf: float | int = 0.00,
                jz_mode: str = "b",
                time_start: pd.Timestamp | None = None,
        ) -> Tuple[np.ndarray, Dict[str, Any]]:
            """
            计算回测指标（仅支持单利模式）

            Args:
                positions: 持仓序列（1=多头, -1=空头, 0=空仓）
                close: 收盘价序列
                open: 开盘价序列
                datetime_arr: 时间序列
                strategy_name: 策略名称
                fees: 单边交易成本
                time_start: 子周期起始时间（None 表示全时段）

            Returns:
                Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
            """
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

            # --- 交易成本 ---
            fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos)
            total_cost = np.sum(fee_arr)

            # --- 单利收益 ---
            open_price = np.where(is_open_pos, open, np.nan)
            open_price = ffill_numpy(open_price)
            open_price = np.nan_to_num(open_price, nan=1.0)
            close_price = np.where(is_close_pos, next_open, close)
            cum_return_no_fee = (close_price - open_price) * pos  # (close_price / open_price - 1) * pos

            # --- 累计净值 ---
            daily_raw_return = np.zeros_like(pos)
            daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
            daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
            cumsum_input = daily_raw_return - fee_arr
            jz_arr = np.cumsum(cumsum_input)

            # --- 基础指标 ---
            total_return = jz_arr[-1]
            time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
            days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
            total_hold_bars = np.sum(pos != 0)
            bar_win_rate = np.sum(cumsum_input > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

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
                if is_drawdown_end[-1] == total_bars - 1 and np.argmax(
                        is_drawdown_end - is_drawdown_start) == drawdown_count - 1:
                    max_drawdown_recovery_days *= 1.2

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
                "最大回撤%": float(round(max_drawdown, 3)),
                "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
                "最大回撤修复天数": float(round(max_drawdown_recovery_days, 3)),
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
                "交易成本占比%": float(round(cost_rate, 3)),
            }

            if time_start is None:
                metrics = {
                    **{
                        "策略名称": strategy_name,
                        "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                        "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                    },
                    **metrics,
                }
            else:
                metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

            return jz_arr, metrics


        def compute_strategy_metrics(
                pos_arr: np.ndarray,
                datetime_arr: np.ndarray,
                close_arr: np.ndarray,
                open_arr: np.ndarray,
                strategy_name: str,
                fees: float,
                rf: float,
                jz_mode: str,
                sub_groups: List[Tuple[pd.Timestamp, np.ndarray]]
        ) -> Tuple[np.ndarray, Dict[str, Any]]:
            """评估单个信号在单个窗口内的回测

            Args:
                pos_arr, datetime_arr, close_arr, open_arr, strategy_name, fees, rf, jz_mode, sub_groups

            Returns:
                Tuple[np.ndarray, Dict[str, Any]]: (累计净值曲线, 指标字典)
            """
            if jz_mode == "d" or jz_mode == "f":
                basic_metrics = basic_metricsv3
            elif jz_mode == "b":
                basic_metrics = basic_metrics_basis
            else:
                raise ValueError(f"Invalid jz_mode: {jz_mode}")

            # 全时段指标
            jz_arr, all_metrics = basic_metrics(
                pos_arr, close_arr, open_arr, datetime_arr,
                strategy_name, fees, rf, jz_mode
            )
            if not all_metrics:
                return jz_arr, all_metrics

            # 子时段指标
            for time_start, indices in sub_groups:
                _, sub_metrics = basic_metrics(
                    pos_arr[indices], close_arr[indices], open_arr[indices], datetime_arr[indices],
                    strategy_name, fees, rf, jz_mode, time_start
                )
                if sub_metrics:
                    all_metrics.update(sub_metrics)

            return jz_arr, all_metrics


        def evaluate_single_strategy(
                decoded_params: Dict,
                datetime_arr: np.ndarray,
                open_arr: np.ndarray,
                high_arr: np.ndarray,
                low_arr: np.ndarray,
                close_arr: np.ndarray,
                precomputed_data: List[Dict[str, np.ndarray]],
                backtest_config: Dict[str, Any],
                sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
                return_jz: bool = False,
                including_factor: bool = False
        ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]] | Dict[str, Any]:
            """
            评估单个策略

            Returns:
                Tuple[Tuple[str, pd.DataFrame], Dict[str, float]]: ((策略名称, 市场数据), 指标字典)
            """
            strategy_name = decoded_params["StrategyName"]
            direction_long = decoded_params["DirectionLong"]

            # 构建入场过滤器组合
            entry_filter_combined = [precomputed_data[0][name] for name in decoded_params["EntryFilters"]]
            # 构建入场信号组合
            entry_signal_combined = [precomputed_data[1][name] for name in decoded_params["EntrySignals"]]
            # 构建出场信号组合
            exit_signal_combined = [precomputed_data[2][name] for name in decoded_params["ExitSignals"]]
            # 处理持仓出场信号
            exit_positions_combined = decoded_params["ExitPositions"]

            # 生成持仓序列
            signal_arr, all_exit_result = generate_signal_array(
                open_arr=open_arr,
                high_arr=high_arr,
                low_arr=low_arr,
                close_arr=close_arr,
                entry_filter_combined=entry_filter_combined,
                entry_signal_combined=entry_signal_combined,
                exit_signal_combined=exit_signal_combined,
                exit_positions_combined=exit_positions_combined,
                entry_filter_vote_size=[len(decoded_params["EntryFilters"])],
                direction_long=direction_long,
                including_factor=including_factor
            )

            pos_arr = np.concatenate(([0], signal_arr[:-1]))

            # 计算回测指标
            jz_arr, metrics = compute_strategy_metrics(
                pos_arr=pos_arr,
                datetime_arr=datetime_arr,
                close_arr=close_arr,
                open_arr=open_arr,
                strategy_name=strategy_name,
                fees=backtest_config.get("fees"),
                rf=backtest_config.get("rf"),
                jz_mode=backtest_config.get("jz_mode"),
                sub_groups=sub_groups
            )

            if return_jz:
                if not metrics:
                    jz_arr_out = np.ones(len(datetime_arr))  # 无持仓时净值恒为 1（等价原标量 1.0 广播）
                else:
                    jz_arr_out = jz_arr
                return metrics, signal_arr, jz_arr_out, all_exit_result
            else:
                return metrics


        def compute_subperiod_groups(
                datetime_arr: np.ndarray,
                resample_rule: str = '1MS',
        ) -> List[Tuple[pd.Timestamp, np.ndarray]]:
            """预计算子周期分组的索引（每个窗口只需算一次）

            Args:
                datetime_arr: 时间序列
                resample_rule: 重采样规则（如 '1MS' = 月初）

            Returns:
                [(time_start, index_array), ...] 子周期分组列表
            """
            ts = pd.Series(np.arange(len(datetime_arr)), index=pd.DatetimeIndex(datetime_arr))

            sub_groups = []
            if resample_rule:
                for time_start, group in ts.resample(resample_rule, closed="left", label="left"):
                    if len(group) > 0:
                        sub_groups.append((time_start, group.values.astype(np.intp)))

            # 定义 resample_rule 参数时尽可能将 datetime_arr 分为三组，确保每段行情有不同的特点，且 bars 不至于太少
            # 当 TIME_LIST 以月末收尾时，需要去除仅有少量 bars 的第一组，防止聚类失败
            sub_groups = sub_groups[-3:]

            return sub_groups

    # ==================== 多进程回测与绘图 ====================

    _worker_context: Dict[str, Any] = {}  # 回测 worker 的公共数据容器（由 Pool initializer 注入）


    def _init_worker(
            precomputed_data: List[Dict[str, np.ndarray]],
            datetime_arr: np.ndarray,
            open_arr: np.ndarray,
            high_arr: np.ndarray,
            low_arr: np.ndarray,
            close_arr: np.ndarray,
            backtest_config: Dict,
            sub_groups: List[Tuple[pd.Timestamp, np.ndarray]]
    ) -> None:
        """Pool 工作进程初始化：把公共大对象注入 worker 全局，避免每个任务重复序列化"""
        _worker_context["precomputed_data"] = precomputed_data
        _worker_context["datetime_arr"] = datetime_arr
        _worker_context["open_arr"] = open_arr
        _worker_context["high_arr"] = high_arr
        _worker_context["low_arr"] = low_arr
        _worker_context["close_arr"] = close_arr
        _worker_context["backtest_config"] = backtest_config
        _worker_context["sub_groups"] = sub_groups


    def _run_single_strategy_task(single_stg_params: Dict) -> Tuple[str, Optional[Dict], Optional[np.ndarray], Optional[np.ndarray], Optional[Dict], str]:
        """在工作进程中评估单个策略。

        Returns:
            (strategy_name, metrics, signal_arr, jz_arr, exit_result, err_str)
            失败时 metrics/signal_arr/jz_arr/exit_result 为 None，err_str 为完整 traceback 字符串。
        """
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
                return_jz=True,  # 函数最终同时返回策略的持仓和净值
                including_factor=True  # 函数最终同时返回策略的各因子值
            )
            return strategy_name, metrics, signal_arr, jz_arr, exit_result, ""
        except Exception:
            return strategy_name, None, None, None, None, traceback.format_exc()


    _plot_context: Dict[str, Any] = {}  # 绘图 worker 的公共数据容器（由 Pool initializer 注入）


    def _init_plot_worker(
            all_signal_df: pd.DataFrame,
            all_jz_df: pd.DataFrame,
            all_metrics: pd.DataFrame,
            signal_id_dict: Dict[str, str],
            signal_func_dict: Dict[str, str],
            output_dir: str,
            code_id: str,
            signal_type: str,
            frequency: str,
            precomputed_data_plus: List[Dict[str, Any]],
            is_strategy_plot: bool,
    ) -> None:
        """Pool 工作进程初始化：注入绘图所需的公共大对象"""
        _plot_context["all_signal_df"] = all_signal_df
        _plot_context["all_jz_df"] = all_jz_df
        _plot_context["all_metrics"] = all_metrics
        _plot_context["signal_id_dict"] = signal_id_dict
        _plot_context["signal_func_dict"] = signal_func_dict
        _plot_context["output_dir"] = output_dir
        _plot_context["code_id"] = code_id
        _plot_context["signal_type"] = signal_type
        _plot_context["frequency"] = frequency
        _plot_context["precomputed_data_plus"] = precomputed_data_plus
        _plot_context["is_strategy_plot"] = is_strategy_plot


    def _render_single_strategy(single_stg_params: Dict) -> Tuple[str, str]:
        """为单个策略绘图并在浏览器显示（主进程串行调用或 Pool worker 调用共用）。

        Returns:
            (策略名, 错误信息)；成功时错误信息为空字符串。
        """
        stg_name = single_stg_params['StrategyName']
        direction_long = single_stg_params['DirectionLong']
        direction = "long" if direction_long else "short"
        try:
            all_signal_df = _plot_context["all_signal_df"]
            all_jz_df = _plot_context["all_jz_df"]
            all_metrics = _plot_context["all_metrics"]
            signal_id_dict = _plot_context["signal_id_dict"]
            signal_func_dict = _plot_context["signal_func_dict"]
            output_dir = _plot_context["output_dir"]
            CODE_ID = _plot_context["code_id"]
            SIGNAL_TYPE = _plot_context["signal_type"]
            FREQUENCY = _plot_context["frequency"]
            precomputed_data_plus = _plot_context["precomputed_data_plus"]
            IS_STRATEGY_PLOT = _plot_context["is_strategy_plot"]

            signal_series = all_signal_df[stg_name]
            jz_series = all_jz_df[stg_name]
            study_signal_name = signal_id_dict[stg_name]
            study_signal_func = signal_func_dict[stg_name]
            _output_dir = rf"{output_dir}\{study_signal_func}_{direction}"
            os.makedirs(_output_dir, exist_ok=True)
            signal_param = study_signal_name.split("^", 1)[1]
            output_path = os.path.join(
                _output_dir,
                f"{CODE_ID}_{FREQUENCY}_{SIGNAL_TYPE}_{direction}_{signal_param}.html"  # 加入 study_signal_func 后文件名长度可能超过上限
            )

            _metrics = all_metrics.loc[all_metrics["策略名称"] == stg_name].iloc[0, 3:26]
            long_signals = (signal_series == 1) & (signal_series.shift() != 1)
            short_signals = (signal_series == -1) & (signal_series.shift() != -1)
            close_long_signals = (signal_series == 0) & (signal_series.shift() == 1)
            close_short_signals = (signal_series == 0) & (signal_series.shift() == -1)
            if IS_STRATEGY_PLOT:  # 制作策略图（包含统计表格、净值和持仓等）

                # 创建子图
                fig = make_subplots(
                    rows=4,
                    cols=1,
                    shared_xaxes=True,  # 共享 x 轴
                    row_heights=[0.1, 0.2, 0.5, 0.2],  # 控制每行高度比例
                    subplot_titles=('统计表格', '累计净值和持仓', '价格与交易信号', '过滤因子'),
                    specs=[[{"type": "table"}], [{"secondary_y": True}], [{}], [{}]],  # 设置双 Y 轴
                    vertical_spacing=0.05,
                )
                # 第一张图
                fig.add_trace(go.Table(
                    header=dict(values=list(_metrics.index)),
                    cells=dict(values=list(_metrics)),
                ), row=1, col=1)
                # 第二张图
                fig.add_trace(
                    go.Scatter(
                        x=all_signal_df.index,
                        y=jz_series,
                        mode='lines',
                        name='累计净值',
                        line=dict(color='white', width=2)
                    ),
                    row=2,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=all_signal_df.index,
                        y=signal_series,
                        mode="lines",
                        line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                        fill="tozeroy",
                        fillcolor="rgba(0, 255, 0, 0.2)",
                        name="持仓",
                    ),
                    row=2,
                    col=1,
                    secondary_y=True
                )
                # 第三张图
                base_offset = (all_signal_df["high"] - all_signal_df["low"]).mean()
                open_offset = base_offset * 3.5  # 计算 K 线平均波幅，保证开仓和平仓标记悬空在 K 线外侧
                fig.add_trace(  # K线图
                    go.Candlestick(
                        x=all_signal_df.index,
                        open=all_signal_df["open"],
                        high=all_signal_df["high"],
                        low=all_signal_df["low"],
                        close=all_signal_df["close"],
                        name="K线"
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 开多
                    go.Scatter(
                        x=all_signal_df[long_signals].index,
                        y=all_signal_df.loc[long_signals, "low"] - open_offset,
                        mode="markers",
                        name="做多开仓",
                        marker=dict(
                            symbol="triangle-up",
                            size=12,
                            color="#00E676",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["开多"] * sum(long_signals),
                        hovertemplate="%{x}<br>开多<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 做空开仓
                    go.Scatter(
                        x=all_signal_df[short_signals].index,
                        y=all_signal_df.loc[short_signals, "high"] + open_offset,
                        mode="markers",
                        name="做空开仓",
                        marker=dict(
                            symbol="triangle-down",
                            size=12,
                            color="#FF1744",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["开空"] * sum(short_signals),
                        hovertemplate="%{x}<br>开空<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 多头平仓
                    go.Scatter(
                        x=all_signal_df[close_long_signals].index,
                        y=all_signal_df.loc[close_long_signals, "high"] + open_offset,
                        mode="markers",
                        name="多头平仓",
                        marker=dict(
                            symbol="x",
                            size=12,
                            color="#FF1744",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["平多"] * sum(close_long_signals),
                        hovertemplate="%{x}<br>平多<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 空头平仓
                    go.Scatter(
                        x=all_signal_df[close_short_signals].index,
                        y=all_signal_df.loc[close_short_signals, "low"] - open_offset,
                        mode="markers",
                        name="空头平仓",
                        marker=dict(
                            symbol="x",
                            size=12,
                            color="#00E676",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["平空"] * sum(close_short_signals),
                        hovertemplate="%{x}<br>平空<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                for filter_name in single_stg_params["EntrySignals"]:
                    pre_data_df = precomputed_data_plus[1][filter_name]["price^signal_bool"]
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df[pre_data_df].index,
                            y=all_signal_df.loc[pre_data_df, "low"] - open_offset * 2 if direction_long else
                            all_signal_df.loc[pre_data_df, "high"] + open_offset * 2,
                            mode="markers",
                            name=filter_name,
                            marker=dict(
                                symbol="0",
                                size=8
                            ),
                        ),
                        row=3,
                        col=1
                    )
                for filter_name in single_stg_params["ExitSignals"]:
                    pre_data_df = precomputed_data_plus[2][filter_name]["price^signal_bool"]
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df[pre_data_df].index,
                            y=all_signal_df.loc[pre_data_df, "high"] + open_offset * 2 if direction_long else
                            all_signal_df.loc[pre_data_df, "low"] - open_offset * 2,
                            mode="markers",
                            name=filter_name,
                            marker=dict(
                                symbol="0",
                                size=8
                            ),
                        ),
                        row=3,
                        col=1
                    )
                for filter_name in single_stg_params["ExitPositions"]:
                    pre_data_df = precomputed_data_plus[3][stg_name][filter_name]["price^signal_bool"]
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df[pre_data_df].index,
                            y=all_signal_df.loc[pre_data_df, "high"] + open_offset * 2 if direction_long else
                            all_signal_df.loc[pre_data_df, "low"] - open_offset * 2,
                            mode="markers",
                            name=filter_name,
                            marker=dict(
                                symbol="0",
                                size=8
                            ),
                        ),
                        row=3,
                        col=1
                    )
                # 第四张图
                for i, filter_name in enumerate(single_stg_params["EntryFilters"]):
                    pre_data_df = precomputed_data_plus[0][filter_name]["price^signal_bool"]
                    fig.add_trace(
                        go.Scatter(
                            x=all_signal_df.index,
                            y=pre_data_df * (i + 1),
                            mode="lines",
                            line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                            fill="tozeroy",
                            name=filter_name,
                        ),
                        row=4,
                        col=1
                    )
                # 全局交互与布局配置
                fig.update_xaxes(
                    rangeslider_visible=False,  # 关闭滑块
                    tickvals=all_signal_df.index[::50],  # 每30个点显示一个刻度
                    ticktext=all_signal_df["datetime"][::50],  # 显示日期
                    tickangle=-90,  # 旋转90度
                )
                fig.update_layout(
                    title=f"CODE_ID: {CODE_ID}, Frequency: {FREQUENCY}, DirectionLong: {direction_long}, StrategyName: {stg_name}",
                    hovermode='x unified',  # 鼠标悬停显示整条 X 轴数据
                    template="plotly_dark",  # 暗黑背景
                    paper_bgcolor="#121212",
                    plot_bgcolor="#1E1E1E",
                    legend=dict(
                        orientation="v",
                        yanchor="bottom",
                        y=0.9,
                        xanchor="right",
                        x=1.02,
                        font=dict(size=11, color="#E0E0E0")
                    ),
                    font=dict(color="#E0E0E0")
                )
                # 保存并在浏览器显示
                # fig.show(renderer="browser")
                fig.write_html(output_path)

            else:  # 制作因子图（包含信号指标等）

                if study_signal_name in single_stg_params["EntryFilters"]:
                    study_signal_type = 'filter'
                    single_signal_dict = precomputed_data_plus[0][study_signal_name]
                elif study_signal_name in single_stg_params["EntrySignals"]:
                    study_signal_type = 'entry'
                    single_signal_dict = precomputed_data_plus[1][study_signal_name]
                elif study_signal_name in single_stg_params["ExitSignals"]:
                    study_signal_type = 'exit'
                    single_signal_dict = precomputed_data_plus[2][study_signal_name]
                elif study_signal_name in single_stg_params["ExitPositions"]:
                    study_signal_type = 'exit'
                    single_signal_dict = precomputed_data_plus[3][stg_name][study_signal_name]
                else:
                    raise ValueError(f"{study_signal_name} 不是 {single_stg_params['StrategyName']} 的一个完整因子")

                fig_dict = {}
                for key in single_signal_dict.keys():
                    fig_id = key.split("^")[0]
                    fig_ax = fig_dict.setdefault(fig_id, [])
                    fig_ax.append(key)
                len_fig = len(fig_dict) + 2
                row_heights = [1 / len_fig] * len_fig
                row_heights[0] = min(row_heights[0], 0.1)
                subplot_titles = tuple(["dataframe", "position", "price"] + [i for i in fig_dict.keys() if i != "price"])
                specs = [[{"type": "table"}]] + [[{"secondary_y": True}]] * (len_fig - 1)
                # 创建子图
                fig = make_subplots(
                    rows=len_fig,
                    cols=1,
                    shared_xaxes=True,  # 共享 x 轴
                    row_heights=row_heights,  # 控制每行高度比例
                    subplot_titles=subplot_titles,  # 子图名称
                    specs=specs,  # 设置双 Y 轴
                    vertical_spacing=0.04,
                )
                # 第一张图
                fig.add_trace(
                    go.Table(
                        header=dict(values=list(_metrics.index)),
                        cells=dict(values=list(_metrics)),
                    ),
                    row=1,
                    col=1
                )
                # 第二张图
                fig.add_trace(
                    go.Scatter(
                        x=all_signal_df.index,
                        y=jz_series,
                        mode='lines',
                        name='累计净值',
                        line=dict(color='white', width=2)
                    ),
                    row=2,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=all_signal_df.index,
                        y=signal_series,
                        mode="lines",
                        line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                        fill="tozeroy",
                        fillcolor="rgba(0, 255, 0, 0.2)",
                        name="持仓",
                    ),
                    row=2,
                    col=1,
                    secondary_y=True
                )
                # 第三张图：K 线主图 + 优化箭头与间距后的信号标记
                base_offset = (all_signal_df["high"] - all_signal_df["low"]).mean()
                open_offset = base_offset * 3.5  # 计算 K 线平均波幅，保证开仓和平仓标记悬空在 K 线外侧
                fig.add_trace(  # K线图
                    go.Candlestick(
                        x=all_signal_df.index,
                        open=all_signal_df["open"],
                        high=all_signal_df["high"],
                        low=all_signal_df["low"],
                        close=all_signal_df["close"],
                        name="K线"
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 做多开仓
                    go.Scatter(
                        x=all_signal_df[long_signals].index,
                        y=all_signal_df.loc[long_signals, "low"] - open_offset,
                        mode="markers",
                        name="做多开仓",
                        marker=dict(
                            symbol="triangle-up",
                            size=12,
                            color="#00E676",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["开多"] * sum(long_signals),
                        hovertemplate="%{x}<br>开多<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 做空开仓
                    go.Scatter(
                        x=all_signal_df[short_signals].index,
                        y=all_signal_df.loc[short_signals, "high"] + open_offset,
                        mode="markers",
                        name="做空开仓",
                        marker=dict(
                            symbol="triangle-down",
                            size=12,
                            color="#FF1744",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["开空"] * sum(short_signals),
                        hovertemplate="%{x}<br>开空<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 多头平仓
                    go.Scatter(
                        x=all_signal_df[close_long_signals].index,
                        y=all_signal_df.loc[close_long_signals, "high"] + open_offset,
                        mode="markers",
                        name="多头平仓",
                        marker=dict(
                            symbol="x",
                            size=12,
                            color="#FF1744",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["平多"] * sum(close_long_signals),
                        hovertemplate="%{x}<br>平多<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                fig.add_trace(  # 空头平仓
                    go.Scatter(
                        x=all_signal_df[close_short_signals].index,
                        y=all_signal_df.loc[close_short_signals, "low"] - open_offset,
                        mode="markers",
                        name="空头平仓",
                        marker=dict(
                            symbol="x",
                            size=12,
                            color="#00E676",
                            line=dict(width=1.5, color="#FFFFFF"),
                        ),
                        text=["平空"] * sum(close_short_signals),
                        hovertemplate="%{x}<br>平空<br>价格: %{y:.2f}<extra></extra>",
                    ),
                    row=3,
                    col=1,
                )
                # 其他图与指标绘制
                for subplot_id, fig_id in enumerate(subplot_titles):
                    key_list = fig_dict.get(fig_id, [])

                    if fig_id == "price":
                        for key in key_list:
                            single_signal_series = single_signal_dict[key]
                            if key == "price^signal_bool":
                                if study_signal_type == "filter":
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df.index,
                                            y=single_signal_series.astype(int),
                                            mode="lines",
                                            line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                                            fill="tozeroy",
                                            fillcolor="rgba(255, 179, 0, 0.2)",
                                            name=key,
                                        ),
                                        row=3,
                                        col=1,
                                        secondary_y=True
                                    )
                                elif study_signal_type == "entry":
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df[single_signal_series].index,
                                            y=all_signal_df.loc[
                                                  single_signal_series, "low"] - open_offset * 2 if direction_long else
                                            all_signal_df.loc[single_signal_series, "high"] + open_offset * 2,
                                            mode="markers",
                                            name=key,
                                            marker=dict(
                                                symbol="0",
                                                size=8
                                            ),
                                        ),
                                        row=3,
                                        col=1
                                    )
                                else:  # "exit"
                                    fig.add_trace(
                                        go.Scatter(
                                            x=all_signal_df[single_signal_series].index,
                                            y=all_signal_df.loc[
                                                  single_signal_series, "high"] + open_offset * 2 if direction_long else
                                            all_signal_df.loc[single_signal_series, "low"] - open_offset * 2,
                                            mode="markers",
                                            name=key,
                                            marker=dict(
                                                symbol="0",
                                                size=8
                                            ),
                                        ),
                                        row=3,
                                        col=1
                                    )
                            else:
                                fig.add_trace(
                                    go.Scatter(
                                        x=all_signal_df.index,
                                        y=single_signal_series,
                                        mode="lines",
                                        name=key,
                                        line=dict(width=1.5)
                                    ),
                                    row=3,
                                    col=1,
                                )
                    else:
                        bool_signal_id = 0
                        for key in key_list:
                            single_signal_series = single_signal_dict[key]
                            if isinstance(single_signal_series, (int, float)):
                                fig.add_trace(
                                    go.Scatter(
                                        x=all_signal_df.index,
                                        y=[single_signal_series] * len(all_signal_df),
                                        mode="lines",
                                        line=dict(width=1.5),
                                        name=key,
                                    ),
                                    row=subplot_id + 1,
                                    col=1,
                                )
                            elif single_signal_series.dtype == bool:
                                bool_signal_id += 1
                                fig.add_trace(
                                    go.Scatter(
                                        x=all_signal_df.index,
                                        y=single_signal_series.astype(int) * bool_signal_id,
                                        mode="lines",
                                        line=dict(width=0, shape="hv"),  # hv 表示阶梯线
                                        fill="tozeroy",
                                        name=key,
                                    ),
                                    row=subplot_id + 1,
                                    col=1,
                                )
                            else:
                                fig.add_trace(
                                    go.Scatter(
                                        x=all_signal_df.index,
                                        y=single_signal_series,
                                        mode="lines",
                                        line=dict(width=1.5),
                                        name=key,
                                    ),
                                    row=subplot_id + 1,
                                    col=1,
                                )
                # 全局交互与布局配置
                fig.update_layout(
                    title=f"CODE_ID: {CODE_ID}, Frequency: {FREQUENCY}, DirectionLong: {direction_long}, StrategyName: {stg_name}",
                    hovermode="x unified",  # 鼠标悬停显示整条 X 轴数据
                    template="plotly_dark",  # 暗黑背景
                    paper_bgcolor="#121212",
                    plot_bgcolor="#1E1E1E",
                    legend=dict(
                        orientation="v",
                        yanchor="bottom",
                        y=0.9,
                        xanchor="right",
                        x=1.02,
                        font=dict(size=11, color="#E0E0E0")
                    ),
                    font=dict(color="#E0E0E0")
                )
                fig.update_xaxes(
                    rangeslider_visible=False,  # 关闭滑块
                    tickvals=all_signal_df.index[::50],
                    ticktext=all_signal_df["datetime"][::50],
                    tickangle=-90,  # 旋转90度
                )
                # 保存并在浏览器显示
                # fig.show(renderer="browser")
                fig.write_html(output_path)
            return stg_name, ""
        except Exception:
            return stg_name, traceback.format_exc()


    def run_multi_strategy(
            mp_num_workers: int,
            decoded_params: List[Dict | str],
            backtest_config: Dict,
            market_path: str,
            resample_rule: str,
            buffer_days: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        多策略回测入口：对给定策略列表逐一回测。

        Returns: 指标列表, 持仓DataFrame, 净值DataFrame, 策略名称列表)
        """
        # 加载数据
        logger.info("正在加载市场数据...")
        start = pd.to_datetime(backtest_config["start_date"],utc=1)
        end = pd.to_datetime(backtest_config["end_date"],utc=1)
        market_df_full = load_market_data(start, end, market_path, buffer_days)
        # 预切片市场数据到目标回测时间段
        dt_arr = market_df_full["datetime"].values
        period_indices = np.where(
            (dt_arr >= np.datetime64(start))
            & (dt_arr < np.datetime64(end))
        )[0]
        datetime_arr = dt_arr[period_indices]
        open_arr = market_df_full["open"].values[period_indices]
        high_arr = market_df_full["high"].values[period_indices]
        low_arr = market_df_full["low"].values[period_indices]
        close_arr = market_df_full["close"].values[period_indices]
        # 策略拆解信号 & 预计算
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        precomputed_full, precomputed_full_plus = prepare_precomputed_data(
                        market_df_full=market_df_full,
                        signals_to_precompute=signals_to_precompute,
                        including_factor=True  # 函数最终同时返回策略的各因子值
                    )
        precomputed_data = filter_to_period(
            precomputed_full=precomputed_full,
            period_cond=period_indices
        )
        precomputed_data_plus = [{signal_name:
            {
                sub_signal_name: sub_signal_arr if isinstance(sub_signal_arr, (float, int)) else sub_signal_arr[period_indices] for sub_signal_name, sub_signal_arr in signal_result.items()
            } for signal_name, signal_result in sub_dict.items()
        } for sub_dict in precomputed_full_plus]
        # 子周期分组切片
        sub_groups = compute_subperiod_groups(
            datetime_arr=datetime_arr,
            resample_rule=resample_rule,
        )
        # 逐策略回测
        all_metrics = []
        signal_cols: Dict[str, np.ndarray] = {}  # 策略名 -> 持仓数组
        jz_cols: Dict[str, np.ndarray] = {}  # 策略名 -> 净值数组
        processed_raw_strategies = set()

        progress_bar = tqdm(total=len(all_stg_params), desc='回测')
        if mp_num_workers>1:
            stg_params_by_name = {p["StrategyName"]: p for p in all_stg_params}

            def collect_result(result):
                """异步结果回调（由 Pool 的结果线程在主进程中串行调用，无需加锁）"""
                strategy_name, metrics, signal_arr, jz_arr, exit_result, err_str = result
                progress_bar.update(1)
                if not metrics:
                    return
                all_metrics.append(metrics)
                if stg_params_by_name[strategy_name]["ExitPositions"]:
                    sub_pre_data_plus = precomputed_data_plus[3].setdefault(strategy_name, {})
                    exit_pos = stg_params_by_name[strategy_name]["ExitPositions"][0]
                    value = exit_result.pop(exit_pos)
                    sub_pre_data_plus[exit_pos] = value

                signal_cols[strategy_name] = signal_arr
                jz_cols[strategy_name] = jz_arr

            # 公共大数据经 Pool initializer 一次性注入各 worker，任务只传轻量的策略参数
            pool = Pool(
                processes=mp_num_workers,
                initializer=_init_worker,
                initargs=(precomputed_data, datetime_arr, open_arr, high_arr, low_arr, close_arr,
                          backtest_config, sub_groups),
            )
            for idx, single_stg_params in enumerate(all_stg_params):
                strategy_name = single_stg_params.get("StrategyName", "")

                if strategy_name in processed_raw_strategies:
                    progress_bar.update(1)
                    logger.info(f"  → 跳过重复策略（索引{idx}）: {strategy_name[:50]}...")
                    continue
                processed_raw_strategies.add(strategy_name)

                pool.apply_async(
                    _run_single_strategy_task,
                    args=(single_stg_params,),
                    callback=collect_result,
                )
            pool.close()
            pool.join()
        else:
            worker_func = partial(
                evaluate_single_strategy,
                datetime_arr=datetime_arr,
                open_arr=open_arr,
                high_arr=high_arr,
                low_arr=low_arr,
                close_arr=close_arr,
                precomputed_data=precomputed_data,
                backtest_config=backtest_config,
                sub_groups=sub_groups,
                return_jz=True,  # 函数最终同时返回策略的持仓和净值
                including_factor=True  # 函数最终同时返回策略的各因子值
            )

            for idx, single_stg_params in enumerate(all_stg_params):
                strategy_name = single_stg_params.get("StrategyName", "")
                progress_bar.update(1)

                if strategy_name in processed_raw_strategies:
                    logger.info(f"  → 跳过重复策略（索引{idx}）: {strategy_name[:50]}...")
                    continue
                processed_raw_strategies.add(strategy_name)
                try:
                    metrics, signal_arr, jz_arr, exit_result = worker_func(decoded_params=single_stg_params)
                except Exception as e:
                    # traceback.print_exc()
                    # logger.error(f"策略回测失败：{strategy_name}", exc_info=True)
                    raise e
                if not metrics:
                    continue
                all_metrics.append(metrics)
                if single_stg_params["ExitPositions"]:
                    sub_pre_data_plus = precomputed_data_plus[3].setdefault(strategy_name, {})
                    exit_pos = single_stg_params["ExitPositions"][0]
                    value = exit_result.pop(exit_pos)
                    sub_pre_data_plus[exit_pos] = value

                signal_cols[strategy_name] = signal_arr
                jz_cols[strategy_name] = jz_arr

        progress_bar.close()
        all_metrics = pd.DataFrame(all_metrics)
        base_dict = {"datetime": datetime_arr, "open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr}
        all_signal_df = pd.DataFrame({**base_dict, **signal_cols})
        all_jz_df = pd.DataFrame({**base_dict, **jz_cols})

        return all_metrics, all_signal_df, all_jz_df, all_stg_params, precomputed_data_plus

# 过滤信号筛选
if True:

    import matplotlib as mpl

    mpl.rcParams['font.family'] = 'SimHei'  # 显示中文
    mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from tqdm import tqdm
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from scipy.stats import f_oneway


    # =====================================================================    # 回测窗口生成    # =====================================================================

    def generate_backtest_windows(
            start: datetime,
            end: datetime,
            roll_months: int = 4,
            step_months: int = 1,
            time_list: Optional[List] = None
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """生成回测窗口列表

        滚动窗口，窗口大小为 roll_months 个月，每次滑动 step_months 个月。
        例如 roll_months=3, step_months=1: 2~5, 3~6, 4~7 ...

        Args:
            start: 起始时间
            end: 结束时间
            roll_months: 滚动回看周期月数
            step_months: 滚动步长月数
            time_list: 自定义起止时间

        Returns:
            [(window_start, window_end), ...] 窗口列表
        """
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        if time_list:
            windows = [(pd.Timestamp(i), pd.Timestamp(j)) for i, j in time_list]
        else:
            windows = []
            current = start_ts

            while current < end_ts:
                window_end = current + pd.DateOffset(months=roll_months)
                if window_end > end_ts:
                    break
                windows.append((current, window_end))
                current = current + pd.DateOffset(months=step_months)

        return windows


    # =====================================================================    # 筛选逻辑    # =====================================================================

    def winsorize(data: np.ndarray, qrange: tuple = (0.01, 0.99)) -> np.ndarray:
        """
        百分位去极值
        """
        data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
        data_clean = np.where(np.isinf(data), np.nan, data)  # 处理无穷值
        lower_q, upper_q = qrange[0], qrange[1]
        lower = np.nanpercentile(data_clean, lower_q * 100, axis=0)
        upper = np.nanpercentile(data_clean, upper_q * 100, axis=0)
        return np.clip(data, lower, upper)


    def normalize(data: np.ndarray) -> np.ndarray:
        """
        归一化处理 (Min-Max)
        """
        data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
        data_min = np.nanmin(data, axis=0)
        data_max = np.nanmax(data, axis=0)
        max_min = data_max - data_min
        if isinstance(max_min, np.ndarray):
            max_min = np.where(max_min < 1e-12, 1, max_min)
        elif max_min < 1e-12:
            max_min = 1
        return (data - data_min) / max_min


    def standardize(data: np.ndarray) -> np.ndarray:
        """
        标准化处理 (Z-score)
        """
        data = np.asarray(data)  # 避免 DataFrame/Series 触发 numpy->pandas 委托（clip/where 降级警告）
        mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0)
        if isinstance(std, np.ndarray):
            std = np.where(std < 1e-12, 1, std)
        elif std < 1e-12:
            std = 1
        return (data - mean) / std


    def evaluate_signals(
            results_df: pd.DataFrame,
            constraint_config: List[Dict],
            score_config: Dict[str, float]
    ) -> pd.DataFrame:
        """
        先硬性约束，再打分

        Args:
            results_df: 所有参数组合的回测结果
            constraint_config: 硬性约束条件
            score_config: 打分权重

        Returns:
            打分后的结果 DataFrame
        """
        # 硬性约束
        cond_list = [pd.Series([True] * len(results_df), index=results_df.index, name=0)]
        for obj_config in constraint_config:
            column_name = obj_config['name']
            column_threshold = obj_config["threshold"]
            column_direction = obj_config["direction"]
            if column_direction == -1:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数", "交易成本占比%"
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

        # 打分
        rank_list = [pd.Series([0] * len(_results_df), index=_results_df.index, name=0)]
        for column_name, column_weight in score_config.items():
            if column_name.endswith("交易次数"):
                ori_series = np.sqrt(_results_df[column_name])
            else:
                ori_series = _results_df[column_name]
            # 标准化后加权
            if False:
                rank_series = ori_series.rank(pct=True, method="average", ascending=True) * column_weight
            else:
                rank_values = standardize(winsorize(ori_series.values, qrange=(0.001, 0.999)))
                rank_series = pd.Series(rank_values, index=ori_series.index, name=ori_series.name) * column_weight
            rank_list.append(rank_series)
        _results_df['score'] = pd.DataFrame(rank_list).sum(axis=0)

        return _results_df


    def find_cluster_structure(
            metrics_df: pd.DataFrame,
            n_clusters: int,
            max_clusters: int,
            n_per_cluster: int,
            col_clusters: list[str],
            is_plot: bool = False
    ):
        """
        KMeans 聚类算法

        Parameters:
        -----------
        metrics_df: pd.DataFrame
            每组参数的评价序列
        n_clusters: int
            分组数
        max_clusters: int
            根据打分筛选组数
        n_per_cluster: int
            每组保留策略数量
        col_clusters: int
            分组依据
        is_plot: bool
            可视化（用于优化参数）

        Returns:
        --------
        results_df : pd.DataFrame
            高原
        """
        # 聚类准备
        _metrics_df = metrics_df.copy()
        _df = _metrics_df[col_clusters]
        _col_clusters = _df.columns[np.all(np.isfinite(_df), axis=0)]  # 剔除存在空值的列（例如 "2026-04-01+累计收益率%"）
        _df = _metrics_df[_col_clusters]
        _n_clusters = min(len(np.unique(_df, axis=0)), n_clusters)  # 至少能分成的组数
        scaled_features = standardize(_df.values)  # 标准化
        # KMeans 聚类
        kmeans = KMeans(n_clusters=_n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_features)
        _metrics_df['cluster'] = clusters
        clusters_list = (_metrics_df.groupby('cluster')['score'].mean()
                         .nlargest(max_clusters).index.tolist())
        results_df = (_metrics_df[_metrics_df['cluster'].isin(clusters_list)]
                      .sort_values(['score'], ascending=False)
                      .groupby('cluster').head(n_per_cluster))
        # 可视化（用于优化参数）
        if is_plot:
            # 画图研究分析聚类逻辑
            index = _metrics_df.index
            feature_df = pd.DataFrame(scaled_features, index=index, columns=_col_clusters)
            inertia_list = []
            silhouettes = []
            clusters_range = range(5, 12)
            for n_cluster in clusters_range:
                # KMeans 聚类
                kmeans = KMeans(n_clusters=n_cluster, random_state=42)
                clusters = kmeans.fit_predict(scaled_features)
                feature_df['cluster'] = clusters
                # Inertia: 每个策略到它所属簇中心的距离的平方和，随 n_cluster 单调递减。
                inertia_list.append(kmeans.inertia_)
                # 轮廓系数(Silhouette Score): 基于簇内紧密度和簇间分离度计算，取值范围为 [-1, 1] ，接近 1 聚类效果极佳，反之极差。
                silhouettes.append(silhouette_score(scaled_features, clusters))
                # 计算 ANOVA （观察每个特征总贡献度）
                feature_names = feature_df.columns[:-1]  # 去掉'cluster'列
                anova_results = []
                for feat in feature_names:
                    groups = [feature_df[feature_df['cluster'] == c][feat].values for c in range(n_cluster)]
                    f_stat, p_val = f_oneway(*groups)
                    anova_results.append({'Feature': feat, 'F_Statistic': f_stat, 'P_Value': p_val})
                anova_results.sort(key=lambda x: x['F_Statistic'], reverse=True)
                # 画雷达图 （观察每组的每个特征贡献度）
                group_means = feature_df.groupby('cluster').mean().nlargest(3, '累计收益率%')
                logger.info(group_means)
            # 画图（通过肘部法则寻点（边际收益递减的点）或轮廓系数寻点）
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.plot(clusters_range, inertia_list, 'bo-')
            ax1.set_xlabel('n_clusters')
            ax1.set_ylabel('Inertia')
            ax1.set_title('肘部法则')
            ax2.plot(clusters_range, silhouettes, 'ro-')
            ax2.set_xlabel('n_clusters')
            ax2.set_ylabel('Silhouette Score')
            ax2.set_title('轮廓系数')

        return results_df



    def evaluate_single_signal_multi_periods(
            signal_name,
            signal_id_list,
            direction,
            signal_type,
            market_df_full,
            generate_signal_ids,
            all_params_entry_filters,
            all_params_exit_signals,
            all_params_exit_positions,
            window_periods,
            resample_rule,
            backtest_config,
            constraint_config,
            score_config,
            cluster_config,
            entry_filters: list[str],
            entry_signals: list[str],
            exit_signals: list[str],
            exit_positions: list[str],
    ):
        """单个 signal 的预计算 + 全窗口评估（多进程工作函数）

        将原来 main() 中内层循环整体封装，使每个 signal 可以独立并行执行。

        Args:
            signal_name,       # str
            signal_id_list,    # List[str]
            market_df_full,    # pd.DataFrame
            window_periods,    # Dict[str, np.ndarray]
            backtest_config,   # Dict[str, float]

        Returns:
            signal_window_metrics
        """
        dt_arr = market_df_full["datetime"].values
        open_arr = market_df_full["open"].values
        high_arr = market_df_full["high"].values
        low_arr = market_df_full["low"].values
        close_arr = market_df_full["close"].values

        # 获取所有策略配置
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
            # _exit_signals = []
            # for func_name in exit_signals:
            #     if func_name in all_params_exit_signals.keys():
            #         _exit_signals.extend(generate_signal_ids(func_name, all_params_exit_signals[func_name]))
            #     else:
            #         _exit_signals.append(func_name)
            _exit_positions = []
            for func_name in exit_positions:
                if func_name in all_params_exit_positions.keys():
                    _exit_positions.extend(generate_signal_ids(func_name, all_params_exit_positions[func_name]))
                else:
                    _exit_positions.append(func_name)
            for signal_id in signal_id_list:
                for entry_filter_id in _entry_filters:
                    # for exit_signal_id in _exit_signals:
                    for exit_position_id in _exit_positions:
                        decoded_params.append({"EntryFilters": [entry_filter_id],
                                               "EntrySignals": [signal_id] + entry_signals,
                                               "ExitSignals": exit_signals,
                                               "ExitPositions": [exit_position_id],
                                               "Direction": direction})
        # 策略拆解信号 & 预计算
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        precomputed_full, _ = prepare_precomputed_data(
            market_df_full=market_df_full,
            signals_to_precompute=signals_to_precompute
        )
        signal_window_metrics = []
        for window_label, window_indices in window_periods.items():
            logger.debug(f"  {signal_name}: 窗口 {window_label} 开始信号评估")

            # 对每个窗口评估
            if window_indices is None or len(window_indices) == 0:
                continue
            _datetime_arr = dt_arr[window_indices]
            _open_arr = open_arr[window_indices]
            _high_arr = high_arr[window_indices]
            _low_arr = low_arr[window_indices]
            _close_arr = close_arr[window_indices]
            # 信号切片
            precomputed_data = filter_to_period(precomputed_full, window_indices)
            # 子周期分组切片
            sub_groups = compute_subperiod_groups(
                datetime_arr=_datetime_arr,
                resample_rule=resample_rule,
            )
            # 聚类参数的调整
            _col_clusters = []
            for col in cluster_config.get("col_clusters"):
                if "resample" in col:
                    c = col.split("+")[-1]
                    _col_clusters.extend([f"{i[0]:%Y-%m-%d}+{c}" for i in sub_groups])
                else:
                    _col_clusters.append(col)

            worker_func = partial(
                evaluate_single_strategy,
                datetime_arr=_datetime_arr,
                open_arr=_open_arr,
                high_arr=_high_arr,
                low_arr=_low_arr,
                close_arr=_close_arr,
                precomputed_data=precomputed_data,
                backtest_config=backtest_config,
                sub_groups=sub_groups,
                return_jz=False
            )

            window_eval_metrics = []
            for single_stg_params in all_stg_params:
                signal_id = single_stg_params.get("EntryFilters")[0] if signal_type == "filters" else \
                    single_stg_params.get("EntrySignals")[0]

                try:
                    metrics = worker_func(decoded_params=single_stg_params)
                except Exception as e:
                    # traceback.print_exc()
                    # logger.error(f"{signal_id} 存在报错，跳过")
                    raise e
                else:
                    if not metrics:
                        continue
                    # 添加 signal 信息
                    metrics["signal_id"] = signal_id
                    metrics["signal_func"] = signal_name
                    signal_param = signal_id.split("^")[1:]
                    for i, value in enumerate(signal_param):
                        metrics[f"param_{i}"] = value
                    # 添加 window 信息
                    metrics['window_label'] = window_label
                    # 添加方向信息
                    metrics['direction'] = direction

                    window_eval_metrics.append(metrics)

            if len(window_eval_metrics) == 0:
                logger.debug(f"  ⚠ {signal_name}: 窗口 {window_label} 的信号评估无结果")
                continue
            else:
                logger.debug(f"  ✓ {signal_name}: 窗口 {window_label} 开始过滤筛选打分")
            window_eval_metrics = pd.DataFrame(window_eval_metrics)

            # 硬性约束和评分
            # "持仓比率": 0.3~0.6
            # "均持bars": >30
            # "持仓稳定性": >1
            metrics_df = evaluate_signals(window_eval_metrics, constraint_config, score_config)
            if metrics_df.empty:
                logger.debug(f"  ⚠ {signal_name}: 窗口 {window_label} 的信号硬性约束后无结果")
                continue
            else:
                logger.debug(f"  ✓ {signal_name}: 窗口 {window_label} 开始聚类分组筛选最佳参数")

            # 对每个窗口筛选最佳参数
            group_best = find_cluster_structure(
                metrics_df=metrics_df,
                n_clusters=cluster_config.get('n_clusters'),  # 分组数
                max_clusters=cluster_config.get('max_clusters'),  # 根据打分筛选组数
                n_per_cluster=cluster_config.get('n_per_cluster'),  # 每组保留策略数量
                col_clusters=_col_clusters,  # 分组依据
                is_plot=False
            )
            if group_best.empty:
                continue
            signal_window_metrics.append(group_best)

        return signal_window_metrics

    def std_out(df: pd.DataFrame,N1 = 5,N2 = 20):
        high0 = df['high'].values
        std = talib.STDDEV(df['close'].values,100)
        ma1 = talib.SMA(std,N1)
        ma2 = talib.SMA(std,N2)
        exit_signals = crossunder(ma1,ma2)
        exit_signals = (exit_signals).astype(int)
        exit_sum = rolling_func(exit_signals,20,'sum')

        up = talib.MAX(high0,20)
        up = shift_numpy(up,1)
        exit_signals = (high0 > up) & (exit_sum >0)

        return {"price^signal_bool": exit_signals}
    def std_out2(df: pd.DataFrame,N1 = 5,N2 = 20):
        high0 = df['high'].values
        std = talib.STDDEV(df['close'].values,100)
        ma1 = talib.SMA(std,N1)
        ma2 = talib.SMA(std,N2)
        exit_signals = crossunder(ma1,ma2)
        exit_signals = (exit_signals).astype(int)
        exit_sum = rolling_func(exit_signals,20,'sum')

        up = talib.MAX(high0,20)
        up = shift_numpy(up,1)
        exit_signals = (high0 > up) & (exit_sum >0)

        return {"price^signal_bool": exit_signals}

    # ===================================================================== 主程序 =====================================================================

    def run_main_evaluate_signals(filter_config):
        """
        筛选过滤信号的主函数

        Args:
            filter_config: 筛选配置字典，包含所有回测参数
        """
        # 基础配置
        SAVE_DIR = filter_config["save_dir"]
        USE_MULTIPROCESSING = filter_config["use_multiprocessing"]
        MP_NUM_WORKERS = filter_config["mp_num_workers"]
        # 数据配置
        CODE_IDS = filter_config["code_ids"]
        FREQUENCYS = filter_config["frequencys"]
        # 信号配置
        SIGNAL_TYPE = filter_config["signal_type"]
        ENTRY_FILTERS = filter_config["entry_filters"]
        ENTRY_SIGNALS = filter_config["entry_signals"]
        EXIT_SIGNALS = filter_config["exit_signals"]
        EXIT_POSITIONS = filter_config["exit_positions"]
        # 时间配置
        TEST_START = filter_config["test_start"]
        TEST_END = filter_config["test_end"]
        BUFFER_DAYS = filter_config["buffer_days"]
        # 回测配置
        BACKTEST_CONFIG = filter_config["backtest_config"]
        # 筛选配置
        SCORE_CONFIG = filter_config["score_config"]
        CLUSTER_CONFIG = filter_config["cluster_config"]
        upper_warning = filter_config.get("upper_warning", 10000)
        lower_warning = filter_config.get("lower_warning", 300)

        # ==================== 信号参数构建 ====================
        # 参数数量检查函数
        def check_params_count(test_signals: Dict, upper_limit, lower_limit):
            """检查信号参数数量是否在合理范围内"""
            for key, value in test_signals.items():
                param_count = len(value)
                if param_count > upper_limit:
                    logger.warning(f"参数过多警告: {key}: {param_count} 个")
                elif param_count < lower_limit:
                    logger.warning(f"参数过少警告: {key}: {param_count} 个")
                else:
                    logger.debug(f"参数正常: {key}: {param_count} 个")
            return test_signals

        # 生成最终测试信号字典
        # TEST_SIGNALS 直接来自 filter_config["test_signals"]：{方向: {信号名: 参数源}}
        TEST_SIGNALS = {
            _d: check_params_count({k: generate_signal_ids(k, v) for k, v in _srcs.items()}, upper_warning, lower_warning)
            for _d, _srcs in filter_config["test_signals"].items()
        }

        # ==================== 主循环：频率遍历 ====================
        for FREQUENCY in FREQUENCYS:
            # 获取当前频率配置
            freq_config = filter_config["frequency_configs"].get(FREQUENCY)
            if not freq_config:
                logger.error(f"不支持的频率: {FREQUENCY}")
                continue

            # 从配置中提取参数
            ROLL_MONTHS = freq_config["roll_months"]
            STEP_MONTHS = freq_config["step_months"]
            TIME_LIST = freq_config["time_list"]
            RESAMPLE_RULE = freq_config["resample_rule"]
            CONSTRAINT_CONFIG = freq_config["constraint_config"]

            # 输出目录设置
            WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{ROLL_MONTHS}_{STEP_MONTHS}"
            OUTPUT_DIR = rf"{SAVE_DIR}\{FREQUENCY}\{SIGNAL_TYPE}_results"
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            # 更新窗口标签（添加滚动参数）
            TIME_LIST = TIME_LIST[-1:]  # 使用最后一个时间窗口

            # ==================== 窗口生成和回测 ====================
            # 生成回测窗口
            backtest_windows = generate_backtest_windows(
                TEST_START, TEST_END, ROLL_MONTHS, STEP_MONTHS, TIME_LIST
            )
            logger.info(
                f"回测模式: 滚动回测，共 {len(backtest_windows)} 个窗口"
                f"（每 {STEP_MONTHS} 个月滚动一次，每次回看 {ROLL_MONTHS} 个月）："
            )
            for i, (ws, we) in enumerate(backtest_windows):
                logger.info(f"  窗口 {i}: {ws:%Y-%m-%d %H:%M:%S} ~ {we:%Y-%m-%d %H:%M:%S}")
            logger.info(f"  强约束配置: {CONSTRAINT_CONFIG}")

            n_codes = len(CODE_IDS)
            for i_code, code_id in enumerate(CODE_IDS):
                logger.info("=" * 80)
                logger.info(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {FREQUENCY}  —  滚动回测")
                logger.info("=" * 80)

                # --- 步骤1：加载市场数据，并切片滚动回测窗口 ---
                logger.info("加载市场数据...")
                market_path = get_market_data_path(code_id, FREQUENCY)
                market_df_full = load_market_data(
                    start=TEST_START,
                    end=TEST_END,
                    market_path=market_path,
                    buffer_days=BUFFER_DAYS,
                )
                dt_arr = market_df_full["datetime"].values
                logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  已加载 {len(market_df_full)} 条市场数据")

                # 预切片市场数据
                window_periods = {}
                for window_start, window_end in backtest_windows:
                    window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"

                    # 预切片市场数据（每个窗口只做一次 DataFrame 切片）
                    window_indices = np.where(
                        (dt_arr >= np.datetime64(window_start))
                        & (dt_arr < np.datetime64(window_end))
                    )[0]
                    if len(window_indices) == 0:
                        logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  窗口: {window_label} 切片无数据")
                        continue
                    else:
                        window_periods[window_label] = window_indices
                        logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口: {window_label} 切片完成")

                # --- 步骤2：计算并筛选 signal 信号 ---
                logger.info("计算并筛选 signal 信号...")
                if code_id.startswith("基差"):
                    BACKTEST_CONFIG["jz_mode"] = "b"
                worker_func = partial(evaluate_single_signal_multi_periods,
                                      signal_type=SIGNAL_TYPE,
                                      market_df_full=market_df_full,
                                      generate_signal_ids=generate_signal_ids,
                                      all_params_entry_filters=all_params_entry_filters,
                                      all_params_exit_signals=all_params_exit_signals,
                                      all_params_exit_positions=all_params_exit_positions,
                                      window_periods=window_periods,
                                      resample_rule=RESAMPLE_RULE,
                                      backtest_config=BACKTEST_CONFIG,
                                      constraint_config=CONSTRAINT_CONFIG,
                                      score_config=SCORE_CONFIG,
                                      cluster_config=CLUSTER_CONFIG,
                                      entry_filters=ENTRY_FILTERS,
                                      entry_signals=ENTRY_SIGNALS,
                                      exit_signals=EXIT_SIGNALS,
                                      exit_positions=EXIT_POSITIONS
                                      )

                # 可选多进程并行评估
                all_signal_window_metrics = []
                test_signals_num = len(TEST_SIGNALS["long"]) + len(TEST_SIGNALS["short"])
                progress_bar = tqdm(total=test_signals_num, desc=f"品种: {code_id} {FREQUENCY}")

                if USE_MULTIPROCESSING:
                    def tianjia(results):
                        all_signal_window_metrics.extend(results)
                        progress_bar.update(1)



                    with Pool(processes=MP_NUM_WORKERS) as pool:
                        for direction, test_signals_dict in TEST_SIGNALS.items():
                            for signal_name, signal_id_list in test_signals_dict.items():
                                pool.apply_async(worker_func, args=(signal_name, signal_id_list, direction),
                                                 callback=partial(tianjia),
                                                 error_callback=lambda e: print(f"{signal_name}::Error occurred: {e}"), )
                        pool.close()
                        pool.join()  # 依然建议显式加入，等待所有任务完成
                else:
                    # 单进程评估
                    for direction, test_signals_dict in TEST_SIGNALS.items():
                        for signal_name, signal_id_list in test_signals_dict.items():
                            progress_bar.set_postfix(direction=direction, signal_name=signal_name)
                            signal_window_metrics = worker_func(
                                signal_name, signal_id_list, direction)
                            all_signal_window_metrics.extend(signal_window_metrics)
                            progress_bar.update(1)
                progress_bar.close()

                if len(all_signal_window_metrics) == 0:
                    logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  无结果")
                    continue
                else:
                    logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  开始相关性去重")

                # --- 步骤3：相关性去重并保存 signal 信号 ---
                logger.info("相关性去重并保存 signal 信号...")
                all_signal_window_metrics = pd.concat(
                    all_signal_window_metrics, join='outer', ignore_index=True
                )
                all_window_best_df = []
                for window_label, window_df in all_signal_window_metrics.groupby('window_label'):

                    window_best_df = []
                    for direction, window_direction_df in window_df.groupby('direction'):

                        window_best_num = len(window_direction_df)
                        if window_best_num == 0:
                            logger.info(f"  ⚠ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 无结果")
                            continue
                        elif window_best_num == 1:
                            logger.info(
                                f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 只剩 1 个结果, 跳过相关性去重")
                            group_best = window_direction_df
                        else:
                            logger.info(
                                f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 有 {window_best_num} 个结果，开始按相关性去重")
                            group_best = window_direction_df
                            logger.info(
                                f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} [{direction}] 筛选最佳参数剩余 {len(group_best)} 个结果")

                        window_best_df.append(group_best)

                    if not window_best_df:
                        logger.info(
                            f"  ⚠   ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} 的 long 和 short 均无结果，跳过")
                        continue
                    else:
                        logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY}  —  窗口 {window_label} 开始保存结果")

                    # 合并到最终结果
                    window_best_df = pd.concat(window_best_df, join='outer', ignore_index=True)

                    all_window_best_df.append(window_best_df)

                # 汇总所有窗口的结果
                if not all_window_best_df:
                    logger.info(f"  ⚠   ✓ 品种: {code_id} {FREQUENCY} 的所有窗口均无结果，跳过")
                    continue
                else:
                    logger.debug(f"  ✓ 品种: {code_id} {FREQUENCY} 开始汇总保存所有窗口结果")

                all_window_best_df = pd.concat(all_window_best_df, join='outer', ignore_index=True)
                all_window_best_df = all_window_best_df.sort_values(by=['window_label', 'direction', 'calmar比率'],
                                                                    ascending=True)

                all_window_path = os.path.join(
                    OUTPUT_DIR,
                    f"{code_id}_{FREQUENCY}_{SIGNAL_TYPE}_{WINDOWS_LABEL}_全量滚动窗口筛选结果.csv"
                )
                all_window_best_df.to_csv(
                    all_window_path, index=False, encoding='utf-8-sig'
                )
                logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  全量滚动窗口筛选结果已保存: {all_window_path}")

                logger.info(f"✓ 品种: {code_id} {FREQUENCY}  —  回测完成！")

    def single_stg_run(
            stg_path,
            market_df_full,
            backtest_config,
    ):
        print(market_df_full.tail())
        market_df_full["candle_begin_time"] = pd.to_datetime(market_df_full["candle_begin_time"],utc=True)
        market_df_full = market_df_full.sort_values(by="candle_begin_time")
        market_df_full = market_df_full[market_df_full['candle_begin_time'] >= backtest_config['start_date']]
        market_df_full = market_df_full[market_df_full['candle_begin_time'] <= backtest_config['end_date']]
        market_df_full = market_df_full.reset_index(drop=True)

        dt_arr = market_df_full["candle_begin_time"].values
        open_arr = market_df_full["open"].values
        high_arr = market_df_full["high"].values
        low_arr = market_df_full["low"].values
        close_arr = market_df_full["close"].values

        # 获取所有策略配置
        decoded_params = []
        df_stg = pd.read_csv(stg_path)
        df_stg = df_stg.iloc[:,:15]

        for ix,stg0 in df_stg.iterrows():
            if stg0['累计收益率%']<=14:continue

            print(stg0.to_dict())
            f,s,e1,e2 ,d= stg0["策略名称"].split("&")
            decoded_params.append({"EntryFilters": [f],
                                   "EntrySignals": [s] ,
                                   "ExitSignals": [e1],
                                   "ExitPositions": [e2],
                                   "Direction": d})
        # 策略拆解信号 & 预计算
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        precomputed_full, _ = prepare_precomputed_data(
            market_df_full=market_df_full,
            signals_to_precompute=signals_to_precompute
        )
        sub_groups = compute_subperiod_groups(
            datetime_arr=dt_arr,
            resample_rule='1MS',
        )
        worker_func = partial(
            evaluate_single_strategy,
            datetime_arr=dt_arr,
            open_arr=open_arr,
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            precomputed_data=precomputed_full,
            backtest_config=backtest_config,
            sub_groups=sub_groups,
            return_jz=False
        )
        print("="*100)
        for single_stg_params in all_stg_params:

            try:
                metrics = worker_func(decoded_params=single_stg_params)
                print(metrics)
            except Exception as e:

                logger.error(f"存在报错，跳过{traceback.format_exc()}")

    def with_f_single_stg_run(
            stg_path,
            filer_list,
            market_df_full,
            backtest_config,
            MP_NUM_WORKERS=10
    ):
        all_signal_window_metrics =[]
        market_df_full["candle_begin_time"] = pd.to_datetime(market_df_full["candle_begin_time"],utc=True)
        market_df_full = market_df_full.sort_values(by="candle_begin_time")
        market_df_full = market_df_full[market_df_full['candle_begin_time'] >= backtest_config['start_date']]
        market_df_full = market_df_full[market_df_full['candle_begin_time'] <= backtest_config['end_date']]
        market_df_full = market_df_full.reset_index(drop=True)

        dt_arr = market_df_full["candle_begin_time"].values
        open_arr = market_df_full["open"].values
        high_arr = market_df_full["high"].values
        low_arr = market_df_full["low"].values
        close_arr = market_df_full["close"].values

        # 获取所有策略配置
        decoded_params = []
        df_stg = pd.read_csv(stg_path)
        df_stg = df_stg.iloc[:,:]
        con = (df_stg['累计收益率%']>=5)
        con &= (df_stg['最大回撤%']<=11)
        con &= (df_stg['calmar比率']>=1)
        df_stg00 = df_stg[con]
        # print(list(df_stg.keys()))
        all_df_list = []
        Nss = 30
        for dr in ['long', 'short']:
            df_stg = df_stg00 [df_stg00['direction']==dr]
            for col0 in ['累计收益率%','calmar比率','sortino比率','最大连续亏损次数','持仓稳定性','最大连续盈利次数',"交易胜率%", '分段胜率%', 'bar胜率%','盈亏比']:
                df_stg0 = df_stg.drop_duplicates(subset=[col0],keep='last')
                df_stg1 = df_stg0[df_stg0[col0] > df_stg0[col0].quantile(0.6)]
                df_stg2 = df_stg0[df_stg0[col0] < df_stg0[col0].quantile(0.4)]
                df0 = df_stg1.sort_values(by=col0,ascending=True).iloc[::].tail(Nss)
                all_df_list.append(df0)
                df0 = df_stg2.sort_values(by=col0,ascending=True).iloc[::].tail(Nss)
                all_df_list.append(df0)

            for col0 in ['最大回撤%','日波动率%','最大连续亏损次数']:
                df_stg0 = df_stg.drop_duplicates(subset=[col0], keep='last')
                df_stg1 = df_stg0[df_stg0[col0] > df_stg0[col0].quantile(0.6)]
                df_stg2 = df_stg0[df_stg0[col0] < df_stg0[col0].quantile(0.4)]
                df0 = df_stg1.sort_values(by=col0, ascending=False).iloc[::].tail(Nss)
                all_df_list.append(df0)
                df0 = df_stg2.sort_values(by=col0, ascending=False).iloc[::].tail(Nss)
                all_df_list.append(df0)


        df_stg = pd.concat(all_df_list)
        df_stg = df_stg.drop_duplicates(subset=['策略名称'], keep='last')

        print(df_stg.shape)
        for f in filer_list:
            for i00,(ix,stg0) in enumerate(df_stg.iterrows()):
                if (stg0['最大回撤%']>=8):continue
                if (stg0['累计收益率%']<=6):continue
                if (stg0['calmar比率']<=1.5):continue
                if (stg0['累计收益率%']<=df_stg['累计收益率%'].quantile(0.4)):continue
                if (stg0['calmar比率']>=df_stg['calmar比率'].quantile(0.7)):continue

                _,s,e1,e2 ,d= stg0["策略名称"].split("&")

                decoded_params.append({"EntryFilters": [f],
                                       "EntrySignals": [s] ,
                                       "ExitSignals": [e1],
                                       "ExitPositions": [e2],
                                       "Direction": d})

        # 策略拆解信号 & 预计算
        all_stg_params, signals_to_precompute = parse_and_collect_from_decoded_params(decoded_params)
        precomputed_full, _ = prepare_precomputed_data(
            market_df_full=market_df_full,
            signals_to_precompute=signals_to_precompute
        )
        sub_groups = compute_subperiod_groups(
            datetime_arr=dt_arr,
            resample_rule='1MS',
        )
        worker_func = partial(
                            evaluate_single_strategy,
                            datetime_arr=dt_arr,
                            open_arr=open_arr,
                            high_arr=high_arr,
                            low_arr=low_arr,
                            close_arr=close_arr,
                            precomputed_data=precomputed_full,
                            backtest_config=backtest_config,
                            sub_groups=sub_groups,
                            return_jz=False
                        )
        test_signals_num = len(all_stg_params)
        progress_bar = tqdm(total=test_signals_num, desc=f"")

        print("="*100)
        print(test_signals_num)
        # return

        if MP_NUM_WORKERS>1:
            print('开始多进程优化。')
            def tianjia(results):
                all_signal_window_metrics.append(results)
                progress_bar.update(1)

            with Pool(processes=MP_NUM_WORKERS) as pool:
                for single_stg_params in all_stg_params:
                    pool.apply_async(
                        worker_func,
                        args=(single_stg_params,),
                        callback=partial(tianjia),
                        error_callback=lambda e: print(f"Error occurred: {e}")
                    )
                pool.close()
                pool.join()  # 依然建议显式加入，等待所有任务完成
        else:
            print('开始单个 进程优化。')
            for single_stg_params in all_stg_params:
                try:
                    metrics = worker_func(decoded_params=single_stg_params)
                    all_signal_window_metrics.append(metrics)
                    progress_bar.update(1)

                except Exception as e:
                    logger.error(f"存在报错，跳过{traceback.format_exc()}")

        return all_signal_window_metrics


if __name__ == "__main__":
    all_params_entry_filters = {}
    all_params_exit_signals = {}
    code_ids = [
                   "CLmain", "GCmain",
                   "SImain",
                   "HGmain",
                   # "NQmain",
                   # "ESmain",
                   "ZSmain", "ZMmain", "ZLmain", "ZWmain", # "ZCmain",

               ][:]


    backtest_config = {
        "fees": 0.0005,  # 单边交易成本
        "rf": 0.00,  # 无风险利率
        "start_date": '2026-01-01',
        "end_date": '2026-10-30',
        "jz_mode": "d",
    }
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-new-stop_profit-9month\15min"
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-new-stop_profit-9month\15min"
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-new-trailing-9month\15min"
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-new-stop_profit-9month\15min"
    stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel_long-10month\15min"
    # stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-stop_profit-10month\15min"
    # stg_path_dir = rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-trailing_stop_profit_pro-10month\15min"
    raw_path = rf"{stg_path_dir}\entries_results"
    os.makedirs( raw_path, exist_ok=True)
    save_path = rf"{stg_path_dir}\results"
    os.makedirs(save_path, exist_ok=True)
    save_pool_path = rf"{stg_path_dir}\results_new_pool-2"
    os.makedirs(save_pool_path, exist_ok=True)

    if 1*0:
        for code_id in code_ids:
            try :
                # stg_path = rf"{raw_path}\{code_id}_15min_entries_20260701_20261020_5_1_全量滚动窗口筛选结果.csv"
                stg_path = rf"{raw_path}\{code_id}_15min_entries_20260701_20261020_4_1_全量滚动窗口筛选结果.csv"
                stg_path0 = rf"{save_path}\{code_id}_res_metrics.csv"
                if not os.path.exists(stg_path):
                    continue

                market_df_path = get_market_data_path(code_id=code_id, frequency='15min')
                market_df_full = pd.read_csv(market_df_path)
                all_filter_list = []
                for k, cfg00 in {**demo_mom_short,**demo_mom_long,**demo_trend,**demo_std,**demo_vol}.items():
                    all_filter_list.extend(generate_signal_ids(k, cfg00))

                all_signal_window_metrics = with_f_single_stg_run(
                    stg_path = stg_path,
                    filer_list=all_filter_list,
                    market_df_full=market_df_full,
                    backtest_config=backtest_config,
                    MP_NUM_WORKERS=20

                )
                df_metrics = pd.DataFrame(all_signal_window_metrics)
                df_metrics = df_metrics[(df_metrics['累计收益率%'] > 5)&(df_metrics['calmar比率'] > 1.5)&(df_metrics['sharpe比率'] >1.25)]
                print(df_metrics.tail())
                df_metrics.to_csv(stg_path0, index=False)
            except Exception as e:
                print(traceback.format_exc())
                print(stg_path)
                print(code_id)

    if 0*1:
        for code_id in code_ids:
            all_df_list = []
            stg_path = rf'{save_path}\{code_id}_res_metrics.csv'
            stg_path0 = rf'{save_path}\{code_id}_res_metrics_filter.csv'
            try:
                df = pd.read_csv(stg_path)
                df.to_csv(stg_path0, index=False)

                df = df[df['策略名称'] != ""].copy()
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_dif_higher_threshold','mom_tsi_dif_higher_threshold') if str(x).startswith('tsi_dif_higher_threshold') else x)
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_ma_higher_threshold','mom_tsi_ma_higher_threshold') if str(x).startswith('tsi_ma_higher_threshold') else x)
                # df['策略名称'] = df['策略名称'].apply(lambda x : str(x).replace('tsi_hist_higher_threshold','mom_tsi_hist_higher_threshold') if str(x).startswith('tsi_hist_higher_threshold') else x)

                df['策略名称'] = df['策略名称'].fillna('')
                df["策略名称_raw"] = df['策略名称'].copy()
                df["策略名称"] = df['策略名称_raw'].apply(lambda x: "&".join(x.split("&")[:-1]) if x.endswith('long') | x.endswith('short') else x)
                df['direction'] = df['策略名称_raw'].apply(lambda x: x.split("&")[-1]) if "direction" not in df.columns else df['direction']
                df['f_name'] = df['策略名称_raw'].apply(lambda x: x.split("&")[0]) if "f_name" not in df.columns else df['f_name']
                df['s_name'] = df['策略名称_raw'].apply(lambda x: (x.split("&")[1]).split("^")[0]) if "s_name" not in df.columns else df['s_name']
                df['f_name_period'] = df['f_name'].apply(lambda x: x.split("^")[1]) if "f_name_period" not in df.columns else df['f_name_period']
                df['f_name_style'] = df['f_name'].apply(lambda x: x.split("^")[-1]) if "f_name_style" not in df.columns else df['f_name_style']

                # for gg, df0 in df.groupby(['direction' ]):
                #     print(gg)
                #     print(df0.describe())

                df = df[df['累计收益率%'] > max(8, df['累计收益率%'].quantile(0.6))]
                df = df[df['sharpe比率'] > max(1.5, df['sharpe比率'].quantile(0.6))]
                df = df[df['calmar比率'] > max(2, df['calmar比率'].quantile(0.6))]
                df = df[df['最大回撤%'] < min(7, df['累计收益率%'].quantile(0.4))]
                # df = df[df['最大回撤持续天数'] < 55]
                # df = df[['策略名称', 'first_bar', 'end_bar', '累计收益率%', '年化收益率%']]

                NS = 2
                df = df.sort_values(['累计收益率%', 's_name'], ascending=True)
                for gg, df0 in df.groupby(['direction', 'f_name', 'f_name_period', 'f_name_style', ]):
                    df00 = df0.reset_index(drop=True)
                    df00 = df00.drop_duplicates(['s_name'], keep='last')
                    df00 = df00.tail(NS)
                    all_df_list.append(df00)

                dfall = pd.concat(all_df_list)
                dfall = dfall.reset_index(drop=True)
                dfall['symbol'] = code_id

                # dfall.to_csv(stg_path0)
                for gg, df0 in dfall.groupby(['direction']):
                    print(code_id, gg)
                    print(df0.describe())
                input()
            except Exception as e:
                print(traceback.format_exc())
                print(stg_path)
                print(code_id)
                # input()
    if 1:
        NS = 3
        for code_id in code_ids:
            all_df_list = []
            stg_path = rf'{save_path}\{code_id}_res_metrics.csv'
            stg_path0 = rf'{save_pool_path}\{code_id}_res_metrics_filter.csv'
            try:
                if not os.path.exists(stg_path):
                    print(code_id,stg_path,'文件不存在！')
                    continue
                df = pd.read_csv(stg_path)

                df['策略名称'] = df['策略名称'].fillna('')
                df = df[df['策略名称'] != ""].copy()
                df['no_trade'] = df['策略名称'].apply(lambda x : True if (("higher" in str(x).split("&")[0])&("short" in str(x).split("&")[-1]))|
                                                                         (("lower" in str(x).split("&")[0])&("long" in str(x).split("&")[-1]) )else False)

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
                # df = df[df['calmar比率'] > max(2, df['calmar比率'].quantile(0.6))]
                # df = df[df['最大回撤%'] < min(7, df['累计收益率%'].quantile(0.4))]
                # df = df[df['最大回撤持续天数'] < 60]
                # df = df[['策略名称', 'first_bar', 'end_bar', '累计收益率%', '年化收益率%']]

                df = df.sort_values(['累计收益率%', 's_name'], ascending=True)
                for dr, df0 in df.groupby(['direction']):
                    
                    if dr[0] == 'long':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(7.5,df0['calmar比率'].quantile(0.5))]
                        df0 = df0[df0['交易次数'] > 30]
                        df0 = df0[df0['交易胜率%'] > 45]
                        df0 = df0[df0['最大回撤持续天数'] <  max(85, df0['最大回撤持续天数'].quantile(0.6))]
                        df0 = df0[df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))]
                    elif dr[0] == 'short':
                        df0 = df0[df0['sharpe比率'] > min(1.5, df0['sharpe比率'].quantile(0.6))]
                        df0 = df0[df0['calmar比率'] > min(2, df0['calmar比率'].quantile(0.6))]
                        df0 = df0[df0['最大回撤%'] < max(7.5,df0['calmar比率'].quantile(0.5))]
                        df0 = df0[df0['最大回撤持续天数'] <  max(85, df0['最大回撤持续天数'].quantile(0.6))]
                        df0 = df0[df0['交易次数'] > 30]
                        df0 = df0[df0['交易胜率%'] > 45]
                        df0 = df0[df0['累计收益率%'] > min(7.5, df0['累计收益率%'].quantile(0.6))]

                    ls_list = []
                    for gg, _df00 in df0.groupby([ 'f_func_name', 'f_name_style', ]):# 'f_name_period',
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
            except Exception as e:
                print(traceback.format_exc())
                print(stg_path)
                print(code_id)
                # input()


