
import time  # 时间相关功能
import sys  # 系统相关功能
import os  # 操作系统接口
import traceback  # 异常跟踪和堆栈信息
import warnings
from typing import Dict, List, Tuple, Union, Any, Optional  # 类型提示
from datetime import datetime  # 日期时间处理
from importlib import import_module  # 动态模块导入
from functools import partial  # 函数式编程工具：偏函数

# 第三方库导入
import numpy as np  # NumPy：科学计算基础库
import orjson
import pandas as pd  # Pandas：数据分析和处理
import talib
from logust import logger  # Loguru：现代化的日志记录库

from tqdm import tqdm

logger.remove()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


def import_modules(m_lsit):
    for mm in m_lsit:
        import_module(mm)

    _SIGNAL_FUNCTIONS = {}
    for module_path in m_lsit[:]:
        module = sys.modules[module_path]
        for name in dir(module):
            if not name.startswith('_') and not name.startswith('builtins'):
                obj = getattr(module, name)
                # 只收集可调用的函数
                if callable(obj):
                    _SIGNAL_FUNCTIONS[name] = obj
    return _SIGNAL_FUNCTIONS



    time_name = "candle_begin_time"

import_dir = ''

m_lsit = [ f"{import_dir}filter_pool", f"{import_dir}factor_pool_channel_V2_raw", f"{import_dir}exit_pool_2"]
_SIGNAL_FUNCTIONS = import_modules(m_lsit)


def resample_market_data(
        market_df: pd.DataFrame,
        inv: str,
        time_col = "candle_begin_time"
) -> Tuple[pd.DataFrame, pd.Series]:
    if inv == "15min":
        market_df_new = market_df
    else:
        market_df_new = market_df.resample(rule=inv, on=time_col, label='left', closed='left').agg(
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
        base_rule='15min',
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
            if None in a:
                ao = a.astype(object)
                ao[pd.isna(ao)] = False
                signal_dict_new[col] = ao.astype(bool)
            else:
                signal_dict_new[col] = a

    return signal_dict_new


def parse_params_to_types(params: List[str]) -> List[Any]:
    """将字符串参数转换为正确的类型（int, float, str），用于函数调用"""
    converted = []
    for param in params:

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


def parse_strategy_to_func_params(signal_name: str) -> Tuple[str]:
    """将字符串解析分解"""
    func_name, *func_params = signal_name.split("^")

    return func_name, *func_params


def decode_binary_vector(x: np.ndarray, config: List[Dict]) -> Dict[str, List[str]]:
    """
    将 pymoo 的二进制决策向量解码为选定的策略组件（纯函数）

    Args:
        x: 二进制决策向量，长度为所有信号数量的总和
        config: 策略参数配置 (STRATEGY_PARAMS_CONFIG)

    Returns:
        Dict[str, List[str]]: 解码后的策略组件字典
    """
    offset = 0  # 当前在决策向量中的偏移位置
    result = {}  # 存储解码结果
    # 遍历每个信号组
    for group in config:
        group_items = group["items"]  # 当前组的所有信号项
        group_bits = x[offset:offset + len(group_items)]  # 提取当前组对应的二进制位
        # 选择所有被标记为 1 的信号
        selected = [group_items[i] for i, bit in enumerate(group_bits) if bit]
        result[group["name"]] = selected

        offset += len(group_items)  # 移动到下一组的起始位置

    return result


def encode_strategy_to_name(decoded: Dict[str, List[str]]) -> str:
    """
    将解码后的策略转换为可读的策略名称（纯函数）

    Args:
        decoded: 解码后的策略组件字典

    Returns:
        str: 策略名称字符串，格式为 "过滤器&信号&出场"
    """
    filters = "|".join(decoded.get("EntryFilters", ["_"]))
    signals = "|".join(decoded.get("EntrySignals", ["_"]))
    exits = "|".join(decoded.get("ExitSignals", ["_"]))
    return f"{filters}&{signals}&{exits}"


def stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list):
    '''
    根据策略名称列表，生成策略解码列表,按照标准格式生成。
    '''
    f_list = []
    e_list = []
    ex_list = []
    tr_list = []

    all_stg_decode_params_map = {}
    for single_cl_params0 in all_stg_str_name_list:

        f, e, ex, tr, dr = single_cl_params0.split('&')
        stg_f_list = [i for i in f.split('|')]
        stg_e_list = [i for i in e.split('|')]
        stg_ex_list = [i for i in ex.split('|')]
        stg_tr_list = [i for i in tr.split('|')]
        f_list.extend(stg_f_list)
        e_list.extend(stg_e_list)
        ex_list.extend(stg_ex_list)
        tr_list.extend(stg_tr_list)
        single_clcfg0 = {"name": single_cl_params0,
                         "direction": dr,
                         "EntryFilters": stg_f_list,
                         'EntrySignals': stg_e_list,
                         'ExitSignals': stg_ex_list,
                         'trail_ExitSignals': stg_tr_list,
                         }

        all_stg_decode_params_map[single_cl_params0] = single_clcfg0
    else:
        stg_name_list_cfg = {"EntryFilters":
                                 {'name': "EntryFilters",
                                  "select_count": 1,
                                  'combination': 'and',
                                  'items': list(set(f_list))},
                             'EntrySignals':
                                 {'name': "EntrySignals",
                                  "select_count": 1,
                                  'combination': 'or',
                                  'items': list(set(e_list))},
                             'ExitSignals':
                                 {'name': "ExitSignals",
                                  "select_count": 1,
                                  'combination': 'or',
                                  'items': list(set(ex_list))},
                             'trail_ExitSignals':
                                 {'name': "trail_ExitSignals",
                                  "select_count": 1,
                                  'combination': 'or',
                                  'items': list(set(tr_list))},
                             }
    return all_stg_decode_params_map, stg_name_list_cfg


def print_search_space_stats(config,population_size,n_generations) -> None:
    from math import comb

    total_combinations = 1

    for group in config:
        n_items = len(group["items"])
        n_select = group["select_count"]
        n_comb = comb(n_items, n_select)
        total_combinations *= n_comb
        logger.info(f"{group['name']}: C({n_items}, {n_select}) = {n_comb}")

    total_evaluations = population_size * n_generations
    coverage = (total_evaluations / total_combinations) * 100

    logger.info(f"总搜索空间: {total_combinations} ~~~ n_generations:{n_generations}-population_size:{population_size} | 覆盖率: {coverage:.4f}%")

    if coverage > 80:
        n_generations = int(0.8*total_evaluations//population_size)

        total_evaluations = population_size * n_generations
        coverage = (total_evaluations / total_combinations) * 100
        logger.info(f"修正总搜索空间: {total_combinations:,}-{n_generations}-{population_size} | 覆盖率: {coverage:.4f}%")

    return population_size, n_generations

# ==================== 预计算层 ====================

def is_false_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([False] * len(market_df))

def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([True] * len(market_df))

# 0. 预计算子进程全局上下文：共享常量由 initializer 发一次，任务只传信号名
_precompute_ctx = {}
def _init_precompute_worker(ctx_dict):
    global _precompute_ctx
    _precompute_ctx = ctx_dict

# 1. 多进程包装函数：从全局 ctx 取共享数据（market_df/函数字典等），任务参数只剩信号名
def _worker_wrapper(name):
    res_dict, res_arr = precal_mutil_signal(name,_precompute_ctx)
    return name, res_dict, res_arr

# 2. 核心计算函数（顶级作用域）
def precal_mutil_signal(
        name:str,
        task_cfg:dict,
) :

    market_df = task_cfg["market_df"]
    extra_exit_names = task_cfg["extra_exit_names"]
    pool_concatenate = task_cfg["pool_concatenate"]
    _SIGNAL_FUNCTIONS = task_cfg["_SIGNAL_FUNCTIONS"]
    parse_strategy_fn = task_cfg["parse_strategy_fn"]
    parse_params_fn = task_cfg["parse_params_fn"]
    aim_time = task_cfg["aim_time"]
    base_time = task_cfg["base_time"]
    time_name = task_cfg["time_name"]
    is_save_yz_arr = task_cfg["is_save_yz_arr"]

    n_bars = len(market_df)
    if pool_concatenate == "and":
        res0 = np.ones(n_bars, dtype=bool)
    else:
        res0 = np.zeros(n_bars, dtype=bool)

    def get_cal_func(func_name: str) -> Any:
        if func_name in _SIGNAL_FUNCTIONS:
            return _SIGNAL_FUNCTIONS[func_name]
        raise ValueError(f"函数 '{func_name}' 未找到。")

    def _eval_single(name0: str) -> np.ndarray:
        zq = name0.split("+")[0]
        if zq in ["15min","30min",  "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
            name0 = name0.split("+")[1]

        func_name = name0.split("^")[0]
        if func_name in ['is_true_signal']:
            res_arr = np.ones(len(market_df), dtype=bool)
            return {"price^signal_bool":res_arr},res_arr
        elif func_name in ['is_false_signal']:
            res_arr = np.zeros(len(market_df), dtype=bool)
            return {"price^signal_bool":res_arr},res_arr
        elif ("^" not in name0) or (func_name in extra_exit_names) or func_name.startswith("trail") or "trail" in func_name:
            res_arr = res0
            return {"price^signal_bool":res_arr},res_arr
        else:
            func_name_parsed, *func_params = parse_strategy_fn(name0)
            func = get_cal_func(func_name_parsed)
            params = parse_params_fn(func_params)
            res = func(market_df, *params)

            if isinstance(res, dict):
                if "price^signal_bool" in res:
                    result_dict = res
                else:
                    raise KeyError(f"信号 '{name0}' 返回值中缺少 'price^signal_bool'")

            else:
                raise TypeError(f"信号 '{name0}' 返回值类型错误: {type(res)}")

            if zq in ["30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D"]:
                inv_num = int(pd.Timedelta(zq) / pd.Timedelta("15min"))
                result_dict = trans_data_to_base_time(result_dict, inv_num, aim_time, base_time, time_name)

            return result_dict, result_dict.get("price^signal_bool")

    res_signal_dict = {}
    if "|" in name:
        name_res = []
        for _name in name.split("|"):
            resdict, res_arr = _eval_single(_name)
            name_res.append(res_arr)
            if is_save_yz_arr:
                res_signal_dict[_name] = resdict

        if pool_concatenate in ["or","|"]:
            all_res = np.any(name_res, axis=0)
            all_res_shift = np.concatenate([[False], all_res[:-1]])
            all_res = all_res & ~all_res_shift
        elif pool_concatenate in ["and","&"]:
            all_res = np.all(name_res, axis=0)
        else:
            all_res = np.any(name_res, axis=0)


        return res_signal_dict,all_res
    else:
        resdict, res_arr = _eval_single(name)
        if is_save_yz_arr:
            res_signal_dict[name] = resdict
        if pool_concatenate in ["or"]:
            all_res_shift = np.concatenate([[False], res_arr[:-1]])
            all_res = res_arr & ~all_res_shift
        else:
            all_res = res_arr

        return res_signal_dict,all_res

# 3. 预计算主函数
def precompute_all_part_signals(
        market_df: pd.DataFrame,
        market_df_full_zq: pd.DataFrame,
        signal_names: List[str],
        pool_concatenate: str = 'or',
        _SIGNAL_FUNCTIONS: dict = None,
        zq :str = "15min",
        cpu_num = 8,
        is_save_yz_arr=False,

) -> Dict[str, np.ndarray]:
    '''
    计算 每一个部分的信号，返回字典
    '''
    chunksize = 32
    if _SIGNAL_FUNCTIONS is None:
        _SIGNAL_FUNCTIONS = {}
        raise ValueError("信号函数字典 _SIGNAL_FUNCTIONS 不能为空!")

    base_time = market_df['candle_begin_time']
    aim_time = market_df_full_zq['candle_begin_time']
    time_name = "candle_begin_time"


    show_progress = True
    extra_exit_names = ["trailing_stop", "trail_stop", "fixed_bars", "stop_loss", "take_profit"]


    all_res = {}
    all_res_dict = {}



    # 构建任务列表：只传信号名，market_df/函数字典等共享数据不再逐任务 pickle
    tasks = list(signal_names)

    # 共享上下文：全体任务不变的数据，initializer 发一次（多进程）/直接置全局（单进程），任务只传信号名
    _pc_ctx = {
        "aim_time": aim_time,
        "base_time": base_time,
        "time_name": time_name,
        "market_df": market_df_full_zq,
        "extra_exit_names": extra_exit_names,
        "pool_concatenate": pool_concatenate,
        "_SIGNAL_FUNCTIONS": _SIGNAL_FUNCTIONS,
        "parse_strategy_fn": parse_strategy_to_func_params,
        "parse_params_fn": parse_params_to_types,
        "is_save_yz_arr" : is_save_yz_arr

    }
    # 多进程逻辑 (信号量 > 100)
    if len(signal_names) > 200 and cpu_num > 1:
        from multiprocessing import Pool, cpu_count
        with Pool(processes=min(cpu_count(), cpu_num),
                  initializer=_init_precompute_worker,
                  initargs=(_pc_ctx,)) as pool:
            res_iter = pool.imap_unordered(_worker_wrapper, tasks, chunksize=chunksize)
            if show_progress:
                res_iter = tqdm(res_iter, total=len(tasks), desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")
            for name, res_dict, res_arr in res_iter:
                res0 = {name: res_arr}

                all_res.update(res0)
                all_res_dict.update(res_dict)
    # 单进程逻辑
    else:
        task_iter = tasks
        if show_progress:
            task_iter = tqdm(tasks, desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")
        global _precompute_ctx
        _precompute_ctx = _pc_ctx
        for task in task_iter:
            name, res_dict ,res_arr = _worker_wrapper(task)
            res0 = {name: res_arr}
            all_res.update(res0)
            all_res_dict.update(res_dict)

    return all_res, all_res_dict


def precomputed_data_func(market_df_dict, strategy_config,start,end,_SIGNAL_FUNCTIONS,cpu_num0=1):
    market_df_full = market_df_dict.get("15min")
    precomputed_data_full = {}
    precomputed_data_full_all = {}
    logger.info("正在过滤到目标回测时间段...")
    period_cond = (market_df_full["candle_begin_time"] >= start) & (market_df_full["candle_begin_time"] <= end)
    period_cond_np = period_cond.values
    for name,cfg0 in strategy_config.items():
        name00 = cfg0['name']
        combination00 = cfg0['combination']
        items00 = cfg0.get('items', [])
        stg_dict = {}
        for stg0 in items00:
            zq = stg0.split("+")[0]
            if zq in ["15min","30min",  "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
                stg_dict.setdefault(zq, []).append(stg0)
            else:
                stg_dict.setdefault("15min", []).append(stg0)

        for zq,stg_list0 in stg_dict.items():
            if zq in ["30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
                market_df_full_zq = market_df_dict.get(zq)
            else:
                market_df_full_zq = market_df_full

            res_arr_dict,res_all_dict = precompute_all_part_signals(market_df_full,market_df_full_zq, stg_list0, combination00,_SIGNAL_FUNCTIONS,zq, cpu_num0)
            for _name,_arr in res_arr_dict.items():
                res_arr_dict[_name] = _arr[period_cond_np]

            for _name,_arr_dict in res_all_dict.items():
                for _name_yz,_arr in _arr_dict.items():
                    res_all_dict[_name][_name_yz] = _arr[period_cond_np]

            precomputed_data_full.setdefault(name00, {}).update(res_arr_dict)
            precomputed_data_full_all.setdefault(name00, {}).update(res_all_dict)

    market_df_full_filter = market_df_full[period_cond].reset_index(drop=True)
    return market_df_full_filter,precomputed_data_full,precomputed_data_full_all

# 信号计算统计
if True:
    def basic_metrics_num(
            positions: np.ndarray,
            close: np.ndarray,
            open: np.ndarray,
            datetime_arr: np.ndarray,
            strategy_name: str,
            fees: float | int = 0.000,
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
            rf: 无风险收益率
            jz_mode: 净值计算模式 ('f': 复利, 'd': 单利)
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


    def basic_metrics(
            mkdf: pd.DataFrame,
            strategy_name: str,
            fees: float | int = 0.004,
            rf: float | int = 0.00,
            jz_mode: str = "d",
            time_start: pd.Timestamp = None
    ):
        """
        计算基础回测指标（整合自 jz.py，支持单利/复利模式）

        Args:
            mkdf: 行情数据以及回测中间数据，必须包含 pos, close, open, datetime 列
            strategy_name: 策略名称
            fees: 单边交易成本（例如 0.0004 为万四）
            rf: 无风险收益率（例如 0.02 为百二）
            jz_mode: 净值计算模式 ('f': 复利, 'd': 单利)
            time_start: 子周期的起始时间（可选）

        Returns:
            Tuple[pd.Series, Dict]: (累计净值曲线, 指标字典)
        """
        pos_series = mkdf["pos"]
        close_series = mkdf["close"]
        open_series = mkdf["open"]
        time_series = pd.to_datetime(mkdf["candle_begin_time"],utc=True)
        index_series = mkdf.index

        open_pos_con = (pos_series != pos_series.shift(1)) & (pos_series != 0)
        close_pos_con = (pos_series != pos_series.shift(-1)) & (pos_series != 0)
        trans_pos_con1 = (pos_series != pos_series.shift(1))
        # close_pos_con = (pos_series != pos_series.shift(-1))
        # ==================== 基础收益率计算 ====================
        # 交易成本
        fees_series = fees * (open_pos_con.astype(int) + close_pos_con.astype(int))*pos_series.abs()

        open_p_series = pd.Series(np.where(open_pos_con, open_series, np.nan), index=index_series).ffill()
        per_cum_jz_series = (close_series / open_p_series - 1) * pos_series
        per_jz_nofee = close_series.pct_change(1).fillna(0) * pos_series
        per_jz_nofee[trans_pos_con1] = per_cum_jz_series
        per_jz_series = per_jz_nofee - fees_series

        if jz_mode == "f":
            # 复利收益

            jz_series = (per_jz_series + 1).cumprod()

            # plt.plot(jz_series)
        elif jz_mode == 'd': #jz_mode == 'd'
            # 单利收益
            # 单利模式
            per_jz_nofee_2 = per_cum_jz_series.diff(1)
            per_jz_nofee_2[trans_pos_con1] = per_cum_jz_series
            jz_series = ((per_jz_nofee_2-fees_series).cumsum()  + 1).fillna(1)

        elif jz_mode == 'n': #jz_mode == 'd'
            jz_series, metrics = basic_metrics_num(
                pos_series.values,
                    close=close_series.values,
                    open=open_series.values,
                    datetime_arr = time_series.values,
                    strategy_name=strategy_name,
                    fees= fees,
                    time_start=time_start,
                    )
            return jz_series, metrics


        # ==================== 基础指标 ====================
        # 总收益率, 年化收益率, 年化波动率
        total_returns = jz_series.iloc[-1] - 1
        count_days = (time_series.iloc[-1] - time_series.iloc[0]).total_seconds() / (24 * 3600)
        delta_inv = (time_series.diff().mean().total_seconds()) / (24 * 3600)

        if total_returns >= 0:
            annualized_returns = (1 + total_returns) ** (365 / count_days) - 1
        else:
            annualized_returns = -((1 - total_returns) ** (365 / count_days) - 1)

        daily_std = np.nanstd(per_jz_series) * np.sqrt(1 / delta_inv)
        annualized_std = daily_std * (365 ** 0.5)

        # 最大回撤（正数）
        running_max = jz_series.cummax()
        drawdown = (running_max - jz_series) / running_max
        max_drawdown = drawdown.max()

        # sharpe 比率
        sharpe = (annualized_returns - rf) / annualized_std if annualized_std != 0 else 0.0

        # sortino 比率
        negative_returns = per_jz_series[per_jz_series < 0]
        if len(negative_returns) == 0:
            sortino = 100  # 给一个极大但不爆炸的值作为上限
        else:
            year_downside_std = np.std(negative_returns) * np.sqrt(1 / delta_inv) * (365 ** 0.5)
            sortino = (annualized_returns - rf) / year_downside_std if year_downside_std != 0 else 0.0

        # Calmar 比率
        calmar = annualized_returns / max_drawdown if max_drawdown != 0 else 0.0

        # 总交易成本
        total_cost = fees_series.sum()

        # bar 胜率
        total_hold_bars = (pos_series != 0).sum()
        bar_win_rate = (per_jz_series > 0).sum() / total_hold_bars if total_hold_bars > 0 else 0.0

        # ==================== 单笔交易统计 ====================
        # 每笔持仓
        bar_index_series = pd.Series(range(len(mkdf)), index=index_series)
        open_index_series = pd.Series(np.where(open_pos_con, bar_index_series, np.nan), index=index_series).ffill()
        per_hold_bars_series = pd.Series(
            np.where(close_pos_con, bar_index_series - open_index_series + 1, np.nan),
            index=index_series
        )

        # 交易次数
        trades_count = (per_hold_bars_series.notnull()).sum()

        if trades_count == 0:
            ave_hold_bars = 0.0
            trade_win_rate = 0.0
            profit_factor = 0.0
        else:
            # 平均持仓周期
            ave_hold_bars = np.sum(per_hold_bars_series) / trades_count * delta_inv

            # 交易胜率
            per_pnl_value = pd.Series(
                np.where(close_pos_con, per_cum_jz_series - 2 * fees, np.nan),
                index=index_series
            )
            profit_con = per_pnl_value > 0
            loss_con = per_pnl_value <= 0
            win_count = profit_con.sum()
            loss_count = loss_con.sum()
            trade_win_rate = win_count / trades_count

            # 盈亏比
            avg_win = np.mean(per_pnl_value[profit_con]) if win_count > 0 else 0.0
            avg_loss = np.mean(per_pnl_value[loss_con]) if loss_count > 0 else 0.0
            profit_factor = avg_win / abs(avg_loss) if avg_loss != 0 else 100

        # ==================== 组装结果 ====================
        metrics = {
            "总收益率%": float(round(total_returns * 100, 3)),
            "年化收益率%": float(round(annualized_returns * 100, 3)),
            "最大回撤%": float(round(max_drawdown * 100, 3)),
            "sharpe比率": float(round(sharpe, 3)),
            "sortino比率": float(round(sortino, 3)),
            "calmar比率": float(round(calmar, 3)),
            "年化波动率%": float(round(annualized_std * 100, 3)),
            "日波动率%": float(round(daily_std * 100, 3)),
            "均持天数": float(round(ave_hold_bars, 3)),
            "交易次数": float(trades_count),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "总交易成本%": float(round(total_cost * 100, 3))
        }

        if time_start is None:
            metrics = {f"total+{k}": v for k, v in metrics.items()}
            metrics = {**{ "开始时间": time_series.iloc[0], "结束时间": time_series.iloc[-1]}, **metrics,**{"策略名称": strategy_name}}
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

        return jz_series, metrics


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
            # "持仓稳定性": float(round(0, 3)),
            "持仓比率%": float(round(0 * 100, 3)),
            "均持bars": float(round(0, 3)),
            "交易次数": int(0),
            "均持天数": float(round(0, 3)),
            # "max_period_sum": float(round(0, 3)),
            "分段corr一阶": float(round(-9, 3)),
            "分段corr方向": float(round(-9, 3)),
            "max_period_sum_rate" : float(round(100, 3)),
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
        pos_diff = np.diff(pos,prepend=0)
        fee_arr = fees *  np.abs(pos_diff)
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
            # std_hold_bars = np.nanstd(trade_duration)
            # stability_hold_bars = avg_hold_bars / std_hold_bars if std_hold_bars > 1e-11 else 0.0
            pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
            valid_mask = ~np.isnan(pnl_rate)
            # pnl_rate_notnan = pnl_rate[valid_mask]
            # max_sort = np.sort(pnl_rate_notnan)
            # max12_pnl = max_sort[-2:] if len(max_sort) > 1 else max_sort[-1:]
            # max_pnl = np.sum(max12_pnl)


            mean_pnl = np.nanmean(pnl_rate)
            # std_pnl = np.nanstd(pnl_rate)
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

            chunk_sum = np.array([0.0001 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pnl_corr = np.corrcoef(chunk_sum[:-1], chunk_sum[1:])[0, 1]
                sign_corr = np.corrcoef(np.sign(chunk_sum[:-1]), np.sign(chunk_sum[1:]))[0, 1]
            pnl_corr = -9 if np.isnan(pnl_corr) else pnl_corr
            sign_corr = -9 if np.isnan(sign_corr) else sign_corr
            max_period_sum = np.max(chunk_sum)
            segment_win_rate = np.sum(chunk_sum > 0) / period_num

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
            # "持仓稳定性": float(round(stability_hold_bars, 3)),
            "持仓比率%": float(round(hold_rate * 100, 3)),
            "均持bars": float(round(avg_hold_bars, 3)),
            "交易次数": int(trades_count),
            "均持天数": float(round(avg_hold_days, 3)),
            "分段corr一阶": float(round(pnl_corr, 3)),
            "分段corr方向": float(round(sign_corr, 3)),
            "max_period_sum_rate" : float(round(100*max_period_sum / total_return, 3)),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "ln盈亏比": float(round(ln_profit_factor, 3)),
            "分段胜率%": float(round(segment_win_rate * 100, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "最大连续盈利次数": int(max_consecutive_wins),
            "最大连续亏损次数": int(max_consecutive_losses),
            "交易成本占比%": float(round(cost_rate * 100, 3)),
        }
        metrics_dict.update(metrics)

        if time_start is None:
            metrics = {
                **{
                    "策略名称": strategy_name,
                    "first_bar": np.datetime_as_string(datetime_arr[0], unit='s'),
                    "end_bar": np.datetime_as_string(datetime_arr[-1], unit='s'),
                },
                **metrics_dict,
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
            "策略名称": strategy_name,

            "总收益率%": float(round(0 * 100, 3)),
            "年化收益率%": float(round(0 * 100, 3)),
            "最大回撤%": float(round(0 * 100, 3)),
            "最大回撤持续天数": float(round(0, 3)),
            "最大回撤修复天数": float(round(0, 3)),
            "sharpe比率": float(round(0, 3)),
            "sortino比率": float(round(0, 3)),
            "calmar比率": float(round(0, 3)),
            "年化波动率%": float(round(0 * 100, 3)),
            "日波动率%": float(round(0 * 100, 3)),
            # "持仓稳定性": float(round(0, 3)),
            "持仓比率%": float(round(0 * 100, 3)),
            "均持bars": float(round(0, 3)),
            "交易次数": int(0),
            "均持天数": float(round(0, 3)),
            # "max_period_sum": float(round(0, 3)),
            "分段corr一阶": float(round(-9, 3)),
            "分段corr方向": float(round(-9, 3)),
            "max_period_sum_rate" : float(round(100, 3)),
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
            jz_arr = np.zeros_like(positions)
            return np.array(jz_arr), metrics_dict
        if total_bars == 0 :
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
        # total_cost = np.sum(fee_arr)
        # --- 交易成本 ---
        pos_diff = np.diff(pos,prepend=0)
        fee_arr = fees *  np.abs(pos_diff)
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
                                                    datetime_arr = datetime_arr,
                                                    strategy_name=strategy_name,
                                                    fees= fees,
                                                    time_start=time_start,
                                                    )
            return jz_series, metrics
        else:
            raise ValueError(f"无效的 jz_mode: {jz_mode}")

        # --- 基础指标 ---
        total_return = jz_arr[-1] - 1
        # total_days = (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]').astype(np.float64) / (24 * 3600)
        total_days = (datetime_arr[-1] - datetime_arr[0]) / np.timedelta64(1, 's') / (24 * 3600)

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
            # std_hold_bars = np.nanstd(trade_duration)
            # stability_hold_bars = avg_hold_bars / std_hold_bars if std_hold_bars > 1e-11 else 0.0
            pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
            valid_mask = ~np.isnan(pnl_rate)
            # pnl_rate_notnan = pnl_rate[valid_mask]
            # max_sort = np.sort(pnl_rate_notnan)
            # max12_pnl = max_sort[-2:] if len(max_sort) > 1 else max_sort[-1:]
            # max_pnl = np.sum(max12_pnl)


            mean_pnl = np.nanmean(pnl_rate)
            # std_pnl = np.nanstd(pnl_rate)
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

            chunk_sum = np.array([0.0001 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pnl_corr = np.corrcoef(chunk_sum[:-1], chunk_sum[1:])[0, 1]
                sign_corr = np.corrcoef(np.sign(chunk_sum[:-1]), np.sign(chunk_sum[1:]))[0, 1]
            pnl_corr = -9 if np.isnan(pnl_corr) else pnl_corr
            sign_corr = -9 if np.isnan(sign_corr) else sign_corr
            max_period_sum = np.max(chunk_sum)
            segment_win_rate = np.sum(chunk_sum > 0) / period_num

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
            # "持仓稳定性": float(round(stability_hold_bars, 3)),
            "持仓比率%": float(round(hold_rate * 100, 3)),
            "均持bars": float(round(avg_hold_bars, 3)),
            "交易次数": int(trades_count),
            "均持天数": float(round(avg_hold_days, 3)),
            "分段corr一阶": float(round(pnl_corr, 3)),
            "分段corr方向": float(round(sign_corr, 3)),
            "max_period_sum_rate" : float(round(100*max_period_sum / total_return, 3)),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "ln盈亏比": float(round(ln_profit_factor, 3)),
            "分段胜率%": float(round(segment_win_rate * 100, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "最大连续盈利次数": int(max_consecutive_wins),
            "最大连续亏损次数": int(max_consecutive_losses),
            "交易成本占比%": float(round(cost_rate * 100, 3)),
        }
        metrics_dict.update(metrics)

        if time_start is None:
            metrics = {
                        **{
                            "策略名称": strategy_name,
                            "开始时间": pd.to_datetime(datetime_arr[0], unit='s').strftime("%Y-%m-%d %H:%M:%S"),
                            "结束时间": pd.to_datetime(datetime_arr[-1], unit='s').strftime("%Y-%m-%d %H:%M:%S"),
                        },
                **metrics_dict,
            }
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

        return jz_arr, metrics


    def compute_backtest_metrics_with_jz(
            market_df: pd.DataFrame,
            position_series: pd.Series,
            combo_name: str,
            transaction_cost: float = 0.0004,
            rf: float = 0.00,
            jz_mode: str = "d",
            resample_rule: str = "",
    ) -> Tuple[pd.Series, Dict[str, float]]:
        """
        使用 jz.py 的 basic_metrics 计算完整回测指标

        Args:
            market_df: 市场数据 DataFrame，必须包含 OHLCV 数据
            position_series: 持仓序列（0=空仓，1=持仓）
            combo_name: 策略名称
            transaction_cost: 单边交易成本
            rf: 无风险利率
            jz_mode: 净值计算模式 ('f'=复利, 'd'=单利)
            resample_rule: 重采样规则（用于子时段指标）

        Returns:
            Tuple[pd.Series, Dict[str, float]]: (累计净值曲线, 指标字典)
        """
        # 准备数据
        mkdf = market_df.copy()
        mkdf["pos"] = position_series
        mkdf = mkdf[["candle_begin_time", "open", "high", "low", "close", "volume", "pos"]].copy()
        mkdf["candle_begin_time"] = pd.to_datetime(mkdf["candle_begin_time"],utc=True)

        mkdf["pos"] = mkdf["pos"].shift(1)
        mkdf["pos"] = mkdf["pos"].ffill().fillna(0)

        cum_curve, all_metrics = basic_metricsv3(
                                     positions=mkdf["pos"].to_numpy(),
                                     close=mkdf["close"].to_numpy(),
                                     open=mkdf["open"].to_numpy(),
                                     datetime_arr=mkdf["candle_begin_time"].to_numpy(),
                                     strategy_name=combo_name,
                                     fees=transaction_cost,
                                     rf=rf,
                                     jz_mode=jz_mode,
                                     time_start=None
                            )

        logger.debug(rf'{all_metrics}')
        # 计算子时段指标（如果需要）
        if resample_rule:
            for time_start, sub_df in mkdf.resample(resample_rule, on='candle_begin_time', closed="left", label="left"):
                if sub_df['candle_begin_time'].max() -sub_df['candle_begin_time'].min() <pd.Timedelta(days=5):
                    continue

                _, sub_metrics = basic_metricsv3(
                    positions=sub_df["pos"].to_numpy(),
                    close=sub_df["close"].to_numpy(),
                    open=sub_df["open"].to_numpy(),
                    datetime_arr=sub_df["candle_begin_time"].to_numpy(),

                    strategy_name=combo_name,
                    fees=transaction_cost,
                    rf=rf,
                    jz_mode=jz_mode,
                    time_start=time_start)

                # _, sub_metrics = basic_metrics(
                #     mkdf=sub_df,
                #     strategy_name=combo_name,
                #     fees=transaction_cost,
                #     rf=rf,
                #     jz_mode=jz_mode,
                #     time_start=time_start
                # )
                all_metrics.update(sub_metrics)

        return cum_curve, all_metrics



    def generate_position_series4(market_df,precomputed_data,stg_decoded,_SIGNAL_FUNCTIONS={}):
        entry_filter_vote_size = len(stg_decoded["EntryFilters"])
        direction_name = stg_decoded.get("direction", 1)
        if direction_name in [True, 1, "long"]:
            direction = 1
        elif direction_name in [False, -1, "short"]:
            direction =  -1
        else:
            raise ValueError("direction must be 1 or 0 or -1")
        # 构建入场过滤器组合
        entry_filter_combined = [(name, np.array(precomputed_data["EntryFilters"][name],dtype=np.bool_)) for name in  stg_decoded.get("EntryFilters",[])]
        # 构建入场信号组合
        entry_signal_combined = [(name, np.array(precomputed_data["EntrySignals"][name],dtype=np.bool_)) for name in  stg_decoded.get("EntrySignals",[])]
        # 构建出场信号组合
        exit_signal_combined = [(name, np.array(precomputed_data["ExitSignals"][name],dtype=np.bool_)) for name in  stg_decoded.get("ExitSignals",[]) if 'trail' not in name ]

        # 构建追踪出场信号组合
        exit_trail_signal_combined = [name for name in stg_decoded.get("trail_ExitSignals",[])]

        # 第一步：构建入场过滤条件
        entry_filter_names = []
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size)
        entry_filter = np.all(entry_filter_sum, axis=0) # t\f

        # 第二步：构建入场信号条件
        entry_signal_names = []
        entry_signal_sum = []
        e_names, e_arrays = zip(*entry_signal_combined)
        entry_signal_names.append("|".join(e_names))
        entry_signal_sum.append(np.any(e_arrays, axis=0))

        entry_signal = np.any(entry_signal_sum, axis=0)

        # 第三步：整合入场条件（过滤 AND 信号）
        entry_signal = entry_filter & entry_signal


        # 第四步：构建出场点位
        if exit_signal_combined:
            exit_name0, x_array = zip(*exit_signal_combined)
            exit_signal_array = list(x_array)
        else:
            exit_name0 =[]
            exit_signal_array = []

        exit_signal_names = ["|".join(list(exit_name0) )]

        # 转换为 numpy 数组
        exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_) if exit_signal_array else np.array([False]*len(entry_signal), dtype=np.bool_)
        exit_signal_sum = [exit_signal_array]
        exit_dict ={}
        for exit_trail0 in exit_trail_signal_combined:
            func_name, *func_params = parse_strategy_to_func_params(exit_trail0)

            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找

            params = parse_params_to_types(func_params)
            market_df['entry_signal'] = entry_signal.astype(int) if direction >0 else (entry_signal.astype(int) * -1)
            market_df['exit_signal'] = exit_signal_array.astype(int)*-1 if direction >0  else (exit_signal_array.astype(int) )
            exit_res = func(market_df, *params)
            if isinstance(exit_res,Dict):
                exit_signal = exit_res.get('price^signal_bool')
                exit_signal_sum.append(exit_signal)

            else:
                exit_signal = exit_res
                if len(exit_signal) >0:
                    exit_signal_sum.append(exit_signal)
                exit_res = {'price^signal_bool':exit_res}

            exit_dict.update({exit_trail0:exit_res})

        exit_signal = np.any(exit_signal_sum, axis=0)
        # 第六步：生成组合名称和持仓序列
        combo_name = stg_decoded.get('name')
        if combo_name is None:
            combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}&{'|'.join(list(exit_trail_signal_combined))}"
            combo_name += rf"&{direction_name}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[entry_signal] = 1 if direction >0  else -1
        position_series.loc[exit_signal] = 0
        position_series.ffill(inplace=True)

        return combo_name,position_series,exit_dict


    def evaluate_single_strategy(
            market_df: pd.DataFrame,
            precomputed_data: Dict[str, Dict[str, np.ndarray]],
            backtest_config: Dict,
            _SIGNAL_FUNCTIONS: Dict[str, Any],
            stg_decoded0: Dict[str, List[str]],
    ) -> Tuple[Tuple[str, pd.DataFrame], Dict[str, float]]:
        """
        评估单个策略（使用 jz.py 的 basic_metrics）
        Args:
            market_df: 市场数据 DataFrame
            decoded_params: 解码后的策略参数字典
            precomputed_data: 预计算的信号数据字典
            backtest_config: 回测配置字典
            jz_mode: 净值计算模式 ('f'=复利, 'd'=单利)
        Returns:
            Tuple[Tuple[str, pd.DataFrame], Dict[str, float]]: ((策略名称, 市场数据), 指标字典)
        """
        direction = stg_decoded0.get('direction')

        if direction is None:
            raise ValueError("direction must be specified")
        if direction in ['short', 'long']:
            pass
        else:
            raise ValueError("direction must be 'long' or 'short'")

        market_df0 = market_df.copy()

        combo_name, position_series ,exit_res_dict = generate_position_series4(
                                                    market_df=market_df0,
                                                    precomputed_data= precomputed_data,
                                                    stg_decoded=stg_decoded0,
                                                    _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
                                                )

        jz_series, metrics = compute_backtest_metrics_with_jz(
                                    market_df=market_df0,
                                    position_series=position_series.values,
                                    combo_name=combo_name,
                                    transaction_cost=backtest_config["transaction_cost"],
                                    rf=backtest_config.get("rf", 0.00),
                                    jz_mode=backtest_config["jz_mode"],
                                    resample_rule=backtest_config.get("resample_rule", ""),
                                )
        market_df0['jz'] = jz_series


        return combo_name, position_series.values, jz_series, metrics,exit_res_dict




def run_single_stg_to_pos(
        market_df_dict: {},
        strategy_name_map: [],
        base_inv = "15min",
        pre_cal_cpu_num0=1,
        start=pd.to_datetime(time.time(), unit='s', utc=True) - pd.Timedelta(days=100) ,
        end = pd.to_datetime(time.time(), unit='s', utc=True)

        ):
    '''
    {'account_id': 'acc-003', 'group': 'G00', 'direction': True, 'coin_name': 'CLmain', 'inv0': '15min',
     'cl_name': 'volume_ma_alignment^30^90^180^True&right_STOCH_J_2madiff_long^100^QT^190^3.6&is_false_signal&trailing_stop_profit^100^4.0^4.0&long',
     'cl_canshu': [1, 1], 'is_run': 1,
      'total_return': 45.582, 'annualized_return': 56.895, 'max_drawdown': 2.786, 'sharpe_ratio': 6.199, 'sortino_ratio': 7.829, 'calmar_ratio': 20.419, 'annualized_volatility': 9.178,
       '评分': 65.77990410772452, '基因多样性': 75.0, 'avg_correlation': 0.1497578479518154, 'avg_pos_correlation': 0.2670276750843771, '標記': 'alltime',
        '策略名称': 'portfolio', '日波动率%': 0.48, 'bar胜率%': 27.579, 'days': 304.3541666666667, '开始时间': '2026-01-01', '结束时间': '2026-11-02',
         'cl_id': 'CLmain+15min+volume_ma_alignment^30^90^180^True&right_STOCH_J_2madiff_long^100^QT^190^3.6&is_false_signal&trailing_stop_profit^100^4.0^4.0&long+[1, 1]+G00+acc-003',
         'cl_index': 'cl_1'}

    '''
    global _SIGNAL_FUNCTIONS
    # 回测默认配置
    backtest_config = {
        "transaction_cost": 0.0005,  # 单边交易成本（万三）
        "direction_long": 1,  # 做多方向
        "ignore_new_entry": True,  # 持仓时不更新出场条件
        "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
        "rf": 0.00,
        "jz_mode": "d",

    }


    all_cl_cfg_dict = {stg_str_name0['cl_name']:stg_str_name0 for stg_str_name0 in strategy_name_map}
    all_stg_str_name_list = list(all_cl_cfg_dict.keys())
    print(all_stg_str_name_list)
    # exit()

    all_stg_decode_params_map, stg_name_list_cfg = stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list)

    logger.info("正在加载市场数据...")
    # 预计算所有信号
    logger.info("正在预计算所有信号...")
    market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(market_df_dict, stg_name_list_cfg, start, end, _SIGNAL_FUNCTIONS, pre_cal_cpu_num0)

    market_df0 = market_df.copy()

    exit_all_res_dict = {}
    backtest_res_dict = {}
    backtest_res_dict.setdefault("market_data", {})['market_data'] = market_df0

    for stg_str_name, stg_decoded0 in all_stg_decode_params_map.items():

        try:
            strategy_cfg0 = all_cl_cfg_dict.get(stg_str_name)
            combo_name, position_series, jz_series, metrics, exit_res_dict = evaluate_single_strategy(market_df.copy(),
                                                                                                     precomputed_data,
                                                                                                     backtest_config,
                                                                                                      _SIGNAL_FUNCTIONS,
                                                                                                     stg_decoded0=stg_decoded0
                                                                                                     )

            exit_all_res_dict[stg_str_name] = exit_res_dict
            metrics.update({"code_id": strategy_cfg0.get("coin_name")})

            backtest_res_dict.setdefault(stg_str_name, {})['metrics'] = metrics
            backtest_res_dict.setdefault(stg_str_name, {})['position'] = position_series
            backtest_res_dict.setdefault(stg_str_name, {})['jz'] = jz_series

        except Exception as e:
            print(e)
            print(traceback.format_exc())
            logger.error(f"策略回测失败：{combo_name}", exc_info=True)
            continue

    precomputed_data_full_all['trail_ExitSignals'] = exit_all_res_dict

    return backtest_res_dict,precomputed_data_full_all

if __name__ == "__main__":

    def recal(dfjz0, inv='1MS'):
        grouper = pd.Grouper(key='datetime', freq=inv, closed='left')
        dfjz0['opt_jz'] = dfjz0.groupby(grouper)['opt_jz'].transform(
            lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
        )
        dfjz0['raw_jz'] = dfjz0.groupby(grouper)['raw_jz'].transform(
            lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
        )
        dfjz0['portfolio_jz'] = dfjz0.groupby(grouper)['portfolio_jz'].transform(
            lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
        )
        dfjz0['close'] = dfjz0.groupby(grouper)['close'].transform(
            lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
        )
        dfjz0['interval_start'] = dfjz0.groupby(grouper)['datetime'].transform('first')
        return dfjz0


    import redis
    import pandas as pd

    import matplotlib.pyplot as plt
    import matplotlib

    logger.remove()
    logger.add(sys.stderr, level="DEBUG")
    matplotlib.use('tkAgg')
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    matplotlib.rcParams['font.family'] = 'sans-serif'
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei',  # 有中文
                                              'SimHei',
                                              'Arial Unicode MS',
                                              'DejaVu Sans']  # 兜底
    matplotlib.rcParams['axes.unicode_minus'] = False
    inv0 = '15min'
    data_redis_client = redis.Redis(
        host="47.83.140.255",
        # host="47.239.69.67",
        port=6379,
        password="e7LpFUoMwBzjfPBvJW",
        decode_responses=True
    )
    data_redis_client_list = redis.Redis(
        host="47.239.69.67",
        port=6379,
        password="e7LpFUoMwBzjfPBvJW",
        decode_responses=True
    )
    data_redis_client_list = redis.Redis(
        host="47.119.185.124",
        port=6379,
        password="e7LpFUoMwBzjfPBvJW",
        decode_responses=True
    )

    inv0 = "15min"

    if 1:

        use_cols = ['account_id', 'group', 'direction', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run',
                    'total_return', 'annualized_return', 'max_drawdown', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio',
                    'annualized_volatility', '评分', '基因多样性', 'avg_correlation', 'avg_pos_correlation', '標記', '策略名称',
                    '日波动率%', 'bar胜率%', 'days', '开始时间', '结束时间',
                    ]
        st_time = '2026-01-01 00:00:00'
        start = pd.to_datetime(st_time, utc=True)
        end = pd.to_datetime("2026-11-25", utc=True)

        st_num = 5000

        csv_p = rf"..\实盘参数_group_results_real.csv"
        csv_p = rf"..\实盘参数_group_results.csv"
        # csv_p = rf".\inverse.csv"

        if os.path.exists(csv_p):
            df0 = pd.read_csv(csv_p)
            # df0.loc[df0['group']=='long','direction'] = True
            # df0.loc[df0['group']=='short','direction'] = False
            # df0['cl_name'] = df0['策略名称']
            # df0['direction'] = df0['cl_name'].apply(lambda x: x.split("&")[-1])
            # df0['inv0'] = "15min" if 'inv0' not in df0.keys() else df0
            # df0['coin_name'] = "" if 'coin_name' not in df0.keys() else df0
            # df0['group'] = "001" if 'group' not in df0.keys() else df0

            df0.loc[df0['direction']=='long','direction'] = True
            df0.loc[df0['direction']=='short','direction'] = False
            d_list = df0['direction'].unique()
            g_list = df0['group'].unique()
            inv_list = df0['inv0'].unique()
            coin_name_list = df0['coin_name'].unique()
            # print(list(df0.keys()))
            df0 = df0.rename(columns={k:k.replace('总收益率%','累计收益率%') for k in df0.keys() if '总收益率%' in k })
            df0['ft'] = df0['cl_name'].apply(lambda x:x.split("+")[0])
            print(df0.tail())
            df0 = df0.sort_values("2026-10-01+累计收益率%") if "2026-10-01+累计收益率%" in df0.keys() else df0
            df0 = df0.drop_duplicates(['cl_name'], keep='first') if "cl_name" in df0.keys() else df0
            # df0['cl_name'] = df0['cl_name'].apply(lambda x: str(x).replace("long", "short").replace("higher0", "lower0"))
            # df0['cl_name'] = df0['cl_name'].apply(lambda x: str(x).replace("short", "long").replace("lower0", "higher0"))

            # df0 = df0[df0['2026-11-01+累计收益率%'].astype(float) > -0.75] if '2026-11-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-10-01+累计收益率%'].astype(float) > -0.5] if '2026-10-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-09-01+累计收益率%'].astype(float) > -0.5] if '2026-09-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-08-01+累计收益率%'].astype(float) > -0.5] if '2026-08-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-07-01+累计收益率%'].astype(float) > -0.5] if '2026-07-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-06-01+累计收益率%'].astype(float) > -0.5] if '2026-06-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-05-01+累计收益率%'].astype(float) > -0.52] if '2026-05-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-04-01+累计收益率%'].astype(float) > -0.52] if '2026-04-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-03-01+累计收益率%'].astype(float) > 0.52] if '2026-03-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-02-01+累计收益率%'].astype(float) > 0.52] if '2026-02-01+累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['2026-01-01+累计收益率%'].astype(float) > 0.52] if '2026-01-01+累计收益率%' in df0.keys() else df0
            #
            # df0 = df0[df0['最大回撤%'].astype(float)< 5] if '最大回撤%' in df0.keys() else df0
            # df0 = df0[df0['最大连续亏损次数'].astype(float)<8] if '最大连续亏损次数' in df0.keys() else df0
            # df0 = df0[df0['累计收益率%'].astype(float) > 15] if '累计收益率%' in df0.keys() else df0
            # df0 = df0[df0['累计收益率%'].astype(float) < df0['累计收益率%'].quantile(0.5)] if '累计收益率%' in df0.keys() else df0
            # df0 = df0[(df0['交易胜率%'].astype(float) > df0['交易胜率%'].quantile(0.9)) |(df0['交易次数'].astype(float) > df0['交易次数'].quantile(0.9))] if '盈亏比' in df0.keys() else df0
            # df0 = df0[(df0['交易胜率%'].astype(float) > df0['交易胜率%'].quantile(0.9)) |(df0['交易次数'].astype(float) < df0['交易次数'].quantile(0.1))] if '盈亏比' in df0.keys() else df0
            # df0 = df0[(df0['交易胜率%'].astype(float) < df0['交易胜率%'].quantile(0.1)) |(df0['交易次数'].astype(float) > df0['交易次数'].quantile(0.9))] if '盈亏比' in df0.keys() else df0
            # df0 = df0[(df0['交易胜率%'].astype(float) < df0['交易胜率%'].quantile(0.1)) |(df0['交易次数'].astype(float) < df0['交易次数'].quantile(0.1))] if '盈亏比' in df0.keys() else df0
            # df0 = df0[df0['盈亏比'].astype(float) > df0['盈亏比'].quantile(0.9)] if '盈亏比' in df0.keys() else df0
            # df0 = df0.drop_duplicates(['cl_name'], keep='first')
            df0 = df0.drop_duplicates(['累计收益率%'], keep='first') if "累计收益率%" in df0.keys() else df0
            print(df0.describe())

            all_get_cl = []
            for k ,g in df0.groupby('ft'):
                all_get_cl.append(g.tail(10))
                # all_get_cl.append(g.head(3))
            df0 = pd.concat(all_get_cl)
            print(df0.describe())
            # exit()
            df0['group'] = "G00"
            df000 = df0[use_cols].copy()
            df000.to_csv(csv_p.replace(".csv", '_real.csv'), index=False)

            # exit()
            for k, g in df000.groupby(['coin_name']):
                print(k, g.shape[0] / 2)
            # input()
            for p, df_0 in df000.groupby(['coin_name']):
                s0 = p[0]
                all_jz_log = pd.DataFrame()
                all_pos_log = pd.DataFrame()
                all_stg_names_set = set()
                print(s0)
                print(df_0.tail())
                all_stg_names_list = []

                for pp, df in df_0.groupby(['direction', 'inv0']):
                    dr0, inv0 = pp
                    if df.empty:
                        raise ValueError(f"{s0} {dr0} {inv0} 空数据")
                        # continue
                    if dr0:
                        df['cl_canshu'] = "[1,1]"
                        dr0 = True
                    else:
                        df['cl_canshu'] = "[1,-1]"
                        dr0 = False

                    df = df.drop_duplicates('cl_name')
                    cl_names = df[['cl_name', 'cl_canshu']].to_dict('records')
                    df_cl_cfg_list = df.to_dict('records')
                    # kline_ = data_redis_client_list.lrange(f"tiger_his_kline_list:{inv0}:{s0}", -1*st_num, -1)
                    # df0 = pd.DataFrame(orjson.loads(kline0) for kline0 in kline_)
                    # df0['volume'] = df0['vol']

                    # kline_ = data_redis_client.hget(f"tiger_kline:{inv0}", s0)
                    # df0 = pd.read_json(kline_)
                    market_df_dict = {}
                    df0 = pd.read_csv(rf"D:\贵金属_data\comex_15min\comex_{s0}_15min.csv")
                    df0['candle_begin_time'] = pd.to_datetime(df0['candle_begin_time'], utc=True)
                    df0 = df0[df0['candle_begin_time'] >= pd.to_datetime(st_time, utc=True) - pd.Timedelta(days=300)]
                    market_df_dict["15min"] = df0
                    for inv00 in ['1h','2h',]:
                        df00 = resample_market_data(df0,inv00,'candle_begin_time')
                        print(df00.tail())
                        market_df_dict[inv00] = df00
                        # print(df0.tail())
                    # kline_ = data_redis_client.hget(f"ib_kline:{inv0}", "SI2612")
                    # kline_ = data_redis_client.hget(f"tiger_kline:{inv0}", "SImain")
                    # df0 = pd.read_json(kline_)
                    # print(df0.tail())

                    # 回测默认配置
                    BACKTEST_CONFIG = {
                        "direction_long": dr0,  # 做多方向
                        "transaction_cost": 0.0005,  # 单边交易成本（万三）
                        "ignore_new_entry": True,  # 持仓时不更新出场条件
                        "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
                        "rf": 0.00,
                        "jz_mode": "d"  # 无风险利率
                    }
                    code_id = s0
                    try:
                        all_pos_df_dict = {}
                        all_jz_df_dict = {}
                        mk_dict = {}
                        all_metrics_dict = {}
                        aim_inv0,df_cl_cfg_list = "15min",df_cl_cfg_list
                        backtest_res_dict, precomputed_data_full_all = run_single_stg_to_pos(  market_df_dict=market_df_dict,
                                                                                               strategy_name_map=df_cl_cfg_list,
                                                                                               base_inv="15min",
                                                                                               pre_cal_cpu_num0=1,
                                                                                               start=start,
                                                                                               end= end

                        )

                        mkdata = backtest_res_dict.pop("market_data")['market_data']
                        mkdata_dict = mkdata.to_dict('list')

                        pos_df_dict = {}
                        jz_df_dict = {}
                        for stg_name, stg_result in backtest_res_dict.items():
                            all_metrics_dict[stg_name] = {"symbol": s0, "inv0": aim_inv0, **stg_result.get('metrics', {})}
                            pos_df_dict[stg_name] = stg_result.get('position')
                            jz_df_dict[stg_name] = stg_result.get('jz')

                        if aim_inv0 in ["15min"]:
                            mk_dict = {k: v for k, v in mkdata_dict.items() if k in ['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']}
                            base_time = mkdata_dict['candle_begin_time']
                            all_pos_df_dict['candle_begin_time'] = base_time

                        elif aim_inv0 in ["30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D"]:
                            inv_num = int(pd.Timedelta(aim_inv0) / pd.Timedelta("15min"))
                            aim_time = mkdata_dict['candle_begin_time']
                            if (aim_inv0 is None) or (base_time is None):
                                raise "aim_inv0 is None  or  aim_inv0 is None"
                            pos_df_dict = trans_data_to_base_time(pos_df_dict, inv_num, aim_time, base_time, time_name="candle_begin_time")
                            jz_df_dict = trans_data_to_base_time(jz_df_dict, inv_num, aim_time, base_time, time_name="candle_begin_time")

                        all_pos_df_dict.update(pos_df_dict)
                        all_jz_df_dict.update(jz_df_dict)


                        # df00.to_csv("inverse.csv", index=False)
                    except Exception as e:
                        print(traceback.format_exc())

                    all_mitrics_df = pd.DataFrame(all_metrics_dict).T
                    all_stg_names_list .extend(list(all_metrics_dict.keys()))
                    print(all_mitrics_df)
                    if all_pos_log.empty:
                        all_jz_df_dict.update(mk_dict)
                        all_pos_df_dict.update(mk_dict)
                        all_jz_0 = pd.DataFrame(all_jz_df_dict)
                        all_pos_0 = pd.DataFrame(all_pos_df_dict)
                        all_pos_log = all_pos_0
                        all_jz_log = all_jz_0
                    else:
                        all_jz_df_dict['candle_begin_time'] = mk_dict['candle_begin_time']
                        all_pos_df_dict['candle_begin_time'] = mk_dict['candle_begin_time']
                        all_jz_0 = pd.DataFrame(all_jz_df_dict)
                        all_pos_0 = pd.DataFrame(all_pos_df_dict)

                        all_pos_log = pd.merge(all_pos_log,all_pos_0,on="candle_begin_time",how="left")
                        all_jz_log = pd.merge(all_jz_log,all_jz_0,on="candle_begin_time",how="left")

                    # print(pp)
                    # print(all_pos_0.describe())



                    # from echarts_render_pool import render_jz_pos

                    # dir_path = rf'..\html_save'
                    # dir_path = rf'D:\IB_CTA_SYS\最新版本-V11\html_save'
                    # render_jz_pos(all_jz_log, all_pos_log,res_df=pd.DataFrame(df00),
                    #               out_path=fr"{dir_path}\{code_id}_{inv0}_pool_jz_pos.html")
                    # exit()

                    if 0:
                        from rolling_jz_func import rolling_jz_func
                        print(all_jz_log.tail())

                        rank_df, rank_jz_df = rolling_jz_func(all_jz_log,  stg_names = all_stg_names_list, anchor_time="01:00:00",rolling_n=180,group_N=10)

                        print(rank_jz_df.tail())
                        rank_jz_df = rank_jz_df.reset_index(drop=True)
                        plt.plot(rank_jz_df,label = rank_jz_df.keys())
                        plt.plot(rank_jz_df['jz_rank_1']+rank_jz_df['jz_rank_2']-1,label = "1+10")
                        clsoe0 = all_jz_log['close'].loc[all_jz_log.index]
                        plt.plot(clsoe0/clsoe0.iloc[0],label = "clsoe")
                        ticks = all_jz_log.index[::3 * 100]
                        labels = all_jz_log["candle_begin_time"].dt.strftime("%m-%d").iloc[::3 * 100]
                        plt.xticks(ticks, labels,rotation =90)

                        plt.legend()
                        plt.grid()
                        plt.show()
                        continue
                        exit()
                # print(all_pos_log.describe())
                # exit()
                if 1:

                    print(all_pos_log.tail())
                    all_stg_names_list = list(set(all_stg_names_list))
                    aim_u = 1 / (len(all_stg_names_list) * 0.5)*1
                    aim_d = -1 / (len(all_stg_names_list) * 0.5)*1

                    div0num = 0.01
                    all_pos_log['pos0'] = all_pos_log[list(all_stg_names_list)].mean(axis=1)
                    all_pos_log['pos'] = all_pos_log['pos0']*2
                    # all_pos_log['pos'] = all_pos_log['pos0'].apply(lambda x: div0num * np.sign(x) * (abs(x) // div0num))
                    # all_pos_log['pos0'] = all_pos_log[list(all_stg_names_list)].sum(axis=1)

                    # all_pos_log.loc[all_pos_log['pos0'] > 0.1, 'pos'] = 1
                    # all_pos_log.loc[all_pos_log['pos0'] <= 0.1, 'pos'] = 0
                    # all_pos_log.loc[all_pos_log['pos0'] < -0.1, 'pos'] = -1
                    # all_pos_log.loc[all_pos_log['pos0'] >= -0.1, 'pos'] = 0

                    # all_pos_log.loc[all_pos_log['pos0'] > aim_u, 'pos'] = 1
                    # # all_pos_log.loc[all_pos_log['pos0'] <= aim_u, 'pos'] = 1
                    # all_pos_log.loc[all_pos_log['pos0'] < aim_d, 'pos'] = -1
                    # # all_pos_log.loc[all_pos_log['pos0'] > aim_d, 'pos'] = 0
                    # all_pos_log.loc[(all_pos_log['pos0'] <= aim_u) & (all_pos_log['pos0'] >= aim_d), 'pos'] = 0
                    # all_pos_log['pos'] = (all_pos_log['pos']).clip(-1, 1)
                    # all_pos_log['pos'] = all_pos_log['pos'].apply(lambda x: div0num * np.sign(x) * (abs(x) // div0num))

                    # quantile =0.9
                    # all_pos_log['up'] = 1*(all_pos_log['pos0'].shift().rolling(100).quantile(0.75))
                    # all_pos_log['down'] = -1*(all_pos_log['pos0'].shift().rolling(100).quantile(0.25))
                    # all_pos_log['1'] = aim_u
                    # all_pos_log['-1'] = -1*aim_d
                    # all_pos_log['up'] = all_pos_log[['up','1']].max(axis=1)
                    # all_pos_log['down'] = all_pos_log[['down','-1']].min(axis=1)
                    # all_pos_log.loc[all_pos_log['pos0'] > all_pos_log['up'],'pos']=1
                    # all_pos_log.loc[all_pos_log['pos0'] < all_pos_log['down'],'pos']=-1
                    # all_pos_log.loc[(all_pos_log['pos0'].ffill() > 0)&(all_pos_log['pos0'] <= 0),'pos']=0
                    # all_pos_log.loc[(all_pos_log['pos0'].ffill() < 0)&(all_pos_log['pos0'] >= 0),'pos']=0
                    # all_pos_log['pos'] = all_pos_log['pos'].apply(lambda x:div0num*np.sign(x)*(abs(x)//div0num))

                    # all_pos_log['pos0'] = all_pos_log['pos0']/all_pos_log['pos0'].rolling(100,min_periods=2).std()
                    # all_pos_log['pos'] = talib.TANH( all_pos_log['pos0'])
                    # all_pos_log['pos'] = all_pos_log['pos'].apply(lambda x:div0num*np.sign(x)*(abs(x)//div0num))
                    print(all_pos_log.tail())

                    jz_series, metrics = compute_backtest_metrics_with_jz(
                        market_df=all_pos_log,
                        position_series=all_pos_log['pos'].values,
                        combo_name='combo',
                        transaction_cost=BACKTEST_CONFIG["transaction_cost"],
                        rf=0,
                        jz_mode=BACKTEST_CONFIG["jz_mode"],
                        resample_rule=BACKTEST_CONFIG.get("resample_rule", ""),
                    )
                    all_jz_log['jz_m'] = all_jz_log[list(all_stg_names_list)].mean(axis=1)
                    all_jz_log['jz_s'] = all_jz_log[list(all_stg_names_list)].sum(axis=1)
                    all_jz_log['jz'] = jz_series
                    all_jz_log[all_stg_names_list] = all_jz_log[all_stg_names_list] / all_jz_log[all_stg_names_list].iloc[0]
                    grouper = pd.Grouper(key='candle_begin_time', freq='1MS', closed='left')
                    all_jz_log['per_jz'] = all_jz_log.groupby(grouper)['jz'].transform(lambda x: x / x.iloc[0] if len(x) > 0 else np.nan)

                    all_jz_log['close0'] = all_jz_log['close'] / all_jz_log['close'].iloc[0]
                    all_jz_log['close0_per'] = all_jz_log.groupby(grouper)['close0'].transform(lambda x: x / x.iloc[0] if len(x) > 0 else np.nan)
                    all_jz_log['interval_start'] = all_jz_log.groupby(grouper)['candle_begin_time'].transform('first')

                if 1:
                    fig, axs = plt.subplots(5, 1, sharex=True, figsize=(12, 10))

                    axs[0].set_title(rf'{dr0}-{s0}-inv:{inv0}')
                    all_jz_log[all_stg_names_list] = all_jz_log.groupby(grouper)[all_stg_names_list].transform(
                        lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
                    )
                    axs[0].plot(all_jz_log[list(all_stg_names_list)], label=all_stg_names_list)
                    axs[0].plot(all_jz_log["per_jz"], label='per_jz', color='black', linewidth=1.5)
                    axs[0].vlines(all_jz_log[all_jz_log['interval_start'] == all_jz_log['candle_begin_time']].index,
                                  0.9, all_jz_log['per_jz'].max() + 0.05,
                                  linestyles="dashed", linewidth=1.1, colors='b')
                    axs[0].set_yscale('log')  # ← 加这一行
                    # leg = axs[0].legend(bbox_to_anchor=(-0.15, 1.25), loc='upper left',
                    #                     fontsize=8, framealpha=0.015)
                    # for text in leg.get_texts():
                    #     text.set_alpha(0.5)
                    axs[0].grid(which='both', alpha=0.3)  # ← 对数轴建议同时显示主/次刻度网格

                    axs[1].plot(all_jz_log['close0_per'], label='close0_per', color='black', linewidth=1.2)
                    axs[1].plot(all_jz_log['per_jz'], label='per_jz', color='red', linewidth=1.2)
                    axs[1].vlines(all_jz_log[all_jz_log['interval_start'] == all_jz_log['candle_begin_time']].index,
                                  0.9, all_jz_log['per_jz'].max() + 0.05,
                                  linestyles="dashed", linewidth=1.1, colors='b')
                    # axs[1].set_yscale('log')  # ← 加这一行
                    axs[1].grid(which='both', alpha=0.3)

                    axs[2].plot(all_jz_log['jz_m'], label="jz_m", color='black', linewidth=1.5)
                    axs[2].plot(all_jz_log['close'] / all_jz_log['close'].iloc[0],
                                label='close', color='blue', linewidth=1.2)
                    axs[2].plot(all_jz_log['jz'], label='jz', color='red', linewidth=1.2)
                    ax2r = axs[2].twinx()
                    # ax2r.plot(100 * (1 - all_jz_log['jz'] / all_jz_log['jz'].cummax()),
                    #           label='mmd', color='green', alpha=0.3, linewidth=1.2)
                    ax2r.plot((all_jz_log['jz'].cummax() - all_jz_log['jz']  ),
                              label='mmd', color='green', alpha=0.3, linewidth=1.2)
                    # axs[2].set_yscale('log')  # ← 加这一行（只影响左轴）
                    axs[2].grid(which='both', alpha=0.3)
                    axs[2].legend()

                    # axs[3] 是仓位信号（0/1/2/3），不要用 log
                    axs[3].plot(all_pos_log['pos0'], label='pos', color='black')
                    axs[3].plot(all_pos_log['pos'] + 3, label='pos', color='red')
                    axs[3].grid()
                    axs[3].legend()

                    # 修复：先设置刻度位置，再设置标签与旋转角度
                    ticks = all_jz_log.index[::3 * 100]
                    labels = all_jz_log["candle_begin_time"].dt.strftime("%m-%d").iloc[::3 * 100]

                    axs[4].text(-1.5, 0.3, pd.DataFrame(all_mitrics_df).describe([0.5]).round(2).iloc[:, 5:29].to_string(),fontsize=6,fontfamily='SimHei')
                    metrics = [(k, v) for k, v in metrics.items()]
                    axs[4].text(-1.5, 0.05, metrics[3:10],fontsize=5,fontfamily='SimHei')

                    # 直接作用于最底部子图，不会被 sharex=True 屏蔽
                    axs[4].set_xticks(ticks)
                    axs[4].set_xticklabels(labels)
                    plt.setp(axs[4].get_xticklabels(), rotation=90)
                    # fig.savefig(rf'{s0}-{inv0}.png', dpi=500)
                    plt.legend()
                    plt.show()
                    plt.close()

