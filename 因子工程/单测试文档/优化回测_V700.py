# -*- coding: utf-8 -*-
# ==================== V700 版本说明(2026-12-15) ====================
# 基于 优化回测_V600.py, 两项改进:
#   1. 多进程评估池改用 shared_memory: 大 numpy 数组(行情/预计算信号)只写一份共享内存块,
#      worker 零拷贝映射(只读), 替代 V600 的 initargs 全量 pickle 每 worker 复制。
#      小数组(<64KB)仍随 initargs 传递, 小数据量行为与 V600 一致。
#   2. import_modules 严格注册: 只登记 m_list 各池自身定义的函数(__module__ ∈ m_list),
#      排除 import 进来的 numpy/pandas/talib 库函数, 消除策略名与库函数名撞车隐患。
# 回测语义(信号/持仓/成交/指标)与 V600 完全一致。

import os
import sys
import time
import traceback
import warnings
from typing import Dict, List, Tuple, Union, Any, Optional
from datetime import datetime
from importlib import import_module
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

logger.remove()
logger.add(sys.stderr, level="INFO")

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)

# ==================== 全局常量 ====================
# 统一的信号周期白名单(信号名 "30min+xxx^..." 的 "+" 前缀部分),全模块唯一来源
# 【2026-12-14 新增秒级】1s/5s/10s/15s/30s 可作基准周期或信号前缀;注意 csv 行数随周期缩短线性膨胀,
# 1s 级全量预计算+多进程复制会撞内存墙(约 9GB/500 信号),5s~30s 可直接用
PERIOD_LIST = ["1s", "5s", "10s", "15s", "30s",
               "1min", "3min", "5min", "10min", "15min", "30min",
               "1h", "2h", "4h", "6h", "8h", "12h",
               "1D", "2D", "3D", "5D", "1W", "2W", "1M"]

# V600 新增 backtest_config 控制字段及默认值(均可在调用方 backtest_config 中覆盖)
V600_DEFAULTS = {
    "return_series": False,      # worker 是否回传 position/jz 序列
    "sub_period_last_n": 3,      # 月度子时段指标只算最近 N 个; None=全部(V500 行为)
    "keep_factor_dict": False,   # 预计算是否保留完整因子字典(绘图/调试用)
}


def is_false_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([False] * len(market_df))


def is_use_filter_exit(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([True] * len(market_df))


def is_use_filter_entry(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([False] * len(market_df))


def is_true_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
    return np.array([True] * len(market_df))


# ==================== 基础工具 ====================
def import_modules(m_list):
    """【V700 严格注册】只登记 m_list 各池自身定义的可调用对象(检查 __module__ ∈ m_list)。
    V600 原版收集模块全部命名空间(含 import 进来的 numpy/pandas/talib 库函数),
    存在策略名与库函数名撞车时静默解析到错误函数的隐患。
    占位函数(is_true_signal 等)在 precal 阶段按名特判, 不依赖本注册表, 不受影响。"""
    for mm in m_list:
        import_module(mm)
    m_list_set = set(m_list)
    _SIGNAL_FUNCTIONS = {}
    for module_path in m_list[:]:
        module = sys.modules[module_path]
        for name in dir(module):
            if name.startswith('_') or name.startswith('builtins'):
                continue
            obj = getattr(module, name)
            if not callable(obj):
                continue
            if getattr(obj, '__module__', None) not in m_list_set:
                continue  # 库函数/其他来源, 不登记
            _SIGNAL_FUNCTIONS[name] = obj
    logger.info(f"[V700] 已注册 {len(_SIGNAL_FUNCTIONS)} 个信号函数, 来源: {m_list}")
    return _SIGNAL_FUNCTIONS


def load_market_data(code_id, start, end, market_data_paths, HISTORICAL_BUFFER_DAYS=30):
    """加载并准备市场数据(纯函数), 与 V500 一致"""
    market_path = market_data_paths.get(code_id)
    if market_path is None:
        raise ValueError(f"未找到 {code_id} 的市场数据路径")
    print(f"正在加载 {code_id} 的市场数据...")
    print(f"{market_path}")
    market_df = pd.read_csv(market_path)
    market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"], utc=True)
    market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()
    buffer_start = pd.to_datetime(start, utc=True) - pd.Timedelta(days=HISTORICAL_BUFFER_DAYS)
    market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= pd.to_datetime(end, utc=True))].reset_index(drop=True)
    return market_df


def resample_market_data(market_df, inv, base_time_inv="15min"):
    if inv == base_time_inv:
        market_df_new = market_df
    else:
        market_df_new = market_df.resample(rule=inv, on="datetime", label='left', closed='left').agg(
            {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'})
        market_df_new.dropna(subset=["close"], inplace=True)
        market_df_new.reset_index(drop=False, inplace=True)
    return market_df_new


def trans_data_to_base_time(signal_dict, inv_num, datetime_series, datetime_series_15,
                            time_name="datetime", base_rule=None):
    """把 zq 周期的信号映射回基准周期网格(防前视对齐)。
    V600: base_rule 改为必传(显式传入基准周期,不再有 '15min' 默认值)"""
    if base_rule is None:
        raise ValueError("V600: trans_data_to_base_time 必须显式传入 base_rule(基准周期)")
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


def parse_params_to_types(params):
    """字符串参数转类型, 与 V500 一致"""
    converted = []
    for param in params:
        if param in ['True', "False"]:
            converted.append(param == "True")
        elif "." in param:
            converted.append(round(float(param), 5))
        elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
            converted.append(int(param))
        else:
            converted.append(param)
    return converted


def parse_strategy_to_func_params(signal_name):
    # 【2026-12-16】strip 防御: 策略串环节的首尾空白(配置手滑)不再导致"函数未找到"
    parts = [p.strip() for p in signal_name.split("^")]
    func_name, *func_params = parts
    return func_name, *func_params


def stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list):
    """策略名称列表 → (策略解码字典, 预计算配置), 与 V500 一致"""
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
    stg_name_list_cfg = {"EntryFilters": {'name': "EntryFilters", "select_count": 1, 'combination': 'and',
                                          'items': list(set(f_list))},
                         'EntrySignals': {'name': "EntrySignals", "select_count": 1, 'combination': 'or',
                                          'items': list(set(e_list))},
                         'ExitSignals': {'name': "ExitSignals", "select_count": 1, 'combination': 'or',
                                         'items': list(set(ex_list))},
                         'trail_ExitSignals': {'name': "trail_ExitSignals", "select_count": 1, 'combination': 'or',
                                               'items': list(set(tr_list))},
                         }
    return all_stg_decode_params_map, stg_name_list_cfg


# ==================== 预计算层 ====================
_precompute_ctx = {}


def _init_precompute_worker(ctx_dict):
    global _precompute_ctx
    _precompute_ctx = ctx_dict


def _worker_wrapper(name):
    res_dict, res_arr = precal_mutil_signal(name, _precompute_ctx)
    return name, res_dict, res_arr


def precal_mutil_signal(name, task_cfg):
    market_df = task_cfg["market_df"]
    extra_exit_names = task_cfg["extra_exit_names"]
    pool_concatenate = task_cfg["pool_concatenate"]
    _SIGNAL_FUNCTIONS = task_cfg["_SIGNAL_FUNCTIONS"]
    parse_strategy_fn = task_cfg["parse_strategy_fn"]
    parse_params_fn = task_cfg["parse_params_fn"]
    aim_time = task_cfg["aim_time"]
    base_time = task_cfg["base_time"]
    time_name = task_cfg["time_name"]
    base_time_inv = task_cfg["base_time_inv"]
    including_factor = task_cfg.get("including_factor", False)

    n_bars = len(market_df)
    if pool_concatenate == "and":
        res0 = np.ones(n_bars, dtype=bool)
    else:
        res0 = np.zeros(n_bars, dtype=bool)

    def get_cal_func(func_name):
        if func_name in _SIGNAL_FUNCTIONS:
            return _SIGNAL_FUNCTIONS[func_name]
        raise ValueError(f"函数 '{func_name}' 未找到。")

    def _eval_single(name0):
        zq = name0.split("+")[0]
        if zq in PERIOD_LIST:
            name0 = name0.split("+")[1]

        func_name = name0.split("^")[0]
        if func_name in ['is_true_signal',"is_use_filter_exit"]:
            if zq in PERIOD_LIST and zq != base_time_inv:
                raise ValueError(f"is_true_signal 不支持非基准周期前缀: {name0}(zq={zq}, base={base_time_inv})")
            res_arr = np.ones(len(market_df), dtype=bool)
            return {"price^signal_bool": res_arr}, res_arr
        elif func_name in ['is_false_signal',"is_use_filter_entry"]:
            if zq in PERIOD_LIST and zq != base_time_inv:
                raise ValueError(f"is_false_signal 不支持非基准周期前缀: {name0}(zq={zq}, base={base_time_inv})")
            res_arr = np.zeros(len(market_df), dtype=bool)
            return {"price^signal_bool": res_arr}, res_arr
        elif ("^" not in name0) or (func_name in extra_exit_names) or func_name.startswith("trail") or "trail" in func_name:
            if zq in PERIOD_LIST and zq != base_time_inv:
                raise ValueError(f"占位/出场信号不支持非基准周期前缀: {name0}(zq={zq}, base={base_time_inv})")
            res_arr = res0
            return {"price^signal_bool": res_arr}, res_arr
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
            elif isinstance(res, pd.Series):
                result_dict = {"price^signal_bool": res.values}
            elif isinstance(res, np.ndarray):
                result_dict = {"price^signal_bool": res}
            else:
                raise TypeError(f"信号 '{name0}' 返回值类型错误: {type(res)}")

            # ---- 周期映射回基准: 全部由 base_time_inv 推导 ----
            if zq in PERIOD_LIST and zq != base_time_inv:
                zq_td = pd.Timedelta(zq)
                base_td = pd.Timedelta(base_time_inv)
                if zq_td <= base_td:
                    raise ValueError(f"信号周期 {zq} 小于基准周期 {base_time_inv}, V600 不支持(避免 shift(-1) 前视): {name0}")
                inv_num = int(zq_td / base_td)
                if inv_num != (zq_td / base_td):
                    # 【2026-12-14】非整数倍组合(如 15s 信号配 10s 基准, 15min 配 10min)原先被 int() 静默截断成同周期,
                    # 映射错位且无任何报错, 显式拒绝
                    raise ValueError(f"信号周期 {zq} 不是基准周期 {base_time_inv} 的整数倍, 无法无损映射: {name0}")
                result_dict = trans_data_to_base_time(result_dict, inv_num, aim_time, base_time, time_name,
                                                      base_rule=base_time_inv)

            # keep_factor_dict=False 时只回传最终布尔数组, 不回传完整因子字典
            return (result_dict if including_factor else {}), result_dict.get("price^signal_bool")

    res_signal_dict = {}
    if "|" in name:
        name_res = []
        names = name.split("|")
        for _name in names:
            resdict, res_arr = _eval_single(_name)
            res_arr = np.nan_to_num(res_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(bool)
            res_signal_dict[_name] = resdict
            name_res.append(res_arr)

        if pool_concatenate in ["or", "|"]:
            all_res = np.any(name_res, axis=0)
            all_res_shift = np.concatenate([[False], all_res[:-1]])
            all_res = all_res & ~all_res_shift
        elif pool_concatenate in ["and", "&"]:
            all_res = np.all(name_res, axis=0)
        else:
            all_res = np.any(name_res, axis=0)
        return res_signal_dict, all_res
    else:
        resdict, res_arr = _eval_single(name)
        res_arr = np.nan_to_num(res_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(bool)
        res_signal_dict[name] = resdict

        if pool_concatenate in ["or"]:
            if name not in ['is_true_signal', 'is_false_signal', "is_use_filter_entry", "is_use_filter_exit"]:
                all_res_shift = np.concatenate([[False], res_arr[:-1]])
                all_res = res_arr & ~all_res_shift
            else:
                all_res = res_arr
        else:
            all_res = res_arr
        return res_signal_dict, all_res


def precompute_all_part_signals(market_df, signal_names, pool_concatenate='or',
                                _SIGNAL_FUNCTIONS=None, zq="15min", base_time_inv="15min",
                                cpu_num=8, including_factor=False):
    """计算每一个部分的信号, 返回 (最终布尔数组字典, 因子字典)"""
    chunksize = 20
    if _SIGNAL_FUNCTIONS is None:
        _SIGNAL_FUNCTIONS = {}
        raise ValueError("信号函数字典 _SIGNAL_FUNCTIONS 不能为空!")

    if zq in PERIOD_LIST:
        market_df_full_zq = resample_market_data(market_df, zq, base_time_inv=base_time_inv)
    else:
        market_df_full_zq = market_df

    base_time = market_df['datetime']
    aim_time = market_df_full_zq['datetime']
    time_name = "datetime"

    show_progress = True
    extra_exit_names = ["trailing_stop", "trail_stop", "fixed_bars", "stop_loss", "take_profit"]

    all_res = {}
    all_res_dict = {}
    tasks = list(signal_names)

    _pc_ctx = {
        "base_time_inv": base_time_inv,
        "aim_time": aim_time,
        "base_time": base_time,
        "time_name": time_name,
        "market_df": market_df_full_zq,
        "extra_exit_names": extra_exit_names,
        "pool_concatenate": pool_concatenate,
        "_SIGNAL_FUNCTIONS": _SIGNAL_FUNCTIONS,
        "parse_strategy_fn": parse_strategy_to_func_params,
        "parse_params_fn": parse_params_to_types,
        "including_factor": including_factor,
    }

    if len(tasks) > 200 and cpu_num > 1:
        with mp.Pool(processes=min(10, cpu_num),
                     initializer=_init_precompute_worker,
                     initargs=(_pc_ctx,)) as pool:
            res_iter = pool.imap_unordered(_worker_wrapper, tasks, chunksize=chunksize)
            if show_progress:
                res_iter = tqdm(res_iter, total=len(tasks), desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")
            for name, res_dict, res_arr in res_iter:
                all_res[name] = res_arr
                all_res_dict.update(res_dict)
    else:
        if show_progress:
            task_iter = tqdm(tasks, desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")
        else:
            task_iter = tasks
        global _precompute_ctx
        _precompute_ctx = _pc_ctx
        for task in task_iter:
            name, res_dict, res_arr = _worker_wrapper(task)
            all_res[name] = res_arr
            all_res_dict.update(res_dict)

    return all_res, all_res_dict


def precomputed_data_func(market_df_full, strategy_config, start, end, base_time_inv,
                          _SIGNAL_FUNCTIONS, cpu_num0=1, keep_factor_dict=False):
    """预计算所有信号并切到目标回测时间段(keep_factor_dict 控制是否保留完整因子字典)"""
    precomputed_data_full = {}
    precomputed_data_full_all = {}
    logger.info("正在过滤到目标回测时间段...")
    period_cond = (market_df_full["datetime"] >= pd.to_datetime(start, utc=1)) & (market_df_full["datetime"] <= pd.to_datetime(end, utc=1))
    period_cond_np = period_cond.values
    for name, cfg0 in strategy_config.items():
        name00 = cfg0['name']
        combination00 = cfg0['combination']
        items00 = cfg0.get('items', [])
        stg_dict = {}
        for stg0 in items00:
            zq = stg0.split("+")[0]
            if zq in PERIOD_LIST:
                stg_dict.setdefault(zq, []).append(stg0)
            else:
                stg_dict.setdefault(base_time_inv, []).append(stg0)

        for zq, stg_list0 in stg_dict.items():
            res_arr_dict, res_all_dict = precompute_all_part_signals(
                market_df_full, stg_list0, combination00, _SIGNAL_FUNCTIONS, zq, base_time_inv, cpu_num0,
                including_factor=keep_factor_dict)

            for _name, _arr in res_arr_dict.items():
                res_arr_dict[_name] = _arr[period_cond_np]

            for _name, _arr_dict in res_all_dict.items():
                for _name_yz, _arr in _arr_dict.items():
                    res_all_dict[_name][_name_yz] = _arr[period_cond_np]

            precomputed_data_full.setdefault(name00, {}).update(res_arr_dict)
            precomputed_data_full_all.setdefault(name00, {}).update(res_all_dict)

    market_df_full_filter = market_df_full[period_cond].reset_index(drop=True)
    return market_df_full_filter, precomputed_data_full, precomputed_data_full_all


# ==================== 指标计算(与 V500 basic_metricsv3 逐行一致) ====================
def ffill_numpy(arr, limit=None):
    """Numpy 版前向填充(等效 pandas ffill)"""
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


def max_consecutive(cond):
    if not np.any(cond):
        return 0
    padded = np.concatenate(([False], cond, [False]))
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    return int(lengths.max()) if len(lengths) > 0 else 0


def basic_metrics_num(positions, close, open, datetime_arr, strategy_name,
                      fees=0.000, time_start=None):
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

    open_price = np.where(is_open_pos, open, np.nan)
    open_price = ffill_numpy(open_price)
    open_price = np.nan_to_num(open_price, nan=1.0)
    close_price = np.where(is_close_pos, next_open, close)
    cum_return_no_fee = (close_price - open_price) * pos

    fee_arr = fees * np.abs(np.diff(pos, prepend=0)) * open
    total_cost = np.sum(fee_arr)

    bar_raw_return = np.zeros_like(pos)
    bar_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
    bar_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
    bar_raw_return_fee = bar_raw_return - fee_arr
    jz_arr = np.cumsum(bar_raw_return_fee)
    net_raw_jz = np.cumsum(bar_raw_return)

    total_return = jz_arr[-1]
    total_days = (datetime_arr[-1] - datetime_arr[0]) / np.timedelta64(1, 's') / (24 * 3600)

    time_diffs_s = np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
    days_per_bar = 0.0 if np.isnan(time_diffs_s).all() else np.nanmean(time_diffs_s) / (24 * 3600)
    annualized_return = total_return * 36 if total_days <= 10 else total_return * (365 / total_days)
    daily_std = 0.0 if np.isnan(bar_raw_return).all() or days_per_bar == 0 else np.nanstd(bar_raw_return) * np.sqrt(1 / days_per_bar)
    annualized_std = daily_std * (365 ** 0.5)
    total_hold_bars = np.sum(pos != 0)
    bar_win_rate = np.sum(bar_raw_return > 0) / total_hold_bars if total_hold_bars > 0 else 0.0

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

    sharpe = annualized_return / annualized_std if annualized_std > 1e-11 else 0.0
    if days_per_bar == 0:
        sortino = 0.0
    else:
        downside = np.minimum(bar_raw_return, 0)
        downside_std = np.sqrt(np.nanmean(downside ** 2))
        year_downside_std = downside_std * np.sqrt(1 / days_per_bar) * (365 ** 0.5)
        sortino = annualized_return / year_downside_std if year_downside_std > 1e-11 else 0.0
    calmar = annualized_return / max_drawdown if max_drawdown > 1e-11 else 0.0

    bar_index = np.arange(total_bars)
    open_index_arr = np.where(is_open_pos, bar_index, np.nan)
    open_index_arr = ffill_numpy(open_index_arr)
    trade_duration = np.where(is_close_pos, bar_index - open_index_arr + 1, np.nan)
    trades_count = int(np.sum(~np.isnan(trade_duration)))

    if trades_count == 0:
        avg_hold_bars = 0.0
        avg_hold_days = 0.0
        hold_rate = 0.0
        stability_hold_bars = 0.0
        stability_pnl = 0.0
        kurtosis_pnl = 0.0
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
        "持仓比率%": float(round(hold_rate * 100, 3)),
        "均持bars": float(round(avg_hold_bars, 3)),
        "交易次数": int(trades_count),
        "均持天数": float(round(avg_hold_days, 3)),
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


def basic_metricsv3(positions, close, open, datetime_arr, strategy_name,
                    fees=0.000, rf=0.00, jz_mode="d", time_start=None):
    """与 V500 完全一致的指标计算(逐行移植)"""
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
        "持仓比率%": float(round(0 * 100, 3)),
        "均持bars": float(round(0, 3)),
        "交易次数": int(0),
        "均持天数": float(round(0, 3)),
        "分段corr一阶": float(round(-9, 3)),
        "分段corr方向": float(round(-9, 3)),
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
        jz_arr = np.zeros_like(positions)
        return np.array(jz_arr), metrics_dict
    if total_bars == 0:
        if np.all(positions == 0):
            return np.array([]), metrics_dict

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
    elif jz_mode == 'n':
        jz_series, metrics = basic_metrics_num(
            pos, close=close, open=open, datetime_arr=datetime_arr,
            strategy_name=strategy_name, fees=fees, time_start=time_start)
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
        avg_hold_bars = 0.0
        avg_hold_days = 0.0
        hold_rate = 0.0
        cost_rate = 0.0
        trade_win_rate = 0.0
        profit_factor = 0.0
        ln_profit_factor = 0.0
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        segment_win_rate = 0.0
        pnl_corr = -9
        sign_corr = -9
        max_period_sum = 0.0001
    else:
        hold_bars = np.nansum(trade_duration)
        avg_hold_bars = hold_bars / trades_count
        avg_hold_days = avg_hold_bars * days_per_bar
        hold_rate = hold_bars / total_bars
        pnl_rate = np.where(is_close_pos, cum_return_no_fee - 2 * fees, np.nan)
        valid_mask = ~np.isnan(pnl_rate)
        mean_pnl = np.nanmean(pnl_rate)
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

        chunk_sum = np.array([0.0001 if np.isnan(chunk).all() else np.nansum(chunk) for chunk in pnl_chunks])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pnl_corr = np.corrcoef(chunk_sum[:-1], chunk_sum[1:])[0, 1]
            sign_corr = np.corrcoef(np.sign(chunk_sum[:-1]), np.sign(chunk_sum[1:]))[0, 1]
        pnl_corr = -9 if np.isnan(pnl_corr) else pnl_corr
        sign_corr = -9 if np.isnan(sign_corr) else sign_corr
        max_period_sum = np.max(chunk_sum)
        segment_win_rate = np.sum(chunk_sum > 0) / period_num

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
        "持仓比率%": float(round(hold_rate * 100, 3)),
        "均持bars": float(round(avg_hold_bars, 3)),
        "交易次数": int(trades_count),
        "均持天数": float(round(avg_hold_days, 3)),
        "分段corr一阶": float(round(pnl_corr, 3)),
        "分段corr方向": float(round(sign_corr, 3)),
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


# ==================== numpy 评估层(V600 核心) ====================
def compute_subperiod_groups(datetime_naive_arr, resample_rule=None, min_days=5.0, last_n=None):
    """月度子时段分组: 每批次只算一次, 所有策略复用。
    last_n=None → 全部(V500 行为); last_n=N → 只保留最近 N 个(sub_period_last_n 字段)"""
    groups = []
    if resample_rule:
        ts = pd.Series(np.arange(len(datetime_naive_arr)), index=pd.DatetimeIndex(datetime_naive_arr))
        for time_start, group in ts.resample(resample_rule, closed="left", label="left"):
            if len(group) == 0:
                continue
            idx = group.values.astype(np.intp)
            span_days = (datetime_naive_arr[idx[-1]] - datetime_naive_arr[idx[0]]) / np.timedelta64(1, 'D')
            if span_days < min_days:
                continue
            groups.append((time_start, idx))
    if last_n is not None:
        groups = groups[-int(last_n):]
    return groups


def _mk_eval_arrays(market_df):
    """行情 DataFrame → 常驻 numpy 数组字典(所有策略共用)"""
    return {
        "open": market_df["open"].to_numpy(dtype=np.float64),
        "high": market_df["high"].to_numpy(dtype=np.float64),
        "low": market_df["low"].to_numpy(dtype=np.float64),
        "close": market_df["close"].to_numpy(dtype=np.float64),
        "volume": market_df["volume"].to_numpy(dtype=np.float64),
        "dt_tz": market_df["datetime"],                                          # tz-aware Series(trail 出场 DataFrame 用)
        "dt_naive": market_df["datetime"].dt.tz_localize(None).to_numpy(),       # 指标计算用
    }


def _build_trail_dataframe(arrays, entry_signal, exit_signal_array, direction):
    """仅当策略含 trail 出场函数时, 构建传给出场函数的最小 8 列 DataFrame。
    列名/列序/带符号 entry/exit 与 V500 的 market_df 完全一致"""
    _entry = entry_signal.astype(int) if direction > 0 else entry_signal.astype(int) * -1
    _exit = exit_signal_array.astype(int) * -1 if direction > 0 else exit_signal_array.astype(int)
    return pd.DataFrame({
        "datetime": arrays["dt_tz"],
        "open": arrays["open"],
        "high": arrays["high"],
        "low": arrays["low"],
        "close": arrays["close"],
        "volume": arrays["volume"],
        "entry_signal": _entry,
        "exit_signal": _exit,
    })


def generate_position_array(arrays, entry_filter_arrays, entry_signal_arrays, exit_signal_arrays,
                            trail_names, direction, _SIGNAL_FUNCTIONS):
    """单方向持仓序列生成(纯 numpy, 语义与 V500 generate_position_series3/4 一致)"""
    n = len(arrays["close"])

    # ---- 入场过滤(and 表决) ----
    if entry_filter_arrays:
        entry_filter = np.sum(np.vstack(entry_filter_arrays), axis=0) >= len(entry_filter_arrays)
    else:
        entry_filter = np.ones(n, dtype=bool)
    entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

    # ---- 入场信号(or) ----
    if entry_signal_arrays:
        entry_signal = np.any(np.vstack(entry_signal_arrays), axis=0)
        if entry_signal.all():
            # is_true_signal: 直接用过滤条件
            entry_signal = entry_filter & entry_signal

        elif not entry_signal.any():
            # is_false_signal: 过滤条件上升沿触发
            entry_signal = entry_filter & ~entry_filter_shift
        else:
            entry_signal = entry_filter & entry_signal
    else:
        entry_signal = np.ones(n, dtype=bool)

    # ---- 出场信号 ----
    if exit_signal_arrays:
        exit_signal_array = np.any(exit_signal_arrays, axis=0)

        if exit_signal_array.all():
            exit_signal_array = ~entry_filter & entry_filter_shift
        elif not exit_signal_array.any():
            exit_signal_array = np.zeros(n, dtype=bool)
        else:
            exit_signal_array =  exit_signal_array
    else:
        exit_signal_array = np.zeros(n, dtype=bool)

    # ---- trail 出场函数(唯一需要 pandas 的环节) ----
    exit_signal_sum = [exit_signal_array]
    exit_dict = {}
    _real_trails = [t for t in trail_names if t]
    if _real_trails:
        trail_df = _build_trail_dataframe(arrays, entry_signal, exit_signal_array, direction)
        for exit_trail0 in _real_trails:
            func_name, *func_params = parse_strategy_to_func_params(exit_trail0)
            func = _SIGNAL_FUNCTIONS.get(func_name)
            if func is None:
                raise ValueError(f"trail 出场函数 '{func_name}' 未找到: {exit_trail0}")
            params = parse_params_to_types(func_params)
            exit_res = func(trail_df, *params)
            if isinstance(exit_res, Dict):
                exit_signal = exit_res.get('price^signal_bool')
                if exit_signal is not None:
                    exit_signal_sum.append(np.asarray(exit_signal, dtype=bool))
            else:
                exit_signal = exit_res
                if exit_signal is not None and len(exit_signal) > 0:
                    exit_signal_sum.append(np.asarray(exit_signal, dtype=bool))
                exit_res = {'price^signal_bool': exit_signal}
            exit_dict[exit_trail0] = exit_res
    exit_signal_final = np.any(np.vstack(exit_signal_sum), axis=0)

    # ---- 持仓序列: 入场→±1, 出场→0, 前向填充(与 V500 相同: 未平仓前 NaN 保持) ----
    pos = np.full(n, np.nan, dtype=np.float64)
    pos[entry_signal] = 1.0 if direction > 0 else -1.0
    pos[exit_signal_final] = 0.0
    pos = ffill_numpy(pos)
    return pos, exit_dict


def compute_backtest_metrics(pos_arr, arrays, combo_name, backtest_config, sub_groups):
    """指标计算(numpy 直调, 无 market_df.copy/shift/resample; 失败直接上抛)"""
    fees = backtest_config.get("transaction_cost", 0.0005)
    rf = backtest_config.get("rf", 0.00)
    jz_mode = backtest_config["jz_mode"]
    close = arrays["close"]
    open_ = arrays["open"]
    dt = arrays["dt_naive"]

    cum_curve, all_metrics = basic_metricsv3(
        positions=pos_arr, close=close, open=open_, datetime_arr=dt,
        strategy_name=combo_name, fees=fees, rf=rf, jz_mode=jz_mode, time_start=None)

    # 【2026-12-16】过拟合体检五指标(段收益t值/最差段收益%/前后半一致比/滚动正sharpe占比%/撤最优段后收益%):
    # 仅整段计算(月度子窗口太短, t 值无意义, 也避免日期前缀键混进 objectives), 且需显式开启 ——
    # 优化中心(优化回测_V600_pymoo)强制置 True; 普通回测不传此键, 指标输出与原来完全一致
    if backtest_config.get('overfit_metrics'):
        from overfit_metrics import compute_overfit_metrics
        all_metrics.update(compute_overfit_metrics(cum_curve, dt))

    for time_start, idx in sub_groups:
        _, sub_metrics = basic_metricsv3(
            positions=pos_arr[idx], close=close[idx], open=open_[idx], datetime_arr=dt[idx],
            strategy_name=combo_name, fees=fees, rf=rf, jz_mode=jz_mode, time_start=time_start)
        all_metrics.update(sub_metrics)

    return cum_curve, all_metrics


def evaluate_single_strategy(stg_decoded0, arrays, precomputed_data, backtest_config,
                             _SIGNAL_FUNCTIONS, sub_groups, return_series=False):
    """评估单个策略(纯 numpy 路径, 语义与 V500 evaluate_single_strategy 一致)

    Returns:
        (combo_name, position_series|None, jz_series|None, metrics, exit_res_dict)
        position_series 为未 shift 的原始持仓序列(与 V500 返回口径一致),
        指标计算内部使用 shift(1) 后的序列(下一根 bar 生效)
    """
    direction = stg_decoded0.get('direction')
    combo_name = stg_decoded0.get('name')

    f_arrays = [np.asarray(precomputed_data["EntryFilters"][nm], dtype=bool) for nm in stg_decoded0.get("EntryFilters", [])]
    e_arrays = [np.asarray(precomputed_data["EntrySignals"][nm], dtype=bool) for nm in stg_decoded0.get("EntrySignals", [])]
    x_arrays = [np.asarray(precomputed_data["ExitSignals"][nm], dtype=bool) for nm in stg_decoded0.get("ExitSignals", []) if 'trail' not in nm]
    trail_names = list(stg_decoded0.get("trail_ExitSignals", []))

    if direction in ("long", "short"):
        pos, exit_res_dict = generate_position_array(
            arrays, f_arrays, e_arrays, x_arrays, trail_names,
            1 if direction == "long" else -1, _SIGNAL_FUNCTIONS)

    elif direction == "both":
        pos_l, exit_res_dict = generate_position_array(
            arrays, f_arrays, e_arrays, x_arrays, trail_names, 1, _SIGNAL_FUNCTIONS)
        if len(combo_name.split("&")) > 1 and combo_name.split("&")[2] in ["is_true_signal","is_use_filter_exit"]:
            # 入场为 is_true_signal 的 both: 多头腿空仓期即为空头(V500 语义)
            pos = np.where(pos_l == 0, -1.0, pos_l)
            pos = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            # 反向腿: 过滤取反 + 入场/出场信号互换(V500 语义)
            if not  np.all(f_arrays):
                f_arrays_inv = [np.where(a, False, True) for a in f_arrays ]
            else:
                f_arrays_inv = f_arrays
            pos_s, exit_res_dict_s = generate_position_array(
                arrays, f_arrays_inv, x_arrays,e_arrays,  trail_names, -1, _SIGNAL_FUNCTIONS)
            pos = (np.nan_to_num(pos_l, nan=0.0, posinf=0.0, neginf=0.0)
                   + np.nan_to_num(pos_s, nan=0.0, posinf=0.0, neginf=0.0))

            # import matplotlib
            #
            # matplotlib.use('tkAgg')  # 注意：matplotlib.use(...) 必须在引入 plt 之前执行，否则可能无法生效。
            # matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
            # matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            # plt.plot(pos_s,label = "s")
            # plt.plot(pos_l,label = "l")
            # plt.legend()
            # plt.show()

            # print(exit_res_dict.keys())
            # exit_res_dict[list(exit_res_dict_s.keys())[0]].update(exit_res_dict_s)
            for k in trail_names:

                update_dict = {k + "_s": v for k, v in exit_res_dict_s[k].items()  if k not in ["price^signal_bool"]}
                exit_res_dict[k].update(update_dict)

    else:
        raise ValueError(f"direction 必须为 long/short/both, 收到: {direction}")

    pos_raw = pos  # 未 shift, 对外返回口径

    # V500: mkdf["pos"].shift(1).fillna(0) —— 信号下一根 bar 生效
    pos = np.concatenate([[0.0], pos[:-1]])
    pos = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)

    jz_arr, metrics = compute_backtest_metrics(
        pos_arr=pos, arrays=arrays, combo_name=combo_name,
        backtest_config=backtest_config, sub_groups=sub_groups)

    if return_series:
        return combo_name, pos_raw, np.asarray(jz_arr, dtype=np.float64), metrics, exit_res_dict
    return combo_name, None, None, metrics, exit_res_dict


# ==================== 共享内存工具(V700 新增) ====================
_SHM_MIN_BYTES = 64 * 1024   # 小于此大小的数组不值得单独开块, 随 initargs 正常 pickle
_SHM_BLOCKS = []             # 主进程持有的块引用, 池回收后统一 close/unlink
_SHM_RESTORED = []           # restore 端(worker/本进程)持有的 attach 句柄, 与视图同生命周期保活


def _shm_share(obj):
    """递归把结构(dict/list/tuple)中的大 numpy 数组搬进共享内存块。
    返回轻量元数据(ndarray → {"__shm__":...} 标记), worker 端用 _shm_restore 重建零拷贝视图。
    小对象(含小数组/函数/配置)原样保留, 走普通 pickle —— 小数据量下行为与 V600 一致。"""
    if isinstance(obj, np.ndarray) and obj.nbytes >= _SHM_MIN_BYTES:
        arr = np.ascontiguousarray(obj)
        shm = SharedMemory(create=True, size=arr.nbytes)
        np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)[:] = arr
        _SHM_BLOCKS.append(shm)
        return {"__shm__": True, "name": shm.name, "shape": tuple(arr.shape), "dtype": arr.dtype.str}
    if isinstance(obj, dict):
        return {k: _shm_share(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_shm_share(v) for v in obj]
        return tuple(seq) if isinstance(obj, tuple) else seq
    return obj


def _shm_restore(obj):
    """worker 端: 把 _shm_share 产出的元数据还原成 numpy 视图(只读, 零拷贝)。
    只读共享无需锁; setflags(write=False) 保证误写立即报错而非悄悄污染。
    【关键】attach 的 SharedMemory 句柄必须与视图同生命周期保活(模块级列表)——
    否则句柄被 GC 后 Windows 映射关闭, 视图变悬空指针, 首次访问即段错误。"""
    if isinstance(obj, dict) and obj.get("__shm__"):
        shm = SharedMemory(name=obj["name"])
        _SHM_RESTORED.append(shm)
        arr = np.ndarray(obj["shape"], dtype=np.dtype(obj["dtype"]), buffer=shm.buf)
        arr.setflags(write=False)
        return arr
    if isinstance(obj, dict):
        return {k: _shm_restore(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_shm_restore(v) for v in obj]
        return tuple(seq) if isinstance(obj, tuple) else seq
    return obj


def _shm_cleanup():
    for shm in _SHM_BLOCKS:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass
    _SHM_BLOCKS.clear()


# ==================== 批量回测(initargs 直传, 无磁盘 pickle) ====================
_EVAL_V6_CTX = {}


def _init_eval_worker_v7(ctx_meta):
    """【V700】worker 初始化: 从共享内存元数据重建评估上下文(大数组零拷贝只读映射)。
    maxtasksperchild 触发 worker 重生时会重新执行本函数, 共享块由主进程持有, 期间始终可按名重连。"""
    global _EVAL_V6_CTX
    _EVAL_V6_CTX = _shm_restore(ctx_meta)


def _eval_worker_v6(item):
    """评估 worker: 按 ctx['return_series'] 决定是否回传序列"""
    cl_str_name, single_cl_params0 = item
    single_cl_params0 = dict(single_cl_params0)
    single_cl_params0['name'] = cl_str_name
    ctx = _EVAL_V6_CTX
    try:
        return evaluate_single_strategy(
            stg_decoded0=single_cl_params0,
            arrays=ctx["arrays"],
            precomputed_data=ctx["precomputed_data"],
            backtest_config=ctx["backtest_config"],
            _SIGNAL_FUNCTIONS=ctx["signal_functions"],
            sub_groups=ctx["sub_groups"],
            return_series=ctx["return_series"],
        )
    except Exception:
        logger.error(traceback.format_exc())
        return None, None, None, None, traceback.format_exc()


def run_batch_single_stg(code_id, market_data_paths, all_stg_str_name_list, backtest_config,
                         m_list=[], cpu_n=1):
    """批量回测(V500 双函数合并版)。

    backtest_config 新增控制字段(可选):
        "return_series":     worker 是否回传 position/jz 序列, 默认 False
        "sub_period_last_n": 月度子时段指标只算最近 N 个, 默认 3; None=全部(V500 行为)
        "keep_factor_dict":  预计算是否保留完整因子字典, 默认 False

    Returns:
        ((all_stg_names, all_pos_df, all_jz_df), all_metrics) —— 与 V500 返回结构一致
    """
    _SIGNAL_FUNCTIONS = import_modules(m_list)
    CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
    if CLEAR_EXIT_CACHE is not None:
        CLEAR_EXIT_CACHE()

    start = backtest_config.get("start")
    end = backtest_config.get("end")
    base_time_inv = backtest_config.get("base_time_inv", "15min")
    his_buff_days = backtest_config.get("his_buff_days", 30)
    if start is None:
        start = pd.to_datetime(time.time(), unit='s', utc=True) - pd.Timedelta(days=100)
    else:
        start = pd.to_datetime(start, utc=True)
    if end is None:
        end = pd.to_datetime(time.time(), unit='s', utc=True)
    else:
        end = pd.to_datetime(end, utc=True)

    return_series = backtest_config.get("return_series", V600_DEFAULTS["return_series"])
    sub_period_last_n = backtest_config.get("sub_period_last_n", V600_DEFAULTS["sub_period_last_n"])
    keep_factor_dict = backtest_config.get("keep_factor_dict", V600_DEFAULTS["keep_factor_dict"])

    logger.info(f"正在初始化评估函数...{m_list}")
    logger.info(f"V600 控制字段: return_series={return_series}, sub_period_last_n={sub_period_last_n}, keep_factor_dict={keep_factor_dict}")

    logger.info("正在加载市场数据...")
    market_df_full = load_market_data(code_id, start, end, market_data_paths, HISTORICAL_BUFFER_DAYS=his_buff_days)

    all_stg_decode_params_map, stg_name_list_cfg = stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list)

    logger.info("正在预计算所有信号...")
    market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(
        market_df_full, stg_name_list_cfg, start, end, base_time_inv, _SIGNAL_FUNCTIONS, cpu_n,
        keep_factor_dict=keep_factor_dict)

    # ---- 常驻评估数据(行情数组 + 子时段分组, 全部策略共用, 只算一次) ----
    arrays = _mk_eval_arrays(market_df)
    sub_groups = compute_subperiod_groups(arrays["dt_naive"], backtest_config.get("resample_rule", ""),
                                          min_days=5.0, last_n=sub_period_last_n)
    logger.info(f"子时段分组: {len(sub_groups)} 个 {[str(t0)[:10] for t0, _ in sub_groups]}")

    all_stg_names = []
    all_metrics = []
    all_jz = {}
    all_pos = {}
    for c in ['datetime', 'open', 'high', 'low', 'close', 'volume']:
        all_jz[c] = market_df[c]
        all_pos[c] = market_df[c]

    def get_res(res00):
        combo_name, position_series, jz_series, metrics, _ = res00
        if combo_name is None:
            logger.error(f"策略回测失败({res00[-1]})")
            return
        all_stg_names.append(combo_name)
        all_metrics.append({**metrics})
        if return_series:
            all_jz[combo_name] = jz_series
            all_pos[combo_name] = position_series

    if cpu_n <= 1:
        logger.info(f'开始单进程回测，共 {len(all_stg_decode_params_map)} 个策略...')
        for raw_strategy_key, single_cl_params0 in tqdm(all_stg_decode_params_map.items(), desc="单进程回测"):
            try:
                res00 = evaluate_single_strategy(
                    stg_decoded0=single_cl_params0,
                    arrays=arrays,
                    precomputed_data=precomputed_data,
                    backtest_config=backtest_config,
                    _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS,
                    sub_groups=sub_groups,
                    return_series=return_series)
                get_res(res00)
            except Exception:
                logger.error(f"策略回测失败：{raw_strategy_key}\n{traceback.format_exc()}")
                continue
    else:
        logger.info(rf'一共有 {len(all_stg_decode_params_map)} 个策略，开始多进程运行: cpu={cpu_n} (V700: 共享内存零拷贝)')
        eval_ctx = {
            "arrays": arrays,
            "precomputed_data": precomputed_data,
            "backtest_config": backtest_config,
            "signal_functions": _SIGNAL_FUNCTIONS,
            "sub_groups": sub_groups,
            "return_series": return_series,
        }
        # 【V700】大数组搬入共享内存块, initargs 只传元数据; 小数组(<64KB)仍走普通 pickle
        ctx_meta = _shm_share(eval_ctx)
        _shm_mb = sum(shm.size for shm in _SHM_BLOCKS) / 1024 / 1024
        logger.info(f"[V700] 共享内存: {len(_SHM_BLOCKS)} 块 / {_shm_mb:.1f}MB → {cpu_n} 个 worker 零拷贝只读映射"
                    f"(未共享部分随 initargs 正常传递)")
        try:
            with mp.Pool(processes=cpu_n, initializer=_init_eval_worker_v7, initargs=(ctx_meta,), maxtasksperchild=2000) as pool:
                results_iter = pool.imap_unordered(_eval_worker_v6, all_stg_decode_params_map.items(), chunksize=20)
                pbar = tqdm(results_iter, total=len(all_stg_decode_params_map), desc="多进程回测")
                for idx, res in enumerate(pbar):
                    get_res(res)
                    if idx % 500 == 0:
                        pbar.set_postfix({"存活进程": len([p for p in pool._pool if p.is_alive()])})
            logger.info(f"总计={len(all_stg_decode_params_map)} 成功={len(all_metrics)} 失败={len(all_stg_decode_params_map) - len(all_metrics)}")
        except Exception:
            logger.error(f"多进程回测发生错误: {traceback.format_exc()}")
            raise
        finally:
            # 池已回收(含 maxtasksperchild 重生的 worker), 此时才可安全释放共享块
            _shm_cleanup()

    # ==================== 结果组装 ====================
    all_jz_df = pd.DataFrame(all_jz)
    all_pos_df = pd.DataFrame(all_pos)
    results_df = pd.DataFrame(all_metrics)

    if not results_df.empty:
        if '累计收益率%' in results_df.columns:
            results_df = results_df.sort_values('累计收益率%', ascending=False).reset_index(drop=True)
            logger.info(f"批量回测完成！成功回测 {len(all_metrics)} 个策略")
            logger.info(f"最佳策略: {results_df.iloc[0]['策略名称']} (收益率: {results_df.iloc[0]['累计收益率%']:.2f}%  -- 卡玛比: {results_df.iloc[0]['sharpe比率']:.2f}%)")
    else:
        logger.info(f"批量回测完成！err回测 {len(all_metrics)} 个策略")

    return (all_stg_names, all_pos_df, all_jz_df), all_metrics


def run_batch_single_stg_with_jz(code_id, market_data_paths, all_stg_str_name_list, backtest_config,
                                 m_list=[], cpu_n=1):
    """V500 兼容别名: 等价于 return_series=True 的 run_batch_single_stg, 返回结构相同"""
    backtest_config = {**backtest_config, "return_series": True}
    return run_batch_single_stg(code_id, market_data_paths, all_stg_str_name_list, backtest_config,
                                m_list=m_list, cpu_n=cpu_n)


# ==================== 绘图/调试路径(保留完整因子字典与序列) ====================
def run_strategy_single(code_id, market_data_paths, all_stg_str_name_list, backtest_config,
                        m_list=[], pre_cal_cpu_num0=1):
    """单策略运行(绘图调试用): 强制 keep_factor_dict=True + return_series=True"""
    _SIGNAL_FUNCTIONS = import_modules(m_list)
    CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
    if CLEAR_EXIT_CACHE is not None:
        CLEAR_EXIT_CACHE()
    start = backtest_config.get("start")
    end = backtest_config.get("end")
    base_time_inv = backtest_config.get('base_time_inv', "15min")
    if start is None:
        start = pd.to_datetime(time.time(), unit='s', utc=True) - pd.Timedelta(days=100)
    if end is None:
        end = pd.to_datetime(time.time(), unit='s', utc=True)

    logger.info("正在加载市场数据...")
    market_df_full = load_market_data(code_id, start, end, market_data_paths)

    all_stg_decode_params_map, stg_name_list_cfg = stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list)

    logger.info("正在预计算所有信号...")
    market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(
        market_df_full, stg_name_list_cfg, start, end, base_time_inv, _SIGNAL_FUNCTIONS, pre_cal_cpu_num0,
        keep_factor_dict=True)

    arrays = _mk_eval_arrays(market_df)
    sub_groups = compute_subperiod_groups(arrays["dt_naive"], backtest_config.get("resample_rule", ""),
                                          min_days=5.0,
                                          last_n=backtest_config.get("sub_period_last_n", V600_DEFAULTS["sub_period_last_n"]))

    exit_all_res_dict = {}
    backtest_res_dict = {}
    backtest_res_dict.setdefault("market_data", {})['market_data'] = market_df.copy()

    for raw_strategy_key, single_cl_params0 in all_stg_decode_params_map.items():
        try:
            combo_name, position_series, jz_series, metrics, exit_res_dict = evaluate_single_strategy(
                stg_decoded0=single_cl_params0,
                arrays=arrays,
                precomputed_data=precomputed_data,
                backtest_config=backtest_config,
                _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS,
                sub_groups=sub_groups,
                return_series=True)
            exit_all_res_dict[raw_strategy_key] = exit_res_dict
            metrics.update({"code_id": code_id})
        except Exception as e:
            logger.error(f"策略回测失败{e}：{raw_strategy_key}", exc_info=True)
            logger.error(traceback.format_exc())
            continue

        backtest_res_dict.setdefault(raw_strategy_key, {})['metrics'] = metrics
        backtest_res_dict.setdefault(raw_strategy_key, {})['position'] = position_series
        backtest_res_dict.setdefault(raw_strategy_key, {})['jz'] = jz_series

    precomputed_data_full_all['trail_ExitSignals'] = exit_all_res_dict
    return backtest_res_dict, precomputed_data_full_all


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')  # 注意：matplotlib.use(...) 必须在引入 plt 之前执行，否则可能无法生效。
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


    stg_name_list_cfg = {"EntryFilters": {"select_count": 1, 'combination': 'and', 'items': []},
                         'EntrySignals': {"select_count": 1, 'combination': 'or', 'items': []},
                         'ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                         'trail_ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                         }

    frequency = "15min"
    MK_DATA_PATHS = {
        "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
        # "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
        # "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
        # "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
        # "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
        # "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
        # "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
        # "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
        # "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
        # "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        # "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
        # "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
        # "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
    }
    r_dir = r''

    m_list = [f"{r_dir}filter_pool", f"{r_dir}factor_pool_channel_V2_raw", f"{r_dir}exit_pool_2"]
    # m_list = [f"{r_dir}filter_pool", f"{r_dir}factor_pool_channel_V2_raw_look", f"{r_dir}exit_pool_2"]

    if 1:  # 原始测试
        _SIGNAL_FUNCTIONS = import_modules(m_list)
        EXIT_FUNC_G = _SIGNAL_FUNCTIONS.get("generate_exit_signal")
        CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
        BACKTEST_CONFIG = {
            "transaction_cost": 0.0008,  # 单边交易成本（万三）
            "ignore_new_entry": True,  # 持仓时不更新出场条件
            "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
            "rf": 0.00,
            "jz_mode": "d",  # 无风险利率
            "start": datetime(2026, 5, 1),
            "end": datetime(2026, 12, 25),
        }
        for code_id in MK_DATA_PATHS.keys():
            all_stg_str_name_list = [
                # '15min+MOM_left_TSI_direct_long^70^MAMA_plus^49^2.4&is_use_filter_entry&is_use_filter_exit&&long',
                # '30min+MOM_right_MACD_H_direct_long^65^MAMA_plus^150^3.8&right_MACD_H_direct_long^29^QT_pro^32^3.2&right_MACD_H_direct_short^29^QT_pro^32^3.2&trailing_stop_profit^100^3.5^4.0&both',
                'is_true_signal&15min+right_RVI_K_direct_long^80^BB_plus2^136^0.8&15min+right_RVI_K_direct_short^80^BB_plus2^136^0.8&trailing_stop_profit^100^4.0^4.0&both',
            ]
            df = pd.read_csv(rf'D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果\output\final_selected.csv')
            print(df)
            all_stg_str_name_list = df['selected'].tolist()
            backtest_res_dict, precomputed_data_full_all = run_strategy_single(
                code_id=code_id,
                market_data_paths=MK_DATA_PATHS,
                all_stg_str_name_list=all_stg_str_name_list,
                backtest_config=BACKTEST_CONFIG,
                m_list=m_list,
            )
            from 因子工程.测试文档.echarts_render_signal_v4 import render_strategy_group

            mkdata = backtest_res_dict.pop("market_data")['market_data']

            all_stg_result = {stg_name: {
                "code_id": stg_result.get('metrics')["code_id"],  # GCmain
                "frequency": stg_result.get('metrics').get("frequency", "15min"),  # 15min
                "strategy_name": stg_name,  # name：A1|A2 & B1|B2 & C1 & D1 & E1
                "market_data": mkdata,  # kline
                "metrics": stg_result.get('metrics', {}),  # 原始指标 dict（_metrics_table 内部剔除前 3 个名称/时间字段）
                "signal_series": stg_result.get('position'),  # 持仓信号序列（1=多, -1=空, 0=空仓pos.shift(-1)
                "jz_series": stg_result.get('jz'),  # 累计净值序列
                "entry_filter": {f0: precomputed_data_full_all["EntryFilters"].get(f0, {}) for f0 in stg_name.split('&')[0].split("|")},  # {A1:{yz1:arr,yz2:arr},A2:{} }
                "entry_signals": {f0: precomputed_data_full_all["EntrySignals"].get(f0, {}) for f0 in stg_name.split('&')[1].split("|")},
                "exit_signals": {f0: precomputed_data_full_all["ExitSignals"].get(f0, {}) for f0 in stg_name.split('&')[2].split("|")},
                "exit_position": {f0: precomputed_data_full_all["trail_ExitSignals"][stg_name].get(f0, {}) for f0 in stg_name.split('&')[3].split("|")},
            } for stg_name, stg_result in backtest_res_dict.items()}

            # print(f'绘制 回测结果：{all_stg_result.get("metrics")}')
            render_strategy_group(all_stg_result, "newtest", output_dir=r'D:\stg_multi_factor_nick\回测结果-test')
            exit()

    if 1*0:
        # 最小冒烟测试(单品种/2个策略/单进程)。正式使用请从外部脚本 import 本模块。
        MK = {"CLmain": r"D:\贵金属_data\comex_15min\comex_CLmain_15min.csv"}
        M_LIST = ["因子工程.单测试文档.filter_pool",
                  "因子工程.单测试文档.factor_pool_channel_V2_raw",
                  "因子工程.单测试文档.exit_pool_2"]
        stgs = [
            # '2h+MOM_left_STOCH_J_direct_long^90^QT^171^3.8&15min+right_STOCHRSI_J0_direct_long^130^BB_pro^195^2.2&15min+right_STOCHRSI_J0_direct_short^130^BB_pro^195^2.2&trailing_stop^40^3.5&both',
            # '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_SMI_J_direct_short^120^QT^180^4.0&is_false_signal&trailing_stop^40^3.5&short',
            '1h+MOM_right_MACD_H_direct_long^92^MAMA_plus^212^3.4&is_use_filter_entry&is_use_filter_exit&&both',
        ]
        cfg = {"transaction_cost": 0.0005, "rf": 0.0, "jz_mode": "d",
               "start": "2026-07-01", "end": "2026-11-25",
               "resample_rule": "1MS", "base_time_inv": "15min", "his_buff_days": 30}
        (names, pos_df, jz_df), metrics = run_batch_single_stg("CLmain", MK, stgs, cfg, M_LIST, cpu_n=1)
        print(pd.DataFrame(metrics))

