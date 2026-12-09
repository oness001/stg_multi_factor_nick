# """
# 优化回测_V320 —— 基于 优化回测_V310.py（继承V310全套：分组均匀交叉/NSGA2装配/动态变异/
# 增量保存+top20收缩/checkpoint pickle修复与内存释放）
#
# V320 相对 V310 的差异（并行维度改造：多品种多进程 → 单品种内多进程）：
# 1. _evaluate 种群评估并行：每代"未命中cache的合法个体"分发到评估Pool并行回测，
#    命中cache的个体不进池直接复用；同代重复key只进池一次（回填所有重复位置）
# 2. 解码/约束/cache查询/目标提取/save_incremental/cache收缩top20 全部保留在主进程，
#    落盘与去重语义与V310完全一致
# 3. worker数据一次性复制：建池 initializer 把 market_df/precomputed_data/backtest_config
#    发给每个worker常驻（数据只发一次，IPC最小），任务只传 decoded_params（极小对象）
# 4. 品种级并行取消：run_optimization_batch 改为品种串行循环，
#    num_processes 语义变为"单品种评估并行数"（默认6）
# 5. worker生命周期：跨代常驻（数据只发一次，最快）；品种结束或minimize异常时 finally
#    close+join 销毁全部worker（进程级强制gc，承V310 maxtasksperchild=1精神）
# 6. worker异常不上抛：worker内捕获返回None，主进程置F=inf（与V310评估失败语义一致）
# 7. checkpoint安全：problem.eval_pool（Pool不可pickle）在save_final前与market_df一同断开
# """
# 标准库导入
import time  # 时间相关功能
import sys  # 系统相关功能
import os  # 操作系统接口
import json  # JSON 序列化
import traceback  # 异常跟踪和堆栈信息
import warnings
from typing import Dict, List, Tuple, Union, Any, Optional  # 类型提示
from datetime import datetime  # 日期时间处理
from importlib import import_module  # 动态模块导入
from multiprocessing import Pool
from functools import partial  # 函数式编程工具：偏函数
# 第三方库导入
import numpy as np  # NumPy：科学计算基础库
import pandas as pd  # Pandas：数据分析和处理
from loguru import logger  # Loguru：现代化的日志记录库
from pymoo.core.callback import Callback
from tqdm import tqdm

from 因子工程.全流程运行文档.cal_func.signal_module.entry_pool1 import exit_signal_numba

sys.path.insert(0, r'D:\nick01\stg_multi_factor_nick\全流程运行文档')
# 配置 loguru 日志系统
logger.remove()  # 移除默认处理器
logger.add(
    sys.stderr,  # 输出到标准错误
    level="INFO",  # 日志级别
)
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

# ==================== 预先导入所有模块到 sys.modules ====================
if True:
    def import_modules(m_list):
        for mm in m_list:
            import_module(mm)

        _SIGNAL_FUNCTIONS = {}
        for module_path in m_list[:]:
            module = sys.modules[module_path]
            for name in dir(module):
                if not name.startswith('_') and not name.startswith('builtins'):
                    obj = getattr(module, name)
                    # 只收集可调用的函数
                    if callable(obj):
                        _SIGNAL_FUNCTIONS[name] = obj
        return _SIGNAL_FUNCTIONS


    def load_market_data(
            code_id: str,
            start: datetime,
            end: datetime,
            market_data_paths: Dict[str, str],
            HISTORICAL_BUFFER_DAYS=30
    ) -> pd.DataFrame:
        """加载并准备市场数据（纯函数）"""
        market_path = market_data_paths.get(code_id)
        if market_path is None:
            raise ValueError(f"未找到 {code_id} 的市场数据路径")
        print(f"正在加载 {code_id} 的市场数据...")
        print(f"{market_path}")

        market_df = pd.read_csv(market_path)
        market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"], utc=True)
        market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()

        buffer_start = pd.to_datetime(start, utc=True) - pd.Timedelta(days=HISTORICAL_BUFFER_DAYS)
        market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= pd.to_datetime(end, utc=True))].reset_index(
            drop=True)

        return market_df


    def resample_market_data(
            market_df: pd.DataFrame,
            inv: str,
            base_time_inv="15min"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        if inv == base_time_inv:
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

# ==================== 预计算层 ====================
if True:
    def is_false_signal(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([False] * len(market_df))

    def is_use_filter_exit(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
        return np.array([True] * len(market_df))
    def is_use_filter_entry(market_df: pd.DataFrame, N1: int = 20) -> np.ndarray:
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
        res_dict, res_arr = precal_mutil_signal(name, _precompute_ctx)
        return name, res_dict, res_arr


    # 2. 核心计算函数（顶级作用域）
    def precal_mutil_signal(
            name: str,
            task_cfg: dict,
    ):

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

        n_bars = len(market_df)
        if pool_concatenate == "and":
            res0 = np.ones(n_bars, dtype=bool)
        else:
            res0 = np.zeros(n_bars, dtype=bool)

        def get_cal_func(func_name: str) -> Any:
            if func_name in _SIGNAL_FUNCTIONS:
                return _SIGNAL_FUNCTIONS[func_name]
            raise ValueError(f"函数 '{func_name}' 未找到。")

        def _eval_single(name0: str,base_time_interver = "5min") -> np.ndarray:
            zq = name0.split("+")[0]
            if zq in ["1min", "3min", "5min","10min","15min", "30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
                name0 = name0.split("+")[1]

            func_name = name0.split("^")[0]
            if func_name in ['is_true_signal','is_use_filter_entry','is_use_filter_exit']:
                res_arr = np.ones(len(market_df), dtype=bool)

                return {"price^signal_bool": res_arr}, res_arr
            elif func_name in ['is_false_signal']:
                res_arr = np.zeros(len(market_df), dtype=bool)
                return {"price^signal_bool": res_arr}, res_arr
            elif ("^" not in name0) or (func_name in extra_exit_names) or func_name.startswith("trail") or "trail" in func_name:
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

                if zq in ["1min", "3min", "5min","10min","15min", "30min",  "1h", "2h", "4h", "6h", "8h", "12h", "1D"]:
                    inv_num = int(pd.Timedelta(zq) / pd.Timedelta(base_time_interver))
                    result_dict = trans_data_to_base_time(result_dict, inv_num, aim_time, base_time, time_name, base_rule=base_time_interver)

                return result_dict, result_dict.get("price^signal_bool")

        res_signal_dict = {}
        if "|" in name:
            name_res = []
            names = name.split("|")
            for _name in names:
                resdict, res_arr = _eval_single(_name,base_time_inv)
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
            resdict, res_arr = _eval_single(name,base_time_inv)
            res_arr = np.nan_to_num(res_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(bool)

            res_signal_dict[name] = resdict

            if pool_concatenate in ["or"]:
                if name not in ['is_true_signal', 'is_false_signal','is_use_filter_entry','is_use_filter_exit']:
                    all_res_shift = np.concatenate([[False], res_arr[:-1]])
                    all_res = res_arr & ~all_res_shift
                else:
                    all_res = res_arr

            else:
                all_res = res_arr

            return res_signal_dict, all_res


    # 3. 预计算主函数
    def precompute_all_part_signals(
            market_df: pd.DataFrame,
            signal_names: List[str],
            pool_concatenate: str = 'or',
            _SIGNAL_FUNCTIONS: dict = None,
            zq: str = "15min",
            base_time_inv="15min",
            cpu_num=8
    ) -> Dict[str, np.ndarray]:
        '''
        计算 每一个部分的信号，返回字典
        '''
        chunksize = cpu_num
        if _SIGNAL_FUNCTIONS is None:
            _SIGNAL_FUNCTIONS = {}
            raise ValueError("信号函数字典 _SIGNAL_FUNCTIONS 不能为空!")

        if zq in ["1min", "3min", "5min","10min", "15min", "30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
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

        # 构建任务列表：只传信号名，market_df/函数字典等共享数据不再逐任务 pickle
        tasks = list(signal_names)

        # 共享上下文：全体任务不变的数据，initializer 发一次（多进程）/直接置全局（单进程），任务只传信号名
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
        }
        # 多进程逻辑 (信号量 > 100)
        if len(tasks) > 200 and cpu_num > 1:
            from multiprocessing import Pool, cpu_count
            with Pool(processes=min(5, cpu_num),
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
            if show_progress:
                task_iter = tqdm(tasks, desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")
            else:
                task_iter = tasks
            global _precompute_ctx
            _precompute_ctx = _pc_ctx
            for task in task_iter:
                name, res_dict, res_arr = _worker_wrapper(task)
                res0 = {name: res_arr}
                all_res.update(res0)
                all_res_dict.update(res_dict)

        return all_res, all_res_dict


    def precomputed_data_func(market_df_full, strategy_config, start, end, base_time_inv, _SIGNAL_FUNCTIONS, cpu_num0=1):
        precomputed_data_full = {}
        precomputed_data_full_all = {}
        logger.info("正在过滤到目标回测时间段...")
        period_cond = (market_df_full["datetime"] >= pd.to_datetime(start,utc=1)) & (market_df_full["datetime"] <= pd.to_datetime(end,utc=1))
        period_cond_np = period_cond.values
        for name, cfg0 in strategy_config.items():
            name00 = cfg0['name']
            combination00 = cfg0['combination']
            items00 = cfg0.get('items', [])
            stg_dict = {}
            for stg0 in items00:
                zq = stg0.split("+")[0]
                if zq in ["1min", "3min", "5min","10min", "15min", "30min", "1h", "2h", "4h", "6h", "8h", "12h", "1D", "2D", "3D", "5D", "1W", "2W", "1M"]:
                    stg_dict.setdefault(zq, []).append(stg0)
                else:
                    stg_dict.setdefault(base_time_inv, []).append(stg0)

            for zq, stg_list0 in stg_dict.items():

                res_arr_dict, res_all_dict = precompute_all_part_signals(market_df_full, stg_list0, combination00, _SIGNAL_FUNCTIONS, zq, base_time_inv, cpu_num0)

                for _name, _arr in res_arr_dict.items():
                    res_arr_dict[_name] = _arr[period_cond_np]

                for _name, _arr_dict in res_all_dict.items():
                    for _name_yz, _arr in _arr_dict.items():
                        res_all_dict[_name][_name_yz] = _arr[period_cond_np]

                precomputed_data_full.setdefault(name00, {}).update(res_arr_dict)
                precomputed_data_full_all.setdefault(name00, {}).update(res_all_dict)

        market_df_full_filter = market_df_full[period_cond].reset_index(drop=True)

        return market_df_full_filter, precomputed_data_full, precomputed_data_full_all

# 信号计算统计-
if True:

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
        time_series = mkdf["datetime"]
        index_series = mkdf.index

        open_pos_con = (pos_series != pos_series.shift(1)) & (pos_series != 0)
        close_pos_con = (pos_series != pos_series.shift(-1)) & (pos_series != 0)
        trans_pos_con1 = (pos_series != pos_series.shift(1))
        # close_pos_con = (pos_series != pos_series.shift(-1))
        # ==================== 基础收益率计算 ====================
        # 交易成本
        fees_series = fees * (open_pos_con.astype(int) + close_pos_con.astype(int)) * pos_series.abs()

        open_p_series = pd.Series(np.where(open_pos_con, open_series, np.nan), index=index_series).ffill()
        per_cum_jz_series = (close_series / open_p_series - 1) * pos_series

        if jz_mode:
            # 复利收益
            per_jz_nofee = close_series.pct_change(1).fillna(0) * pos_series
            per_jz_nofee[trans_pos_con1] = per_cum_jz_series

            per_jz_series = per_jz_nofee - fees_series

            jz_series = (per_jz_series + 1).cumprod()

            # plt.plot(jz_series)
        if jz_mode == 'd':  # jz_mode == 'd'
            # 单利收益
            # 单利模式
            per_jz_nofee_2 = per_cum_jz_series.diff(1)
            per_jz_nofee_2[trans_pos_con1] = per_cum_jz_series
            jz_series = ((per_jz_nofee_2 - fees_series).cumsum() + 1).fillna(1)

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
            "累计收益率%": float(round(total_returns * 100, 3)),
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
            "交易成本占比%": float(round(total_cost * 100, 3))
        }

        if time_start is None:
            metrics = {f"{k}": v for k, v in metrics.items()}
            metrics = {**{"开始时间": time_series.iloc[0], "结束时间": time_series.iloc[-1]}, **metrics, **{"策略名称": strategy_name}}
        else:
            metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

        return jz_series, metrics


    def shift_numpy(arr: np.ndarray, n: int = 1, fillna_value=np.nan) -> np.ndarray:
        arr = np.asarray(arr)
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return arr.copy()
        if n >= len(arr):
            return np.full(len(arr), np.nan, dtype=np.float64)
        return np.concatenate((np.full(n, fillna_value, dtype=np.float64), arr[:-n]))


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
            # "持仓稳定性": float(round(stability_hold_bars, 3)),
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
        mkdf = mkdf[["datetime", "open", "high", "low", "close", "volume", "pos"]].copy()
        mkdf["datetime"] = mkdf["datetime"].dt.tz_localize(None)
        mkdf["pos"] = mkdf["pos"].shift(1).fillna(0)
        try:
            cum_curve, all_metrics = basic_metricsv3(
                positions=mkdf["pos"].to_numpy(),
                close=mkdf["close"].to_numpy(),
                open=mkdf["open"].to_numpy(),
                datetime_arr=mkdf["datetime"].to_numpy(),
                strategy_name=combo_name,
                fees=transaction_cost,
                rf=rf,
                jz_mode=jz_mode,
                time_start=None
            )
        except:
            logger.error(f"{traceback.format_exc()}")
        logger.debug(rf'{all_metrics}')
        # 计算子时段指标（如果需要）
        if resample_rule:
            for time_start, sub_df in mkdf.resample(resample_rule, on='datetime', closed="left", label="left"):
                if sub_df['datetime'].max() - sub_df['datetime'].min() < pd.Timedelta(days=5):
                    continue
                else:
                    _, sub_metrics = basic_metricsv3(
                        positions=sub_df["pos"].to_numpy(),
                        close=sub_df["close"].to_numpy(),
                        open=sub_df["open"].to_numpy(),
                        datetime_arr=sub_df["datetime"].to_numpy(),
                        strategy_name=combo_name,
                        fees=transaction_cost,
                        rf=rf,
                        jz_mode=jz_mode,
                        time_start=time_start
                    )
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


    def generate_position_series3(market_df, precomputed_data, stg_decoded, _SIGNAL_FUNCTIONS={}):
        entry_filter_vote_size = len(stg_decoded["EntryFilters"])
        direction_name = stg_decoded.get("direction", 1)
        if direction_name in [True, 1, "long"]:
            direction = 1
        elif direction_name in [False, -1, "short"]:
            direction = -1
        else:
            raise ValueError("direction must be 1 or 0 or -1")
        # 构建入场过滤器组合
        entry_filter_combined = [(name, np.array(precomputed_data["EntryFilters"][name], dtype=np.bool_)) for name in stg_decoded.get("EntryFilters", [])]
        # 构建入场信号组合
        entry_signal_combined = [(name, np.array(precomputed_data["EntrySignals"][name], dtype=np.bool_)) for name in stg_decoded.get("EntrySignals", [])]
        # 构建出场信号组合
        exit_signal_combined = [(name, np.array(precomputed_data["ExitSignals"][name], dtype=np.bool_)) for name in stg_decoded.get("ExitSignals", []) if 'trail' not in name]

        # 构建追踪出场信号组合
        exit_trail_signal_combined = [name for name in stg_decoded.get("trail_ExitSignals", [])]

        # 第一步：构建入场过滤条件
        entry_filter_names = []
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size)
        entry_filter = np.all(entry_filter_sum, axis=0)  # t\f
        entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

        # 第二步：构建入场信号条件
        entry_signal_names = []
        entry_signal_sum = []
        if entry_signal_combined:
            e_names, e_arrays = zip(*entry_signal_combined)
            entry_signal_names.append("|".join(e_names))
            entry_signal_sum.append(np.any(e_arrays, axis=0))

            entry_signal = np.any(entry_signal_sum, axis=0)
            if np.all(entry_signal) and entry_signal.size >0 :
                entry_signal = entry_filter & entry_signal

            elif np.sum(entry_signal) == 0 and entry_signal.size >0 :
                entry_signal = entry_filter & ~entry_filter_shift
            else:

                entry_signal = entry_filter & entry_signal
        else:
            entry_signal = np.array([True] * len(market_df), dtype=np.bool_)


        # 第四步：构建出场点位
        exit_signal_sum = []
        if exit_signal_combined:
            exit_name0, x_array = zip(*exit_signal_combined)
            exit_signal_names = ["|".join(list(exit_name0))]
            exit_signal_sum.append(np.any(x_array, axis=0))

            exit_signal_array = np.any(exit_signal_sum, axis=0)

            if np.all(exit_signal_array) and exit_signal_array.size > 0:
                exit_signal_array = ~entry_filter & entry_filter_shift
                exit_signal_array = list(exit_signal_array)

            # is_false_signal
            elif np.sum(exit_signal_array) == 0 and exit_signal_array.size > 0:
                exit_signal_array = list(exit_signal_array)

            else:
                exit_signal_array = list(exit_signal_array)

        else:
            exit_signal_array = np.array([False] * len(entry_signal), dtype=np.bool_)

        # 转换为 numpy 数组
        exit_signal_array = np.array(exit_signal_array, dtype=np.bool_)

        market_df['entry_signal'] = entry_signal.astype(int) if direction > 0 else (entry_signal.astype(int) * -1)
        market_df['exit_signal'] = exit_signal_array.astype(int) * -1 if direction > 0 else (exit_signal_array.astype(int))


        # 转换为 numpy 数组
        # exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_)
        exit_signal_sum = [exit_signal_array]
        exit_dict = {}
        for exit_trail0 in exit_trail_signal_combined:
            func_name, *func_params = parse_strategy_to_func_params(exit_trail0)
            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找
            if func is not None:


                params = parse_params_to_types(func_params)

                exit_res = func(market_df, *params)
                if isinstance(exit_res, Dict):
                    exit_signal = exit_res.get('price^signal_bool')
                    exit_signal_sum.append(exit_signal)

                else:
                    exit_signal = exit_res
                    if len(exit_signal) > 0:
                        exit_signal_sum.append(exit_signal)

                    exit_res = {'price^signal_bool': exit_res}

                exit_dict.update({exit_trail0: exit_res})
        else:
            exit_signal = np.any(exit_signal_sum, axis=0)
            # print(exit_signal_array)



        # 第六步：生成组合名称和持仓序列
        combo_name = stg_decoded.get('name')
        if combo_name is None:
            combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}&{'|'.join(list(exit_trail_signal_combined))}"
            combo_name += rf"&{direction_name}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)
        position_series.loc[entry_signal] = 1 if direction > 0 else -1
        position_series.loc[exit_signal] = 0
        position_series.ffill(inplace=True)

        # import matplotlib
        # import matplotlib.pyplot as plt
        # matplotlib.use('tkAgg')
        # matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
        # matplotlib.rcParams['axes.unicode_minus'] = False  # 负号显示
        # plt.subplot(211)
        # plt.plot(market_df['close'])
        # plt.subplot(212)
        # plt.plot(market_df['entry_signal'])
        # plt.plot(market_df['exit_signal'])
        # plt.plot(position_series*0.5)
        # print(stg_decoded.get('name'))
        # print(direction)
        # #
        # plt.show()


        return combo_name, position_series, exit_dict


    def generate_position_series4(market_df, entry_filter_combined, entry_signal_combined, exit_signal_combined, exit_trail_signal_combined,
                                  entry_filter_vote_size, direction, _SIGNAL_FUNCTIONS={}):

        # 第一步：构建入场过滤条件
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size)
        entry_filter = np.all(entry_filter_sum, axis=0)  # t\f
        entry_filter_shift = np.concatenate([[False], entry_filter[:-1]])

        # 第二步：构建入场信号条件
        entry_signal_sum = []
        if entry_signal_combined:
            e_names, e_arrays = zip(*entry_signal_combined)
            entry_signal_sum.append(np.any(e_arrays, axis=0))

            entry_signal = np.any(entry_signal_sum, axis=0)
            # is_true_signal
            if np.all(entry_signal) and entry_signal.size > 0:
                entry_signal = entry_filter & entry_signal
            # is_false_signal
            elif np.sum(entry_signal) == 0 and entry_signal.size > 0:
                entry_signal = entry_filter & ~entry_filter_shift
            else:

                entry_signal = entry_filter & entry_signal
        else:
            entry_signal = np.array([True] * len(market_df), dtype=np.bool_)

        # 第四步：构建出场点位
        exit_signal_sum = []
        if exit_signal_combined:
            exit_name0, x_array = zip(*exit_signal_combined)
            exit_signal_sum.append(np.any(x_array, axis=0))

            exit_signal_array = np.any(exit_signal_sum, axis=0)

            if np.all(exit_signal_array) and exit_signal_array.size > 0:
                exit_signal_array = ~entry_filter & entry_filter_shift
                exit_signal_array = list(exit_signal_array)

            elif np.sum(exit_signal_array) == 0 and exit_signal_array.size > 0:

                exit_signal_array = list(exit_signal_array)

            else:
                exit_signal_array = list(exit_signal_array)

        else:
            exit_signal_array = np.array([False] * len(entry_signal), dtype=np.bool_)

        # 转换为 numpy 数组
        exit_signal_array = np.array(exit_signal_array, dtype=np.bool_)

        market_df['entry_signal'] = entry_signal.astype(int) if direction > 0 else (entry_signal.astype(int) * -1)
        market_df['exit_signal'] = exit_signal_array.astype(int) * -1 if direction > 0 else (exit_signal_array.astype(int))

        # 转换为 numpy 数组
        exit_signal_sum = [exit_signal_array]
        exit_dict = {}
        for exit_trail0 in exit_trail_signal_combined:
            if not exit_trail0: continue
            func_name, *func_params = parse_strategy_to_func_params(exit_trail0)

            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找
            params = parse_params_to_types(func_params)

            # print(market_df[['entry_signal','exit_signal']])
            if func is not None:
                exit_res = func(market_df, *params)
                if isinstance(exit_res, Dict):
                    exit_signal = exit_res.get('price^signal_bool')
                    exit_signal_sum.append(exit_signal)

                else:
                    exit_signal = exit_res
                    if len(exit_signal) > 0:
                        exit_signal_sum.append(exit_signal)
                    exit_res = {'price^signal_bool': exit_res}

                exit_dict.update({exit_trail0: exit_res})

        exit_signal = np.any(exit_signal_sum, axis=0)

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)

        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[entry_signal] = 1 if direction > 0 else -1
        position_series.loc[exit_signal] = 0

        position_series.ffill(inplace=True)

        return position_series, exit_dict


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
        combo_name = stg_decoded0.get('name')
        market_df = market_df.copy()

        if direction in ["long", "short"]:
            direction_name = 'long' if direction == 'long' else 'short'
            stg_decoded0['direction'] = direction_name

            _, position_series, exit_res_dict = generate_position_series3(
                market_df,
                precomputed_data,
                stg_decoded0,
                _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
            )
            position_series = position_series.values

        elif direction == "both":
            stg_decoded0['direction'] = "both"
            # 构建入场过滤器组合
            entry_filter_combined = [(name, np.array(precomputed_data["EntryFilters"][name], dtype=np.bool_)) for name in stg_decoded0.get("EntryFilters", [])]
            # 构建入场信号组合
            entry_signal_combined = [(name, np.array(precomputed_data["EntrySignals"][name], dtype=np.bool_)) for name in stg_decoded0.get("EntrySignals", [])]
            # 构建出场信号组合
            exit_signal_combined = [(name, np.array(precomputed_data["ExitSignals"][name], dtype=np.bool_)) for name in stg_decoded0.get("ExitSignals", []) if 'trail' not in name]
            # 构建追踪出场信号组合
            exit_trail_signal_combined = [name for name in stg_decoded0.get("trail_ExitSignals", [])]

            # print(entry_filter_combined)
            # print(entry_signal_combined)
            # print(exit_signal_combined)
            # print(exit_trail_signal_combined)

            position_series_long, exit_res_dict = generate_position_series4(
                market_df,
                entry_filter_combined,
                entry_signal_combined,
                exit_signal_combined,
                exit_trail_signal_combined,
                entry_filter_vote_size=[len(stg_decoded0["EntryFilters"])],
                direction=1,
                _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
            )

            # print(position_series_long)
            # print(max(position_series_long))
            # print(position_series_long[(position_series_long==1)])

            if combo_name.split("&")[1] in ["is_false_signal"] :
                _pos = position_series_long.values
                position_series = np.where(_pos == 0, -1, _pos)
                position_series = np.nan_to_num(position_series, nan=0.0, posinf=0.0, neginf=0.0)


            else:

                entry_filter_combined = [(name, np.where(pos_arr, False, True)) for name, pos_arr in entry_filter_combined]
                position_series_short, exit_res_dict = generate_position_series4(
                    market_df,
                    entry_filter_combined,
                    exit_signal_combined,
                    entry_signal_combined,
                    exit_trail_signal_combined,
                    entry_filter_vote_size=[len(stg_decoded0["EntryFilters"])],
                    direction=-1,
                    _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
                )
                position_series_long = np.nan_to_num(position_series_long.values, nan=0.0, posinf=0.0, neginf=0.0)
                position_series_short = np.nan_to_num(position_series_short.values, nan=0.0, posinf=0.0, neginf=0.0)

                position_series = np.sum([position_series_long, position_series_short], axis=0)

        jz_series, metrics = compute_backtest_metrics_with_jz(
            market_df=market_df,
            position_series=position_series,
            combo_name=combo_name,
            transaction_cost=backtest_config.get("transaction_cost", 0.0005),
            rf=backtest_config.get("rf", 0.00),
            jz_mode=backtest_config["jz_mode"],
            resample_rule=backtest_config.get("resample_rule", ""),
        )
        market_df['jz'] = jz_series
        # import matplotlib
        # import matplotlib.pyplot as plt
        #
        # matplotlib.use('tkAgg')
        # matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
        # matplotlib.rcParams['axes.unicode_minus'] = False  # 负号显示
        #
        # plt.subplot(211)
        # plt.plot(market_df['jz'])
        # plt.subplot(212)
        # plt.plot(position_series)
        # # plt.plot(position_series_short)
        # #
        # plt.show()

        return combo_name, position_series, jz_series, metrics, exit_res_dict

# 运行测试单策略
if True:

    def run_strategy_single(
            code_id: str,
            market_data_paths: Dict[str, str],
            all_stg_str_name_list: List[Dict],
            backtest_config: Dict,
            m_list=[],
            pre_cal_cpu_num0=1
    ):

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
        # 预计算所有信号
        logger.info("正在预计算所有信号...")
        market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(market_df_full, stg_name_list_cfg, start, end, base_time_inv, _SIGNAL_FUNCTIONS, pre_cal_cpu_num0)

        market_df0 = market_df.copy()
        run_single_func0 = partial(evaluate_single_strategy,
                                   market_df0,
                                   precomputed_data,
                                   backtest_config,
                                   _SIGNAL_FUNCTIONS
                                   )
        exit_all_res_dict = {}
        backtest_res_dict = {}
        backtest_res_dict.setdefault("market_data", {})['market_data'] = market_df0

        for raw_strategy_key, single_cl_params0 in all_stg_decode_params_map.items():

            try:
                combo_name, position_series, jz_series, metrics, exit_res_dict = run_single_func0(stg_decoded0=single_cl_params0)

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

# 运行测试单策略开启多进程
if True:
    import multiprocessing as mp
    from tqdm import tqdm
    import traceback
    import pandas as pd
    import os
    from datetime import datetime
    from functools import partial
    from typing import Dict, Any, List, Tuple

    # ==================== 1. 多进程全局 Worker 机制 ====================
    _EVAL_WORKER_CTX = {}


    def _init_eval_worker01(ctx_dict):
        global _EVAL_WORKER_CTX

        _EVAL_WORKER_CTX = {
            "market_df": ctx_dict["market_df"],
            "precomputed_data": ctx_dict["precomputed_data"],
            "backtest_config": ctx_dict["backtest_config"],
            "signal_functions": ctx_dict["signal_functions"],
        }


    def _eval_decoded_worker0(single_cl_params):
        """子进程评估函数：只计算，只回传 metrics"""

        try:
            cl_str_name, single_cl_params0 = single_cl_params
            single_cl_params0['name'] = cl_str_name
            ctx = _EVAL_WORKER_CTX
            # 只提取 metrics，不接收和保存任何 Series
            combo_name, position_series, jz_series, metrics, _ = evaluate_single_strategy(
                market_df=ctx["market_df"],
                precomputed_data=ctx["precomputed_data"],
                backtest_config=ctx["backtest_config"],
                _SIGNAL_FUNCTIONS=ctx["signal_functions"],
                stg_decoded0=single_cl_params0
            )
            return combo_name, position_series, jz_series, metrics, _

        except Exception:
            # 捕获异常并返回报错字符串
            logger.error(traceback.format_exc())
            return None, None, None, None, traceback.format_exc()


    # 3. 修改子进程初始化函数，让子进程自己读文件
    def _init_eval_worker0(ctx_dict):
        global _EVAL_WORKER_CTX
        # 这里每个子进程各自读一次文件，多进程并发读盘其实非常快（尤其有系统缓存）
        _EVAL_WORKER_CTX = {
            "market_df": pd.read_pickle(ctx_dict["market_df_path"]),
            "precomputed_data": pd.read_pickle(ctx_dict["precomputed_data_path"]),
            "backtest_config": ctx_dict["backtest_config"],
            "signal_functions": ctx_dict["signal_functions"],
        }


    # ==================== 2. 主运行逻辑 ====================
    def run_batch_single_stg(
            code_id: str,
            market_data_paths: Dict[str, str],
            all_stg_str_name_list: List[str],
            backtest_config: Dict,
            m_list=[],
            cpu_n=1
    ):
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

        logger.info(f"正在初始化评估函数...{m_list}")

        logger.info("正在加载市场数据...")
        market_df_full = load_market_data(code_id, start, end, market_data_paths, HISTORICAL_BUFFER_DAYS=his_buff_days)

        all_stg_decode_params_map, stg_name_list_cfg = stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list)

        # 预计算所有信号
        logger.info("正在预计算所有信号...")
        market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(market_df_full, stg_name_list_cfg, start, end, base_time_inv, _SIGNAL_FUNCTIONS, cpu_n)

        all_stg_names = []
        all_metrics = []
        all_jz = {}
        all_pos = {}
        for c in ['datetime', 'open', 'high', 'low', 'close', 'volume']:
            s0 = market_df[c]
            all_jz[c] = s0
            all_pos[c] = s0

        def get_res(res00):
            # combo_name, position_series, jz_series,metrics,_= res00
            combo_name, _, _, metrics, _ = res00
            if combo_name is None:  # worker 内出错的标记
                logger.error(f"策略回测失败({res00[-1]})")
                return
            all_stg_names.append(combo_name)
            all_metrics.append({**metrics})
            # all_jz[combo_name] = jz_series
            # all_pos[combo_name] = position_series

        if cpu_n <= 1:
            logger.info(f'开始单进程回测，共 {len(all_stg_decode_params_map)} 个策略...')
            run_single_func0 = partial(
                evaluate_single_strategy,
                market_df, precomputed_data, backtest_config, _SIGNAL_FUNCTIONS
            )

            for raw_strategy_key, single_cl_params0 in tqdm(all_stg_decode_params_map.items(), desc="单进程回测"):
                try:
                    res00 = run_single_func0(stg_decoded0=single_cl_params0)
                    get_res(res00)

                except Exception:
                    logger.error(f"策略回测失败：{raw_strategy_key}\n{traceback.format_exc()}")
                    continue

        else:
            logger.info(rf'一共有 {len(all_stg_decode_params_map)} 个策略，开始多进程运行: cpu={cpu_n}')

            # main_ctx = {
            #     "market_df": market_df,
            #     "precomputed_data": precomputed_data,
            #     "backtest_config": backtest_config,
            #     "signal_functions": _SIGNAL_FUNCTIONS,
            # }
            del market_df_full
            del precomputed_data_full_all
            # 1. 父进程先落盘
            # 【bug修复】temp_cache 按进程 pid 隔离: 原固定共享路径在同 CWD 并发运行时会被其他
            # V500 进程覆盖, maxtasksperchild 重生的 worker 重新读盘会拿到别的批次的数据(KeyError/错配)
            _cache_dir = os.path.join("./temp_cache", f"run_{os.getpid()}")
            os.makedirs(_cache_dir, exist_ok=True)
            market_df_path = os.path.join(_cache_dir, "market_df.pkl")
            precomputed_data_path = os.path.join(_cache_dir, "precomputed_data.pkl")
            market_df.to_pickle(market_df_path)
            pd.to_pickle(precomputed_data, precomputed_data_path)

            # 2. 修改 init_ctx，只传轻量级的路径和小对象
            main_ctx = {
                "market_df_path": market_df_path,
                "precomputed_data_path": precomputed_data_path,
                "backtest_config": backtest_config,
                "signal_functions": _SIGNAL_FUNCTIONS,
            }
            # print(all_stg_decode_params_map.keys())
            # exit()
            try:
                with mp.Pool(processes=cpu_n, initializer=_init_eval_worker0, initargs=(main_ctx,), maxtasksperchild=2000) as pool:
                    results_iter = pool.imap_unordered(_eval_decoded_worker0, all_stg_decode_params_map.items(), chunksize=cpu_n)
                    pbar = tqdm(results_iter, total=len(all_stg_decode_params_map), desc="多进程回测")
                    for idx, res in enumerate(pbar):
                        get_res(res)
                        # 每 100 个刷新一次进程数，减少无谓的 CPU 开销
                        if idx % 500 == 0:
                            active_workers = len([p for p in pool._pool if p.is_alive()])
                            pbar.set_postfix({"存活进程": active_workers})

                logger.info(f"总计={len(all_stg_decode_params_map)} 成功={len(all_metrics)} 失败={len(all_stg_decode_params_map) - len(all_metrics)}")


            except Exception as e:
                logger.error(f"多进程回测发生错误: {traceback.format_exc()}")
                raise

        # ==================== 3. 结果组装 ====================
        all_jz_df = pd.DataFrame(all_jz)
        all_pos_df = pd.DataFrame(all_pos)
        results_df = pd.DataFrame(all_metrics)

        if not results_df.empty:
            if '累计收益率%' in results_df.columns:
                results_df = results_df.sort_values('累计收益率%', ascending=False).reset_index(drop=True)
                logger.info(f"批量回测完成！成功回测 {len(all_metrics)} 个策略")
                logger.info(f"最佳策略: {results_df.iloc[0]['策略名称']} (收益率: {results_df.iloc[0]['累计收益率%']:.2f}%)")
        else:
            logger.info(f"批量回测完成！err回测 {len(all_metrics)} 个策略")

        # 返回空字典占位，保证外层如果还在解包这三个参数不会报错
        return (all_stg_names, all_pos_df, all_jz_df), all_metrics


    # ==================== 2. 主运行逻辑 ====================
    def run_batch_single_stg_with_jz(
            code_id: str,
            market_data_paths: Dict[str, str],
            all_stg_str_name_list: List[str],
            backtest_config: Dict,
            m_list=[],
            cpu_n=1
    ):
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

        logger.info(f"正在初始化评估函数...{m_list}")

        logger.info("正在加载市场数据...")
        market_df_full = load_market_data(code_id, start, end, market_data_paths, HISTORICAL_BUFFER_DAYS=his_buff_days)

        all_stg_decode_params_map, stg_name_list_cfg = stg_namelist_to_stg_decode_list_for_pre_cal(all_stg_str_name_list)

        # 预计算所有信号
        logger.info("正在预计算所有信号...")
        market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(market_df_full, stg_name_list_cfg, start, end,base_time_inv, _SIGNAL_FUNCTIONS, cpu_n)

        all_stg_names = []
        all_metrics = []
        all_jz = {}
        all_pos = {}
        for c in ['datetime', 'open', 'high', 'low', 'close', 'volume']:
            s0 = market_df[c]
            all_jz[c] = s0
            all_pos[c] = s0

        def get_res(res00):
            combo_name, position_series, jz_series,metrics,_= res00
            if combo_name is None:  # worker 内出错的标记
                logger.error(f"策略回测失败({res00[-1]})")
                return
            all_stg_names.append(combo_name)
            all_metrics.append({**metrics})
            all_jz[combo_name] = jz_series
            all_pos[combo_name] = position_series

        if cpu_n <= 1:
            logger.info(f'开始单进程回测，共 {len(all_stg_decode_params_map)} 个策略...')
            run_single_func0 = partial(
                evaluate_single_strategy,
                market_df, precomputed_data, backtest_config, _SIGNAL_FUNCTIONS
            )

            for raw_strategy_key, single_cl_params0 in tqdm(all_stg_decode_params_map.items(), desc="单进程回测"):
                try:
                    res00 = run_single_func0(stg_decoded0=single_cl_params0)
                    get_res(res00)

                except Exception:
                    logger.error(f"策略回测失败：{raw_strategy_key}\n{traceback.format_exc()}")
                    continue

        else:
            logger.info(rf'一共有 {len(all_stg_decode_params_map)} 个策略，开始多进程运行: cpu={cpu_n}')

            # main_ctx = {
            #     "market_df": market_df,
            #     "precomputed_data": precomputed_data,
            #     "backtest_config": backtest_config,
            #     "signal_functions": _SIGNAL_FUNCTIONS,
            # }
            del market_df_full
            del precomputed_data_full_all
            # 1. 父进程先落盘
            # 【bug修复】temp_cache 按进程 pid 隔离: 原固定共享路径在同 CWD 并发运行时会被其他
            # V500 进程覆盖, maxtasksperchild 重生的 worker 重新读盘会拿到别的批次的数据(KeyError/错配)
            _cache_dir = os.path.join("./temp_cache", f"run_{os.getpid()}")
            os.makedirs(_cache_dir, exist_ok=True)
            market_df_path = os.path.join(_cache_dir, "market_df.pkl")
            precomputed_data_path = os.path.join(_cache_dir, "precomputed_data.pkl")
            market_df.to_pickle(market_df_path)
            pd.to_pickle(precomputed_data, precomputed_data_path)

            # 2. 修改 init_ctx，只传轻量级的路径和小对象
            main_ctx = {
                "market_df_path": market_df_path,
                "precomputed_data_path": precomputed_data_path,
                "backtest_config": backtest_config,
                "signal_functions": _SIGNAL_FUNCTIONS,
            }

            try:
                with mp.Pool(processes=cpu_n, initializer=_init_eval_worker0, initargs=(main_ctx,), maxtasksperchild=2000) as pool:
                    results_iter = pool.imap_unordered(_eval_decoded_worker0, all_stg_decode_params_map.items(), chunksize=cpu_n)
                    pbar = tqdm(results_iter, total=len(all_stg_decode_params_map), desc="多进程回测")
                    for idx, res in enumerate(pbar):
                        get_res(res)
                        # 每 100 个刷新一次进程数，减少无谓的 CPU 开销
                        if idx % 500 == 0:
                            active_workers = len([p for p in pool._pool if p.is_alive()])
                            pbar.set_postfix({"存活进程": active_workers})

                logger.info(f"总计={len(all_stg_decode_params_map)} 成功={len(all_metrics)} 失败={len(all_stg_decode_params_map) - len(all_metrics)}")


            except Exception as e:
                logger.error(f"多进程回测发生错误: {traceback.format_exc()}")
                raise

        # ==================== 3. 结果组装 ====================
        all_jz_df = pd.DataFrame(all_jz)
        all_pos_df = pd.DataFrame(all_pos)
        results_df = pd.DataFrame(all_metrics)

        if not results_df.empty:
            if '累计收益率%' in results_df.columns:
                results_df = results_df.sort_values('累计收益率%', ascending=False).reset_index(drop=True)
                logger.info(f"批量回测完成！成功回测 {len(all_metrics)} 个策略")
                logger.info(f"最佳策略: {results_df.iloc[0]['策略名称']} (收益率: {results_df.iloc[0]['累计收益率%']:.2f}%)")
        else:
            logger.info(f"批量回测完成！err回测 {len(all_metrics)} 个策略")

        # 返回空字典占位，保证外层如果还在解包这三个参数不会报错
        return (all_stg_names, all_pos_df, all_jz_df), all_metrics

# 寻优部分
if True:
    from pymoo.core.problem import Problem  # 优化问题基类
    from pymoo.config import Config  # Pymoo 全局配置

    # 禁用 pymoo 编译警告（提高运行速度）
    Config.warnings['not_compiled'] = False
    # from pymoo.algorithms.moo.nsga2 import NSGA2  # NSGA-II 多目标优化算法
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.optimize import minimize  # 优化执行函数
    from pymoo.core.sampling import Sampling
    from pymoo.core.crossover import Crossover
    from pymoo.core.mutation import Mutation
    from pymoo.core.repair import Repair
    from pymoo.config import Config  # Pymoo 全局配置
    from pymoo.termination import get_termination  # 优化终止条件
    from pymoo.util.ref_dirs import get_reference_directions


    def repair_group_constraints(X, strategy_config):
        """
        X: (population_size, n_var) 待修复的种群
        返回修复后的 X
        """
        # 复制一份，避免修改原数组
        X_repair = X.copy()
        start_idx = 0

        for group in strategy_config:
            n_items = len(group["items"])
            k = group["select_count"]
            end_idx = start_idx + n_items

            # 提取该组的基因片段
            group_bits = X_repair[:, start_idx:end_idx]  # (n_cross, n_items)
            # 计算每个子代当前选择的个数
            counts = group_bits.sum(axis=1)  # (n_cross,)
            # 需要调整的数量
            delta = k - counts  # (n_cross, )
            # 找出需要调整的子代-配对组合
            need_repair = (delta != 0)  # (n_cross, )
            # 找出需要修复的个体
            if not np.any(need_repair):
                start_idx = end_idx
                continue

            repair_indices = np.where(need_repair)[0]
            if len(repair_indices) > 0:
                # 获取组名（如果有）
                group_name = group.get("name", f"组{start_idx // n_items}")
                logger.warning(
                    f"\n⚠️  发现框架注入/生成的非法个体！"
                    f"\n   - 所在策略组: {group_name}"
                    f"\n   - 非法个体索引: {repair_indices.tolist()}"
                    f"\n   - 实际 True 数量: {counts[repair_indices].tolist()} (期望 {k})"
                    f"\n   - 状态：已自动修正为合法个体。"
                )
            for idx in repair_indices:
                # 当前个体的该组位点
                bits = group_bits[idx, :]
                # 如果当前选择数 > k，随机取消一些；如果 < k，随机补充
                d = delta[idx]

                if d > 0:
                    # 需要增加选择：从未选中的基因位中随机选 d 个设为1
                    unselected = np.where(~bits)[0]
                    if len(unselected) >= d:
                        to_select = np.random.choice(unselected, d, replace=False)
                        bits[to_select] = True
                    else:
                        # 如果未选中的数量不足以补充（理论上不可能），则完全重置
                        all_indices = np.arange(n_items)
                        new_selected = np.random.choice(all_indices, k, replace=False)
                        bits[:] = False
                        bits[new_selected] = True
                else:  # d < 0
                    # 需要减少选择：从已选中的基因位中随机选 -d 个设为0
                    selected = np.where(bits)[0]
                    to_deselect = np.random.choice(selected, -d, replace=False)
                    bits[to_deselect] = False

                # 将修复后的基因写回
                X_repair[idx, start_idx:end_idx] = bits

            start_idx = end_idx

        return X_repair


    class ConstrainedRepair3(Repair):
        def __init__(self):
            super().__init__()

        def _do(self, problem, X, **kwargs):
            """
            X: (n_individuals, n_var) 待修复的种群
            返回修复后的 X
            """
            # 复制一份，避免修改原数组
            X_repair = X.copy()
            strategy_config = problem.strategy_config
            start_idx = 0

            for group in strategy_config:
                n_items = len(group["items"])
                k = group["select_count"]
                end_idx = start_idx + n_items

                # 提取该组的基因片段
                group_bits = X_repair[:, start_idx:end_idx]  # (n_cross, n_items)
                # 计算每个子代当前选择的个数
                counts = group_bits.sum(axis=1)  # (n_cross,)
                # 需要调整的数量
                delta = k - counts  # (n_cross, )
                # 找出需要调整的子代-配对组合
                need_repair = (delta != 0)  # (n_cross, )
                # 找出需要修复的个体
                if not np.any(need_repair):
                    start_idx = end_idx
                    continue

                repair_indices = np.where(need_repair)[0]
                for idx in repair_indices:
                    # 当前个体的该组位点
                    bits = group_bits[idx, :]
                    # 如果当前选择数 > k，随机取消一些；如果 < k，随机补充
                    d = delta[idx]

                    if d > 0:
                        # 需要增加选择：从未选中的基因位中随机选 d 个设为1
                        unselected = np.where(~bits)[0]
                        if len(unselected) >= d:
                            to_select = np.random.choice(unselected, d, replace=False)
                            bits[to_select] = True
                        else:
                            # 如果未选中的数量不足以补充（理论上不可能），则完全重置
                            all_indices = np.arange(n_items)
                            new_selected = np.random.choice(all_indices, k, replace=False)
                            bits[:] = False
                            bits[new_selected] = True
                    else:  # d < 0
                        # 需要减少选择：从已选中的基因位中随机选 -d 个设为0
                        selected = np.where(bits)[0]
                        to_deselect = np.random.choice(selected, -d, replace=False)
                        bits[to_deselect] = False

                    # 将修复后的基因写回
                    X_repair[idx, start_idx:end_idx] = bits

                start_idx = end_idx

            return X_repair


    from pymoo.core.crossover import Crossover


    class _NoOpMating:
        """【pickle修复】模块顶层的空占位类：save_final 序列化前临时替换 algorithm.mating。
        必须定义在模块顶层——函数内定义的 local class 同样不可 pickle（闭包同类问题）。"""
        pass


    class ConstrainedBinarySampling(Sampling):
        """
        约束感知的二进制采样器
        保证每个策略组的选择数量严格等于 select_count
        """

        def _do(self, problem, n_samples, *args, **kwargs):
            """
            problem: StrategyOptimizationProblem 实例
            n_samples: 需要生成的个体数量（即 pop_size）
            """
            # 获取策略配置
            strategy_config = problem.strategy_config
            # 获取总决策变量数量
            n_var = problem.n_var
            # 初始化结果
            X = np.zeros((n_samples, n_var), dtype=bool)

            start_idx = 0
            for group in strategy_config:
                n_items = len(group["items"])
                k = group["select_count"]

                # 生成随机矩阵，然后按行排序取前k个
                rand_matrix = np.random.random((n_samples, n_items))  # (n_samples, n_items)
                # 获取每行前k个最小值的索引
                selected_indices = np.argsort(rand_matrix, axis=1)[:, :k]
                # 使用高级索引批量赋值
                rows = np.repeat(np.arange(n_samples), k)
                cols = start_idx + selected_indices.flatten()
                X[rows, cols] = True

                # 验证k约束
                end_idx = start_idx + n_items
                assert np.all(X[:, start_idx:end_idx].sum(axis=1) == k), "子代不满足k约束"

                start_idx += n_items

            return X


    class ConstrainedCrossover(Crossover):
        """
        约束感知的二进制交叉算子
        交叉后仍然保证每个策略组的选择数量等于 select_count
        """

        def __init__(self, prob=0.9, **kwargs):
            """
            prob: 交叉概率（与原始 BinomialCrossover 保持一致）
            """
            # n_parents=2 表示每次交叉需要2个父代
            # n_offsprings=2 表示产生2个子代
            super().__init__(n_parents=2, n_offsprings=2, **kwargs)
            self.prob = prob

        def _do(self, problem, X, *args, **kwargs):
            """
            X: 父代种群，shape = (n_parents, n_matings, n_var)
            返回: 子代种群，shape = (n_offsprings, n_matings, n_var)
            """
            # 获取维度信息
            n_parents, n_matings, n_var = X.shape
            # 先复制所有父代作为初始化子代数组
            Q = X.copy()
            # 确定哪些配对需要交叉
            crossover_mask = np.random.random(n_matings) < self.prob  # (n_matings,)
            # 只对需要交叉的进行处理
            cross_indices = np.where(crossover_mask)[0]  # (n_cross,)
            n_cross = len(cross_indices)
            if n_cross == 0:
                return Q
            # 获取策略配置
            strategy_config = problem.strategy_config

            start_idx = 0
            for group in strategy_config:
                n_items = len(group["items"])
                end_idx = start_idx + n_items
                k = group["select_count"]

                # 提取需要进行交叉的父代基因片段
                P = X[:, cross_indices, start_idx:end_idx]  # (n_offsprings, n_cross, n_items)

                # 生成共享掩码（互补）：
                inherit_mask = np.random.random((n_cross, n_items)) < 0.5  # (n_cross, n_items)
                # 子代1：掩码为 True 时继承 parent1，False 时继承 parent2
                C0 = np.where(inherit_mask, P[0, :, :], P[1, :, :])
                # 子代2：掩码取反（与子代1互补）
                C1 = np.where(~inherit_mask, P[0, :, :], P[1, :, :])
                # 合并为 (2, n_cross, n_items)
                C = np.stack([C0, C1], axis=0)
                # 计算每个子代当前选择的个数
                count_selected = C.sum(axis=2)  # (n_offsprings, n_cross)
                # 需要调整的数量
                delta = k - count_selected  # (n_offsprings, n_cross)
                # 找出需要调整的子代-配对组合
                need_adjust_mask = np.any(delta != 0, axis=0)  # (n_cross,)
                need_adjust_indices = np.where(need_adjust_mask)[0]
                if len(need_adjust_indices) > 0:
                    # 处理需要调整的配对
                    for a in need_adjust_indices:
                        # 获取该个体当前在该组的基因
                        bits0 = C[0, a, :]  # 子代1的基因
                        bits1 = C[1, a, :]  # 子代2的基因
                        d0 = int(delta[0, a])

                        # 确定性地选择要交换的位
                        if d0 > 0:  # 子代 1 需要增加，子代 2 需要减少
                            swap_candidates = np.where((~bits0) & bits1)[0]
                            if len(swap_candidates) < abs(d0):
                                raise ValueError("请检查边界情况")
                                # 降级策略：从任何可交换的位置选择
                                swap_candidates = np.where(bits0 != bits1)[0]
                            to_swap = np.random.choice(swap_candidates, d0, replace=False)
                            bits0[to_swap] = True
                            bits1[to_swap] = False
                        else:  # 子代 1 需要减少，子代 2 需要增加
                            swap_candidates = np.where(bits0 & (~bits1))[0]
                            if len(swap_candidates) < abs(d0):
                                raise ValueError("请检查边界情况")
                                # 降级策略：从任何可交换的位置选择
                                swap_candidates = np.where(bits0 != bits1)[0]
                            to_swap = np.random.choice(swap_candidates, -d0, replace=False)
                            bits0[to_swap] = False
                            bits1[to_swap] = True

                        # 将修复后的基因写回 C 中
                        C[0, a, :] = bits0
                        C[1, a, :] = bits1

                # 将修复后的基因写回 Q 中
                Q[:, cross_indices, start_idx:end_idx] = C[:, :, :]

                # 验证k约束
                assert np.all(Q[:, :, start_idx:end_idx].sum(axis=2) == k), "子代不满足k约束"

                start_idx = end_idx

            return Q


    class ConstrainedBitflipMutation(Mutation):
        """
        约束感知的二进制变异算子
        变异后仍然保证每个策略组的选择数量等于 select_count
        """

        def __init__(self, prob=0.1, **kwargs):
            super().__init__(**kwargs)
            self.prob = prob  # 每个基因的变异概率

        def _do(self, problem, X, **kwargs):
            """
            X: 待变异的个体，shape = (n_individuals, n_var)
            返回: 变异后的个体
            """
            # 获取维度信息
            n_individuals, n_var = X.shape
            # 复制一份，避免修改原始数据
            X_mutated = X.copy()
            # 获取策略配置
            strategy_config = problem.strategy_config

            start_idx = 0
            for group in strategy_config:
                n_items = len(group["items"])
                k = group["select_count"]
                end_idx = start_idx + n_items

                # 提取该组的基因片段
                group_bits = X_mutated[:, start_idx:end_idx]  # (n_individuals, n_items)
                # 计算每个个体在该组的选择数量
                counts = group_bits.sum(axis=1)  # (n_individuals, )
                # 确保所有个体的选择数量为k（理论上所有个体都满足）
                if not np.all(counts == k):
                    # eliminate_duplicates=True 会去重并随机生成的新个体直到种群数量恢复到预设值，导致种群中出现非法个体
                    # continue
                    # 找出非法个体
                    invalid = np.where(counts != k)[0]
                    # 获取组名（如果有）
                    group_name = group.get("name", f"组{start_idx // n_items}")
                    raise ValueError(
                        f"组 '{group_name}' 变异前有非法个体：{invalid.tolist()}，"
                        f"选择数为 {counts[invalid]}，期望 {k}"
                    )
                # 为每个个体生成一个随机掩码
                rand_mat = np.random.random((n_individuals, n_items))  # (n_individuals, n_items)
                # 取消掩码：原本为 True 且随机数 < prob
                cancel_mask = (group_bits) & (rand_mat < self.prob)  # (n_individuals, n_items)
                # 统计每个个体需要取消的数量
                n_to_cancel = cancel_mask.sum(axis=1)  # (n_individuals,)
                # 如果没有需要取消的，跳过该组
                mutate_mask = n_to_cancel > 0
                if not np.any(mutate_mask):
                    continue
                mutate_indices = np.where(mutate_mask)[0]
                for idx in mutate_indices:
                    # 当前行的基因
                    bits = group_bits[idx, :]
                    # 被取消的位置索引
                    deselect_indices = np.where(cancel_mask[idx, :])[0]
                    # 需要补充的数量
                    n_fill = len(deselect_indices)
                    # 未选中的位置索引
                    unselected = np.where(~bits)[0]
                    # 随机选择 n_fill 个
                    if len(unselected) >= n_fill:
                        select_indices = np.random.choice(unselected, n_fill, replace=False)
                        bits[deselect_indices] = False
                        bits[select_indices] = True
                    else:
                        # 例如 C(n, n) 时无未选中，因此无法变异是符合预期的
                        pass

                # 验证k约束
                assert np.all(X_mutated[:, start_idx:end_idx].sum(axis=1) == k), "子代不满足k约束"

                start_idx = end_idx

            return X_mutated


    class AdaptiveMutation(Callback):
        def __init__(self, mut_high=0.8, mut_low=0.05, decay_duration=30,
                     ):
            """
            自适应变异回调类

            参数:
                max_gen: 总代数
                mut_high: 变异概率上限
                mut_low: 变异概率下限
                half_life_gen: 半衰期（代数），变异概率衰减到一半所需代数
                              例如：half_life_gen=50 表示在第50代时变异概率降为初始值的一半
                              推荐值：max_gen 的 1/4 到 1/2
                pulse_duration: 脉冲持续代数
                convergence_window: 收敛判断窗口大小
                convergence_threshold: 维度变化率容忍度
            """
            super().__init__()
            self.mut_high = mut_high
            self.mut_low = mut_low
            self.decay_duration = decay_duration  # 半衰期（更直观的参数）
            self.decay_factor = np.log(100)  # 使用固定衰减因子（标准值，确保 n 代时已衰减 99.0%）

        def notify(self, algorithm):
            if not hasattr(algorithm.mating, 'mutation') or algorithm.mating.mutation is None:
                return

            gen = algorithm.n_gen
            pop = algorithm.pop
            if pop is None or len(pop) == 0:
                return

            frac = gen % self.decay_duration
            base_prob = self.mut_high - ((self.mut_high - self.mut_low) * frac / self.decay_duration)
            base_prob = max(base_prob, 0.005)

            # 基于收敛指标数量的分级脉冲机制
            if gen % self.decay_duration == 0:
                final_prob = self.mut_high
                logger.info(
                    f"[强脉冲触发] gen={gen} | prob↑={final_prob:.4f} | "

                )

            else:
                # 没有指标收敛 → 正常衰减
                final_prob = base_prob
                # logger.info(
                #     f" gen={gen} | prob↑={final_prob:.4f} | "
                #
                # )

            # 更新变异概率
            algorithm.mating.mutation.prob = final_prob


    class StrategyOptimizationProblem(Problem):
        """
        多目标策略优化问题（Pymoo Problem 子类）

        整合了 jz.py 的 basic_metrics 进行策略评估
        """

        def __init__(
                self,
                market_df: pd.DataFrame,
                strategy_config: List[Dict],
                objectives_config: List[Dict],
                precomputed_data: Dict[str, Dict[str, np.ndarray]],
                backtest_config: Dict,
                output_dir: str,
                save_raw_force_filter={},
                eval_pool: Optional = None,
                _SIGNAL_FUNCTIONS={}
        ):
            """
            初始化优化问题

            Args:
                market_df: 市场数据 DataFrame
                strategy_config: 策略参数配置
                objectives_config: 优化目标配置
                precomputed_data: 预计算的信号数据字典
                backtest_config: 回测配置字典
                output_dir: 输出目录
                jz_mode: 净值计算模式 ('f'=复利, 'd'=单利)
            """
            n_var = sum(len(g["items"]) for g in strategy_config)
            n_obj = len(objectives_config)
            n_constr = len(strategy_config)

            super().__init__(
                n_var=n_var,
                n_obj=n_obj,
                n_constr=n_constr,
                xl=0,
                xu=1,
                vtype=bool
            )

            self.market_df = market_df
            self.strategy_config = strategy_config
            self.objectives_config = objectives_config
            self.precomputed_data = precomputed_data
            self.backtest_config = backtest_config
            self.save_raw_force_filter = save_raw_force_filter
            self.output_dir = output_dir
            self.save_path = os.path.join(self.output_dir, "raw_evaluation_cache.csv")

            if os.path.exists(self.save_path):
                if eval_pool is not None:
                    os.remove(self.save_path)
                    print(f"Deleted old cache file: {self.save_path}")

            self.evaluation_cache = {}
            self.saved_keys = set()  # 【V310】已增量写盘的策略key（避免重复追加）
            self.cache_hits = 0
            self.cache_misses = 0
            self.bt_n = 0
            self.eval_pool = eval_pool  # 【V320】单品种评估并行池（None=串行，与V310行为一致）
            self._SIGNAL_FUNCTIONS = _SIGNAL_FUNCTIONS  # 【V320】单品种评估并行池（None=串行，与V310行为一致）

        def _evaluate(self, X, out, *args, **kwargs):
            """
            评估一组策略（Pymoo 核心评估函数）——【V320】未命中cache的个体批量并行评估
            """
            n = X.shape[0]
            F = np.zeros((n, self.n_obj))
            G = np.zeros((n, self.n_constr))
            c_n = 0

            # ---- 阶段1：主进程解码/约束计算/cache查询（轻量，不并行） ----
            rows_of_key = {}  # strategy_key → 本代出现的所有行号
            need_eval = []  # [(strategy_key, decoded)] 未命中cache、待评估（按首次出现去重）

            for i, x in enumerate(X):
                # 解码二进制决策向量
                decoded = decode_binary_vector(x, self.strategy_config)
                # 计算约束违反程度
                for j, group in enumerate(self.strategy_config):
                    expected = group["select_count"]
                    actual = len(decoded[group["name"]])
                    G[i, j] = abs(actual - expected)

                # 如果约束不满足，跳过评估
                if np.any(G[i] > 0):
                    F[i, :] = np.inf
                    continue

                # 生成策略键
                strategy_key = encode_strategy_to_name(decoded)
                rows_of_key.setdefault(strategy_key, []).append(i)

                # 从缓存中查找；同代重复key复用首个副本（V310顺序执行时重复副本同样命中cache）
                first_seen = len(rows_of_key[strategy_key]) == 1
                if strategy_key in self.evaluation_cache or not first_seen:
                    self.cache_hits += 1
                else:
                    need_eval.append((strategy_key, decoded))

            # ---- 阶段2：未命中个体评估（并行池 或 串行兜底，语义与V310一致） ----
            metrics_by_key = {}
            if need_eval:
                if self.eval_pool is not None:
                    # 并行：只传 decoded（极小对象），worker使用建池时复制的数据
                    async_results = [
                        self.eval_pool.apply_async(_eval_decoded_worker, args=(decoded, self._SIGNAL_FUNCTIONS))
                        for _, decoded in need_eval
                    ]
                    for (strategy_key, _), ar in zip(need_eval, async_results):
                        try:
                            ret_key, metrics = ar.get()
                        except Exception as e:
                            # worker进程级异常（如被杀）：本条置inf，不影响其余个体
                            logger.error(f"策略评估worker异常 {strategy_key}: {e}")
                            metrics_by_key[strategy_key] = None
                            continue
                        if ret_key is None:
                            # worker内评估失败（异常已由worker打日志）→ F=inf，语义同V310
                            metrics_by_key[strategy_key] = None
                            continue
                        self.evaluation_cache[strategy_key] = metrics
                        self.cache_misses += 1
                        c_n += 1
                        metrics_by_key[strategy_key] = metrics
                else:
                    # 串行（eval_pool=None，与V310行为一致）
                    for strategy_key, decoded in need_eval:
                        try:
                            _, _, _, metrics, _ = evaluate_single_strategy(
                                market_df=self.market_df,
                                stg_decoded0=decoded,
                                precomputed_data=self.precomputed_data,
                                backtest_config=self.backtest_config,
                                _SIGNAL_FUNCTIONS=self._SIGNAL_FUNCTIONS
                            )
                            metrics['n_gen'] = self.bt_n
                            self.evaluation_cache[strategy_key] = metrics
                            self.cache_misses += 1
                            c_n += 1
                            metrics_by_key[strategy_key] = metrics
                        except Exception as e:
                            traceback.print_exc()
                            logger.warning(f"策略评估失败 {strategy_key}: {e}")
                            metrics_by_key[strategy_key] = None

            # ---- 阶段3：回填F（同key多行填同一份metrics；失败 → inf） ----
            direction_map = {"max": -1, "min": 1}
            for strategy_key, rows in rows_of_key.items():
                metrics = self.evaluation_cache.get(strategy_key)

                if metrics is None:
                    metrics = metrics_by_key.get(strategy_key)
                if metrics is None:
                    for i in rows:
                        F[i, :] = np.inf
                    continue
                for obj_idx, obj_config in enumerate(self.objectives_config):
                    metric_name = f"{obj_config['name']}"
                    if 'optimize' in obj_config.keys():
                        direction = direction_map[obj_config["optimize"]]
                    if 'direction' in obj_config.keys():
                        direction = obj_config["direction"]
                    value = metrics.get(metric_name, 0)
                    for i in rows:
                        F[i, obj_idx] = value * direction

            out["F"] = F
            out["G"] = G

            self.bt_n += 1
            self.save_incremental()

        def _metrics_pass_filter(self, metrics: dict) -> bool:
            """标量判断单条指标是否通过强制过滤阈值（含'最大回撤'取小于，其余取大于）"""
            for col, th in self.save_raw_force_filter.items():
                if col not in metrics:
                    continue
                if "最大回撤" in col:
                    if not (metrics[col] < abs(th)):
                        return False
                else:
                    if not (metrics[col] > th):
                        return False
            return True

        def save_incremental(self):
            """
            【V310增量保存】每代调用：
            1. 扫 cache 中"尚未写过盘"的 key，逐条标量判断阈值（零DataFrame物化）
            2. 通过的追加写 CSV（mode='a'，首写带表头），登记已写 key
            3. 内存收缩：cache 只保留 已写key ∪ 收益前20（cache miss 重算属预期）
            """
            new_keys = [k for k in self.evaluation_cache if k not in self.saved_keys]
            rows = [v for k, v in self.evaluation_cache.items() if k in set(new_keys) and self._metrics_pass_filter(v)]
            if rows:
                inc_df = pd.DataFrame(rows).drop_duplicates(['策略名称'])
                inc_df.to_csv(self.save_path, header=not os.path.exists(self.save_path), index=False, mode='a')
                self.saved_keys.update(inc_df['策略名称'])
                # logger.info(f"增量保存 {len(inc_df)} 条 → {self.save_path}")

            # 内存收缩：保留 已写key（阈值通过者）∪ 收益最好的前20（兜底来源）
            if len(self.evaluation_cache) > 20:
                # 【bug修复】只取key（原 set((k,v)元组) 内含dict不可hash → unhashable type: 'dict'）
                top20_keys = {k for k, _ in sorted(self.evaluation_cache.items(),
                                                   key=lambda kv: kv[1].get('累计收益率%', -1e9),
                                                   reverse=True)[:20]}
                keep = self.saved_keys | top20_keys
                before = len(self.evaluation_cache)
                self.evaluation_cache = {k: v for k, v in self.evaluation_cache.items() if k in keep}
                if before != len(self.evaluation_cache):
                    logger.debug(f"cache收缩: {before} -> {len(self.evaluation_cache)}")

        def finalize_results(self):
            """
            【V310收尾】优化结束后调用：CSV 为空（全程无一条通过阈值）时，
            从 cache 取收益最好的前20填入，保证落盘文件永不空（与旧兜底语义一致）
            """
            if os.path.exists(self.save_path):
                df = pd.read_csv(self.save_path)
                if not df.empty:
                    df = df.drop_duplicates(['策略名称'])
                    if '累计收益率%' in df.keys():
                        df = df.sort_values(by='累计收益率%', ascending=1)
                    df.to_csv(self.save_path.replace('.csv', "_filter.csv"), index=False, mode='w')
                    if df.empty:
                        return

            if os.path.exists(self.save_path.replace('.csv', "_filter.csv")):
                df = pd.read_csv(self.save_path.replace('.csv', "_filter.csv"))
                filter_rows = {k: v for k, v in self.save_raw_force_filter.items() if k in df.keys()}
                # print(filter_rows)
                # exit()
                df['filter_func'] = df['策略名称'].apply(lambda x: x.split("&")[0])
                df['filter_func_name'] = df['策略名称'].apply(lambda x: x.split("&")[0].split("^")[0])

                df['signal_func'] = df['策略名称'].apply(lambda x: x.split("&")[1])
                df['signal_func_name'] = df['策略名称'].apply(lambda x: x.split("&")[1].split("^")[0])
                df['direction'] = df['策略名称'].apply(lambda x: x.split("&")[-1])

                # con0 = pd.Series([False]*df.shape[0])
                # for col,v in filter_rows.items():
                #     if v > 0:
                #         con0 |= (df[col] > df[col].quantile(0.9))
                #         # con0 &= (df[col] > v)
                #     else:
                #         con0 |= (df[col] < df[col].quantile(0.1))
                #         # con0 &= (df[col] < abs(v))
                #
                # df = df[con0]
                # print(df.shape)
                # exit()

                df = df.sort_values(['sharpe比率'], ascending=False)
                all_df_list = []
                for k, v in df.groupby(["direction", 'filter_func_name', 'signal_func_name']):
                    # print(k)
                    v = v.tail(2)
                    all_df_list.append(v)
                # print(len(all_df_list))
                df = pd.concat(all_df_list)
                print(df.shape)

                logger.success(f"当前已写入 {len(df)} 行 → {self.save_path}")
                df.to_csv(self.save_path.replace('.csv', "_filter_end.csv"), index=False, mode='w')
                return
            return
            if not self.evaluation_cache:
                logger.warning("cache为空，无结果可落盘")
                return

            top20 = sorted(self.evaluation_cache.values(),
                           key=lambda v: v.get('累计收益率%', -1e9), reverse=True)[:20]
            pd.DataFrame(top20).to_csv(self.save_path, index=False, mode='w')
            logger.warning(f"CSV为空，兜底写入收益前20 → {self.save_path}")

        def get_cache_stats(self) -> Dict[str, int]:
            """统计接口保留（收尾时外部调用一次）；保存职责已由 save_incremental 每代承担"""
            return {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "size": len(self.evaluation_cache)
            }
        #

# # 批量运行优化 + 多进程设置部分
if True:

    _EVAL_WORKER_CTX: Dict[str, Any] = {}  # 每个worker进程内的常驻数据：market_df/precomputed_data/backtest_config


    def _init_eval_worker(market_df, precomputed_data, backtest_config):
        """Pool initializer：三大数据在每个worker进程内一次性复制常驻（数据只发一次）"""
        global _EVAL_WORKER_CTX
        _EVAL_WORKER_CTX = {
            "market_df": market_df,
            "precomputed_data": precomputed_data,
            "backtest_config": backtest_config,
        }


    def _eval_decoded_worker(decoded, _SIGNAL_FUNCTIONS):
        """评估worker：读本进程常驻数据回测单个个体，返回 (strategy_key, metrics)。
        异常不上抛（返回 None），由主进程置 F=inf —— 与V310评估失败语义一致。"""
        try:
            strategy_key = encode_strategy_to_name(decoded)
            _, _, _, metrics, _ = evaluate_single_strategy(
                market_df=_EVAL_WORKER_CTX["market_df"],
                stg_decoded0=decoded,
                precomputed_data=_EVAL_WORKER_CTX["precomputed_data"],
                backtest_config=_EVAL_WORKER_CTX["backtest_config"],
                _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
            )
            return strategy_key, metrics
        except Exception as e:
            traceback.print_exc()
            logger.warning(f"[worker] 策略评估失败 {decoded}: {e}")
            return None, None


    def run_strategy_optimization(
            code_id: str,
            start: datetime,
            end: datetime,
            strategy_config: List[Dict],
            backtest_config: Dict,
            objectives_config: List[Dict],
            save_raw_force_filter_config: Dict,
            market_data_paths: Dict[str, str],
            output_dir: str,
            population_size: int = 100,
            n_generations: int = 50,
            num_processes: int = 6,
            m_list=[]

    ) -> Dict:

        _SIGNAL_FUNCTIONS = import_modules(m_list)
        CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
        if CLEAR_EXIT_CACHE is not None:
            CLEAR_EXIT_CACHE()
        base_time_inv = backtest_config.get("base_time_inv", "15min")

        logger.info(f"开始优化 {code_id} ({start} 至 {end})，净值模式: {backtest_config.get('jz_mode')}")

        # 加载市场数据
        logger.info("正在加载市场数据...")
        market_df_full = load_market_data(code_id, start, end, market_data_paths)

        # 收集所有信号名称
        all_signals = {config0["name"]: config0 for config0 in strategy_config}

        # 预计算所有信号
        logger.info("正在预计算所有信号...")
        market_df, precomputed_data, precomputed_data_full_all = precomputed_data_func(market_df_full, all_signals, start, end, base_time_inv, _SIGNAL_FUNCTIONS)

        eval_pool = None
        if num_processes > 1:
            logger.info(f"正在创建评估进程池 (workers={num_processes})...")
            eval_pool = Pool(
                processes=num_processes,
                initializer=_init_eval_worker,
                initargs=(market_df, precomputed_data, backtest_config),
            )

        # 创建优化问题实例
        logger.info("正在创建优化项目...")
        problem = StrategyOptimizationProblem(
            market_df=market_df,
            strategy_config=strategy_config,
            objectives_config=objectives_config,
            precomputed_data=precomputed_data,
            backtest_config=backtest_config,
            output_dir=output_dir,
            save_raw_force_filter=save_raw_force_filter_config,
            eval_pool=eval_pool,
            _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS
        )

        # 配置 NSGA-II
        # algorithm = NSGA2(
        #     pop_size=population_size,
        #     sampling=ConstrainedBinarySampling(),  # BinaryRandomSampling(), ConstrainedBinarySampling()
        #     crossover=ConstrainedCrossover(prob=0.9),  # BinomialCrossover(prob=0.9), ConstrainedCrossover(prob=0.9)
        #     mutation=ConstrainedBitflipMutation(prob=0.1),  # BitflipMutation(prob=0.1), ConstrainedBitflipMutation(prob=0.1)
        #     eliminate_duplicates=False,  # True, False
        # )

        n_dim = len(objectives_config)
        if n_dim <= 3:
            n_partitions = 12
            population_size = max(population_size, 100)
        elif n_dim == 4:
            n_partitions = 12
            population_size = max(population_size, 460)
        elif n_dim == 5:
            n_partitions = 6
            population_size = max(population_size, 220)
        elif n_dim >= 6 and n_dim <= 8:
            n_partitions = 3
            population_size = max(population_size, 500)
        else:
            raise ValueError('等待设置 n_partitions 和 population_size 参数')
        ref_dirs = get_reference_directions("das-dennis", n_dim=n_dim, n_partitions=n_partitions)
        algorithm = NSGA3(
            ref_dirs=ref_dirs,
            pop_size=population_size,
            sampling=ConstrainedBinarySampling(),
            crossover=ConstrainedCrossover(prob=0.9),
            mutation=ConstrainedBitflipMutation(prob=0.1),
            repair=ConstrainedRepair3(),
            eliminate_duplicates=False
        )

        # 运行优化
        logger.info(f"正在运行优化 (种群大小={population_size}, 迭代代数={n_generations})...")
        if num_processes > 0:
            try:
                res = minimize(
                    problem,  # 优化问题
                    algorithm,  # 优化算法
                    termination=get_termination("n_gen", n_generations),  # 终止条件
                    callback=AdaptiveMutation(mut_high=0.6, mut_low=0.08, decay_duration=30),  # 使用自适应计算参数
                    seed=42,
                    verbose=True,  # 详细日志输出
                )
            finally:
                if eval_pool is not None:
                    eval_pool.close()
                    eval_pool.join()
                    logger.info(f"评估进程池已销毁 (workers={num_processes})")

            cache_stats = problem.get_cache_stats()
            logger.info(
                f"缓存统计 - 命中: {cache_stats['hits']}, 未命中: {cache_stats['misses']}, 大小: {cache_stats['size']}")

            # 保存优化结果
            logger.info("正在保存优化结果...")
        # 【内存释放】pickle 序列化 algorithm 前断开 problem 对大数组的引用：
        problem.precomputed_data = None
        problem.market_df = None
        problem.eval_pool = None
        problem.finalize_results()

        return


    def run_optimization_for_single_code(
            code_id: str,
            start: datetime,
            end: datetime,
            output_dir: str,
            market_data_paths: Dict[str, str],
            strategy_config: Optional[List[Dict]] = None,
            objectives_config: Optional[List[Dict]] = None,
            backtest_config: Optional[Dict] = None,
            save_raw_force_filter_config: Optional[Dict] = None,
            population_size: int = 100,
            n_generations: int = 50,
            num_processes: int = 6,
            m_list=[]
    ) -> Dict:

        logger.info(f"正在处理品种 {code_id}...")

        output_dir = os.path.join(output_dir, f"optimization_{code_id}")
        os.makedirs(output_dir, exist_ok=True)

        stg_config = strategy_config.get(code_id)
        objectives = objectives_config
        backtest = backtest_config
        save_raw_force_filter_config = save_raw_force_filter_config or {}

        return run_strategy_optimization(
            code_id=code_id,
            start=start,
            end=end,
            strategy_config=stg_config,
            objectives_config=objectives,
            backtest_config=backtest,
            save_raw_force_filter_config=save_raw_force_filter_config,
            market_data_paths=market_data_paths,
            output_dir=output_dir,
            population_size=population_size,
            n_generations=n_generations,
            num_processes=num_processes,
            m_list=m_list
        )


    def run_optimization_batch(
            code_ids: List[str],
            start: datetime,
            end: datetime,
            output_dir: str,
            market_data_paths: Dict[str, str],
            strategy_config: Optional[List[Dict]] = None,
            objectives_config: Optional[List[Dict]] = None,
            backtest_config: Optional[Dict] = None,
            save_raw_force_filter_config={},
            population_size: int = 100,
            n_generations: int = 50,
            num_processes=6,
            m_list=[]
    ) -> List[Dict]:
        results = []
        logger.info(f"正在优化 {len(code_ids)} 个品种（品种串行、每品种内部 {num_processes} 进程评估）...")

        for code_id in code_ids:
            try:
                objectives_config0 = objectives_config.get(code_id)
                save_raw_force_filter_config0 = save_raw_force_filter_config.get(code_id)
                logger.info(f"正在处理品种 {code_id}...")

                result = run_optimization_for_single_code(code_id=code_id,
                                                          start=start,
                                                          end=end,
                                                          output_dir=output_dir,
                                                          market_data_paths=market_data_paths,
                                                          strategy_config=strategy_config,
                                                          objectives_config=objectives_config0,
                                                          backtest_config=backtest_config,
                                                          save_raw_force_filter_config=save_raw_force_filter_config0,
                                                          population_size=population_size,
                                                          n_generations=n_generations,
                                                          num_processes=num_processes,
                                                          m_list=m_list
                                                          )
                results.append({"code_id": code_id, "status": "success", **(result or {})})
                continue
            except Exception as e:
                logger.error(f"{code_id} 优化失败: {e}")
                traceback.print_exc()
                results.append({"code_id": code_id, "status": "failed", "error": str(e)})
                continue

        return results

if __name__ == "__main__":

    import matplotlib

    matplotlib.use('Agg')  # 注意：matplotlib.use(...) 必须在引入 plt 之前执行，否则可能无法生效。
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    import matplotlib.pyplot as plt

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
    sys.path.append(rf'D:\nick01\stg_multi_factor_nick\因子工程')
    r_dir = r'因子工程.测试文档.'

    m_list = [f"{r_dir}filter_pool", f"{r_dir}factor_pool_channel_V2_raw", f"{r_dir}exit_pool_2"]

    if 1 :  # 原始测试
        from cal_func.filter_pool_diy_all import expand_params

        _SIGNAL_FUNCTIONS = import_modules(m_list)
        EXIT_FUNC_G = _SIGNAL_FUNCTIONS.get("generate_exit_signal")
        CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
        BACKTEST_CONFIG = {
            "transaction_cost": 0.0005,  # 单边交易成本（万三）
            "ignore_new_entry": True,  # 持仓时不更新出场条件
            "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
            "rf": 0.00,
            "jz_mode": "d",  # 无风险利率
            "start": datetime(2026, 7, 1),
            "end": datetime(2026, 11, 25),

        }
        for code_id in MK_DATA_PATHS.keys():
            all_stg_str_name_list = [
                '15min+MOM_left_TSI_direct_long^70^MAMA_plus^49^2.4&is_use_filter_entry&is_use_filter_exit&&long',]
            backtest_res_dict, precomputed_data_full_all = run_strategy_single(
                code_id=code_id,
                market_data_paths=MK_DATA_PATHS,
                all_stg_str_name_list=all_stg_str_name_list,
                backtest_config=BACKTEST_CONFIG,
                m_list=m_list,
            )
            # sys.path.append(rf'D:\nick01\stg_multi_factor_nick\因子工程')
            from 因子工程.echarts_render_signal_v4 import render_strategy_group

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

            # print(f'绘制 回测结果：{all_stg_result.get('metrics')}')
            render_strategy_group(all_stg_result, "newtest", output_dir='D:/nick01/stg_multi_factor_nick/回测结果-test')
            exit()

            if 0 * 1:
                matplotlib.use('tkAgg')  # 注意：matplotlib.use(...) 必须在引入 plt 之前执行，否则可能无法生效。
                fig, axs = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
                try:
                    axs[0].plot(market_df0['close'] / market_df0['close'].iloc[0], 'b')
                    jzs = []
                    for clname in combo_name:
                        cum_curve, all_metrics = compute_backtest_metrics_with_jz(
                            market_df=market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume', clname]],
                            position_series=market_df0[clname],
                            combo_name=clname,
                            transaction_cost=0.0005,
                            rf=0.00,
                            jz_mode="d",
                            resample_rule="1MS",
                        )
                        jzs.append(rf"jz_{clname}")
                        market_df0[rf"jz_{clname}"] = cum_curve
                        axs[0].plot(cum_curve)
                    axs[0].plot(market_df0[jzs].mean(axis=1), 'r')

                    axs[1].plot(market_df0[combo_name].mean(axis=1), 'r')

                    plt.show()
                except Exception as e:
                    print(f"Error plotting close price: {e}")
                    continue

    if 1:  # 原始测试

        from cal_func.filter_pool_diy_new import expand_params, multi_filter_dict_long

        _SIGNAL_FUNCTIONS = import_modules(m_list)

        EXIT_FUNC_G = _SIGNAL_FUNCTIONS.get("generate_exit_signal")
        CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
        for code_id in MK_DATA_PATHS.keys():
            BACKTEST_CONFIG = {
                "transaction_cost": 0.0005,  # 单边交易成本（万三）
                "ignore_new_entry": True,  # 持仓时不更新出场条件
                "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
                "rf": 0.00,
                "jz_mode": "d",  # 无风险利率
                "start": datetime(2026, 7, 1),
                "end": datetime(2026, 9, 30),
                "base_time_inv": "15min"
            }
            long_filter_list = []

            all_stg_str_name_list = ['30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_SMI_J_direct_short^120^QT^180^4.0&is_false_signal&trailing_stop^40^3.5&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCHRSI_J_direct_short^180^QT_pro^342^1.8&is_false_signal&trailing_stop^100^4.0&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCH_J_direct_short^180^QT_pro^306^0.8&is_false_signal&trailing_stop^40^3.5&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_TSI_2madiff_short^200^BB^260^1.0&is_false_signal&trailing_stop^70^4.0&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_SMI_J_direct_short^180^QT^198^2.8&is_false_signal&trailing_stop^40^3.5&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCH_J_direct_short^180^QT_pro^270^1.0&is_false_signal&trailing_stop^70^4.0&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCH_J0_direct_short^120^BB_pro^84^3.0&is_false_signal&trailing_stop^40^4.0&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCH_J0_direct_short^170^BB_pro^85^3.6&is_false_signal&trailing_stop^40^4.0&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCHRSI_K_direct_short^180^QT_pro^306^1.6&is_false_signal&trailing_stop^40^3.5&short', '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8&5min+right_STOCH_J_direct_short^180^QT_pro^270^1.0&is_false_signal&trailing_stop^100^4.0&short']


            results_df, all_metrics = run_batch_single_stg_with_jz(code_id=code_id,
                                                           market_data_paths=MK_DATA_PATHS,
                                                           all_stg_str_name_list=all_stg_str_name_list,
                                                           backtest_config=BACKTEST_CONFIG,
                                                           m_list=m_list,
                                                           cpu_n=1)

            resdf = pd.DataFrame(all_metrics)


            # 1. 统一变量名并过滤基础条件

            print(resdf)
            print(results_df[2].tail())
            exit()
            # 2. 基于完整的筛选集计算中位数条件（不提前 tail 截断）
            resdf0 = resdf[(resdf['累计收益率%'] > 1) & (resdf['交易胜率%'] > 10)].copy()
            con1 = resdf0['交易次数'] >= resdf0['交易次数'].quantile(0.5)
            con2 = resdf0['累计收益率%'] >= resdf0['累计收益率%'].quantile(0.5)


            # 3. 分别切分 4 个象限的数据（避免覆盖原始 resdf0）
            df_high_freq_high_win = resdf0.loc[con1 & con2].sort_values(by='累计收益率%').tail(10)  # 胜率高、次数高
            df_high_freq_low_win = resdf0.loc[con1 & ~con2].sort_values(by='累计收益率%').tail(10)  # 胜率低、次数高
            df_low_freq_high_win = resdf0.loc[~con1 & con2].sort_values(by='累计收益率%').tail(10)  # 胜率高、次数低
            df_low_freq_low_win = resdf0.loc[~con1 & ~con2].sort_values(by='累计收益率%').tail(10)  # 胜率低、次数低

            # 4. 打印结果
            print("--- 高频高胜率 ---")
            print(df_high_freq_high_win)
            print("--- 高频低胜率 ---")
            print(df_high_freq_low_win)
            print("--- 低频高胜率 ---")
            print(df_low_freq_high_win)
            print("--- 低频低胜率 ---")
            print(df_low_freq_low_win)
            for df_res00 in [df_high_freq_high_win, df_high_freq_low_win, df_low_freq_high_win, df_low_freq_low_win]:
                if df_res00.empty:
                    continue
                decoded_params = df_res00['策略名称'].tolist()

                (combo_name, market_df0, market_jz), metrics = run_strategy_single(
                    code_id=code_id,
                    start=datetime(2026, 1, 1),
                    end=datetime(2026, 9, 30),
                    market_data_paths=MK_DATA_PATHS,
                    decoded_params=decoded_params,
                    stg_name_list_cfg=stg_name_list_cfg,
                    backtest_config=BACKTEST_CONFIG,
                    m_list=m_list,
                )
                matplotlib.use('tkAgg')  # 注意：matplotlib.use(...) 必须在引入 plt 之前执行，否则可能无法生效。
                fig, axs = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
                try:
                    axs[0].plot(market_df0['close'] / market_df0['close'].iloc[0], 'b')
                    jzs = []
                    for clname in combo_name:
                        print(BACKTEST_CONFIG)
                        cum_curve, all_metrics = compute_backtest_metrics_with_jz(
                            market_df=market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume', clname]],
                            position_series=market_df0[clname],
                            combo_name=clname,
                            transaction_cost=0.0005,
                            rf=0.00,
                            jz_mode="d",
                            resample_rule="1MS",
                        )
                        jzs.append(rf"jz_{clname}")
                        market_df0[rf"jz_{clname}"] = cum_curve
                        axs[0].plot(cum_curve)
                    axs[0].plot(market_df0[jzs].mean(axis=1), 'r')

                    axs[1].plot(market_df0[combo_name].mean(axis=1), 'r')
                    plt.show()
                except Exception as e:
                    print(f"Error plotting close price: {e}")
                    continue
            #
