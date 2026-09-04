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

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# Pymoo 多目标优化库导入
from pymoo.core.problem import Problem  # 优化问题基类
from pymoo.algorithms.moo.nsga2 import NSGA2  # NSGA-II 多目标优化算法
# from pymoo.algorithms.moo.nsga3 import NSGA3  # NSGA-II 多目标优化算法
from pymoo.optimize import minimize  # 优化执行函数
# from pymoo.operators.sampling.rnd import BinaryRandomSampling  # 二进制随机采样初始化
# from pymoo.operators.crossover.binx import BinomialCrossover  # 二项式交叉算子
# from pymoo.operators.mutation.bitflip import BitflipMutation  # 位翻转变异算子
from pymoo.core.sampling import Sampling

from pymoo.config import Config  # Pymoo 全局配置
from pymoo.termination import get_termination  # 优化终止条件

# 优化断点续传模块
from optimization_checkpoint import CheckpointCallback, load_checkpoint, find_latest_checkpoint, resume_optimization, list_available_checkpoints


# 禁用 pymoo 编译警告（提高运行速度）
Config.warnings['not_compiled'] = False
# print(sys.path)
# ==================== 预先导入所有模块到 sys.modules ====================
if True:
    def import_modules(m_lsit ):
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


    # r_dir = r'cal_func.cur.'f"{r_dir}indicators",
    r_dir = r'cal_func.'
    m_lsit = [f"{r_dir}filter_pool1", f"{r_dir}entry_pool1",  f"{r_dir}exit_pool_2"]
    _SIGNAL_FUNCTIONS = import_modules(m_lsit)
    # exit_module = sys.modules[f"{r_dir}exit_pool"]
    EXIT_FUNC_G = _SIGNAL_FUNCTIONS.get("generate_exit_signal")
    CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")

logger.info(f"已构建全局函数字典，共 {len(_SIGNAL_FUNCTIONS)} 个函数")
def parse_params_to_types(params: List[str]) -> List[Any]:
    """将字符串参数转换为正确的类型（int, float, str），用于函数调用"""
    converted = []
    for param in params:
        # if isinstance(param, str) and not param.isdigit():
        #     converted.append(param)  # 保持字符串不变
        # elif isinstance(param, str) and param.isdigit():
        #     if float( param).is_integer():
        #         converted.append(int(param))
        #     else:
        #         converted.append(float(param))

        if "." in param:
            converted.append(round(float(param),5))
        elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
            converted.append(int(param))
        else:
            converted.append(param)  # 保持字符串不变

    return converted



def parse_strategy_to_func_canshu(signal_name: str) -> Tuple[str]:
    """将字符串解析分解"""
    func_name, *func_params = signal_name.split("^")
    return func_name, *func_params

def decode_binary_vector(x: np.ndarray,config: List[Dict]) -> Dict[str, List[str]]:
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

def collect_all_signals(config: List[Dict]) -> Dict[str, List[str]]:
    """
    从配置中收集所有信号名称用于预计算（纯函数）

    Args:
        config: 策略参数配置 (STRATEGY_PARAMS_CONFIG)

    Returns:
        Dict[str, List[str]]: 包含所有信号名称的字典
    """
        # return {
        #     "filters": config[0]["items"],
        #     "signals": config[1]["items"],
        #     "exits": config[2]["items"]
        # }
    return {config0["name"] : config0 for config0 in config}

def print_search_space_stats(
        config,
        population_size,
        n_generations
) -> None:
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
if True :


    def precompute_all_signals(
            market_df: pd.DataFrame,
            signal_names: List[str],
            pool_concatenate = 'or',
            show_progress = True
    ) -> Dict[str, np.ndarray]:
        """
        快速预计算所有信号（自动从预加载模块查找函数）

        Args:
            market_df: 市场数据 DataFrame
            signal_names: 信号名称列表
            pool_type: 信号类型 ("filter", "entry", "exit")
            pool_concatenate: 组合方式 ("or", "and")
            show_progress: 是否显示进度条

        Returns:
            Dict[str, np.ndarray]: 信号名称到信号数组的映射
        """

        def get_cal_func0(func_name: str) -> Any:
            if func_name in _SIGNAL_FUNCTIONS:
                return _SIGNAL_FUNCTIONS[func_name]

            raise ValueError(
                f"函数 '{func_name}' 未找到。\n"
                f"可用函数: {', '.join(list(_SIGNAL_FUNCTIONS.keys())[:20])}..."
            )

        # 默认返回值
        if pool_concatenate == "and":
            res0 = np.array([True] * len(market_df), dtype=bool)
        elif pool_concatenate == "or":
            res0 = np.array([False] * len(market_df), dtype=bool)
        else:
            res0 = np.array([False] * len(market_df), dtype=bool)

        # 特殊处理的退出信号名称
        extra_exit_names = ["trailing_stop","trail_stop", "fixed_bars", "stop_loss", "take_profit"]
        all_pre = {}

        # 进度条
        if show_progress:
            from tqdm import tqdm
            signal_names = tqdm(signal_names, desc=f"预计算{len(signal_names)}: {pool_concatenate} 信号")

        # 主循环：自动查找并调用函数
        for name in signal_names:

            if "|" in name:
                names = name.split("|")
                name_res = []
                for name0 in names:
                    func_name = name0.split("^")[0]

                    if ("^" not in name0) or func_name in extra_exit_names or func_name.startswith("trail") :
                        res = res0
                    else:
                        func_name, *func_params = parse_strategy_to_func_canshu(name0)
                        func = get_cal_func0(func_name)  # 自动查找
                        params = parse_params_to_types(func_params)
                        res = func(market_df, *params)
                    name_res.append(res)

                # 组合结果
                if pool_concatenate == "or":
                    all_res = np.any(name_res, axis=0)
                elif pool_concatenate == "and":
                    all_res = np.all(name_res, axis=0)
                else:
                    all_res = np.any(name_res, axis=0)
                all_pre[name] = all_res
            else:
                func_name = name.split("^")[0]
                if ("^" not in name) or func_name in extra_exit_names or func_name.startswith("trail") :
                    res = res0
                else:
                    func_name, *func_params = parse_strategy_to_func_canshu(name)
                    func = get_cal_func0(func_name)  # 自动查找
                    params = parse_params_to_types(func_params)
                    res = func(market_df, *params)
                all_pre[name] = res

        return all_pre

    def precomputed_data_func(market_df_full, strategy_config,start,end):

        precomputed_data_full = {}
        for name,cfg0 in strategy_config.items():

            name00 = cfg0['name']
            combination00 = cfg0['combination']
            items00 = cfg0['items']
            precomputed_data_full[name00] = precompute_all_signals(market_df_full, items00,  combination00)

        logger.info("正在过滤到目标回测时间段...")
        period_cond = (market_df_full["datetime"] >= start) & (market_df_full["datetime"] <= end)
        market_df_full = market_df_full[period_cond].reset_index(drop=True)
        period_cond_np = period_cond.values
        precomputed_data = {k: {name: array[period_cond_np] for name, array in v.items()}
                            for k, v in precomputed_data_full.items()}
        # 【内存清理】切片完成，buffer全长版（含300天冗余）立即释放，不再滞留
        del precomputed_data_full, period_cond, period_cond_np
        return market_df_full,precomputed_data

# 信号计算统计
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
        fees_series = fees * (open_pos_con.astype(int) + close_pos_con.astype(int))*pos_series.abs()

        open_p_series = pd.Series(np.where(open_pos_con, open_series, np.nan), index=index_series).ffill()
        per_cum_jz_series = (close_series / open_p_series - 1) * pos_series

        if jz_mode :
            # 复利收益
            per_jz_nofee = close_series.pct_change(1).fillna(0) * pos_series
            per_jz_nofee[trans_pos_con1] = per_cum_jz_series

            per_jz_series = per_jz_nofee - fees_series

            jz_series = (per_jz_series + 1).cumprod()

            # plt.plot(jz_series)
        if jz_mode == 'd': #jz_mode == 'd'
            # 单利收益
            # 单利模式
            per_jz_nofee_2 = per_cum_jz_series.diff(1)
            per_jz_nofee_2[trans_pos_con1] = per_cum_jz_series
            jz_series = ((per_jz_nofee_2-fees_series).cumsum()  + 1).fillna(1)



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
            open_: np.ndarray,
            datetime_arr: np.ndarray,
            strategy_name: str,
            fees: float = 0.004,
            rf: float = 0.00,
            jz_mode: str = "d",
            time_start: pd.Timestamp | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Numpy 优化版回测指标计算

        Args:
            positions: 持仓序列（1=多头, -1=空头, 0=空仓）
            close: 收盘价序列
            open_: 开盘价序列
            datetime_arr: 时间序列（pd.Timestamp 的 numpy 数组）
            strategy_name: 策略名称标识
            fees: 单边交易成本比例
            rf: 无风险收益率
            jz_mode: 净值模式 ('f'=复利, 'd'=单利)
            time_start: 子周期起始时间（None 表示全时段）

        Returns:
            (净值曲线数组, 指标字典)
        """
        n = len(positions)
        if n == 0:
            return np.array([]), {}

        pos = positions.astype(np.float64)

        # --- 前后位移持仓，用于检测开仓/平仓 ---
        prev_position = np.empty(n, dtype=np.float64)
        prev_position[0] = 0.0
        prev_position[1:] = pos[:-1]

        next_position = np.empty(n, dtype=np.float64)
        next_position[:-1] = pos[1:]
        next_position[-1] = 0.0

        is_open_pos = (pos != prev_position) & (pos != 0)
        is_close_pos = (pos != next_position) & (pos != 0)
        is_pos_changed = pos != prev_position

        # --- 交易成本 ---
        # fee_arr = fees * (is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)) * np.abs(pos-prev_position)
        fee_arr = fees * np.abs(pos - prev_position)

        # --- 复利收益 ---
        pct_chg = np.empty(n, dtype=np.float64)
        pct_chg[0] = 0.0
        pct_chg[1:] = (close[1:] - close[:-1]) / close[:-1]
        raw_return = pct_chg * pos
        raw_return[is_open_pos] = (
                (close[is_open_pos] / open_[is_open_pos] - 1) * pos[is_open_pos]
        )
        net_return = raw_return - fee_arr

        # --- 单利收益 ---
        open_price = np.where(is_open_pos, open_, np.nan)
        open_price = pd.Series(open_price).ffill().to_numpy()
        with np.errstate(divide='ignore', invalid='ignore'):
            cum_return_no_fee = (close / open_price - 1) * pos

            open_next = np.empty(n, dtype=np.float64)
            open_next[:-1] = open_[1:]
            open_next[-1] = close[-1]
            is_close_pos0 = (pos != next_position)

            diff_chg = (open_next / open_price - 1) * pos
            cum_return_no_fee[is_close_pos0] = diff_chg [is_close_pos0]
        # --- 累计净值 ---
        if jz_mode == 'f':
            jz_arr = np.cumprod(net_return + 1)
        elif jz_mode == 'd':
            daily_raw_return = np.empty(n, dtype=np.float64)
            daily_raw_return[0] = np.nan
            daily_raw_return[1:] = cum_return_no_fee[1:] - cum_return_no_fee[:-1]
            daily_raw_return[is_pos_changed] = cum_return_no_fee[is_pos_changed]
            cumsum_input = daily_raw_return - fee_arr
            nan_mask = np.isnan(cumsum_input)
            cumsum_input = np.where(nan_mask, 0.0, cumsum_input)
            jz_arr = np.cumsum(cumsum_input) + 1
            jz_arr[nan_mask] = 1.0
        else:
            raise ValueError(f"无效的 jz_mode: {jz_mode}")
        # import matplotlib
        # # 确保使用交互式后端
        # matplotlib.use('TkAgg', force=True)
        # plt.plot(np.cumsum(daily_raw_return)+1)
        # plt.plot(np.cumsum(fee_arr)+1)
        # plt.show()

        # --- 基础指标 ---
        total_return = jz_arr[-1] - 1
        # total_days = (
        #         (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]')
        #         .astype(np.float64) / (24 * 3600)
        # )
        total_days = (datetime_arr[-1] - datetime_arr[0]) / np.timedelta64(1, 's') / (24 * 3600)

        time_diffs_s = (
            np.diff(datetime_arr).astype('timedelta64[s]').astype(np.float64)
        )
        days_per_bar = np.nanmean(time_diffs_s) / (24 * 3600)

        if total_return >= 0:
            annualized_return = (1 + total_return) ** (365 / total_days) - 1
        else:
            annualized_return = -((1 - total_return) ** (365 / total_days) - 1)

        daily_std = np.nanstd(net_return) * np.sqrt(1 / days_per_bar)
        annualized_std = daily_std * (365 ** 0.5)

        # 最大回撤（正数）
        running_max = np.maximum.accumulate(jz_arr)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (running_max - jz_arr) / running_max
        max_drawdown = 0.0 if np.all(np.isnan(drawdown)) else np.nanmax(drawdown)

        # 最大回撤持续时间（天）
        is_drawdown = jz_arr < running_max
        prev_is_drawdown = np.concatenate([[False], is_drawdown[:-1]])
        next_is_drawdown = np.concatenate([is_drawdown[1:], [False]])
        is_drawdown_start = np.where((~prev_is_drawdown) & is_drawdown)[0]
        is_drawdown_end = np.where(is_drawdown & (~next_is_drawdown))[0]
        max_drawdown_duration_days = 0.0 if len(is_drawdown_end) == 0 else np.max(is_drawdown_end - is_drawdown_start + 1) * days_per_bar


        # Sharpe / Sortino / Calmar
        sharpe = (
            (annualized_return - rf) / annualized_std
            if annualized_std != 0 else 0.0
        )
        negative_returns = net_return[net_return < 0]
        if len(negative_returns) == 0:
            sortino = 100
        else:
            year_downside_std = (
                    np.std(negative_returns) * np.sqrt(1 / days_per_bar) * (365 ** 0.5)
            )
            sortino = (
                (annualized_return - rf) / year_downside_std
                if year_downside_std != 0 else 0.0
            )
        calmar = annualized_return / max_drawdown if max_drawdown != 0 else 0.0

        # 总交易成本 & bar 胜率
        total_cost = np.sum(fee_arr)
        total_hold_bars = np.sum(pos != 0)
        bar_win_rate = (
            np.sum(net_return > 0) / total_hold_bars
            if total_hold_bars > 0 else 0.0
        )

        # --- 单笔交易统计 ---
        bar_index = np.arange(n)
        open_index_arr = np.where(is_open_pos, bar_index, np.nan)
        open_index_arr = pd.Series(open_index_arr).ffill().to_numpy()

        # 安全地处理 NaN 值：将 NaN 替换为 0（这些位置不会被用于计算）
        open_index_arr = np.nan_to_num(open_index_arr, nan=0.0).astype(np.int64)
        trade_duration = np.where(
            is_close_pos, bar_index - open_index_arr + 1, np.nan
        )
        trades_count = int(np.sum(~np.isnan(trade_duration)))

        if trades_count == 0:
            avg_hold_days = 0.0
            trade_win_rate = 0.0
            profit_factor = 0.0
        else:
            avg_hold_days = np.nansum(trade_duration) / trades_count * days_per_bar
            trade_pnl = np.where(
                is_close_pos, cum_return_no_fee - 2 * fees, np.nan
            )
            valid_mask = ~np.isnan(trade_pnl)
            is_profit = (trade_pnl > 0) & valid_mask
            is_loss = (trade_pnl <= 0) & valid_mask
            win_count = int(np.sum(is_profit))
            loss_count = int(np.sum(is_loss))
            trade_win_rate = win_count / trades_count
            avg_win = np.mean(trade_pnl[is_profit]) if win_count > 0 else 0.0
            avg_loss = np.mean(trade_pnl[is_loss]) if loss_count > 0 else 0.0
            profit_factor = -avg_win / avg_loss if avg_loss != 0 else 100

        # --- 组装结果 ---
        metrics = {
            "总收益率%": float(round(total_return * 100, 3)),
            "年化收益率%": float(round(annualized_return * 100, 3)),
            "最大回撤%": float(round(max_drawdown * 100, 3)),
            "最大回撤持续天数": float(round(max_drawdown_duration_days, 3)),
            "sharpe比率": float(round(sharpe, 3)),
            "sortino比率": float(round(sortino, 3)),
            "calmar比率": float(round(calmar, 3)),
            "年化波动率%": float(round(annualized_std * 100, 3)),
            "日波动率%": float(round(daily_std * 100, 3)),
            "均持天数": float(round(avg_hold_days, 3)),
            "交易次数": float(trades_count),
            "交易胜率%": float(round(trade_win_rate * 100, 3)),
            "盈亏比": float(round(profit_factor, 3)),
            "bar胜率%": float(round(bar_win_rate * 100, 3)),
            "总交易成本%": float(round(total_cost * 100, 3)),
        }

        if time_start is None:
            metrics = {f"total+{k}": v for k, v in metrics.items()}
            metrics = {
                **{
                    "策略名称": strategy_name,
                    "开始时间": datetime_arr[0],
                    "结束时间": datetime_arr[-1],
                },
                **metrics,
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
            direction_long=True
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
        mkdf["pos"] = mkdf["pos"].shift(1).fillna(0)
        # plt.plot(mkdf["pos"])
        # plt.show()
        if direction_long :
            mkdf["pos"] = mkdf["pos"]
        else:
            mkdf["pos"] = mkdf["pos"]*-1


        cum_curve, all_metrics = basic_metricsv3(
                positions=mkdf["pos"].to_numpy(),
                close=mkdf["close"].to_numpy(),
                open_=mkdf["open"].to_numpy(),
                datetime_arr=mkdf["datetime"].to_numpy(),
                strategy_name=combo_name,
                fees=transaction_cost,
                rf=rf,
                jz_mode=jz_mode,
                time_start=None
            )

        # plt.plot(cum_curve)
        # plt.plot(mkdf["close"]/mkdf["close"].iloc[0],color="r")
        # plt.show()
        logger.debug(rf'{all_metrics}')
        # 计算子时段指标（如果需要）
        if resample_rule:
            for time_start, sub_df in mkdf.resample(resample_rule, on='datetime', closed="left", label="left"):
                if sub_df['datetime'].max() -sub_df['datetime'].min() <pd.Timedelta(days=5):
                    continue
                _, sub_metrics = basic_metrics(
                    mkdf=sub_df,
                    strategy_name=combo_name,
                    fees=transaction_cost,
                    rf=rf,
                    jz_mode=jz_mode,
                    time_start=time_start
                )
                all_metrics.update(sub_metrics)

        return cum_curve, all_metrics


    def generate_position_series(
            market_df: pd.DataFrame,
            entry_filter_combined: List[Tuple[str, np.ndarray]],
            entry_signal_combined: List[Tuple[str, np.ndarray]],
            exit_signal_combined: List[List[Tuple[str, np.ndarray]]],

            entry_filter_vote_size: List[int],
            ignore_new_entry: bool,
            direction_long: bool,
    ) -> Tuple[str, pd.Series]:
        """
        从过滤器和信号生成持仓序列（纯函数）

        Args:
            market_df: 市场数据 DataFrame
            entry_filter_combined: 入场过滤器组合列表
            entry_signal_combined: 入场信号组合列表
            exit_signal_combined: 出场信号组合列表
            entry_filter_vote_size: 每个过滤器组需要的投票数
            ignore_new_entry: 持仓时是否忽略新的入场条件
            direction_long: 交易方向（True=做多，False=做空）

        Returns:
            Tuple[str, pd.Series]: (策略名称, 持仓序列)
        """
        # 第一步：构建入场过滤条件
        entry_filter_names = []
        entry_filter_sum = []

        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size[0])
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
        # plt.plot(market_df["close"] / market_df["close"].iloc[0])
        # plt.plot(entry_signal.astype(int), color='red')
        # plt.show()
        # 第四步：构建出场点位
        exit_signal_combined0 = exit_signal_combined[0]
        x_name1 = list(exit_signal_combined[-1])
        if exit_signal_combined0:
            x_name0, x_array = zip(*exit_signal_combined0)
            exit_signal_array = list(x_array)
        else:
            x_name0 =[]
            exit_signal_array = []

        x_names = list(x_name0) + list(x_name1 ) # 简化版本 - exit_signal_combined 只有一个元素
        exit_signal_names = ["|".join(x_names)]
        # 转换为 numpy 数组
        exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_) if exit_signal_array else np.zeros(len(market_df), dtype=np.bool_)

        if x_name1:
            exit_signal = EXIT_FUNC_G(
                market_df=market_df,
                ignore_new_entry=ignore_new_entry,
                direction_long=direction_long,
                entry_signal=entry_signal,
                exit_signal_str=x_name1,
                exit_signal_array=exit_signal_array
            )
        else:
            exit_signal = exit_signal_array

        # 第六步：生成组合名称和持仓序列
        combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[exit_signal] = 0
        position_series.loc[entry_signal] = 1
        position_series.ffill(inplace=True)

        return combo_name, position_series


    def generate_position_series2(market_df,entry_filter_combined,entry_signal_combined,exit_signal_combined,exit_trail_signal_combined,entry_filter_vote_size):
        """
        从过滤器和信号生成持仓序列（纯函数）

        Args:
            market_df: 市场数据 DataFrame
            entry_filter_combined: 入场过滤器组合列表
            entry_signal_combined: 入场信号组合列表
            exit_signal_combined: 出场信号组合列表
            entry_filter_vote_size: 每个过滤器组需要的投票数
            ignore_new_entry: 持仓时是否忽略新的入场条件
            direction_long: 交易方向（True=做多，False=做空）
        Returns:
            Tuple[str, pd.Series]: (策略名称, 持仓序列)
        """
        # 第一步：构建入场过滤条件
        entry_filter_names = []
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size[0])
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
            x_name0, x_array = zip(*exit_signal_combined)
            exit_signal_array = list(x_array)
        else:
            x_name0 =[]
            exit_signal_array = []

        x_names = list(x_name0) + list(exit_trail_signal_combined) # 简化版本 - exit_signal_combined 只有一个元素
        exit_signal_names = ["|".join(x_names)]
        # 转换为 numpy 数组
        exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_) if exit_signal_array else np.zeros(len(market_df), dtype=np.bool_)
        exit_signal_sum = [exit_signal_array]
        for exit_trail0 in exit_trail_signal_combined:
            func_name, *func_params = parse_strategy_to_func_canshu(exit_trail0)
            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找
            params = parse_params_to_types(func_params)
            market_df['entry_signal'] = entry_signal
            exit_signal = func(market_df, *params)

            exit_signal_sum.append(exit_signal)

        # if exit_trail_signal_combined:
        #     exit_signal = EXIT_FUNC_G(
        #         market_df=market_df,
        #         ignore_new_entry=1,
        #         direction_long=1,
        #         entry_signal=entry_signal,
        #         exit_signal_str=exit_trail_signal_combined,
        #         exit_signal_array=exit_signal_array
        #     )
        #     exit_signal_sum.append(exit_signal)

        exit_signal = np.any(exit_signal_sum, axis=0)


        # 第六步：生成组合名称和持仓序列
        combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[entry_signal] = 1
        position_series.loc[exit_signal] = 0
        position_series.ffill(inplace=True)

        return combo_name, position_series

    def generate_position_series3(market_df,precomputed_data,decoded_params,entry_filter_vote_size,direction = 1):
        """
        从过滤器和信号生成持仓序列（纯函数）

        Args:
            market_df: 市场数据 DataFrame
            entry_filter_combined: 入场过滤器组合列表
            entry_signal_combined: 入场信号组合列表
            exit_signal_combined: 出场信号组合列表
            entry_filter_vote_size: 每个过滤器组需要的投票数
            ignore_new_entry: 持仓时是否忽略新的入场条件
            direction_long: 交易方向（True=做多，False=做空）
        Returns:
            Tuple[str, pd.Series]: (策略名称, 持仓序列)
        """

        # 构建入场过滤器组合
        entry_filter_combined = [(name, precomputed_data["EntryFilters"][name]) for name in  decoded_params.get("EntryFilters",[])]
        # 构建入场信号组合
        entry_signal_combined = [(name, precomputed_data["EntrySignals"][name]) for name in  decoded_params.get("EntrySignals",[])]
        # 构建出场信号组合
        exit_signal_combined = [(name, precomputed_data["ExitSignals"][name]) for name in  decoded_params.get("ExitSignals",[]) if 'trail' not in name ]
        # 构建追踪出场信号组合
        exit_trail_signal_combined = [name for name in  decoded_params.get("ExitSignals",[]) if 'trail' in name ]
        exit_trail_signal_combined += [name for name in decoded_params.get("trail_ExitSignals",[])]

        # 第一步：构建入场过滤条件
        entry_filter_names = []
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= entry_filter_vote_size[0])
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
        exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_) if exit_signal_array else np.zeros(len(market_df), dtype=np.bool_)
        exit_signal_sum = [exit_signal_array]
        for exit_trail0 in exit_trail_signal_combined:
            func_name, *func_params = parse_strategy_to_func_canshu(exit_trail0)
            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找
            params = parse_params_to_types(func_params)
            market_df['entry_signal'] = np.where(entry_signal,1*direction,0)
            # print(market_df['entry_signal'].tail(500))
            exit_signal = func(market_df, *params)

            exit_signal_sum.append(exit_signal)

        exit_signal = np.any(exit_signal_sum, axis=0)


        # 第六步：生成组合名称和持仓序列
        combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}&{'|'.join(list(exit_trail_signal_combined))}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[entry_signal] = 1
        position_series.loc[exit_signal] = 0
        position_series.ffill(inplace=True)

        return combo_name, position_series

    def generate_position_series4(market_df,precomputed_data,decoded_params,entry_filter_vote_size):
        """
        从过滤器和信号生成持仓序列（纯函数）

        Args:
            market_df: 市场数据 DataFrame
            entry_filter_combined: 入场过滤器组合列表
            entry_signal_combined: 入场信号组合列表
            exit_signal_combined: 出场信号组合列表
            entry_filter_vote_size: 每个过滤器组需要的投票数
            ignore_new_entry: 持仓时是否忽略新的入场条件
            direction_long: 交易方向（True=做多，False=做空）
        Returns:
            Tuple[str, pd.Series]: (策略名称, 持仓序列)
        """

        # 构建入场过滤器组合
        entry_filter_combined = [(name, precomputed_data["EntryFilters"][name]) for name in decoded_params.get("EntryFilters", [])]

        vol_filter_combined = [(name, precomputed_data["VolFilters"][name]) for name in decoded_params["VolFilters"]]
        # 构建入场信号组合
        entry_signal_combined = [(name, precomputed_data["EntrySignals"][name]) for name in decoded_params.get("EntrySignals", [])]
        # 构建出场信号组合
        exit_signal_combined = [(name, precomputed_data["ExitSignals"][name]) for name in decoded_params.get("ExitSignals", []) if 'trail' not in name]
        # 构建追踪出场信号组合
        exit_trail_signal_combined = [name for name in decoded_params.get("ExitSignals", []) if 'trail' in name]
        exit_trail_signal_combined += [name for name in decoded_params.get("trail_ExitSignals", [])]
        # 第一步：构建入场过滤条件:trend
        entry_filter_names = []
        entry_filter_sum = []
        f_names, f_arrays = zip(*entry_filter_combined)
        entry_filter_names.append("|".join(f_names))
        entry_filter_sum.append(np.sum(f_arrays, axis=0) >= len(decoded_params["EntryFilters"]))
        entry_filter = np.all(entry_filter_sum, axis=0)

        # 第一步：构建入场过滤条件：VOL
        vol_filter_names = []
        v_filter_sum = []
        vf_names, vf_arrays = zip(*vol_filter_combined)
        vol_filter_names.append("|".join(vf_names))
        v_filter_sum.append(np.sum(vf_arrays, axis=0) >= len(decoded_params["VolFilters"]))
        vol_filter = np.all(v_filter_sum, axis=0)
        entry_filter = entry_filter & vol_filter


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
        exit_signal_array = np.any(exit_signal_array, axis=0).astype(np.bool_) if exit_signal_array else np.zeros(len(market_df), dtype=np.bool_)
        exit_signal_sum = [exit_signal_array]
        for exit_trail0 in exit_trail_signal_combined:
            func_name, *func_params = parse_strategy_to_func_canshu(exit_trail0)
            func = _SIGNAL_FUNCTIONS.get(func_name)  # 自动查找
            params = parse_params_to_types(func_params)
            market_df['entry_signal'] = entry_signal
            exit_signal = func(market_df, *params)

            exit_signal_sum.append(exit_signal)

        exit_signal = np.any(exit_signal_sum, axis=0)


        # 第六步：生成组合名称和持仓序列
        combo_name = f"{'|'.join(entry_filter_names)}&{'|'.join(vol_filter_names)}&{'|'.join(entry_signal_names)}&{'|'.join(exit_signal_names)}&{'|'.join(list(exit_trail_signal_combined))}"

        entry_signal = pd.Series(entry_signal, index=market_df.index, dtype=bool)
        exit_signal = pd.Series(exit_signal, index=market_df.index, dtype=bool)
        position_series = pd.Series(np.nan, index=market_df.index, dtype=int)

        position_series.loc[entry_signal] = 1
        position_series.loc[exit_signal] = 0
        position_series.ffill(inplace=True)

        return combo_name, position_series


    def evaluate_single_strategy(
            market_df: pd.DataFrame,
            precomputed_data: Dict[str, Dict[str, np.ndarray]],
            backtest_config: Dict,
            decoded_params: Dict[str, List[str]],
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
        market_df = market_df.copy()
        direction = 1 if backtest_config["direction_long"] else -1

        combo_name, position_series = generate_position_series3(
                                                    market_df=market_df,
                                                    precomputed_data= precomputed_data,
                                                    decoded_params=decoded_params,
                                                    entry_filter_vote_size=[len(decoded_params["EntryFilters"])],
                                                    direction = direction
                                                )

        # 使用 jz.py 的 basic_metrics 计算指标
        jz_series, metrics = compute_backtest_metrics_with_jz(
                                    market_df=market_df,
                                    position_series=position_series.values,
                                    combo_name=combo_name,
                                    transaction_cost=backtest_config["transaction_cost"],
                                    rf=backtest_config.get("rf", 0.00),
                                    jz_mode=backtest_config["jz_mode"],
                                    resample_rule=backtest_config.get("resample_rule", ""),
                                    direction_long=backtest_config["direction_long"]
                                )
        market_df['jz'] = jz_series

        return (combo_name, position_series, jz_series), metrics


# ==================== V320：评估worker基础设施（必须模块顶层，spawn pickle要求） ====================
# 【为什么放顶层】Windows spawn 模式下 Pool 序列化函数按"模块.名字"引用传递，
# 函数内定义的 local function/class 不可 pickle（V310 的 _NoOpMating 已踩过同类坑）
_EVAL_WORKER_CTX: Dict[str, Any] = {}   # 每个worker进程内的常驻数据：market_df/precomputed_data/backtest_config


def _init_eval_worker(market_df, precomputed_data, backtest_config):
    """Pool initializer：三大数据在每个worker进程内一次性复制常驻（数据只发一次）"""
    global _EVAL_WORKER_CTX
    _EVAL_WORKER_CTX = {
        "market_df": market_df,
        "precomputed_data": precomputed_data,
        "backtest_config": backtest_config,
    }


def _eval_decoded_worker(decoded):
    """评估worker：读本进程常驻数据回测单个个体，返回 (strategy_key, metrics)。
    异常不上抛（返回 None），由主进程置 F=inf —— 与V310评估失败语义一致。"""
    try:
        strategy_key = encode_strategy_to_name(decoded)
        _, metrics = evaluate_single_strategy(
            market_df=_EVAL_WORKER_CTX["market_df"],
            decoded_params=decoded,
            precomputed_data=_EVAL_WORKER_CTX["precomputed_data"],
            backtest_config=_EVAL_WORKER_CTX["backtest_config"],
        )
        return strategy_key, metrics
    except Exception as e:
        traceback.print_exc()
        logger.warning(f"[worker] 策略评估失败 {decoded}: {e}")
        return None, None




from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
class ConstrainedRepair(Repair):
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
            counts = group_bits.sum(axis=1)              # (n_cross,)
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
                continue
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

            start_idx = end_idx

        return X_mutated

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
            assert np.all(X[:, start_idx:end_idx].sum(axis=1)==k), "子代不满足k约束"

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
                    else:       # 子代 1 需要减少，子代 2 需要增加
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
            assert np.all(Q[:, :, start_idx:end_idx].sum(axis=2)==k), "子代不满足k约束"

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
            assert np.all(X_mutated[:, start_idx:end_idx].sum(axis=1)==k), "子代不满足k约束"

            start_idx = end_idx

        return X_mutated

class AdaptiveMutation(Callback):
    def __init__(self,  mut_high=0.8, mut_low=0.05, decay_duration=30,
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
        base_prob = self.mut_high -  ((self.mut_high - self.mut_low)*frac/self.decay_duration )
        base_prob = max(base_prob, 0.005)

        # 基于收敛指标数量的分级脉冲机制
        if gen %self.decay_duration == 0 :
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


# ==================== 优化层（Pymoo）====================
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
            save_raw_force_filter = {},
            eval_pool: Optional[Pool] = None,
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
            os.remove(self.save_path)
            print(f"Deleted old cache file: {self.save_path}")

        self.evaluation_cache = {}
        self.saved_keys = set()   # 【V310】已增量写盘的策略key（避免重复追加）
        self.cache_hits = 0
        self.cache_misses = 0
        self.bt_n = 0
        self.eval_pool = eval_pool   # 【V320】单品种评估并行池（None=串行，与V310行为一致）

    def _evaluate(self, X, out, *args, **kwargs):
        """
        评估一组策略（Pymoo 核心评估函数）——【V320】未命中cache的个体批量并行评估
        """
        n = X.shape[0]
        F = np.zeros((n, self.n_obj))
        G = np.zeros((n, self.n_constr))
        c_n = 0

        # ---- 阶段1：主进程解码/约束计算/cache查询（轻量，不并行） ----
        rows_of_key = {}   # strategy_key → 本代出现的所有行号
        need_eval = []     # [(strategy_key, decoded)] 未命中cache、待评估（按首次出现去重）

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
                    self.eval_pool.apply_async(_eval_decoded_worker, args=(decoded,))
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
                        _, metrics = evaluate_single_strategy(
                                            market_df=self.market_df,
                                            decoded_params=decoded,
                                            precomputed_data=self.precomputed_data,
                                            backtest_config=self.backtest_config,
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


        self.bt_n +=1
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
                                               key=lambda kv: kv[1].get('total+总收益率%', -1e9),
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
                df = df.sort_values(by='total+总收益率%', ascending=1)
                logger.success(f"当前已写入 {len(df)} 行 → {self.save_path}")
                df.to_csv(self.save_path, index=False, mode='w')
                return
            return
        if not self.evaluation_cache:
            logger.warning("cache为空，无结果可落盘")
            return
        top20 = sorted(self.evaluation_cache.values(),
                       key=lambda v: v.get('total+总收益率%', -1e9), reverse=True)[:20]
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

def calculate_adaptive_mutation_params(
    total_search_space: int,
    pop_size: int,
    n_gen: int
) -> Dict[str, float]:
    """
    基于搜索空间特征自动计算AdaptiveMutation的最优参数

    参数说明:
        total_search_space: 总搜索空间大小 (如 C(3000,2) ≈ 4.5 million)
        n_gen: 迭代代数
        pop_size: 种群大小
        strategy_config: 策略配置列表，用于计算k和n_total_bits

    返回:
        包含所有AdaptiveMutation参数的字典
    """
    # 计算搜索空间覆盖率
    total_evaluations = pop_size * n_gen
    coverage_rate = total_evaluations / total_search_space

    # 1. mut_high 和 mut_low 自适应计算（基于覆盖率）
    # 覆盖率越低，需要更高的变异概率来增强探索
    # mut_high 计算 (变异概率上限)
    if coverage_rate < 0.0001:
        mut_high = 0.8  # 大幅提高探索能力
    else:
        mut_high = 0.5  # 降低探索，专注开发
    # mut_low 计算 (变异概率下限)
    if coverage_rate < 0.0001:
        mut_low = 0.1  # 覆盖率极低时保持较高下限

    else:
        mut_low = 0.05  # 高覆盖率时降低下限

    # 2. half_life_gen 计算（半衰期：变异概率衰减到初始值一半所需代数）
    half_life_gen = int(10)
    half_life_gen = max(5, half_life_gen)  # 最小半衰期为5代

    # 3. pulse_duration 和 convergence_window
    pulse_duration = max(3, int(0.05 * n_gen))
    convergence_window = max(8, int(0.1 * n_gen))
    convergence_threshold = 0.05

    return {
        'mut_high': mut_high,
        'mut_low': mut_low,
        'half_life_gen': half_life_gen,
        'pulse_duration': pulse_duration,
        'convergence_window': convergence_window,
        'convergence_threshold': convergence_threshold,
    }



def load_market_data(
        code_id: str,
        start: datetime,
        end: datetime,
        market_data_paths: Dict[str, str],
        HISTORICAL_BUFFER_DAYS=300
) -> pd.DataFrame:
    """加载并准备市场数据（纯函数）"""
    market_path = market_data_paths.get(code_id)
    if market_path is None:
        raise ValueError(f"未找到 {code_id} 的市场数据路径")

    market_df = pd.read_csv(market_path)
    market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"]).dt.tz_localize(None)
    market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()

    buffer_start = start - pd.Timedelta(days=HISTORICAL_BUFFER_DAYS)
    market_df = market_df[(market_df["datetime"] >= buffer_start) & (market_df["datetime"] <= end)].reset_index(
        drop=True)

    return market_df


# 批量运行优化
if True:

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
            enable_checkpoint: bool = True,
            num_processes: int = 6,
            checkpoint_interval: int = 1,
            show_progress: bool = True,
    ) -> Dict:
        """
        Args:
            code_id: 品种代码
            start: 优化开始日期
            end: 优化结束日期
            strategy_config: 策略参数配置
            objectives_config: 优化目标配置
            backtest_config: 回测配置
            market_data_paths: 市场数据文件路径字典
            output_dir: 结果输出目录
            population_size: 种群大小
            n_generations: 迭代代数
            show_progress: 是否显示进度条
            enable_checkpoint: 是否启用断点续传功能
            checkpoint_interval: 检查点保存间隔（每N代保存一次）
            jz_mode: 净值计算模式 ('f'=复利, 'd'=单利)

        Returns:
            Dict: 优化结果字典
        """
        logger.info(f"开始优化 {code_id} ({start} 至 {end})，净值模式: {backtest_config.get('jz_mode')}")

        # 加载市场数据
        logger.info("正在加载市场数据...")
        market_df_full = load_market_data(code_id, start, end, market_data_paths)

        # 收集所有信号名称
        all_signals = collect_all_signals(strategy_config)

        # 预计算所有信号
        logger.info("正在预计算所有信号...")
        market_df,precomputed_data = precomputed_data_func(market_df_full, all_signals,start,end)

        # 【V320】单品种评估并行池：initializer 一次性把三大数据复制进每个worker常驻，
        # 每代未命中cache的个体分发进池并行回测（任务只传decoded，极小对象）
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
        )


        # ==================== V310：算法装配（NSGA2 + 分组均匀交叉） ====================
        # NSGA2 的交叉父代经 binary_tournament 挑选（Pareto支配 → rank → 拥挤距离，偏优秀个体），
        # 与 GroupedUniformCrossover 的"共识继承+差异互换"配合良好
        # 配置 NSGA-II
        algorithm = NSGA2(
            pop_size=population_size,
            sampling=ConstrainedBinarySampling(),  # BinaryRandomSampling(), ConstrainedBinarySampling()
            crossover=ConstrainedCrossover(prob=0.9),  # BinomialCrossover(prob=0.9), ConstrainedCrossover(prob=0.9)
            mutation=ConstrainedBitflipMutation(prob=0.1),  # BitflipMutation(prob=0.1), ConstrainedBitflipMutation(prob=0.1)
            eliminate_duplicates=False,  # True, False
        )
        # 运行优化
        logger.info(f"正在运行优化 (种群大小={population_size}, 迭代代数={n_generations})...")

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

        # 【内存释放】pickle 序列化 algorithm 前断开 problem 对大数组的引用：
        problem.precomputed_data = None
        problem.market_df = None
        problem.eval_pool = None   # 【V320】Pool不可pickle，checkpoint前断开（与market_df同因）

        # 设置最终检查点保存（仅保存最终结果，不进行中间保存）
        checkpoint_dir = None
        if enable_checkpoint:
            checkpoint_dir = os.path.join(output_dir, "checkpoints")
            os.makedirs(checkpoint_dir, exist_ok=True)
            logger.info(f"✅ 已启用最终检查点保存功能，仅保存最终结果")
        # 保存最终检查点
        if enable_checkpoint and checkpoint_dir:

            _saved_operators = None
            if hasattr(algorithm, 'mating'):
                _saved_operators = algorithm.mating
                algorithm.mating = _NoOpMating()   # 注意：必须是模块顶层类，函数内定义同样不可pickle

            final_checkpoint = CheckpointCallback(checkpoint_dir, code_id, save_interval=1)
            final_checkpoint.save_final(algorithm)

            # 恢复原算子（本次运行已结束，恢复仅为对象完整性；不写回pickle）
            if _saved_operators is not None:
                algorithm.mating = _saved_operators

        # 【V310收尾】CSV为空时兜底写入收益前20；统计仅打日志
        problem.finalize_results()
        cache_stats = problem.get_cache_stats()
        logger.info(
            f"缓存统计 - 命中: {cache_stats['hits']}, 未命中: {cache_stats['misses']}, 大小: {cache_stats['size']}")

        # 保存优化结果
        logger.info("正在保存优化结果...")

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
            save_raw_force_filter_config = save_raw_force_filter_config,
            market_data_paths=market_data_paths,
            output_dir=output_dir,
            population_size=population_size,
            n_generations=n_generations,
            num_processes=num_processes,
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
        save_raw_force_filter_config = {},
            population_size: int = 100,
            n_generations: int = 50,
            num_processes=6
    ) -> List[Dict]:
        results = []
        logger.info(f"正在优化 {len(code_ids)} 个品种（品种串行、每品种内部 {num_processes} 进程评估）...")

        for code_id in code_ids:
            try:
                objectives_config0 = objectives_config.get(code_id)
                save_raw_force_filter_config0 = save_raw_force_filter_config.get(code_id)
                print(code_id)
                print(backtest_config.get('direction_long'))
                print(objectives_config0)
                print(save_raw_force_filter_config0)
                logger.info(f"正在处理品种 {code_id}...")


                result = run_optimization_for_single_code(code_id=code_id,
                                                        start=start,
                                                        end=end,
                                                        output_dir=output_dir,
                                                        market_data_paths=market_data_paths,
                                                        strategy_config=strategy_config,
                                                        objectives_config=objectives_config0,
                                                        backtest_config=backtest_config,
                                                        save_raw_force_filter_config = save_raw_force_filter_config0,
                                                        population_size=population_size,
                                                        n_generations=n_generations,
                                                        num_processes=num_processes,
                                                        )
                results.append({"code_id": code_id, "status": "success", **(result or {})})
            except Exception as e:
                logger.error(f"{code_id} 优化失败: {e}")
                traceback.print_exc()
                results.append({"code_id": code_id, "status": "failed", "error": str(e)})

        return results


    def run_strategy_single(
            code_id: str,
            start: datetime,
            end: datetime,
            market_data_paths: Dict[str, str],
            decoded_params: List[Dict],
            stg_name_list_cfg: List[Dict],
            backtest_config: Dict,
    ):

        # 清除出场信号模块级缓存（防止不同品种间 shape 相同导致缓存污染）
        if CLEAR_EXIT_CACHE is not None:
            CLEAR_EXIT_CACHE()

        stf_part_name = list( stg_name_list_cfg.keys())
        logger.info("正在加载市场数据...")
        market_df_full = load_market_data(code_id, start, end, market_data_paths)
        all_cl_params = {}
        for single_cl_params0 in decoded_params:
            single_clcfg0 = {}
            for ix ,part_str in enumerate(single_cl_params0.split('&')):

                part_name = stf_part_name[ix]
                stg_name_list_cfg[part_name]['items'].extend( [i for i in part_str.split('|')])
                single_clcfg0[part_name] =  [i for i in part_str.split('|')]
            all_cl_params[single_cl_params0] = single_clcfg0
        stg_cfg0 = []
        for k, v in stg_name_list_cfg.items():

            v['name'] = k
            v['items'] = list(set(v['items']))
            stg_cfg0.append(v)
        all_signals = collect_all_signals(stg_cfg0)

        # 预计算所有信号
        logger.info("正在预计算所有信号...")

        market_df,precomputed_data = precomputed_data_func(market_df_full, all_signals,start,end)

        all_metrics = []
        all_stg_names = []
        all_pos_df = pd.DataFrame()
        all_jz_df = pd.DataFrame()
        processed_raw_strategies = set()
        market_df0 = market_df.copy()

        run_single_func0 = partial(evaluate_single_strategy,
                                   market_df0,
                                       precomputed_data,
                                       backtest_config, )

        for raw_strategy_key, single_cl_params0 in all_cl_params.items():

            if raw_strategy_key in processed_raw_strategies:
                print(f"{raw_strategy_key[:50]}...")
                continue

            processed_raw_strategies.add(raw_strategy_key)

            try:
                (combo_name, position_series, jz_series), metrics = run_single_func0(decoded_params=single_cl_params0)

            except Exception as e:
                print(e)
                print(traceback.format_exc())
                logger.error(f"策略回测失败：{raw_strategy_key}", exc_info=True)
                continue

            res = {**metrics}
            all_metrics.append(res)
            all_stg_names.append(combo_name)

            # ✅ 修改：使用 position_series 和 jz_series 而不是修改 market_df
            # 创建临时 DataFrame 用于合并

            if backtest_config['direction_long']:
                position_series = np.where(position_series > 0, 1, 0)
            else:
                position_series = np.where(position_series > 0, -1, 0)

            temp_pos_df = market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
            temp_pos_df[combo_name] = position_series

            temp_jz_df = market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
            temp_jz_df[combo_name] = jz_series

            if all_pos_df.empty:
                all_pos_df = temp_pos_df
            else:
                all_pos_df = pd.merge(all_pos_df, temp_pos_df[["datetime", combo_name]], on="datetime", how="left")

            if all_jz_df.empty:
                all_jz_df = temp_jz_df
            else:
                all_jz_df = pd.merge(all_jz_df, temp_jz_df[["datetime", combo_name]], on="datetime", how="left")

            # 及时清理临时数据
            del temp_pos_df, temp_jz_df

        return (all_stg_names, all_pos_df, all_jz_df), all_metrics


    def run_batch_single_stg(
            market_df: pd.DataFrame,
            precomputed_data: Dict[str, Dict[str, np.ndarray]],
            filters: List[str],
            signals: List[str],
            exits: List[str],
            backtest_config: Dict,
            select_counts: Dict[str, int],
            show_progress: bool = True,
            cpu_n=1
    ) -> Tuple[pd.DataFrame, List[Dict]]:
        """
        批量回测策略组合（直接使用预计算信号）

        Args:
            market_df: 市场数据 DataFrame
            precomputed_data: 预计算的信号数据字典 {"filters": {...}, "signals": {...}, "exits": {...}}
            filters: 可选过滤器名称列表
            signals: 可选信号名称列表
            exits: 可选退出信号名称列表
            backtest_config: 回测配置字典
            select_counts: 选择数量 {"filters": 2, "signals": 2, "exits": 2}
            show_progress: 是否显示进度条

        Returns:
            Tuple[pd.DataFrame, List[Dict]]: (结果DataFrame按收益率排序, 所有策略指标列表)
        """
        from itertools import combinations
        from math import comb

        # 计算总组合数
        n_filters = comb(len(filters), select_counts["filters"])
        n_signals = comb(len(signals), select_counts["signals"])
        n_exits = comb(len(exits), select_counts["exits"])
        total_combinations = n_filters * n_signals * n_exits

        logger.info(f"开始批量回测 - 过滤器: C({len(filters)}, {select_counts['filters']}) = {n_filters}, "
                    f"信号: C({len(signals)}, {select_counts['signals']}) = {n_signals}, "
                    f"退出: C({len(exits)}, {select_counts['exits']}) = {n_exits}, "
                    f"总组合数: {total_combinations:,}")

        all_metrics = []
        market_df0 = market_df.copy()

        # 创建进度条
        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=total_combinations, desc="批量回测进度")
        all_param_list = []
        # 生成所有可能的组合
        for filters_combo in combinations(filters, select_counts["filters"]):
            for signals_combo in combinations(signals, select_counts["signals"]):
                for exits_combo in combinations(exits, select_counts["exits"]):
                    # 解码参数
                    decoded_params = {
                        "EntryFilters": list(filters_combo),
                        "EntrySignals": list(signals_combo),
                        "ExitSignals": list(exits_combo)
                    }
                    all_param_list.append(decoded_params)
        if cpu_n == 1:
            try:
                # 评估策略
                _, metrics = evaluate_single_strategy(
                    market_df=market_df0,
                    precomputed_data=precomputed_data,
                    backtest_config=backtest_config,
                    decoded_params=decoded_params,
                )

                all_metrics.append(metrics)

                if show_progress:
                    pbar.update(1)
                    pbar.set_postfix({"收益率": f"{metrics.get('total+总收益率%', 0):.2f}%"})

            except Exception as e:
                logger.warning(f"策略回测失败: {filters_combo}&{signals_combo}&{exits_combo} - {e}")
                if show_progress:
                    pbar.update(1)
        else:

            p00 = Pool(processes=cpu_n)

            worker_func = partial(evaluate_single_strategy,
                                  market_df0,
                                  precomputed_data,
                                  backtest_config,
                                  )

            # 多进程并行计算
            for decoded_params in all_param_list:
                p00.apply_async(worker_func, args=(decoded_params,),
                                callback=lambda v: all_metrics.append(v[-1]),
                                error_callback=lambda e: logger.error(f"Error occurred: {e}", exc_info=True), )

            p00.close()
            p00.join()

        if show_progress:
            pbar.close()
        # 转换为 DataFrame 并排序
        results_df = pd.DataFrame(all_metrics)
        if not results_df.empty:
            results_df = results_df.sort_values('total+总收益率%', ascending=False).reset_index(drop=True)
            logger.info(f"批量回测完成！成功回测 {len(all_metrics)} 个策略")
            logger.info(
                f"最佳策略: {results_df.iloc[0]['策略名称']} (收益率: {results_df.iloc[0]['total+总收益率%']:.2f}%)")

        return results_df, all_metrics


    # ==================== 断点续传便捷函数 ====================

    def resume_optimization_from_checkpoint(
            checkpoint_path: str,
            additional_n_gen: int,
            code_id: str = None
    ) -> Dict:
        """
        从检查点恢复优化

        Args:
            checkpoint_path: 检查点文件路径
            additional_n_gen: 额外运行的代数
            code_id: 品种代码（可选，用于日志）

        Returns:
            优化结果字典
        """
        logger.info(f"🔄 正在从检查点恢复优化...")
        logger.info(f"检查点路径: {checkpoint_path}")
        logger.info(f"额外运行代数: {additional_n_gen}")

        try:
            # 加载检查点数据
            checkpoint_data = load_checkpoint(checkpoint_path)

            # 提取必要信息
            algorithm = checkpoint_data['algorithm']
            problem = checkpoint_data['problem']
            current_gen = checkpoint_data['n_gen']
            checkpoint_code_id = checkpoint_data.get('code_id', code_id)

            if not code_id:
                code_id = checkpoint_code_id

            logger.info(f"✅ 成功加载检查点:")
            logger.info(f"   - 品种: {checkpoint_code_id}")
            logger.info(f"   - 当前代数: {current_gen}")
            logger.info(f"   - 目标代数: {current_gen + additional_n_gen}")

            # 继续优化
            from pymoo.optimize import minimize
            from pymoo.termination import get_termination

            res = minimize(
                problem,
                algorithm,
                termination=get_termination("n_gen", current_gen + additional_n_gen),
                seed=42,
                verbose=1
            )

            logger.info(f"🎉 优化恢复完成！总代数: {algorithm.n_gen}")

            return res

        except Exception as e:
            logger.error(f"❌ 恢复优化失败: {e}")
            raise


    def list_code_checkpoints(checkpoint_dir: str, code_id: str = None):
        """
        列出可用的检查点

        Args:
            checkpoint_dir: 检查点目录
            code_id: 品种代码（可选）
        """
        checkpoints = list_available_checkpoints(checkpoint_dir, code_id)

        if not checkpoints:
            logger.info(f"📋 没有找到检查点文件")
            return

        logger.info(f"📋 找到 {len(checkpoints)} 个检查点:")
        logger.info("-" * 100)

        for i, cp in enumerate(checkpoints, 1):
            final_flag = " 🏁 FINAL" if cp.get('is_final') else ""
            logger.info(f"{i}. {cp['filename']}{final_flag}")
            logger.info(f"   代数: {cp['n_gen']}, 大小: {cp['size_mb']:.2f}MB, 修改时间: {cp['modified']}")
            logger.info(f"   路径: {cp['path']}")
            logger.info("-" * 100)


    def auto_resume_latest(code_id: str, additional_n_gen: int, base_dir: str = "."):
        """
        自动查找最新检查点并恢复优化

        Args:
            code_id: 品种代码
            additional_n_gen: 额外运行代数
            base_dir: 基础目录（用于查找检查点目录）

        Returns:
            优化结果字典
        """
        logger.info(f"🔍 正在查找 {code_id} 的最新检查点...")

        # 查找可能的检查点目录
        possible_dirs = []
        for root, dirs, files in os.walk(base_dir):
            if 'checkpoints' in dirs:
                possible_dirs.append(os.path.join(root, 'checkpoints'))

        latest_checkpoint = None
        for checkpoint_dir in possible_dirs:
            checkpoint = find_latest_checkpoint(checkpoint_dir, code_id)
            if checkpoint:
                latest_checkpoint = checkpoint
                break

        if not latest_checkpoint:
            logger.error(f"❌ 未找到 {code_id} 的检查点文件")
            raise FileNotFoundError(f"未找到 {code_id} 的检查点文件")

        logger.info(f"✅ 找到最新检查点: {latest_checkpoint}")

        return resume_optimization_from_checkpoint(
            latest_checkpoint,
            additional_n_gen,
            code_id
        )


if __name__ == "__main__":
    if 1:  # 原始测试
        matplotlib.use('Agg')  # 使用非交互式后端，避免多进程冲突

        frequency = "60min"
        MK_DATA_PATHS = {
            # "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
            # "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
            # "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
            # "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
            # "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
            # "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
            # "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
            # "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
            # "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
            "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
            "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
            # "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
            # "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
        }

        for code_id in MK_DATA_PATHS.keys():
            sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-1_s-3_e-3_jzmode-d-2026-02-01_2026-06-30-long-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-1_s-3_e-3_jzmode-d-2026-02-01_2026-06-30-short-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-1_s-3_e-3_jzmode-d-2026-02-01_2026-06-30-short-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-2_s-2_e-2_jzmode-d-2026-02-01_2026-06-30-short-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-2_s-2_e-2_jzmode-d-2026-02-01_2026-06-30-long-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-2_s-3_e-2_jzmode-d-2026-02-01_2026-06-30-long-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            # sp0 =  rf"D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-{frequency}-diy-指标+止损-v3\roll-2_s-3_e-2_jzmode-d-2026-02-01_2026-06-30-short-严格stop\optimization_{code_id}\raw_evaluation_cache.csv"
            df = pd.read_csv(sp0)
            cl_names = df['策略名称'].tolist()
            # decoded_params = [i for i in cl_names if 'trailing_stop' in i]
            # logger.info(f"\n{df[df['策略名称'].isin(decoded_params)]}")
            # decoded_params = [i.replace("trailing_stop","trailing_stop_profit").replace(i.split('^')[-1],"3")+f"^{i.split('^')[-1]}" for i in cl_names if 'trailing_stop' in i]
            decoded_params = cl_names
            # print(decoded_params)
            BACKTEST_CONFIG = {
                "transaction_cost": 0.0005,  # 单边交易成本（万三）
                "direction_long": True,  # 做多方向
                "ignore_new_entry": True,  # 持仓时不更新出场条件
                "resample_rule": "1MS",  # 重采样规则（空字符串表示不重采样）
                "rf": 0.00,
                "jz_mode": "d"  # 无风险利率
            }
            if "long" in sp0:
                BACKTEST_CONFIG['direction_long'] = True
            elif "short" in sp0:
                BACKTEST_CONFIG['direction_long'] = False

            stg_name_list_cfg= {"EntryFilters":{"select_count":1,'combination': 'and', 'items': []},
                               'EntrySignals':{"select_count":1,'combination': 'or', 'items': []},
                               'ExitSignals':{"select_count":1,'combination': 'or', 'items': []},
                               'trail_ExitSignals':{"select_count":1,'combination': 'or', 'items': []},
                                }
            (combo_name, market_df0, market_jz), metrics = run_strategy_single(
                                                                                code_id=code_id,
                                                                                start=datetime(2025, 10, 1),
                                                                                end=datetime(2026, 7, 28),
                                                                                market_data_paths=MK_DATA_PATHS,
                                                                                decoded_params=decoded_params,
                                                                                stg_name_list_cfg =stg_name_list_cfg,
                                                                                backtest_config=BACKTEST_CONFIG,
                                                                            )

            logger.info(f"策略组合: {combo_name}\n{metrics}")
            pd.DataFrame(metrics).to_csv(sp0, index=False)

            logger.info(f"\n{pd.DataFrame(metrics)}")
            # all_ms = []
            # for clname in combo_name:
            #     cum_curve, all_metrics = compute_backtest_metrics_with_jz(
            #         market_df=market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume', clname]],
            #         position_series=market_df0[clname],
            #         combo_name=clname,
            #         transaction_cost=0.0005,
            #         rf=0.00,
            #         jz_mode="d",
            #         resample_rule="1MS",
            #         direction_long=BACKTEST_CONFIG['direction_long'],
            #     )
            #     all_ms.append(all_metrics)
            #     plt.plot(cum_curve)
            #
            # print(all_metrics)
            # # print(pd.DataFrame(all_ms))
            # plt.plot(market_df0['close'] / market_df0['close'].iloc[0], 'r')
            # plt.show()
            #
            # exit()
