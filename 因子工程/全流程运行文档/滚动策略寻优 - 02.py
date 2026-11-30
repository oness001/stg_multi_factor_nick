"""
多目标优化系统 - 使用 NSGA-II 算法搜索帕累托最优策略组合

架构分层：
  Layer 1: 参数解析与编解码
  Layer 2: 信号预计算
  Layer 3: 回测评估（持仓生成 + 指标计算）
  Layer 4: Pymoo 多目标优化
  Layer 5: 主入口（单策略 / 优化 / 批量）
"""

# ==================== 导入 ====================

import sys
import os
import json
import traceback
from typing import Dict, List, Tuple, Set, Union, Any
from datetime import datetime
from multiprocessing import Pool
from functools import partial

import numpy as np
import pandas as pd
from itertools import combinations, product
from math import comb, prod
from tqdm import tqdm
from loguru import logger

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")

# pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

# Pymoo 多目标优化库导入
from pymoo.core.problem import Problem  # 优化问题基类
from pymoo.algorithms.moo.nsga2 import NSGA2  # NSGA-II 多目标优化算法
from pymoo.optimize import minimize  # 优化执行函数
from pymoo.operators.sampling.rnd import BinaryRandomSampling  # 二进制随机采样初始化
from pymoo.operators.crossover.binx import BinomialCrossover  # 二项式交叉算子
from pymoo.operators.mutation.bitflip import BitflipMutation  # 位翻转变异算子
from pymoo.config import Config  # Pymoo 全局配置
from pymoo.termination import get_termination  # 优化终止条件
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.core.callback import Callback

# 禁用 pymoo 编译警告（提高运行速度）
Config.warnings['not_compiled'] = False


sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from strategy_pool.单策略回测 import (
    load_market_data, filter_to_period, compute_subperiod_groups,
    evaluate_single_strategy, prepare_precomputed_data, get_market_data_path
)


# ==================== Layer 1: 参数解析与编解码 ====================

if True:

    def decode_binary_vector(x: np.ndarray, config: List[Dict]) -> Dict[str, List[str] | str]:
        """将二进制决策向量解码为选定的策略组件"""
        offset = 0
        result = {"StrategyName": ""}
        for group in config:
            group_items = group["items"]
            group_bits = x[offset:offset + len(group_items)]
            selected_indices = np.where(group_bits)[0]
            selected = [group_items[idx] for idx in selected_indices]
            result[group["name"]] = selected
            offset += len(group_items)
        return result


    def encode_strategy_to_name(decoded: Dict[str, List[str] | str]) -> str:
        """将解码后的策略转换为可读名称，格式: 过滤器&信号&出场"""
        filters = "|".join(sorted(decoded.get("EntryFilters", ["_"])))
        entries = "|".join(sorted(decoded.get("EntrySignals", ["_"])))
        exits = "|".join(sorted(decoded.get("ExitSignals", ["_"])))
        return f"{filters}&{entries}&{exits}"


    def collect_signals_for_precompute(config: List[Dict]) -> Dict[str, Set[str]]:
        """从配置中收集所有信号名称用于预计算"""
        return {
            "filters": set(config[0]["items"]),
            "entries": set(config[1]["items"]),
            "exits": set(config[2]["items"]),
        }


    def print_search_space_stats(config: List[Dict], population_size: int = 100, n_generations: int = 50) -> Tuple[int, float]:
        """打印搜索空间统计信息"""
        total_combinations = 1
        for group in config:
            n_items = len(group["items"])
            n_select = group["select_count"]
            n_comb = comb(n_items, n_select)
            total_combinations *= n_comb
            logger.info(f"{group['name']}: C({n_items}, {n_select}) = {n_comb}")
        total_evaluations = population_size * n_generations
        coverage = (total_evaluations / total_combinations) * 100
        logger.info(f"总搜索空间: {total_combinations:,} | 覆盖率: {coverage:.6f}%")
        return total_combinations, coverage


# ==================== Layer 2: 回测窗口生成 ====================

def generate_backtest_windows(
    start: datetime,
    end: datetime,
    mode: str = "rolling",
    roll_months: int = 3,
    step_months: int = 1,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """生成回测窗口列表

    支持两种模式：
    - "rolling"：滚动窗口，窗口大小为 roll_months 个月，每次滑动 step_months 个月。
      例如 roll_months=3, step_months=1: 2~5, 3~6, 4~7 ...
    - "full"：全量单窗口，整个 [start, end) 作为一个窗口，不滚动。

    Args:
        start: 起始时间
        end: 结束时间
        mode: 窗口模式 ("rolling" | "full")
        roll_months: 滚动回看周期月数（仅 rolling 模式生效）
        step_months: 滚动步长月数（仅 rolling 模式生效）

    Returns:
        [(window_start, window_end), ...] 窗口列表
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    if mode == "full":
        return [(start_ts, end_ts)]

    # rolling 模式
    if TIME_LIST:
        windows = [(pd.Timestamp(i), pd.Timestamp(j)) for i, j in TIME_LIST]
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

# ==================== Layer 4: Pymoo 多目标优化 ====================

class StrategyOptimizationProblem(Problem):
    """
    多目标策略优化问题（Pymoo Problem 子类）

    使用二进制决策向量选择策略组件，通过 NSGA-II 进行多目标优化。
    内置评估缓存避免重复计算。
    """

    def __init__(
        self,
        datetime_arr: np.ndarray,
        open_arr: np.ndarray,
        high_arr: np.ndarray,
        low_arr: np.ndarray,
        close_arr: np.ndarray,
        precomputed_data: Dict[str, Dict[str, np.ndarray]],
        strategy_config: List[Dict],
        backtest_config: Dict[str, Any],
        sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
        direction_long: bool,
        constraint_config: Dict[str, float],
        objectives_config: List[Dict],
        save_constraint_config: Dict[str, float],
        output_dir: str,
    ):
        n_var = sum(len(g["items"]) for g in strategy_config)
        n_obj = len(objectives_config)
        self.n_strategy_constr = len(strategy_config)
        self.n_metric_constr = len(constraint_config)
        n_constr = self.n_strategy_constr + self.n_metric_constr

        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=0, xu=1, vtype=bool)

        self.datetime_arr = datetime_arr
        self.open_arr = open_arr
        self.high_arr = high_arr
        self.low_arr = low_arr
        self.close_arr = close_arr
        self.precomputed_data = precomputed_data
        self.strategy_config = strategy_config
        self.backtest_config = backtest_config
        self.sub_groups = sub_groups
        self.direction_long = direction_long
        self.constraint_config = constraint_config
        self.objectives_config = objectives_config
        self.save_constraint_config = save_constraint_config
        self.save_path = os.path.join(output_dir, "raw_evaluation_cache.csv")

        if os.path.exists(self.save_path):
            os.remove(self.save_path)
            logger.warning(f"Deleted old cache file: {self.save_path}")

        self.evaluation_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.penalty = 1e11

    def _evaluate(self, X, out, *args, **kwargs):
        """Pymoo 核心评估函数"""
        n = X.shape[0]  # X.shape[0] 为种群大小(population_size), X.shape[1] 为决策变量的维度(n_var)
        F = np.zeros((n, self.n_obj))
        G = np.zeros((n, self.n_constr))

        for i, x in enumerate(X):
            decoded = decode_binary_vector(x, self.strategy_config)

            # # 定义硬性约束 G[i]（策略组件选择数量约束）    # 一定满足 k 个 1，所以不需要 G 硬性约束
            # for j, group in enumerate(self.strategy_config):
            #     k = group["select_count"]
            #     actual = len(decoded[group["name"]])
            #     G[i, j] = abs(actual - k)
            #
            # if np.any(G[i] > 0):
            #     F[i, :] = self.penalty
            #     continue

            strategy_name = encode_strategy_to_name(decoded)

            if strategy_name in self.evaluation_cache:
                metrics = self.evaluation_cache[strategy_name]
                self.cache_hits += 1
            else:
                try:
                    metrics = evaluate_single_strategy(
                        decoded_params=decoded,
                        datetime_arr=self.datetime_arr,
                        open_arr=self.open_arr,
                        high_arr=self.high_arr,
                        low_arr=self.low_arr,
                        close_arr=self.close_arr,
                        precomputed_data=self.precomputed_data,
                        backtest_config=self.backtest_config,
                        sub_groups=self.sub_groups,
                        direction_long=self.direction_long,
                        return_jz=False,
                    )
                except Exception as e:
                    # traceback.print_exc()  # 将异常信息打印到控制台
                    logger.warning(f"策略评估失败 {strategy_name}: {e}")
                    F[i, :] = self.penalty
                    continue
                if not metrics:
                    F[i, :] = self.penalty
                    continue
                self.evaluation_cache[strategy_name] = metrics
                self.cache_misses += 1

            # 定义指标硬性约束 G[i]（如交易次数 >= 阈值等）
            constraint_violated = False
            for c_idx, (column_name, threshold) in enumerate(self.constraint_config.items()):
                column_value = metrics.get(column_name, 0)
                if not np.isfinite(column_value):
                    constraint_violated = True
                    break
                if "回撤" in column_name:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数"
                    # 回撤类指标：值越小越好，约束为 column_value <= threshold
                    G[i, self.n_strategy_constr + c_idx] = column_value - abs(threshold)
                else:
                    # 一般指标：值需 >= threshold
                    G[i, self.n_strategy_constr + c_idx] = threshold - column_value
                if G[i, self.n_strategy_constr + c_idx] > 0:
                    constraint_violated = True
                    break

            if constraint_violated:
                F[i, :] = self.penalty
                continue

            # 定义优化目标 F[i]
            for obj_idx, obj_config in enumerate(self.objectives_config):
                column_name = obj_config['name']
                column_direction = obj_config["direction"]
                column_value = metrics.get(column_name, 0)
                if not np.isfinite(column_value):
                    F[i, :] = self.penalty
                    break
                F[i, obj_idx] = column_value * column_direction

            # 诊断1
            if np.any(np.isinf(F[i, :])) and not np.all(np.isinf(F[i, :])):
                logger.error("F存在但不全是inf！")
                exit()
            if np.any(np.isnan(F[i, :])):
                logger.error("F存在nan！")
                exit()
            if np.any(np.isnan(G[i, :])):
                logger.error("G存在nan！")
                exit()

        # 诊断2
        for obj_idx in range(self.n_obj):
            # 检查这一列是否全部是inf
            if np.all(np.isinf(F[:, obj_idx])):
                logger.warning(f"目标列 {obj_idx} 全部为inf！设置默认值")
                F[:, obj_idx] = 1.0  # 或根据目标方向设置
                exit()

        out["F"] = F
        out["G"] = G

    def _save_cache_to_csv(self):
        """将评估缓存保存到 CSV（含强制过滤条件）"""
        raw_df = pd.DataFrame(self.evaluation_cache.values())
        if raw_df.empty:
            return

        force_con = pd.Series([True] * len(raw_df), index=raw_df.index)
        for column_name, threshold in self.save_constraint_config.items():
            if column_name not in raw_df.columns:
                logger.error(rf"{column_name} not in raw_df.columns")
                continue
            if "回撤" in column_name:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数"
                force_con &= raw_df[column_name] < abs(threshold)
            else:
                force_con &= raw_df[column_name] > threshold

        raw_df = raw_df[force_con]
        raw_df.sort_values('累计收益率%', ascending=1, inplace=True)
        raw_df.to_csv(self.save_path, index=False, mode="w")
        logger.info(f"保存了 {len(raw_df)} 个raw策略到 {self.save_path}")

    def get_cache_stats(self) -> Dict[str, int]:
        """返回缓存统计信息"""
        self._save_cache_to_csv()
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "size": len(self.evaluation_cache),
        }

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

class AdaptiveMutation(Callback):
    def __init__(self, max_gen, mut_high=0.6, mut_low=0.02, half_life_gen=50,
        pulse_duration=5, convergence_window=15, convergence_threshold=0.01,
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
        self.max_gen = max_gen
        self.mut_high = mut_high
        self.mut_low = mut_low
        self.half_life_gen = half_life_gen  # 半衰期（更直观的参数）
        self.pulse_duration = pulse_duration
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold

        # 四个维度：性能(ideal_norm), 局部多样性, 全局多样性, 拥挤距离方差
        self.metrics_history = {
            'ideal_norm': [],          # ideal点的L2范数历史（性能指标）
            'local_div': [],           # 组内位方差历史
            'global_div': [],          # 全局多样性历史
            'crowding_var': []         # 拥挤距离方差历史
        }
        self.prev_ideal = None
        self.pulse_remaining = 0

    def _get_performance(self, F):
        """
        使用当前种群的目标值，计算各维度的最小值（即当前理想点）
        作为性能变化的监测指标。（无需额外计算HV）
        """
        # 每维取最小值，即为当前理想点
        return np.min(F, axis=0)  # (n_obj,)

    def _get_local_diversity(self, X, strategy_config):
        """
        计算组内平均位方差（微观多样性，反映各组的同质化程度）
        """
        group_variances = []
        start = 0
        for group in strategy_config:
            n_items = len(group["items"])
            end = start + n_items
            group_bits = X[:, start:end]  # (n_samples, n_items)
            p = np.mean(group_bits, axis=0)   # (n_items,)
            # 位方差均值
            var = np.mean(p * (1 - p))
            group_variances.append(var)
            start = end
        # 返回所有组的平均方差（或取最小值，更敏感）
        return np.mean(group_variances)

    def _get_global_diversity(self, X):
        """
        计算个体间的平均汉明距离（宏观多样性）
        使用随机采样对，避免 O(N^2) 的高额计算
        """
        n_individuals, n_var = X.shape
        if n_individuals < 2:
            return 0.0

        # 如果种群太大，随机采样配对
        n_pairs = min(200, n_individuals * (n_individuals - 1) // 2)
        if n_pairs < 200:
            # 小种群：生成所有配对索引
            i_indices, j_indices = np.triu_indices(n_individuals, k=1)
            selected_pairs = min(len(i_indices), n_pairs)
            i_indices = i_indices[:selected_pairs]
            j_indices = j_indices[:selected_pairs]
        else:
            # 大种群：随机采样配对
            i_indices = np.random.randint(0, n_individuals, n_pairs)
            j_indices = np.random.randint(0, n_individuals, n_pairs)
            # 确保不重复同一索引
            mask = i_indices != j_indices
            i_indices = i_indices[mask]
            j_indices = j_indices[mask][:n_pairs]
        # 向量化计算汉明距离
        hamming_distances = np.sum(X[i_indices] != X[j_indices], axis=1)
        avg_hamming_ratio = np.mean(hamming_distances) / n_var
        return avg_hamming_ratio

    def _get_crowding_distance_variance(self, F):
        """
        计算种群在目标空间中的拥挤距离方差
        高方差 → 解分布均匀 → 探索良好
        低方差 → 解聚集 → 可能局部最优
        """
        n_individuals, n_obj = F.shape
        if n_individuals < 2:
            return 0.0
        # 计算每对个体在目标空间中的欧氏距离
        distances = []
        for i in range(n_individuals):
            for j in range(i + 1, n_individuals):
                dist = np.linalg.norm(F[i] - F[j])
                distances.append(dist)
        if not distances:
            return 0.0
        distances = np.array(distances)
        # 计算距离的方差
        variance = np.var(distances)
        return variance

    def _check_convergence_by_trend(self, metric_history):
        """
        基于历史变化趋势判断指标是否收敛
        """
        if len(metric_history) < self.convergence_window:
            return False, np.nan

        recent_values = metric_history[-self.convergence_window:]
        recent_values = np.array(recent_values)

        # 变异系数 (Coefficient of Variation)：标准差 / 均值
        std_value = np.std(recent_values)
        mean_value = np.mean(recent_values)
        relative_change = std_value / (abs(mean_value) + 1e-10)

        # 收敛判断标准
        if mean_value < 1e-10:
            return True, 0.0
        is_converged = relative_change < self.convergence_threshold
        return is_converged, relative_change

    def _update_metrics_history(self, ideal_norm, local_div, global_div, crowding_var):
        """更新所有指标的历史记录"""
        self.metrics_history['ideal_norm'].append(ideal_norm)
        self.metrics_history['local_div'].append(local_div)
        self.metrics_history['global_div'].append(global_div)
        self.metrics_history['crowding_var'].append(crowding_var)

        # 保持历史窗口大小
        for metric_name in self.metrics_history:
            if len(self.metrics_history[metric_name]) > self.convergence_window * 2:
                # 只保留最近的历史
                self.metrics_history[metric_name].pop(0)

    def notify(self, algorithm):
        if not hasattr(algorithm.mating, 'mutation') or algorithm.mating.mutation is None:
            return

        gen = algorithm.n_gen
        pop = algorithm.pop
        if pop is None or len(pop) == 0:
            return
        X = pop.get("X")  # (n_individuals, n_var)
        F = pop.get("F")  # (n_individuals, n_obj)
        strategy_config = algorithm.problem.strategy_config

        # 基础衰减率（指数衰减，基于半衰期概念）
        frac = min(gen / self.max_gen, 1.0)
        # 根据 half_life_gen 动态计算 decay_factor
        # 公式：当 frac = half_life_gen / max_gen 时，exp(-decay_factor * frac) = 0.5
        # 推导：decay_factor = ln(2) * max_gen / half_life_gen
        effective_decay = np.log(2) * self.max_gen / self.half_life_gen
        base_prob = self.mut_low + (self.mut_high - self.mut_low) * np.exp(-effective_decay * frac)
        base_prob = max(base_prob, 0.005)

        # 多样性检测（四重指标）
        current_ideal = self._get_performance(F)
        ideal_norm = np.linalg.norm(current_ideal) if current_ideal is not None else 0.0  # 性能检测：获取当前 ideal 点的 L2 范数（作为性能指标）
        local_div = self._get_local_diversity(X, strategy_config)  # 组内位方差
        global_div = self._get_global_diversity(X)  # 个体间汉明距离比例
        crowding_var = self._get_crowding_distance_variance(F)  # 拥挤距离方差

        # 更新指标历史记录（四个维度并列）
        self._update_metrics_history(ideal_norm, local_div, global_div, crowding_var)

        # 基于历史变化趋势判断收敛
        ideal_converged, ideal_change = self._check_convergence_by_trend(
            self.metrics_history['ideal_norm'])
        local_converged, local_change = self._check_convergence_by_trend(
            self.metrics_history['local_div'])
        global_converged, global_change = self._check_convergence_by_trend(
            self.metrics_history['global_div'])
        crowding_converged, crowding_change = self._check_convergence_by_trend(
            self.metrics_history['crowding_var'])

        # 脉冲逻辑（基于历史变化趋势的判断）
        if self.pulse_remaining > 0:
            final_prob = self.mut_high
            self.pulse_remaining -= 1
        else:
            # 计算收敛的指标数量
            converged_metrics_count = sum([
                ideal_converged, local_converged,
                global_converged, crowding_converged
            ])

            # 基于收敛指标数量的分级脉冲机制
            if converged_metrics_count >= 3:
                # 3+个指标收敛 → 强脉冲
                final_prob = self.mut_high
                self.pulse_remaining = self.pulse_duration - 1
                logger.info(
                    f"[强脉冲触发] gen={gen}/{self.max_gen} | prob↑={final_prob:.4f} | "
                    f"收敛指标={converged_metrics_count}/4 | "
                    f"ideal_change={ideal_change:.4f} | local_change={local_change:.4f} | "
                    f"global_change={global_change:.4f} | crowding_change={crowding_change:.4f}"
                )
            elif converged_metrics_count >= 2:
                # 2个指标收敛 → 中脉冲
                final_prob = self.mut_high * 0.8
                self.pulse_remaining = (self.pulse_duration // 2) - 1
                logger.info(
                    f"[中脉冲触发] gen={gen}/{self.max_gen} | prob↑={final_prob:.4f} | "
                    f"收敛指标={converged_metrics_count}/4 | "
                    f"ideal_change={ideal_change:.4f} | local_change={local_change:.4f} | "
                    f"global_change={global_change:.4f} | crowding_change={crowding_change:.4f}"
                )
            elif converged_metrics_count >= 1:
                # 1个指标收敛 → 弱脉冲
                final_prob = min(self.mut_high * 0.6, base_prob * 1.5)
                logger.info(
                    f"[弱脉冲触发] gen={gen}/{self.max_gen} | prob↑={final_prob:.4f} | "
                    f"收敛指标={converged_metrics_count}/4 | "
                    f"ideal_change={ideal_change:.4f} | local_change={local_change:.4f} | "
                    f"global_change={global_change:.4f} | crowding_change={crowding_change:.4f}"
                )
            else:
                # 没有指标收敛 → 正常衰减
                final_prob = base_prob

        # 更新变异概率
        algorithm.mating.mutation.prob = final_prob

        # 定期日志（包含四个维度）
        if gen % 5 == 0:
            logger.info(
                f"[动态变异] gen={gen}/{self.max_gen} | base={base_prob:.4f} | final={final_prob:.4f} | "
                f"ideal_norm={ideal_norm:.4f} | local={local_div:.4f} | "
                f"global={global_div:.4f} | crowding_var={crowding_var:.4f} | "
                f"ideal_change={ideal_change:.4f} | local_change={local_change:.4f} | "
                f"global_change={global_change:.4f} | crowding_change={crowding_change:.4f}"
            )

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
        mut_high = 0.9  # 大幅提高探索能力
    elif coverage_rate < 0.001:
        mut_high = 0.8  # 大幅提高探索能力
    elif coverage_rate < 0.01:
        mut_high = 0.7  # 大幅提高探索能力
    elif coverage_rate < 0.05:
        mut_high = 0.6  # 标准探索能力
    elif coverage_rate < 0.10:
        mut_high = 0.5  # 中等探索能力
    else:
        mut_high = 0.4  # 降低探索，专注开发
    # mut_low 计算 (变异概率下限)
    if coverage_rate < 0.0001:
        mut_low = 0.1  # 覆盖率极低时保持较高下限
    elif coverage_rate < 0.01:
        mut_low = 0.06  # 覆盖率极低时保持较高下限
    elif coverage_rate < 0.01:
        mut_low = 0.04  # 覆盖率极低时保持较高下限
    elif coverage_rate < 0.05:
        mut_low = 0.02  # 标准下限
    else:
        mut_low = 0.01  # 高覆盖率时降低下限
    # 确保合理性约束
    mut_high = max(0.3, min(0.9, mut_high))
    mut_low = max(0.005, min(0.1, mut_low))
    mut_low = min(mut_low, mut_high * 0.3)  # 确保下限不超过上限的30%

    # 2. half_life_gen 计算（半衰期：变异概率衰减到初始值一半所需代数）
    # 覆盖率越低，需要更长的探索期，半衰期应该更长（推荐范围：max_gen 的 1/4 到 1/2）
    half_life_ratio = 0.25  # 半衰期为总代数的 25%
    half_life_gen = int(n_gen * half_life_ratio)
    half_life_gen = max(10, half_life_gen)  # 最小半衰期为10代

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

def test_adaptive_params_calculation(pop_size=None, n_gen=None, strategy_config=None):
    """测试参数计算函数，验证针对用户场景的计算结果"""

    if pop_size is None:
        pop_size = 1000
    if n_gen is None:
        n_gen = 100

    total_search_space, coverage = print_search_space_stats(strategy_config, pop_size, n_gen)
    params = calculate_adaptive_mutation_params(
        total_search_space=total_search_space,
        pop_size=pop_size,
        n_gen=n_gen
    )

    logger.info("=== 自适应参数计算结果 ===")
    logger.info(f"  mut_high: {params['mut_high']:.3f} (变异概率上限)")
    logger.info(f"  mut_low: {params['mut_low']:.3f} (变异概率下限)")
    logger.info(f"  half_life_gen: {params['half_life_gen']} (半衰期：第{params['half_life_gen']}代时变异概率降为初始值的一半)")
    logger.info(f"  pulse_duration: {params['pulse_duration']} (脉冲持续代数)")
    logger.info(f"  convergence_window: {params['convergence_window']} (收敛判断窗口大小)")
    logger.info(f"  convergence_threshold: {params['convergence_threshold']} (维度变化率容忍度)")

    return params


# ==================== Layer 5: 结果保存 ====================

def save_optimization_results(
    result,
    output_dir: str,
    strategy_config: List[Dict],
    objectives_config: List[Dict],
) -> Dict:
    """保存帕累托最优解到 JSON 和 CSV 文件"""

    json_path = os.path.join(output_dir, f"pareto_solutions.json")
    csv_path = os.path.join(output_dir, f"pareto_metrics.csv")

    if result.X is None or result.F is None:
        error_msg = "优化未找到任何满足约束条件的解。请尝试增大种群大小或调整 select_count 参数。"
        logger.error(error_msg)

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({"error": error_msg, "n_solutions": 0}, f, indent=2, ensure_ascii=False)

        pd.DataFrame({"error": [error_msg]}).to_csv(csv_path, index=False, encoding='utf-8-sig')

        return {
            "solutions": [], "json_path": json_path, "csv_path": csv_path,
            "n_solutions": 0, "error": error_msg,
        }

    # 解码所有帕累托最优解
    solutions = []
    for i, (x, f) in enumerate(zip(result.X, result.F)):
        decoded = decode_binary_vector(x, strategy_config)
        strategy_name = encode_strategy_to_name(decoded)
        solution = {
            "rank": i,
            "策略名称": strategy_name,
            "entry_filters": decoded["EntryFilters"],
            "entry_signals": decoded["EntrySignals"],
            "exit_signals": decoded["ExitSignals"],
            "objectives": {
                obj["name"]: float(f[idx] * obj["direction"])
                for idx, obj in enumerate(objectives_config)
            },
        }
        solutions.append(solution)

    # 保存 JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(solutions, f, indent=2, ensure_ascii=False)

    # 保存 CSV
    df = pd.DataFrame([
        {**s["objectives"], "策略名称": s["策略名称"]}
        for s in solutions
    ])
    df = df.drop_duplicates(subset=['策略名称'], keep='last')
    df = df.sort_values(by=f"累计收益率%")
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    logger.info(f"已保存 {len(df)} 个帕累托最优解到{csv_path}\n{df.tail()}")

    return {
        "solutions": solutions, "json_path": json_path, "csv_path": csv_path,
        "n_solutions": len(solutions),
    }


# ==================== Layer 5: 主入口函数 ====================

def run_single_optimization(
    datetime_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    precomputed_data: Dict[str, Dict[str, np.ndarray]],
    strategy_config: List[Dict],
    backtest_config: Dict[str, Any],
    sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
    direction: str,
    constraint_config: Dict[str, float],
    objectives_config: List[Dict],
    save_constraint_config: Dict[str, float],
    output_dir: str,
    population_size: int = 100,
    n_generations: int = 50
):
    """
    多目标优化入口：使用 NSGA-II 搜索帕累托最优策略组合

    NSGA-II 返回指标:
        n_gen:第几代, n_eval:累计评估策略个数, n_nds:帕累托前沿解的数量, cv_min:所有个体中最小约束违反值,
        cv_avg:所有个体中平均约束违反值, eps:算法收敛步长, indicator:优化阶段，包括 ideal（理想点）、nadir（最差点）和f（当前解）

    """

    # 创建优化问题
    logger.info(f"正在创建优化项目...")
    problem = StrategyOptimizationProblem(
        datetime_arr=datetime_arr,
        open_arr=open_arr,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        precomputed_data=precomputed_data,
        strategy_config=strategy_config,
        backtest_config=backtest_config,
        sub_groups=sub_groups,
        direction_long=True if direction == 'long' else False,
        constraint_config=constraint_config,
        objectives_config=objectives_config,
        save_constraint_config=save_constraint_config,
        output_dir=output_dir
    )

    # 配置 NSGA-II
    algorithm = NSGA2(
        pop_size=population_size,
        sampling=ConstrainedBinarySampling(),  # BinaryRandomSampling(), ConstrainedBinarySampling()
        crossover=ConstrainedCrossover(prob=0.9),  # BinomialCrossover(prob=0.9), ConstrainedCrossover(prob=0.9)
        mutation=ConstrainedBitflipMutation(prob=0.1),  # BitflipMutation(prob=0.1), ConstrainedBitflipMutation(prob=0.1)
        eliminate_duplicates=False,  # True, False
        repair=None  # ConstrainedRepair(), None  # 一定满足 k 个 1，所以不需要 repair
    )

    # 运行优化
    logger.info(f"正在运行优化 (种群大小={population_size}, 迭代代数={n_generations})...")

    # 自适应计算AdaptiveMutation参数
    total_combinations, coverage = print_search_space_stats(strategy_config, population_size, n_generations)
    adaptive_params = calculate_adaptive_mutation_params(
        total_search_space=total_combinations,
        pop_size=population_size,
        n_gen=n_generations
    )
    adaptive_params = test_adaptive_params_calculation(
        pop_size=population_size,
        n_gen=n_generations,
        strategy_config=strategy_config
    )

    res = minimize(
        problem,  # 优化问题
        algorithm,  # 优化算法
        termination=get_termination("n_gen", n_generations),  # 终止条件
        callback=AdaptiveMutation(max_gen=n_generations, **adaptive_params),  # 使用自适应计算参数
        seed=42,
        verbose=True,  # 详细日志输出
    )

    cache_stats = problem.get_cache_stats()
    logger.info(f"缓存统计 - 命中: {cache_stats['hits']}, 未命中: {cache_stats['misses']}, 大小: {cache_stats['size']}")

    # 保存结果
    logger.info("正在保存优化结果...")
    result = save_optimization_results(res, output_dir, strategy_config, objectives_config)

def run_single_all_combinations(
    datetime_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    precomputed_data: Dict[str, Dict[str, np.ndarray]],
    strategy_config: List[Dict],
    backtest_config: Dict[str, Any],
    sub_groups: List[Tuple[pd.Timestamp, np.ndarray]],
    direction: str,
    constraint_config: Dict[str, float],
    save_constraint_config: Dict[str, float],
    output_dir: str
):
    """遍历全部排列组合"""
    csv_path = os.path.join(output_dir, f"all_combinations_metrics.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)
        logger.warning(f"Deleted old cache file: {csv_path}")
    metrics_results = []

    def save_to_csv():
        """"""
        df = pd.DataFrame(metrics_results)
        file_exists = pd.io.common.file_exists(csv_path)
        df.to_csv(csv_path, index=False, mode='a', header=not file_exists)
        logger.info(f"已保存 {len(metrics_results)} 个策略结果 -> {csv_path}")

    # 遍历所有组合
    comb_size = []
    all_combs = []
    all_num_combs = []
    for config in strategy_config:
        items = config["items"]
        select_count = config["select_count"]
        comb_size.append(select_count)
        all_combs.append(combinations(items, select_count))
        all_num_combs.append(comb(len(items), select_count))

    # 内置出场规则直接保存名称，后续在 generate_position_series() 函数中特殊处理
    all_combinations = product(*all_combs)
    all_num_combinations = prod(all_num_combs)

    run_single_func = partial(
        evaluate_single_strategy,
        datetime_arr=datetime_arr,
        open_arr=open_arr,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        precomputed_data=precomputed_data,
        backtest_config=backtest_config,
        sub_groups=sub_groups,
        direction_long=True if direction == 'long' else False,
        return_jz=False,
    )

    logger.info(f"总组合个数: {all_num_combinations}")
    progress_bar = tqdm(total=all_num_combinations, leave=True)  # 创建进度条

    for combo in all_combinations:
        ef, es, ex = combo
        strategy_name = f"{'|'.join(ef)}&{'|'.join(es)}&{'|'.join(ex)}"
        single_cl_params = {"StrategyName": strategy_name, "EntryFilters": ef, "EntrySignals": es, "ExitSignals": ex}
        progress_bar.update(1)
        progress_bar.set_postfix(strategy_name=strategy_name)

        try:
            metrics = run_single_func(decoded_params=single_cl_params)
        except Exception as e:
            # traceback.print_exc()  # 将异常信息打印到控制台
            logger.error(f"策略回测失败：{strategy_name}", exc_info=True)
            continue
        if not metrics:
            continue

        constraint_violated = False
        for column_name, threshold in constraint_config.items():
            column_value = metrics.get(column_name, 0)
            if "回撤" in column_name:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数"
                violate_cond = column_value > abs(threshold)
            else:
                violate_cond = column_value < threshold
            if violate_cond:
                constraint_violated = True
                break
        for column_name, threshold in save_constraint_config.items():
            column_value = metrics.get(column_name, 0)
            if "回撤" in column_name:  # "最大回撤%", "最大回撤持续天数", "最大回撤修复天数"
                violate_cond = column_value > abs(threshold)
            else:
                violate_cond = column_value < threshold
            if violate_cond:
                constraint_violated = True
                break
        if constraint_violated:
            continue

        metrics_results.append(metrics)
        if len(metrics_results) >= 5000:
            save_to_csv()
            metrics_results.clear()

    if metrics_results:
        save_to_csv()
        metrics_results.clear()
    progress_bar.close()

    logger.info(f"已计算全部排列组合，结果保存在: {csv_path}")


def evaluate_single_code(
    code_id,
    frequency,
    start,
    end,
    buffer_days,
    backtest_windows,
    window_mode,
    signal_type,
    windows_label,
    resample_rule,
    backtest_config,
    entry_filters,
    entry_signals,
    exit_signals,
    constraint_config,
    objectives_config,
    save_constraint_config,
    input_dir,
    output_dir,
    is_optimization
):
    mode_label = "全量回测" if window_mode == "full" else "滚动回测"
    logger.info("=" * 80)
    logger.info(f"品种: {code_id} {frequency}  —  {mode_label}")
    logger.info("=" * 80)

    # --- 步骤1：加载市场数据，并切片滚动回测窗口 ---
    logger.info("加载市场数据...")
    market_path = get_market_data_path(code_id, frequency)
    market_df_full = load_market_data(
        start=start,
        end=end,
        market_path=market_path,
        buffer_days=buffer_days,
    )
    dt_arr = market_df_full["datetime"].values
    open_arr = market_df_full["open"].values
    high_arr = market_df_full["high"].values
    low_arr = market_df_full["low"].values
    close_arr = market_df_full["close"].values
    logger.info(f"✓ 品种: {code_id} {frequency}  —  已加载 {len(market_df_full)} 条市场数据")

    # 预切片市场数据
    window_periods = {}
    for window_start, window_end in backtest_windows:
        if window_mode == "full":
            window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}_full"
        else:
            window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"

        # 预切片市场数据（每个窗口只做一次 DataFrame 切片）
        window_indices = np.where(
            (dt_arr >= np.datetime64(window_start))
            & (dt_arr < np.datetime64(window_end))
        )[0]
        if len(window_indices) == 0:
            logger.info(f"  ⚠ 品种: {code_id} {frequency}  —  窗口: {window_label} 切片无数据")
            continue
        else:
            window_periods[window_label] = window_indices
            logger.debug(f"  ✓ 品种: {code_id} {frequency}  —  窗口: {window_label} 切片完成")

    _input_dir = os.path.join(input_dir, rf"{code_id}_{frequency}_{signal_type}_{windows_label}_全量滚动窗口筛选结果.csv")
    signal_df = pd.read_csv(_input_dir, low_memory=False)
    logger.info(f"✓ 品种: {code_id} {frequency}  —  已加载信号数据，地址: {_input_dir} ")

    if code_id.startswith("基差"):
        backtest_config["jz_mode"] = "b"

    for window_label, window_indices in window_periods.items():

        # 对每个窗口评估
        if window_indices is None or len(window_indices) == 0:
            continue
        _datetime_arr = dt_arr[window_indices]
        _open_arr = open_arr[window_indices]
        _high_arr = high_arr[window_indices]
        _low_arr = low_arr[window_indices]
        _close_arr = close_arr[window_indices]
        # 子周期分组切片
        sub_groups = compute_subperiod_groups(
            datetime_arr=_datetime_arr,
            resample_rule=resample_rule,
        )

        cond1 = signal_df["window_label"] == window_label

        for direction in ["long", "short"][:]:

            cond2 = signal_df["direction"] == direction
            filter_id_list = signal_df.loc[cond1 & cond2, "signal_id"].to_list()
            if len(filter_id_list) == 0:
                logger.info(f"  ✓ 品种: {code_id} {frequency}  —  {direction} {window_label} 无信号可选，跳过")
                continue

            STRATEGY_CONFIG = [
                {"name": "EntryFilters", "items": filter_id_list + entry_filters + ["no_filter"],
                 "select_count": len(entry_filters)},
                {"name": "EntrySignals", "items": [] + entry_signals, "select_count": len(entry_signals)},
                {"name": "ExitSignals", "items": [] + exit_signals, "select_count": len(exit_signals)},
            ]
            # ['trailing_stop^34^2.5', 'trailing_stop^34^2.0', 'trailing_stop^34^3.0', 'trailing_stop^34^3.5',
            # 'trailing_stop^34^4.0', 'trailing_stop^84^3.5', 'trailing_stop^84^4.0', 'trailing_stop^84^2.5',
            # 'trailing_stop^84^2.0', 'trailing_stop^84^3.0',]

            # 信号去重 & 预计算
            signals_to_compute = collect_signals_for_precompute(STRATEGY_CONFIG)
            precomputed_full = prepare_precomputed_data(
                market_df_full=market_df_full,
                signals_to_compute=signals_to_compute,
                show_progress=False,
            )
            # 信号切片
            precomputed_data = filter_to_period(precomputed_full, window_indices)

            for s1, s2, s3 in [(2, 0, 0), ]:

                logger.info(f"  ✓ 品种: {code_id} {frequency}  —  {window_label} {direction} ({s1}, {s2}, {s3}) 开始计算")

                STRATEGY_CONFIG[0]["select_count"] = STRATEGY_CONFIG[0]["select_count"] + s1
                STRATEGY_CONFIG[1]["select_count"] = STRATEGY_CONFIG[1]["select_count"] + s2
                STRATEGY_CONFIG[2]["select_count"] = STRATEGY_CONFIG[2]["select_count"] + s3
                count_s1 = len(STRATEGY_CONFIG[0]["items"])
                count_s2 = len(STRATEGY_CONFIG[1]["items"])
                count_s3 = len(STRATEGY_CONFIG[2]["items"])
                if count_s1 < s1 or count_s2 < s2 or count_s3 < s3:
                    logger.warning(f"  ✓ 品种: {code_id} {frequency}  —  {direction} {window_label} ({s1}, {s2}, {s3}) 信号个数为 ({count_s1}, {count_s2}, {count_s3})，信号太少，跳过")
                    continue
                else:
                    logger.info(f"  ✓ 品种: {code_id} {frequency}  —  {direction} {window_label} ({s1}, {s2}, {s3}) 信号个数为 ({count_s1}, {count_s2}, {count_s3})")

                key = "".join([str(s1), str(s2), str(s3)])  # 输出目录

                if is_optimization:
                    _output_dir = os.path.join(output_dir, rf"{window_label}_{direction}_{key}\optimization_{code_id}")
                    os.makedirs(_output_dir, exist_ok=True)

                    run_single_optimization(
                        datetime_arr=_datetime_arr,
                        open_arr=_open_arr,
                        high_arr=_high_arr,
                        low_arr=_low_arr,
                        close_arr=_close_arr,
                        precomputed_data=precomputed_data,
                        strategy_config=STRATEGY_CONFIG,
                        backtest_config=backtest_config,
                        sub_groups=sub_groups,
                        direction=direction,
                        constraint_config=constraint_config,
                        objectives_config=objectives_config,
                        save_constraint_config=save_constraint_config,
                        output_dir=_output_dir,
                        population_size=2000,
                        n_generations=150
                    )
                else:
                    _output_dir = os.path.join(output_dir, rf"{window_label}_{direction}_{key}\all_combinations_{code_id}")
                    os.makedirs(_output_dir, exist_ok=True)

                    run_single_all_combinations(
                        datetime_arr=_datetime_arr,
                        open_arr=_open_arr,
                        high_arr=_high_arr,
                        low_arr=_low_arr,
                        close_arr=_close_arr,
                        precomputed_data=precomputed_data,
                        strategy_config=STRATEGY_CONFIG,
                        backtest_config=backtest_config,
                        sub_groups=sub_groups,
                        direction=direction,
                        constraint_config=constraint_config,
                        save_constraint_config=save_constraint_config,
                        output_dir=_output_dir
                    )

if __name__ == "__main__":

    # =====================================================================
    # 全局配置
    # =====================================================================

    # 多进程配置
    USE_MULTIPROCESSING = True  # 是否启用多进程加速（信号数量较多时建议开启）
    MP_NUM_WORKERS = 14  # 多进程工作进程数
    # 是否启用策略寻优（否则遍历全部排列组合）
    IS_OPTIMIZATION = True  # True, False

    # 品种
    CODE_IDS = ["GCmain", "SImain", "CLmain", "HGmain",
                "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                "HSImain", "HTImain", "ESmain", "NQmain",
                "基差_GCmain", "基差_SImain", "基差_CLmain", "基差_HGmain",][:-4][:1]
    # 频率
    FREQUENCYS = ["15min"]

    # 信号类型
    SIGNAL_TYPE = "filters"
    # 通配入场过滤配置
    ENTRY_FILTERS = []
    # 通配入场配置
    ENTRY_SIGNALS = ["is_true_signal"]
    # 通配出场配置
    EXIT_SIGNALS = ["is_true_signal"]

    # 回测时间范围
    TEST_START = datetime(2025, 7, 1)
    TEST_END = datetime(2026, 8, 7)
    BUFFER_DAYS = 40
    # 回测窗口模式配置
    WINDOW_MODE = "rolling"  # 可选值: "rolling" (滚动窗口) | "full" (全量单窗口)

    # 回测配置
    BACKTEST_CONFIG = {
        "ignore_new_entry": True,  # 持仓时是否不更新出场条件
        "fees": 0.0005,            # 交易成本
        "rf": 0.00,                # 无风险利率
        "jz_mode": "d",
    }
    # 重采样规则，推荐 "1MS" （空字符串表示不重采样）
    RESAMPLE_RULE = ""

    for FREQUENCY in FREQUENCYS:

        if FREQUENCY == "15min":
            ROLL_MONTHS = 3  # 每次滚动的回看周期（月数），仅 rolling 模式生效
            STEP_MONTHS = 1  # 每次滚动的步长（月数），仅 rolling 模式生效
            TIME_LIST = [
                # ("2025-09-30 22:00:00", "2025-12-31 22:00:00"),
                # ("2025-10-31 22:00:00", "2026-01-31 22:00:00"),
                # ("2025-11-30 22:00:00", "2026-02-28 22:00:00"),
                ("2025-12-31 22:00:00", "2026-03-31 22:00:00"),
                # ("2026-01-31 22:00:00", "2026-04-30 22:00:00"),
                ("2026-02-28 22:00:00", "2026-05-31 22:00:00"),
                # ("2026-03-31 22:00:00", "2026-06-30 22:00:00"),
                ("2026-04-30 22:00:00", "2026-07-31 22:00:00"),
                # ("2026-05-31 22:00:00", "2026-08-31 22:00:00"),
            ]
            freq = 4
        elif FREQUENCY == "30min":
            ROLL_MONTHS = 4  # 每次滚动的回看周期（月数），仅 rolling 模式生效
            STEP_MONTHS = 1  # 每次滚动的步长（月数），仅 rolling 模式生效
            TIME_LIST = [
                # ("2025-08-31 22:00:00", "2025-12-31 22:00:00"),
                # ("2025-09-30 22:00:00", "2026-01-31 22:00:00"),
                # ("2025-10-31 22:00:00", "2026-02-28 22:00:00"),
                ("2025-11-30 22:00:00", "2026-03-31 22:00:00"),
                # ("2025-12-31 22:00:00", "2026-04-30 22:00:00"),
                ("2026-01-31 22:00:00", "2026-05-31 22:00:00"),
                # ("2026-02-28 22:00:00", "2026-06-30 22:00:00"),
                ("2026-03-31 22:00:00", "2026-07-31 22:00:00"),
                # ("2026-04-30 22:00:00", "2026-08-31 22:00:00"),
            ]
            freq = 2
        elif FREQUENCY == "60min":
            ROLL_MONTHS = 6  # 每次滚动的回看周期（月数），仅 rolling 模式生效
            STEP_MONTHS = 1  # 每次滚动的步长（月数），仅 rolling 模式生效
            TIME_LIST = [
                # ("2025-06-30 22:00:00", "2025-12-31 22:00:00"),
                # ("2025-07-31 22:00:00", "2026-01-31 22:00:00"),
                # ("2025-08-31 22:00:00", "2026-02-28 22:00:00"),
                ("2025-09-30 22:00:00", "2026-03-31 22:00:00"),
                # ("2025-10-31 22:00:00", "2026-04-30 22:00:00"),
                ("2025-11-30 22:00:00", "2026-05-31 22:00:00"),
                # ("2025-12-31 22:00:00", "2026-06-30 22:00:00"),
                ("2026-01-31 22:00:00", "2026-07-31 22:00:00"),
                # ("2026-02-28 22:00:00", "2026-08-31 22:00:00"),
            ]
            freq = 1
        else:
            raise ValueError(f"Invalid frequency: {FREQUENCY}")
        bars = ROLL_MONTHS * freq
        trade_times = bars * 1.5
        drawdown_days = trade_times ** 0.75 * 30 / freq
        # 硬性约束条件
        CONSTRAINT_CONFIG = {
            "交易次数": trade_times, "累计收益率%": 0, "最大回撤%": 20, "最大回撤修复天数": drawdown_days, }  # , "sharpe比率": 1, "calmar比率": 1

        # 优化目标
        OBJECTIVES_CONFIG = [
            {'name': '累计收益率%', 'direction': -1},
            {'name': 'sharpe比率', 'direction': -1},
            {'name': 'calmar比率', 'direction': -1},
            # {'name': '最大回撤%', 'direction': 1},
            {'name': '最大回撤修复天数', 'direction': 1},
            # {'name': '交易胜率%', 'direction': -1},
            # {'name': '交易次数', 'direction': -1},
            # {'name': '2026-01-01+累计收益率%', 'direction': -1},
            # {'name': '2026-02-01+累计收益率%', 'direction': -1},
            # {'name': '2026-03-01+累计收益率%', 'direction': -1},
            # {'name': '2026-04-01+累计收益率%', 'direction': -1},
            # {'name': '2026-05-01+累计收益率%', 'direction': -1},
            # {'name': '2026-06-01+累计收益率%', 'direction': -1},
            # {'name': '2026-01-01+最大回撤%', 'direction': 1},
            # {'name': '2026-03-01+最大回撤%', 'direction': 1},

        ]
        # 每次优化用于保存的强制过滤
        SAVE_CONSTRAINT_CONFIG = {
            # "累计收益率%": 50,
            # "交易胜率%": 55,
            # "交易次数": 20
        }

        # 输入目录和输出目录
        if WINDOW_MODE == "full":
            WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_full"
        else:
            WINDOWS_LABEL = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{ROLL_MONTHS}_{STEP_MONTHS}"
        # INPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\results\{FREQUENCY}\{SIGNAL_TYPE}_results\{WINDOWS_LABEL}_V2"
        # OUTPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\results\{FREQUENCY}\optimization_results\{WINDOWS_LABEL}"
        INPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\results\{FREQUENCY}\{SIGNAL_TYPE}_results\{WINDOWS_LABEL}_factor"
        OUTPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\results\{FREQUENCY}\optimization_results\{WINDOWS_LABEL}_factor"


        """主程序入口：信号评估 + 筛选（支持全量/滚动模式）"""
        # 生成回测窗口
        backtest_windows = generate_backtest_windows(
            TEST_START, TEST_END, WINDOW_MODE, ROLL_MONTHS, STEP_MONTHS
        )
        if WINDOW_MODE == "full":
            logger.info(f"回测模式: 全量回测，1 个窗口 [{TEST_START:%Y-%m-%d %H:%M:%S} ~ {TEST_END:%Y-%m-%d %H:%M:%S})")
        else:
            logger.info(
                f"回测模式: 滚动回测，共 {len(backtest_windows)} 个窗口"
                f"（每 {STEP_MONTHS} 个月滚动一次，每次回看 {ROLL_MONTHS} 个月）："
            )
            for i, (ws, we) in enumerate(backtest_windows):
                logger.info(f"  窗口 {i}: {ws:%Y-%m-%d %H:%M:%S} ~ {we:%Y-%m-%d %H:%M:%S}")

        worker_func = partial(
            evaluate_single_code,
            frequency=FREQUENCY,
            start=TEST_START,
            end=TEST_END,
            buffer_days=BUFFER_DAYS,
            backtest_windows=backtest_windows,
            window_mode=WINDOW_MODE,
            signal_type=SIGNAL_TYPE,
            windows_label=WINDOWS_LABEL,
            resample_rule=RESAMPLE_RULE,
            backtest_config=BACKTEST_CONFIG,
            entry_filters=ENTRY_FILTERS,
            entry_signals=ENTRY_SIGNALS,
            exit_signals=EXIT_SIGNALS,
            constraint_config=CONSTRAINT_CONFIG,
            objectives_config=OBJECTIVES_CONFIG,
            save_constraint_config=SAVE_CONSTRAINT_CONFIG,
            input_dir=INPUT_DIR,
            output_dir=OUTPUT_DIR,
            is_optimization=IS_OPTIMIZATION
        )

        if USE_MULTIPROCESSING:
            pool = Pool(processes=MP_NUM_WORKERS)
            for i_code, code_id in enumerate(CODE_IDS):
                pool.apply_async(worker_func, args=(code_id, ), error_callback=lambda e: logger.error(f"Error occurred: {e}"), )
            pool.close()
            pool.join()
        else:
            # 单进程评估
            for i_code, code_id in enumerate(CODE_IDS):
                worker_func(code_id)



