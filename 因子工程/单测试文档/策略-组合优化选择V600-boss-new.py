import pandas as pd
import numpy as np
import json
import os
import sys
from typing import Dict, List, Tuple
from datetime import datetime
from loguru import logger
import traceback

# ==================== Matplotlib配置 ====================
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

from 优化回测_V700 import basic_metricsv3, run_batch_single_stg_with_jz  # 【2026-12-15】引擎升级 V700, V600 保留作回退
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.optimize import minimize
from pymoo.operators.crossover.binx import BinomialCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair

from pymoo.config import Config
from pymoo.termination import get_termination
from multiprocessing import Pool

# 禁用 pymoo 编译警告
Config.warnings['not_compiled'] = False

# 配置 loguru 日志系统
logger.remove()
logger.add(sys.stderr, level="INFO")

if True:
    # ==================== 自定义采样器 ====================

    class FixedSizeBinarySampling(Sampling):
        """
        固定大小的二进制采样器
        确保每个个体恰好有n_select个元素为1
        """

        def __init__(self, n_select=10):
            super().__init__()
            self.n_select = n_select

        def _do(self, problem, n_samples, **kwargs):
            # 获取变量维度
            n_var = problem.n_var

            # 确保n_select不超过n_var
            n_select = min(self.n_select, n_var)

            # 初始化种群矩阵（整数类型）
            X = np.zeros((n_samples, n_var), dtype=int)

            for i in range(n_samples):
                # 随机选择n_select个位置设置为1
                selected_indices = np.random.choice(n_var, n_select, replace=False)
                X[i, selected_indices] = 1

            return X


    class StrategyPortfolioProblem(Problem):
        """
        策略组合优化问题

        从N个策略中选择X个策略的组合，根据配置优化组合的各项指标
        """

        def __init__(
                self,
                jz_data_dict: Dict[str, pd.Series],  # {策略名称: 净值序列}
                backtest_config: Dict,
                objectives_config: List[Dict],
                n_select: int = 10,
                pos_data_dict: Dict[str, pd.Series] = None,  # {策略名称: 持仓序列}
                mk_data_dict: Dict[str, pd.Series] = None,
                metrics_data_dict: Dict[str, Dict] = None,  # {策略名称: 指标字典}
                save_dir_path: str = None,
                eval_pool=None,
                second_opt_config={"func_name": "second_opt_qt_updn",
                                   "opt_lable": "second_opt_qt_updn",
                                   "N1": 150,
                                   "param_grid": [[0.1, 0.2]],
                                   "fees_new": 0.0005,
                                   "fees_raw": 0.0005,
                                   }

        ):

            self.jz_data_dict = jz_data_dict
            self.mk_data_dict = mk_data_dict
            self.backtest_config = backtest_config
            self.objectives_config = objectives_config
            self.n_select = n_select
            self.n_strategies = len(jz_data_dict)
            self.strategy_names = list(jz_data_dict.keys())
            self.pos_data_dict = pos_data_dict or {}
            self.metrics_data_dict = metrics_data_dict or {}
            self.total_return_val = 0.1
            self.save_raw_path = os.path.join(save_dir_path, "raw_results.csv")
            self.eval_pool = eval_pool  # 【修复2026-08-31】原硬编码 None：run_portfolio_optimization 传入的池被丢弃，并行从未生效
            self.evaluation_cache = {}  # 【V320】单品种评估并行池（None=串行，与V310行为一致）
            self.cache_misses = 0
            self.cache_hits = 0
            self.n_gen = 0
            self.second_opt_config = second_opt_config
            # 决策变量：每个策略是否被选中（二进制）
            n_var = self.n_strategies
            n_obj = len(objectives_config)  # 根据配置动态确定目标数量
            n_constr = 1  # 1个约束：选择数量约束
            xl = np.zeros(n_var)
            xu = np.ones(n_var)

            super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu)

            logger.info(f"优化问题初始化: {n_var}个候选策略，选择{n_select}个，{n_obj}个优化目标")
            logger.info(f"优化目标配置:")
            for i, obj in enumerate(objectives_config):
                direction_str = "最大化" if obj['direction'] < 0 else "最小化"
                logger.info(f"  目标{i + 1}: {obj['name']} ({direction_str}, 权重={obj.get('weight', 1.0)})")

        def _evaluate(self, X, out, *args, **kwargs):
            """评估目标函数 - 支持缓存与多进程并行计算"""
            n_samples = X.shape[0]
            n_obj = len(self.objectives_config)
            F = np.zeros((n_samples, n_obj))
            G = np.zeros((n_samples, 1))

            result_all = []
            direction_map = {"max": -1, "min": 1}
            self.n_gen += 1

            # ---- 阶段1：解码、约束检查与缓存查找 ----
            rows_of_key = {}  # strategy_key -> 行号列表
            need_eval = []  # [(strategy_key, selected_indices, selected_jz_series, selected_pos_series)]

            for i in range(n_samples):
                x = X[i, :]
                selected_indices = np.where(x > 0.5)[0]

                # 约束计算：选择数量必须严格等于 n_select
                G[i, 0] = abs(len(selected_indices) - self.n_select)

                # 约束不满足，直接设为无穷大/惩罚值，跳过后续处理
                if G[i, 0] > 0 or len(selected_indices) < 2:
                    penalty_value = 999.0
                    F[i, :] = [penalty_value if obj.get('direction', 1) > 0 else -penalty_value
                               for obj in self.objectives_config]
                    continue

                # 生成策略唯一键 (使用排序后的索引组合作为 Key)
                strategy_key = tuple(sorted(selected_indices.tolist()))
                rows_of_key.setdefault(strategy_key, []).append(i)

                # 从缓存查找（同代重复 key 仅首个提取去评估）
                first_seen = len(rows_of_key[strategy_key]) == 1
                if strategy_key in self.evaluation_cache or not first_seen:
                    self.cache_hits += 1
                else:
                    # 提取该策略组合所需的数据对象
                    selected_metrics_data_dict = {self.strategy_names[idx]: self.metrics_data_dict[self.strategy_names[idx]] for idx in selected_indices}
                    selected_jz_series = { self.strategy_names[idx]: self.jz_data_dict[self.strategy_names[idx]] for idx in selected_indices}
                    selected_pos_series = ({self.strategy_names[idx]: self.pos_data_dict[self.strategy_names[idx]] for idx in selected_indices}
                                           if self.pos_data_dict else None)
                    need_eval.append((strategy_key, selected_jz_series, selected_pos_series, selected_metrics_data_dict))

            # ---- 阶段2：未命中 Cache 的个体批量评估（并行池 或 串行） ----
            metrics_by_key = {}
            if need_eval:
                if getattr(self, 'eval_pool', None) is not None:
                    async_results = [self.eval_pool.apply_async(_eval_portfolio_worker, args=(jz_s, pos_s, metrics_dict, self.second_opt_config))
                                     for strategy_key, jz_s, pos_s, metrics_dict in need_eval]

                    for need_ret, ar in zip(need_eval, async_results):
                        strategy_key = need_ret[0]
                        try:
                            ret_key, portfolio_metrics = ar.get()
                        except Exception as e:
                            logger.error(f"组合评估 worker 异常 {strategy_key}: {e}")
                            metrics_by_key[strategy_key] = None
                            continue

                        if not portfolio_metrics:  # None 或空字典（评估失败时返回{}）均视为失败
                            metrics_by_key[strategy_key] = None
                            continue

                        self.evaluation_cache[strategy_key] = portfolio_metrics
                        self.cache_misses += 1
                        metrics_by_key[strategy_key] = portfolio_metrics

                        if portfolio_metrics.get('total_return', 0) > self.total_return_val:
                            result_all.append(portfolio_metrics)
                else:
                    # 【串行模式】
                    for strategy_key, jz_s, pos_s, metrics_dict in need_eval:
                        try:

                            portfolio_metrics = compute_portfolio_metrics_from_jz(
                                jz_s,
                                pos_s,
                                self.mk_data_dict,
                                self.backtest_config,
                                metrics_dict,
                                is_plot=False,
                                second_opt_config=self.second_opt_config,  # 【修复】串行模式与并行 worker 保持同一二次优化配置，原先落回默认配置导致口径不一致
                            )
                            if not portfolio_metrics:  # 空字典视为失败
                                portfolio_metrics = None
                            self.evaluation_cache[strategy_key] = portfolio_metrics
                            self.cache_misses += 1
                            metrics_by_key[strategy_key] = portfolio_metrics

                            if portfolio_metrics.get('total_return', 0) > self.total_return_val:
                                result_all.append(portfolio_metrics)

                        except Exception as e:
                            errstr = traceback.format_exc()
                            logger.warning(f"组合评估失败 {strategy_key}: {e}\n{errstr}")
                            metrics_by_key[strategy_key] = None

            # ---- 阶段3：回填 F 矩阵 ----
            for strategy_key, rows in rows_of_key.items():
                metrics = self.evaluation_cache.get(strategy_key)
                if metrics is None:
                    metrics = metrics_by_key.get(strategy_key)

                # 评估失败则填充惩罚值
                if metrics is None:
                    penalty_value = 999.0
                    for i in rows:
                        F[i, :] = [penalty_value if obj.get('direction', 1) > 0 else -penalty_value
                                   for obj in self.objectives_config]
                    continue

                # 正常填入指标
                for obj_idx, obj_config in enumerate(self.objectives_config):
                    metric_name = obj_config['name']
                    weight = obj_config.get('weight', 1.0)

                    # 获取方向配置（适配 'direction' 或 'optimize' 参数名）
                    if 'direction' in obj_config:
                        direction = obj_config['direction']
                    elif 'optimize' in obj_config:
                        direction = direction_map[obj_config['optimize']]
                    else:
                        direction = 1

                    value = metrics.get(metric_name, None)
                    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
                        # 指标缺失/NaN 时填充惩罚值后继续，避免中断整代评估
                        logger.warning(f"目标指标缺失/NaN，已填惩罚值: {metric_name}")
                        value = 999.0 if obj_config.get('direction', 1) > 0 else -999.0
                    for i in rows:
                        F[i, obj_idx] = value * direction * weight

            # 保存计算成功的原始指标
            if result_all:
                res_df_all = pd.DataFrame(result_all)
                res_df_all.to_csv(self.save_raw_path, index=False, mode='a', header=not os.path.exists(self.save_raw_path))
                if self.n_gen % 20 == 0:
                    logger.info(f"保存了 {len(result_all)} 行原始指标数据{self.save_raw_path}")

            out["F"] = np.nan_to_num(F, nan=999.0)
            out["G"] = np.nan_to_num(G, nan=999.0)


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
                # end_idx = start_idx + n_items
                # assert np.all(X[:, start_idx:end_idx].sum(axis=1)==k), "子代不满足k约束"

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
                                # raise ValueError("请检查边界情况")
                                # 降级防御：候选位不足时，直接调用分组修复
                                sub_pair = repair_group_constraints(
                                    np.stack([bits0, bits1]),
                                    [{"items": range(n_items), "select_count": k, }],
                                )
                                bits0, bits1 = sub_pair[0], sub_pair[1]
                            else:
                                to_swap = np.random.choice(swap_candidates, d0, replace=False)
                                bits0[to_swap] = True
                                bits1[to_swap] = False
                        else:  # 子代 1 需要减少，子代 2 需要增加
                            swap_candidates = np.where(bits0 & (~bits1))[0]
                            if len(swap_candidates) < abs(d0):
                                # raise ValueError("请检查边界情况")
                                # 降级防御：候选位不足时，直接调用分组修复
                                sub_pair = repair_group_constraints(
                                    np.stack([bits0, bits1]),
                                    [{"items": range(n_items), "select_count": k, }],
                                )
                                bits0, bits1 = sub_pair[0], sub_pair[1]
                            else:
                                to_swap = np.random.choice(swap_candidates, -d0, replace=False)
                                bits0[to_swap] = False
                                bits1[to_swap] = True

                        # 将修复后的基因写回 C 中
                        C[0, a, :] = bits0
                        C[1, a, :] = bits1

                # 将修复后的基因写回 Q 中
                Q[:, cross_indices, start_idx:end_idx] = C[:, :, :]

                # 验证k约束
                # assert np.all(Q[:, :, start_idx:end_idx].sum(axis=2)==k), "子代不满足k约束"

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
            X: 待变异的个体，shape = (population_size, n_var)
            返回: 变异后的个体
            """
            # 获取维度信息
            population_size, n_var = X.shape
            # 获取策略配置
            strategy_config = problem.strategy_config

            # 复制一份，避免修改原始数据
            # X_mutated = X.copy()
            # 在变异入口处增加自动修复防御，不再抛出 ValueError
            X_mutated = repair_group_constraints(X, strategy_config)

            start_idx = 0
            for group in strategy_config:
                n_items = len(group["items"])
                k = group["select_count"]
                end_idx = start_idx + n_items

                # 提取该组的基因片段
                group_bits = X_mutated[:, start_idx:end_idx]  # (population_size, n_items)
                # 计算每个个体在该组的选择数量
                # counts = group_bits.sum(axis=1)  # (population_size, )
                # 确保所有个体的选择数量为k（理论上所有个体都满足）
                # if not np.all(counts == k):
                #     # eliminate_duplicates=True 会去重并随机生成的新个体直到种群数量恢复到预设值，导致种群中出现非法个体
                #     # start_idx = end_idx
                #     # continue
                #     # 找出非法个体
                #     invalid = np.where(counts != k)[0]
                #     # 获取组名（如果有）
                #     group_name = group.get("name", f"组{start_idx // n_items}")
                #     raise ValueError(
                #         f"组 '{group_name}' 变异前有非法个体：{invalid.tolist()}，"
                #         f"选择数为 {counts[invalid]}，期望 {k}"
                #     )
                # 为每个个体生成一个随机掩码
                rand_mat = np.random.random((population_size, n_items))  # (population_size, n_items)
                # 取消掩码：原本为 True 且随机数 < prob
                cancel_mask = (group_bits) & (rand_mat < self.prob)  # (population_size, n_items)
                # 统计每个个体需要取消的数量
                n_to_cancel = cancel_mask.sum(axis=1)  # (population_size,)
                # 如果没有需要取消的，跳过该组
                mutate_mask = n_to_cancel > 0
                if not np.any(mutate_mask):
                    start_idx = end_idx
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
                # assert np.all(X_mutated[:, start_idx:end_idx].sum(axis=1)==k), "子代不满足k约束"

                start_idx = end_idx

            return X_mutated


    class ConstrainedRepair(Repair):
        def __init__(self):
            super().__init__()

        def _do(self, problem, X, **kwargs):
            strategy_config = problem.strategy_config
            return repair_group_constraints(X, strategy_config)


# ==================== 二次优化层（组合持仓 -> 二次信号） ====================

def second_opt_mean_updn(dfpos, N1=200, N2=0.2, ):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)

    dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos'].rolling(window=N1).mean()
    dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos_ma'].apply(lambda x: np.max([N2, x]))
    if N2 > 0:
        dfpos.loc[dfpos['portfolio_pos'] > dfpos['portfolio_pos_ma'], 'pos'] = 1
        dfpos.loc[dfpos['portfolio_pos'] <= dfpos['portfolio_pos_ma'], 'pos'] = 0
    if N2 < 0:
        dfpos.loc[dfpos['portfolio_pos'] >= dfpos['portfolio_pos_ma'], 'pos'] = 0
        dfpos.loc[dfpos['portfolio_pos'] < dfpos['portfolio_pos_ma'], 'pos'] = -1

    del dfpos['portfolio_pos_ma']

    return dfpos


def second_opt_qt_updn(dfpos, N1=200, N2=0.2, N3=0.2, ):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)

    if N3 > 0:
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos'].rolling(window=N1).quantile(N2)
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos_ma'].apply(lambda x: np.max([N3, x]))
        dfpos.loc[dfpos['portfolio_pos'] > dfpos['portfolio_pos_ma'], 'pos'] = 1
        dfpos.loc[dfpos['portfolio_pos'] <= dfpos['portfolio_pos_ma'], 'pos'] = 0
    if N3 < 0:
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos'].rolling(window=N1).quantile(1 - N2)
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos_ma'].apply(lambda x: np.max([N3, x]))

        dfpos.loc[dfpos['portfolio_pos'] >= dfpos['portfolio_pos_ma'], 'pos'] = 0
        dfpos.loc[dfpos['portfolio_pos'] < dfpos['portfolio_pos_ma'], 'pos'] = -1

    del dfpos['portfolio_pos_ma']

    return dfpos


def second_opt_num_updn(dfpos, N1=200, N2=0.2, N3=0.2, ):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)


    dfpos.loc[dfpos['portfolio_pos'] > N2, 'pos'] = 1
    dfpos.loc[dfpos['portfolio_pos'] < -N2, 'pos'] = -1
    dfpos.loc[(dfpos['portfolio_pos'] >= -N2)&(dfpos['portfolio_pos'] <= N2), 'pos'] = 0

    return dfpos


def second_opt_std_updn(dfpos, N1=200, N2=0.2, N3=0.2, ):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)

    if N3 > 0:
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos'].rolling(window=N1).std() * N2
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos_ma'].apply(lambda x: np.max([N3, x]))
        dfpos.loc[dfpos['portfolio_pos'] > dfpos['portfolio_pos_ma'], 'pos'] = 1
        dfpos.loc[dfpos['portfolio_pos'] <= dfpos['portfolio_pos_ma'], 'pos'] = 0
    if N3 < 0:
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos'].rolling(window=N1).std() * N2 * -1
        dfpos['portfolio_pos_ma'] = dfpos['portfolio_pos_ma'].apply(lambda x: np.max([N3, x]))

        dfpos.loc[dfpos['portfolio_pos'] >= dfpos['portfolio_pos_ma'], 'pos'] = 0
        dfpos.loc[dfpos['portfolio_pos'] < dfpos['portfolio_pos_ma'], 'pos'] = -1

    del dfpos['portfolio_pos_ma']

    return dfpos


def second_opt_diff_updn(dfpos, N1=200, N2=0.2, N3=0.2, ):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)
    dfpos['diff'] = dfpos['portfolio_pos'].diff()

    dfpos.loc[(dfpos['portfolio_pos'] > 0) & (dfpos['diff'] > 0), 'pos'] = dfpos['portfolio_pos']
    dfpos.loc[(dfpos['portfolio_pos'] > 0) & (dfpos['diff'] < 0), 'pos'] = dfpos['portfolio_pos'] - dfpos['diff']

    dfpos.loc[(dfpos['portfolio_pos'] < 0) & (dfpos['diff'] > 0), 'pos'] = dfpos['portfolio_pos'] + dfpos['diff']
    dfpos.loc[(dfpos['portfolio_pos'] < 0) & (dfpos['diff'] < 0), 'pos'] = dfpos['portfolio_pos']

    del dfpos['portfolio_pos_ma']

    return dfpos


# 二次优化函数注册表（替代原脚本 on_second_stg_run 里的 eval(fanc_name)，改为字典分发）
SECOND_OPT_FUNCS = {
    'second_opt_mean_updn': second_opt_mean_updn,
    'second_opt_qt_updn': second_opt_qt_updn,
    'second_opt_num_updn': second_opt_num_updn,
    'second_opt_std_updn': second_opt_std_updn,
}

# 二次优化默认配置（与原脚本硬编码一致：qt 窗口150 / 参数组合[0.1,0.2] / new费率万六 / raw费率万五）
SECOND_OPT_CONFIG_DEFAULT = {
    'func_name': 'second_opt_qt_updn',  # 可选 second_opt_mean_updn / second_opt_std_updn
    'N1': 150,
    'param_grid': [[0.1, 0.2]],  # 待遍历的 (n2, n3) 参数组合
    'fees_new': 0.0005,  # 二次信号(new_jz)回测费率
    'fees_raw': 0.0005,  # 原始组合持仓(jz_raw)回测费率
}


# ==================== 工具函数 ====================

def on_second_stg_run(dfjz, df_pos, mk_df, is_plot=0, second_opt_config: Dict = None):
    # 【2026-12-15】移除未使用的 exit_pool_2 延迟 import —— trail_multiple_exit_1 已删, 原先会 ImportError
    pos_columns = [col for col in df_pos.columns if col.startswith('strategy_') or ("&" in col)]

    close = mk_df['close'].values
    open_ = mk_df['open'].values
    datetime_arr = mk_df['datetime'].values
    if second_opt_config is None:
        second_opt_config = SECOND_OPT_CONFIG_DEFAULT

    jz_columns = [col for col in dfjz.columns if col.startswith('strategy_') or ("&" in col)]
    dfjz['portfolio_jz'] = dfjz[jz_columns].mean(axis=1)

    res1 = {}

    df_pos['portfolio_pos'] = df_pos[pos_columns].mean(axis=1).shift().fillna(0)
    df_pos['portfolio_pos'] = df_pos['portfolio_pos'].ffill().fillna(0)
    raw_jz_arr0, res0 = basic_metricsv3(positions=df_pos['portfolio_pos'].to_numpy(), close=close, open=open_,
                                        datetime_arr=datetime_arr, strategy_name='jz_raw',
                                        fees=second_opt_config['fees_raw'], rf=0.000, jz_mode="d", time_start=None)

    dfjz['raw_jz'] = raw_jz_arr0
    dfjz['datetime'] = mk_df['datetime']
    dfjz['close'] = mk_df['close']
    dfjz['datetime'] = pd.to_datetime(dfjz['datetime'])

    # from matplotlib.figure import Figure
    # fig = Figure(figsize=(10, 10))
    # axs = fig.subplots(2, 1, sharex=1)
    # import matplotlib
    # matplotlib.use('TkAgg', force=True)
    # fig0,axs = plt.subplots(2,1,sharex=True)
    # ax1 = axs[0]
    # ax2 = axs[1]
    #
    # ax1.set_title(rf"{second_opt_config['opt_lable']}-{second_opt_config['func_name']}")
    # ax1.plot(dfjz['close']/dfjz['close'].iloc[0], label='close')
    # ax1.plot(dfjz['portfolio_jz'], label='portfolio_jz')
    # ax1.plot(dfjz['raw_jz'], label='raw_jz_pos')
    # ax1.legend()
    # ax2.plot(df_pos['portfolio_pos'], label='portfolio_pos')

    # plt.show()
    # fig.savefig(second_opt_config.get('plt_path'), dpi=500, bbox_inches='tight')
    # jz_arr1, res1 = basic_metricsv3(positions=df_pos['portfolio_pos'].to_numpy(), close=close, open_=open_,
    #                                 datetime_arr=datetime_arr, strategy_name='raw_jz',
    #                                 fees=second_opt_config['fees_new'], rf=0.000, jz_mode="d", time_start=None)
    # dfjz['jz_arr1'] = jz_arr1
    #
    # dfjz2 = dfjz.copy()
    # import matplotlib
    # matplotlib.use('TkAgg', force=True)
    # fig0,axs = plt.subplots(5,1,sharex=True)
    # for cl0 in pos_columns:
    #     jz_arr1, res1 = basic_metricsv3(positions=df_pos[cl0].shift().fillna(0).to_numpy(), close=close, open_=open_,
    #                                 datetime_arr=datetime_arr, strategy_name='raw_jz',
    #                                 fees=second_opt_config['fees_new'], rf=0.000, jz_mode="d", time_start=None)
    #     dfjz2[cl0] = jz_arr1
    #
    #     axs[0].plot(jz_arr1,label=cl0)
    #     # axs[0].legend()
    #
    #     axs[1].plot(dfjz[cl0],label=cl0)
    #     # axs[1].legend()
    #
    #     axs[2].plot(df_pos[cl0].shift().fillna(0),label=cl0)
    #     axs[2].legend()
    #     print(res1)
    # axs[3].plot(dfjz['jz_arr1'], label='jz_arr1')
    # axs[3].plot(dfjz['portfolio_jz'], label='jz_arr2')
    # axs[3].plot(dfjz2[pos_columns].mean(axis=1), label='jz_arr3')
    # axs[3].legend()
    #
    # axs[4].plot( df_pos['portfolio_pos'], label='jz_arr3')
    # axs[4].legend()
    # plt.show()

    if is_plot:
        for (n2, n3) in second_opt_config['param_grid']:

            df_pos['portfolio_pos'] = df_pos[pos_columns].mean(axis=1)
            if df_pos['portfolio_pos'].min() < 0:
                n3 = -n3

            func = SECOND_OPT_FUNCS[second_opt_config['func_name']]  # 原 eval(fanc_name)
            dfpos = func(df_pos.copy(), N1=second_opt_config['N1'], N2=n2, N3=n3)
            dfpos['pos'] = dfpos['pos'].shift().ffill().fillna(0)

            jz_arr1, res1 = basic_metricsv3(positions=dfpos['pos'].to_numpy(), close=close, open=open_,
                                            datetime_arr=datetime_arr, strategy_name='new_jz',
                                            fees=second_opt_config['fees_new'], rf=0.000, jz_mode="d", time_start=None)
            dfjz['opt_jz'] = jz_arr1

            if 1:
                dfjz = dfjz.sort_values('datetime').reset_index(drop=True)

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

                dfjz0 = recal(dfjz.copy(), '1MS')

                from matplotlib.figure import Figure
                n_t = 600

                fig = Figure(figsize=(10, 10))
                axs = fig.subplots(4, 1, sharex=1)
                ax1 = axs[0]
                ax2 = axs[1]
                ax3 = axs[2]
                ax4 = axs[3]
                ax1.set_title(rf"{second_opt_config['opt_lable']}-{second_opt_config['func_name']}-{n2},{n3}")
                ax1.plot(dfjz0['close'], label='close')
                ax1.plot(dfjz0['opt_jz'], label='new')
                ax1.plot(dfjz0['raw_jz'], label='raw-pos_cal')
                ax1.plot(dfjz0['portfolio_jz'], label='portfolio_jz')
                ax1.vlines(dfjz0[dfjz0['interval_start'] == dfjz0['datetime']].index, 0.9, dfjz0['opt_jz'].max() + 0.1, linestyles="dashed", linewidth=1.1, colors='b')
                ax1.set_xticks(mk_df.index[::n_t], mk_df['datetime'].dt.strftime('-%m-%d')[::n_t], rotation=90)
                ax1.grid()
                ax1.legend()

                ax2.plot(close / close[0], label='close')
                ax2.plot(dfjz['opt_jz'], label='new')
                ax2.plot(dfjz['raw_jz'], label='raw')
                ax2.plot(dfjz['portfolio_jz'], label='portfolio_jz')
                ax2.twinx().plot(100 * (1 - dfjz['opt_jz'] / dfjz['opt_jz'].cummax()), label='mmd', alpha=0.35)
                ax2.set_xticks(mk_df.index[::n_t], mk_df['datetime'].dt.strftime('-%m-%d')[::n_t], rotation=90)
                ax2.grid()
                ax2.legend()

                ax3.plot(dfpos['portfolio_pos'], label='portfolio_pos')
                ax3.plot(dfpos['pos'] + 2, label='pos')
                ax3.set_xticks(mk_df.index[::n_t], mk_df['datetime'].dt.strftime('-%m-%d')[::n_t], rotation=90)
                ax3.grid()
                ax3.legend()

                ax3.plot(dfpos['portfolio_pos'], label='portfolio_pos')
                ax3.plot(dfpos['pos'] + 2, label='pos')
                ax3.legend()

                items0 = [f'{k.split("+")[-1]}:{v}' for k, v in res0.items()][3:-1]
                ax4.text(0.01, 0.9, 'raw_jz:' + "\n".join(" |".join(items0[i:i + 5]) for i in range(0, len(items0), 5)),
                         ha='left', va='top', transform=ax4.transAxes)

                items1 = [f'{k.split("+")[-1]}:{v}' for k, v in res1.items()][3:-1]
                ax4.text(0.01, 0.44, 'new_jz:' + "\n".join(" |".join(items1[i:i + 5]) for i in range(0, len(items1), 5)),
                         ha='left', va='top', transform=ax4.transAxes)
                ax4.set_xticks(mk_df.index[::n_t])
                ax4.set_xticklabels(mk_df['datetime'].dt.strftime('%y-%m-%d')[::n_t], rotation=90, fontsize=6)
                # plt.show()
                fig.savefig(second_opt_config.get('plt_path'), dpi=500, bbox_inches='tight')
                # plt.close()  # 【修复2026-09-03】直建 Figure 无 GUI/Tk 资源，无需 pyplot close

    return dfjz, df_pos, res1


def detect_direction_from_csv_path(csv_path: str) -> bool:
    """
    从CSV文件路径中自动检测交易方向

    规则：
    - 路径包含 "long" 或 "做多" → direction_long = True (做多)
    - 路径包含 "short" 或 "做空" → direction_long = False (做空)
    - 无法识别 → 默认做多
    """
    path_lower = csv_path.lower()

    if 'long' in path_lower or '做多' in csv_path:
        return True  # 做多
    elif 'short' in path_lower or '做空' in csv_path:
        return False  # 做空
    else:
        return True  # 做多


def auto_configure_backtest_from_csv(csv_path: str, backtest_config: Dict) -> Dict:
    """根据CSV文件路径自动配置回测参数（direction_long）"""
    updated_config = backtest_config.copy()

    try:
        direction = detect_direction_from_csv_path(csv_path)
        updated_config['direction_long'] = direction

        direction_str = "做多" if direction else "做空"
        logger.info(f"✓ 自动检测交易方向: {direction_str} (从路径: {csv_path})")

    except Exception as e:
        logger.warning(f"⚠ 无法自动检测方向: {e}")
        logger.warning(f"使用配置中的默认值: direction_long = {backtest_config.get('direction_long')}")

        if backtest_config.get('direction_long') is None:
            logger.warning("⚠ 配置中没有direction_long，默认设置为False（做空）")
            updated_config['direction_long'] = False

    return updated_config


def setup_output_directory(base_dir: str) -> str:
    """创建输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d")
    output_path = os.path.join(base_dir, f"optimization_{timestamp}")
    os.makedirs(output_path, exist_ok=True)
    logger.info(f"输出目录创建: {output_path}")
    return output_path

def parse_strategy_string(strategy_str: str) -> Dict[str, List[str]]:
    """
    解析策略字符串为结构化字典
    格式: filter1|filter2&signal1|signal2&exit1|exit2&trail_exit1|trail_exit2

    Returns:
        Dict[str, List[str]]: {EntryFilters: [...], EntrySignals: [...], ExitSignals: [...], trail_ExitSignals: [...]}
    """
    parts = strategy_str.split('&')


    entry_filters = []
    entry_signals = []
    exit_signals = []
    trail_exit_signals = []

    # Part 0: EntryFilters
    entry_filters = [p for p in parts[0].split('|') if p]

    # Part 1: EntrySignals
    entry_signals = [p for p in parts[1].split('|') if p]

    # Part 2: ExitSignals
    exit_signals = [p for p in parts[2].split('|') if p]

    # Part 3: trail_ExitSignals (追踪止损信号)
    trail_exit_signals = [p for p in parts[3].split('|') if p]

    return {
        'EntryFilters': entry_filters,
        'EntrySignals': entry_signals,
        'ExitSignals': exit_signals,
        'trail_ExitSignals': trail_exit_signals,
    }


def extract_all_signals_from_strategies(strategy_names: List[str]) -> Dict[str, set]:
    """从所有策略中提取不重复的信号列表"""
    all_signals = {
        'EntryFilters': set(),
        'EntrySignals': set(),
        'ExitSignals': set(),
        'trail_ExitSignals': set(),
    }

    for strategy_name in strategy_names:
        try:
            parsed = parse_strategy_string(strategy_name)
            for signal_type, signal_list in parsed.items():
                if signal_list:
                    all_signals[signal_type].update(signal_list)
        except Exception as e:
            logger.warning(f"解析策略 {strategy_name[:30]}... 失败: {e}")
            continue

    return all_signals


def build_strategy_config(all_signals: Dict[str, set]) -> Dict[str, Dict]:
    """构建策略配置用于 优化回测_V3.py"""
    config = {}

    config['EntryFilters'] = {
        'select_count': 1,
        'combination': 'and',
        'items': list(all_signals['EntryFilters']),
    }

    config['EntrySignals'] = {
        'select_count': 1,
        'combination': 'or',
        'items': list(all_signals['EntrySignals']),
    }

    config['ExitSignals'] = {
        'select_count': 1,
        'combination': 'or',
        'items': list(all_signals['ExitSignals']),
    }

    config['trail_ExitSignals'] = {
        'select_count': 1,
        'combination': 'or',
        'items': [],  # 追踪止损信号，通常从策略字符串中提取
    }

    return config


def _segment_returns(per_ret, period_num: int = 10) -> np.ndarray:
    """
    将逐 bar 收益序列按时间顺序等分为 period_num 段，返回各段收益（段内收益加总）。
    净值曲线逐 bar 连续，等分 bar 数≈等分时间；口径与回测引擎的 period_num=10 分段一致。
    """
    ret = pd.Series(per_ret).reset_index(drop=True).to_numpy(dtype="float64")
    period_num = max(2, min(period_num, len(ret)))
    chunks = np.array_split(ret, period_num)
    return np.array([np.nansum(c) for c in chunks])


def segment_metrics_from_returns(per_ret, period_num: int = 10) -> tuple[float, float]:
    """
    段级一致性统计（净值曲线过拟合体检）之一：收益的时间均匀性

        段收益t值 = mean(段收益) / std(段收益) * sqrt(段数)
            真优势应当在每一段都在；过拟合的优势往往把盈利集中在少数几段（t 值低甚至为负）。
            经验阈值：t >= 2 通过（10 段、自由度 9）
        最差段收益 = min(段收益)
            对未来表现（OOS）的悲观代理：下一期最像你最差的那一段。阈值按品种波动自定下限。

    返回: (段收益t值, 最差段收益)   # 最差段收益为小数，-0.02 表示 -2%
    """
    seg_ret = _segment_returns(per_ret, period_num)
    n = len(seg_ret)
    mean_r = np.nanmean(seg_ret)
    std_r = np.nanstd(seg_ret, ddof=1) if n > 1 else 0.0
    if not np.isfinite(std_r) or std_r < 1e-12:
        seg_t = 0.0
    else:
        seg_t = mean_r / std_r * np.sqrt(n)

    worst_seg = np.nanmin(seg_ret) if n > 0 else 0.0
    return float(seg_t), float(worst_seg)


def persistence_metrics_from_returns(
        per_ret,
        delta_inv: float,
        annual_days: int = 365,
        period_num: int = 10,
        rolling_window_days: float = 60,
) -> dict:
    """
    段级一致性统计（净值曲线过拟合体检）之二：持久性与盈利集中度

        前后半一致比 ∈ [0,1]
            前半段与后半段各自年化 sharpe 的 min/max（两年窗口下即第一年 vs 第二年）。
            任一半非正记 0。越大代表优势跨期持续；接近 0 = 后半段优势消失或反转。
        滚动正sharpe占比% ∈ [0,100]
            rolling_window_days 天窗口的滚动 sharpe 为正的窗口占比。
            优势应存在于大多数子窗口，而不是靠少数几波行情撑起全期。
        撤最优段后收益%
            撤掉 period_num 段中最赚钱一段后的剩余总收益（算术口径，与引擎 max_period_sum_rate 同源）。
            若撤一段后利润所剩无几，说明整个区间的盈利集中在一波行情上，两年期过拟合的典型形态。
    """
    per = pd.Series(per_ret).reset_index(drop=True)
    n = len(per)
    bars_per_year = annual_days / delta_inv if delta_inv > 0 else float(annual_days)

    # ---- 前后半一致比 ----
    half = n // 2
    sr_list = []
    for part in (per.iloc[:half], per.iloc[half:]):
        if len(part) == 0:
            sr_list.append(0.0)
            continue
        m = float(np.nanmean(part))
        s = float(np.nanstd(part))
        sr_list.append(m / s * np.sqrt(bars_per_year) if s > 1e-12 else 0.0)
    sr_1, sr_2 = sr_list
    halves_ratio = min(sr_1, sr_2) / max(sr_1, sr_2) if (sr_1 > 0 and sr_2 > 0) else 0.0

    # ---- 滚动正sharpe占比 ----
    n_bars_w = max(2, int(round(rolling_window_days / delta_inv))) if delta_inv > 0 else 60
    n_bars_w = min(n_bars_w, max(2, n // 4))
    roll_mean = per.rolling(n_bars_w).mean()
    roll_std = per.rolling(n_bars_w).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        roll_sr = roll_mean / roll_std.replace(0, np.nan)
    valid_sr = roll_sr.dropna()
    pos_ratio = float((valid_sr > 0).mean()) if len(valid_sr) > 0 else 0.0

    # ---- 撤最优段后收益 ----
    seg_ret = _segment_returns(per, period_num)
    total_sum = float(np.nansum(per))
    drop_best_ret = total_sum - float(np.nanmax(seg_ret))

    return {
        "前后半一致比": float(round(halves_ratio, 3)),
        "滚动正sharpe占比%": float(round(pos_ratio * 100, 3)),
        "撤最优段后收益%": float(round(drop_best_ret * 100, 3)),
    }


def metrics_from_jz(
        jz_series,
        time_series=None,
        strategy_name: str = "",
        rf: float | int = 0.00,
        time_start: pd.Timestamp = None,
        annual_days: int = 365,
        with_health: bool = False,
) -> Dict[str, float]:
    """
    从累计净值曲线直接计算统计指标（无需 position 信息）

    与 basic_metrics 的区别：
        - 输入已是累计净值（jz_series），不再从 pos+open+close 推导
        - 因此无法计算依赖持仓的指标：交易次数/交易胜率/盈亏比/均持天数/总交易成本
        - 其余收益、风险、回撤、sharpe/sortino/calmar、bar胜率 均可计算
    """
    # ---- 标准化输入 ----
    jz = pd.Series(jz_series, dtype="float64").reset_index(drop=True)
    if jz.isna().all() or len(jz) < 2:
        raise ValueError(f"jz_series 数据不足或全为 NaN，长度: {len(jz)}")

    if time_series is None:
        if isinstance(jz_series, pd.Series) and isinstance(jz_series.index, pd.DatetimeIndex):
            time_ser = pd.Series(jz_series.index)
        else:
            raise ValueError("time_series 为空，且 jz_series.index 不是 DatetimeIndex，无法推断时间")
    else:
        time_ser = pd.Series(time_series).reset_index(drop=True)

    # 期间总秒数 / 单步平均天数
    total_seconds = (pd.Timestamp(time_ser.iloc[-1]) - pd.Timestamp(time_ser.iloc[0])).total_seconds()
    count_days = total_seconds / (24 * 3600)
    delta_inv = (time_ser.diff().dropna().map(lambda x: x.total_seconds()).mean()) / (24 * 3600)
    if not np.isfinite(delta_inv) or delta_inv <= 0:
        delta_inv = 1.0  # 退化情况：按 1 步 = 1 天

    # ---- 收益 / 波动 ----
    per_jz = jz.pct_change().fillna(0)
    total_returns = jz.iloc[-1] - 1

    if total_returns >= 0:
        annualized_returns = (1 + total_returns) ** (annual_days / count_days) - 1
    else:
        annualized_returns = -((1 - total_returns) ** (annual_days / count_days) - 1)

    daily_std = np.nanstd(per_jz) * np.sqrt(1 / delta_inv)
    annualized_std = daily_std * (annual_days ** 0.5)

    # ---- 最大回撤 ----
    running_max = jz.cummax()
    drawdown = (running_max - jz) / running_max
    max_drawdown = drawdown.max()

    # ---- 风险调整收益 ----
    sharpe = (annualized_returns - rf) / annualized_std if annualized_std != 0 else 0.0

    negative_returns = per_jz[per_jz < 0]
    if len(negative_returns) == 0:
        sortino = 100.0
    else:
        year_downside_std = np.std(negative_returns) * np.sqrt(1 / delta_inv) * (annual_days ** 0.5)
        sortino = (annualized_returns - rf) / year_downside_std if year_downside_std != 0 else 0.0

    calmar = annualized_returns / max_drawdown if max_drawdown != 0 else 0.0

    # bar 胜率（净值视角：正收益 bar 占比）
    total_bars = len(per_jz)
    bar_win_rate = (per_jz > 0).sum() / total_bars if total_bars > 0 else 0.0

    # ---- 【boss-new】组合体检指标（稳健性/持久性/反过拟合）----
    # with_health=True 时才计算并输出（只有组合口径的调用传 True）；
    # 逐月子窗口等其他调用保持原指标集，不多算也不输出这 5 列
    if with_health:
        seg_t, worst_seg = segment_metrics_from_returns(per_jz, period_num=10)
        persist_metrics = persistence_metrics_from_returns(
            per_jz, delta_inv=delta_inv, annual_days=annual_days)
        health_metrics = {
            "段收益t值": float(round(seg_t, 3)),
            "最差段收益%": float(round(worst_seg * 100, 3)),
            **persist_metrics,
        }
    else:
        health_metrics = {}

    metrics = {
        "累计收益率%": float(round(total_returns * 100, 3)),
        "年化收益率%": float(round(annualized_returns * 100, 3)),
        "最大回撤%": float(round(max_drawdown * 100, 3)),
        "sharpe比率": float(round(sharpe, 3)),
        "sortino比率": float(round(sortino, 3)),
        "calmar比率": float(round(calmar, 3)),
        "年化波动率%": float(round(annualized_std * 100, 3)),
        "日波动率%": float(round(daily_std * 100, 3)),
        "bar胜率%": float(round(bar_win_rate * 100, 3)),
        **health_metrics,
    }

    time_start = 'alltime' if time_start is None else f"{time_start:%Y-%m-%d}"
    metrics = {f"{k}": v for k, v in metrics.items()}
    metrics = {
        **{
            "標記": time_start,
            "策略名称": strategy_name,

        },
        **metrics,
        **{"days": count_days,
           "开始时间": pd.Timestamp(time_ser.iloc[0]).strftime("%Y-%m-%d"),
           "结束时间": pd.Timestamp(time_ser.iloc[-1]).strftime("%Y-%m-%d"), }
    }

    return metrics


def eval_sec(jz_series_list,
             pos_series_list,
             mk_data_dict={},
             backtest_config={},
             is_plot=False,
             second_opt_config: Dict = None):
    # 创建净值DataFrame
    combined_jz = pd.DataFrame()
    combined_pos = pd.DataFrame()
    for i, (stg_name, jz_series) in enumerate(jz_series_list.items()):
        combined_jz[stg_name] = jz_series
    for i, (stg_name, pos_series) in enumerate(pos_series_list.items()):
        combined_pos[stg_name] = pos_series

    combined_jz = combined_jz.ffill().fillna(1.0)
    combined_pos = combined_pos.ffill().fillna(0)

    # 检查数据是否为空
    if len(combined_jz) == 0 or combined_jz.empty:
        logger.warning("组合净值为空，返回惩罚值")
        return

    mk_df = pd.DataFrame(mk_data_dict)

    combined_jz, combined_pos, res1 = on_second_stg_run(combined_jz, combined_pos, mk_df, is_plot, second_opt_config)

    return combined_jz, combined_pos, res1


def compute_portfolio_metrics_from_jz(
        jz_series_list,
        pos_series_list,
        mk_data_dict={},
        backtest_config={},
        metrics_dict={},
        is_plot=False,
        second_opt_config: Dict = None,
):
    """计算组合指标（等权组合净值 -> metrics_from_jz + 策略间相关性）"""
    res00 = {
        'total_return': -999.0,
        'annualized_return': -999.0,
        'max_drawdown': 999.0,
        'sharpe_ratio': -999.0,
        'sortino_ratio': -999.0,
        'calmar_ratio': -999.0,
        'annualized_volatility': 999.0,
        'avg_correlation': 999.0,
        'avg_pos_correlation': 999.0,
        "stg_names": [],
    }
    try:
        mk_df = pd.DataFrame(mk_data_dict)
        combined_jz, combined_pos, res_raw = eval_sec(jz_series_list, pos_series_list,
                                                      mk_data_dict, backtest_config,
                                                      is_plot, second_opt_config)
        jz_columns = [col for col in combined_jz.columns if col.startswith('strategy_') or ("&" in col)]
        if combined_jz['portfolio_jz'].isna().all() or len(combined_jz['portfolio_jz'].dropna()) < 2:
            logger.warning("组合净值数据不足，返回惩罚值")
            return res00

        portfolio_jz_series = combined_jz['portfolio_jz']
        portfolio_metrics_raw = metrics_from_jz(jz_series=portfolio_jz_series,
                                                time_series=mk_df['datetime'],
                                                strategy_name="portfolio",
                                                rf=backtest_config['rf'],
                                                time_start=None,
                                                annual_days=365,
                                                with_health=True,  # 【boss-new】组合口径启用 5 个体检指标
                                                )

        def corr_func(per_jz0, per_pos0):

            # 取上三角矩阵（不含对角线）的平均值
            correlation_matrix = per_jz0.pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_correlation = correlation_matrix.where(mask).stack().mean()
            corr_jz = avg_correlation

            correlation_matrix = per_pos0.pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_pos_correlation = correlation_matrix.where(mask).stack().mean()
            corr_pos = avg_pos_correlation

            return corr_jz, corr_pos

        if backtest_config['resample_rule']:
            all_pf = []
            mmdlist = []
            rtnlist = []
            calmarlist = []
            corr_jz_list = []
            corr_pos_list = []
            sl_list = []
            bar_sl_list = []
            for time_start, sub_df in mk_df.resample(backtest_config['resample_rule'], on='datetime', closed="left", label="left"):
                if sub_df['datetime'].max() - sub_df['datetime'].min() < pd.Timedelta(days=5):
                    continue
                jz_per_df = portfolio_jz_series[sub_df.index] / portfolio_jz_series[sub_df.index].iloc[0]
                corr_jz, corr_pos = corr_func(combined_jz[jz_columns].loc[sub_df.index], combined_pos[jz_columns].loc[sub_df.index])

                sub_metrics = metrics_from_jz(
                    jz_series=jz_per_df,
                    time_series=sub_df['datetime'],
                    strategy_name="portfolio",
                    rf=backtest_config['rf'],
                    time_start=None,
                    annual_days=365
                )

                calmar0 = sub_metrics['calmar比率']
                mmd0 = sub_metrics['最大回撤%']
                rtn0 = sub_metrics['累计收益率%']
                bar_sl0 = sub_metrics['bar胜率%']
                sp = sub_metrics.get('sharpe比率', 0.0) * sub_metrics.get('累计收益率%', 0.0) / sub_metrics.get('最大回撤%', 1.0) if sub_metrics.get('最大回撤%', 1.0) != 0 else 0.0

                calmarlist.append(calmar0)
                mmdlist.append(mmd0)
                rtnlist.append(rtn0)
                # sl_list.append(sl0)
                bar_sl_list.append(bar_sl0)

                sub_metrics['corr_jz'] = corr_jz
                sub_metrics['corr_pos'] = corr_pos
                corr_jz_list.append(corr_jz)
                corr_pos_list.append(corr_pos)
                all_pf.append(sp)

                sub_metrics = {rf'{time_start.strftime("%Y-%m-%d")}+{k}': v for k, v in sub_metrics.items() if k in ['累计收益率%', '最大回撤%']}
                portfolio_metrics_raw.update(sub_metrics)

        cl_genes = []
        for clname in jz_columns:
            for cl2 in clname.split('&')[:2]:
                for cl3 in cl2.split('|'):
                    cl_genes.append(cl3.split('^')[0])
        portfolio_metrics_raw["基因多样性"] = 100 * len(set(cl_genes)) / len(cl_genes)

        corr_jz, corr_pos = corr_func(combined_jz[jz_columns], combined_pos[jz_columns])
        portfolio_metrics_raw['avg_correlation'] = corr_jz
        portfolio_metrics_raw['avg_pos_correlation'] = corr_pos
        portfolio_metrics_raw['mean_corr_pos'] = np.mean(corr_pos_list)
        portfolio_metrics_raw['mean_corr_jz'] = np.mean(corr_jz_list)
        portfolio_metrics_raw['per_mmd_max'] = np.max(mmdlist)
        portfolio_metrics_raw['per_ret_mean'] = np.mean(rtnlist)
        portfolio_metrics_raw['per_cm'] = np.mean(calmarlist)
        portfolio_metrics_raw["bar_sl"] = np.mean(bar_sl_list)
        portfolio_metrics_raw["评分"] = np.mean(all_pf)

        if metrics_dict:
            df_res = pd.DataFrame(metrics_dict.values())
            # 【修复】原条件 or ([...列表...]) 恒为真，导致所有日期前缀的单策略均值列都混入并覆盖组合口径列
            # （组合口径只生成 日期+累计收益率% / 日期+最大回撤% 两类，其余日期列才允许用单策略均值）
            _mean_white = ['+分段corr一阶', '+分段corr方向', '+max_period_sum_rate', '+交易胜率%', '+交易次数',
                           '+最大连续盈利次数', '+最大连续亏损次数', ]
            metrics_dict0 = {k: v for k, v in df_res.mean(numeric_only=True, skipna=True).to_dict().items()
                             if ("+" not in k) or any(w in k for w in _mean_white)}
        else:
            metrics_dict0 ={}


        result = {
            'total_return': portfolio_metrics_raw.pop('累计收益率%', 0.0),
            'annualized_return': portfolio_metrics_raw.pop('年化收益率%', 0.0),
            'max_drawdown': portfolio_metrics_raw.pop('最大回撤%', 0.0),
            'sharpe_ratio': portfolio_metrics_raw.pop('sharpe比率', 0.0),
            'sortino_ratio': portfolio_metrics_raw.pop('sortino比率', 0.0),
            'calmar_ratio': portfolio_metrics_raw.pop('calmar比率', 0.0),
            'annualized_volatility': portfolio_metrics_raw.pop('年化波动率%', 0.0),
            'stg_names': jz_columns
        }
        result = {**result, **portfolio_metrics_raw,**metrics_dict0 }

        return result

    except Exception as e:
        logger.error(f"计算组合指标失败: {e}")
        logger.error(traceback.format_exc())
        # 返回惩罚值
        return {}


# ==================== 多目标优化问题 ====================
def _eval_portfolio_worker(selected_jz_series, selected_pos_series, metrics_dict, second_opt_config):
    """
    多进程 Worker 函数，负责执行真正的耗时组合计算
    行情/配置由 _init_eval_worker 在 worker 启动时一次性复制到 _EVAL_WORKER_CTX 常驻，
    每次任务只传选中策略的净值/持仓序列（不再逐任务全量 pickle 行情数据）
    """
    mk_data_dict = _EVAL_WORKER_CTX.get("market_df")
    backtest_config = _EVAL_WORKER_CTX.get("backtest_config")
    try:
        portfolio_metrics = compute_portfolio_metrics_from_jz(
            selected_jz_series,
            selected_pos_series,
            mk_data_dict,
            backtest_config,
            metrics_dict,
            is_plot=False,
            second_opt_config=second_opt_config
        )

        return True, portfolio_metrics
    except Exception as e:
        logger.error(f"Worker 内组合评估异常: {e},{traceback.format_exc()}")
        return None, None


# ==================== 主优化流程 ====================
_EVAL_WORKER_CTX = {}  # 每个worker进程内的常驻数据：market_df/precomputed_data/backtest_config


def _init_eval_worker(market_df, precomputed_data, backtest_config):
    """Pool initializer：三大数据在每个worker进程内一次性复制常驻（数据只发一次）"""
    global _EVAL_WORKER_CTX
    _EVAL_WORKER_CTX = {
        "market_df": market_df,
        "precomputed_data": precomputed_data,
        "backtest_config": backtest_config,
    }


def run_portfolio_optimization(
        jz_data_dict: Dict[str, pd.Series],
        backtest_config: Dict,
        objectives_config: List[Dict],
        save_cfg: Dict,
        optimization_config: Dict,
        n_select: int = 10,
        output_dir: str = None,
        pos_data_dict: Dict[str, pd.Series] = None,
        metrics_data_dict: Dict[str, Dict] = None,
        mk_data_dict=None,
        SAVE_PATH: str = None,
        num_processes=10
):
    logger.info("=" * 80)
    logger.info("开始策略组合多目标优化")
    logger.info(f"候选策略数量: {len(jz_data_dict)}")
    logger.info(f"选择策略数量: {n_select}")
    logger.info(f"优化目标数量: {len(objectives_config)}")
    logger.info(f"优化代数: {optimization_config['n_generations']}")
    logger.info(f"种群大小: {optimization_config['population_size']}")
    logger.info("=" * 80)

    # 【2026-12-17】样本空间: 从 N 个候选策略中选 n_select 个的组合数 C(N, n_select)
    from math import comb as _comb
    _n_cand, _k_sel = len(jz_data_dict), min(n_select, len(jz_data_dict))
    _space = _comb(_n_cand, _k_sel)
    try:
        _sci = f"{float(_space):.2e}"
    except OverflowError:
        _sci = f"1e+{len(str(_space)) - 1}"
    _pop0 = optimization_config.get('population_size') or 0
    _gen0 = optimization_config.get('n_generations') or 0
    _budget = _pop0 * _gen0
    _cover = f"{_budget / _space * 100:.2e}%" if _space > 0 else "n/a"
    logger.info(f"★ 本次优化样本空间 = C({_n_cand},{_k_sel}) = {_space:,} (≈{_sci}) 个组合 | "
                f"NSGA-II 评估预算 ≈ 种群{_pop0}×{_gen0}代 = {_budget:,} 次 | 覆盖率 ≈ {_cover}")

    eval_pool = None
    if  num_processes >= 1:
        logger.info(f"正在创建评估进程池 (workers={num_processes})，initializer 常驻行情数据...")
        eval_pool = Pool(
            processes=num_processes,
            initializer=_init_eval_worker,  # 行情/配置只发一次，worker 进程内常驻（V320 同款模式）
            initargs=(mk_data_dict, None, backtest_config),
        )

    # 创建优化问题
    problem = StrategyPortfolioProblem(
        jz_data_dict=jz_data_dict,
        pos_data_dict=pos_data_dict,
        backtest_config=backtest_config,
        objectives_config=objectives_config,
        n_select=n_select,
        metrics_data_dict=metrics_data_dict,
        mk_data_dict=mk_data_dict,
        save_dir_path=SAVE_PATH,
        eval_pool=eval_pool
    )
    if num_processes > 0:
        # 初始化算法
        algorithm = NSGA2(
            pop_size=optimization_config['population_size'],
            sampling=FixedSizeBinarySampling(n_select=n_select),  # 使用固定大小采样
            crossover=BinomialCrossover(prob=optimization_config['crossover_prob']),
            mutation=BitflipMutation(prob=optimization_config['mutation_prob']),
            eliminate_duplicates=True,
        )

        if False:
            from pymoo.util.ref_dirs import get_reference_directions
            # 配置 NSGA-III
            n_dim = len(objectives_config)
            n_generations = 100
            if n_dim <= 3:
                n_partitions = 12
                population_size = 100
            elif n_dim == 4:
                n_partitions = 12
                population_size = 460
            elif n_dim == 5:
                n_partitions = 6
                population_size = 220
            elif n_dim >= 6 and n_dim <= 8:
                n_partitions = 3
                population_size = 500
            else:
                raise ValueError('等待设置 n_partitions 和 population_size 参数')
            ref_dirs = get_reference_directions("das-dennis", n_dim=n_dim, n_partitions=n_partitions)
            algorithm = NSGA3(
                ref_dirs=ref_dirs,
                pop_size=population_size,
                sampling=ConstrainedBinarySampling(),  # BinaryRandomSampling(), ConstrainedBinarySampling()
                crossover=ConstrainedCrossover(prob=0.9),  # BinomialCrossover(prob=0.9), ConstrainedCrossover(prob=0.9)
                mutation=ConstrainedBitflipMutation(prob=0.1),  # BitflipMutation(prob=0.1), ConstrainedBitflipMutation(prob=0.1)
                repair=ConstrainedRepair(),  # ConstrainedRepair(), None  # NSGA-III 发现种群退化或参考点饥饿时会随机生成新个体，导致种群中出现非法个体
                eliminate_duplicates=False  # eliminate_duplicates=True 会去重并随机生成的新个体直到种群数量恢复到预设值，导致种群中出现非法个体
            )

        # 将algorithm对象传递给problem，使其在_evaluate中可以访问
        problem.algorithm = algorithm

        # 终止条件
        termination = get_termination("n_gen", optimization_config['n_generations'])

        # 运行优化
        logger.info("开始运行NSGA-II优化算法...")
        try:
            res = minimize(
                problem,
                algorithm,
                termination,
                verbose=True
            )
            logger.info("优化完成!")
            logger.info(f"找到 {len(res.X)} 个Pareto最优解")
        finally:
            # 评估结束立即回收进程池（主流程多品种×多config循环跑，旧池不关进程数会滚雪球）
            if eval_pool is not None:
                eval_pool.close()
                eval_pool.join()
                logger.info("评估进程池已关闭回收")

    if output_dir:
        N = save_cfg.get('save_n', 2)
        filter_list = save_cfg.get('save_filter_list')
        long_filter_list = save_cfg.get('long_save_list', [])
        short_filter_list = save_cfg.get('short_save_list', [])
        raw_results_path = problem.save_raw_path
        if os.path.exists(raw_results_path):
            try:
                logger.info(f"正在读取原始结果文件: {raw_results_path}")

                if True:
                    df_all_results = pd.read_csv(raw_results_path)

                    con0 = np.array([True] * len(df_all_results))
                    for (c, v00) in filter_list:

                        if c in list(df_all_results.keys()):
                            con0 &= (df_all_results[c] > v00)
                        else:
                            print(c, 'err')

                    df_all_results0 = df_all_results[con0]
                    df00list = []
                    for c in long_filter_list:
                        df00 = df_all_results0.sort_values([c], ascending=True).tail(N)
                        df00['label'] = c
                        df00list.append(df00)

                    for c in short_filter_list:
                        df00 = df_all_results0.sort_values([c], ascending=False).tail(N)
                        df00['label'] = c
                        df00list.append(df00)
                    df_valid = pd.concat(df00list).reset_index(drop=True)
                    if len(df_valid) > 0:
                        df_valid = df_valid.drop_duplicates('total_return', keep='last')
                        df_valid = df_valid.reset_index(drop=True)
                        top_results_path = os.path.join(SAVE_PATH, f'top_results.csv')
                        df_valid.to_csv(top_results_path, index=False, encoding='utf-8-sig')
                        logger.info(f" \n{df_valid}")
                        logger.info(f" Top5结果已保存至: {top_results_path}")
                    else:
                        logger.info("没有找到有效的结果")
                    return df_valid

            except Exception as e:
                logger.error(f"处理原始结果文件时出错: {e}")
                logger.error(traceback.format_exc())
                return pd.DataFrame()
        else:
            logger.warning("原始结果文件不存在:{}".format(raw_results_path))
            return pd.DataFrame()
    else:
        raise Exception(' 优化结果未保存，无法返回')

    return pd.DataFrame()


# ==================== 主函数 ====================
def print_objectives_config_summary(objectives_config: List[Dict]):
    """打印当前优化配置的摘要（原脚本通过 globals() 反查 OBJECTIVES_CONFIG_* 变量名，改为直接传参）"""
    logger.info("=" * 80)
    logger.info("当前优化目标配置:")
    logger.info("=" * 80)

    logger.info(f"优化目标数量: {len(objectives_config)}")
    for i, obj in enumerate(objectives_config, 1):
        direction_str = "最大化" if obj['direction'] < 0 else "最小化"
        logger.info(f"  目标{i}: {obj['name']:20s} | {direction_str:6s} | 权重: {obj.get('weight', 1.0)}")

    logger.info("=" * 80)


def main(config: dict, code_id: str = "CLmain", direction: str = 'long'):
    """
    主流程（optimize 模式）：读CSV -> 批量回测 -> NSGA-II组合优化 -> top_5
    （适配：CSV_FILE_PATH/CHOOSE_N/OUTPUT_DIR/MK_DATA_PATHS/BACKTEST_CONFIG 等全局变量全部改由 config 提供）
    """
    logger.info("=" * 80)
    logger.info("策略组合优化选择脚本启动")
    logger.info(f"品种: {code_id}  方向: {direction}")
    logger.info("从N个策略中选择X个策略的组合进行优化")
    logger.info("=" * 80)

    # 打印当前优化配置
    print_objectives_config_summary(config["objectives_config"])
    # 创建输出目录
    output_dir = config["output_dir"]
    look_in_pp = config["look_in_dir"]
    save_label = config["save_label"]

    m_list = config["m_list"]
    freq = config["frequency"]
    choose_n = config["choose_n"]
    label_save = config["objectives_config"][0].get('name')
    SAVE_PATH = os.path.join(output_dir, f"{freq}-{label_save}", f'{freq}-{direction}-{code_id}-{choose_n}')
    os.makedirs(SAVE_PATH, exist_ok=True)
    backtest_cfg = config["backtest_config"]

    try:
        all_df = []
        for csv_path0 in look_in_pp:

            csv_path = csv_path0.replace("GCmain", code_id)


            logger.info(f"正在读取CSV文件: {csv_path}")
            df = pd.read_csv(csv_path)
            df['direction'] =df['策略名称'].apply(lambda x :x.split("&")[-1])

            df = df.sort_values('累计收益率%', ascending=True)
            df['direction'] = df['direction'] if 'direction' in df.columns else df['策略名称'].apply(lambda x: x.split("&")[-1])


            if save_label == 'all':
                df = df
            else:
                df = df[df['f_name'].str.startswith(save_label)].copy()

            df = df[df['direction'] == direction].copy()

            all_df.append(df)
            print(df.shape)
        else:
            all_df = pd.concat(all_df)
            all_df = all_df.drop_duplicates('策略名称')


        strategy_names = all_df['策略名称'].unique().tolist()
        logger.info(f"最终读取到 {len(strategy_names)} 个策略:")


    except Exception as e:
        logger.error(f"读取策略名称失败: {e}-{traceback.format_exc()}")
        return
    if len(strategy_names) < config["choose_n"]:
        logger.error(f"策略数量不足: {len(strategy_names)} < {config['choose_n']}")
        return

    logger.info(f"最终策略数量: {len(strategy_names)}")

    # 2. 设置回测时间范围
    start_date = backtest_cfg['start']
    end_date = backtest_cfg['end']

    backtest_cfg['base_time_inv'] = freq
    # 3. 提取所有信号并构建配置
    logger.info("正在提取所有策略信号...")

    all_signals = extract_all_signals_from_strategies(strategy_names)

    strategy_config = build_strategy_config(all_signals)


    logger.info(f"信号统计:")
    logger.info(f"  EntryFilters: {len(all_signals['EntryFilters'])}")
    logger.info(f"  EntrySignals: {len(all_signals['EntrySignals'])}")
    logger.info(f"  ExitSignals: {len(all_signals['ExitSignals'])}")

    # 4. 使用 run_strategy_single 批量回测所有策略
    logger.info("开始批量回测策略...")
    try:

        (all_stg_names, all_pos_df, all_jz_df), all_metrics = run_batch_single_stg_with_jz(
                                                            code_id=code_id,
                                                            market_data_paths=config["mk_data_paths"],
                                                            all_stg_str_name_list=strategy_names,
                                                            backtest_config=backtest_cfg,
                                                            m_list=m_list,
                                                            cpu_n=config.get("num_processes"),
                                                        )

        logger.info(f"批量回测完成，成功回测 {len(all_stg_names)} 个策略")

        df0_res = pd.DataFrame(all_metrics)
        s_p = os.path.join(SAVE_PATH, f'所有测试策略.csv')
        s_pos = os.path.join(SAVE_PATH, f'所有测试策略pos.csv')
        s_jzs = os.path.join(SAVE_PATH, f'所有测试策略jz.csv')
        df0_res.to_csv(s_p, index=False, encoding='utf-8-sig')
        all_pos_df.to_csv(s_pos, index=False, encoding='utf-8-sig')
        all_jz_df.to_csv(s_jzs, index=False, encoding='utf-8-sig')

        print(s_p)
        if isinstance(all_metrics,list):
            all_metrics_dict = {v['策略名称']: v for v in all_metrics}
        else:
            all_metrics_dict = {v['策略名称']: v for v in all_metrics.to_dict("records")}
    except Exception as e:
        logger.error(f"批量回测失败: {e}")
        logger.error(traceback.format_exc())
        return

    # 5. 提取每个策略的净值序列、持仓序列和指标数据
    logger.info("提取净值序列、持仓序列和指标数据...")
    metrics_data_dict = {}
    mk_data_dict = {k0: v0 for k0, v0 in all_jz_df.to_dict("list").items() if k0 in ['datetime', 'open', 'high', 'low', 'close', 'volume', ]}
    jz_data_dict = {}
    pos_data_dict = {}

    for i, stg_name in enumerate(all_stg_names):
        # 净值序列
        jz_series = all_jz_df[stg_name].values
        jz_data_dict[stg_name] = pd.Series(jz_series)

        # 持仓序列
        if stg_name in all_pos_df.columns:
            pos_data_dict[stg_name] = all_pos_df[stg_name]
        else:
            logger.warning(f"策略 {stg_name} 没有持仓数据")

        # 指标数据
        if stg_name in all_metrics_dict:
            metrics_data_dict[stg_name] = all_metrics_dict[stg_name]
        else:
            logger.warning(f"策略 {stg_name} 没有指标数据")

    logger.info(f"数据准备完成，共 {len(jz_data_dict)} 个策略")
    logger.info(f"  - 净值数据: {len(jz_data_dict)} 个")
    logger.info(f"  - 持仓数据: {len(pos_data_dict)} 个")
    logger.info(f"  - 指标数据: {len(metrics_data_dict)} 个")

    # 6. 调整选择数量
    actual_choose_n = min(config["choose_n"], len(jz_data_dict))
    if actual_choose_n < config["choose_n"]:
        logger.warning(f"调整选择数量从{config['choose_n']}到{actual_choose_n}")

    if actual_choose_n < 2:
        logger.error("有效策略数量不足，无法进行组合优化")
        return

    # 7. 运行多目标优化
    try:
        df_valid = run_portfolio_optimization(jz_data_dict=jz_data_dict,
                                              pos_data_dict=pos_data_dict,
                                              backtest_config=backtest_cfg,
                                              objectives_config=config["objectives_config"],
                                              save_cfg=config["save_cfg"],
                                              optimization_config=config["optimization_config"],
                                              n_select=max(2, actual_choose_n),
                                              output_dir=output_dir,
                                              metrics_data_dict=metrics_data_dict,
                                              mk_data_dict=mk_data_dict,
                                              SAVE_PATH=SAVE_PATH,
                                              num_processes=config.get("num_processes"),
                                              )

        def parse_to_g_df(df, inv0, coin_name, direction, metrics_dict={}):
            import ast

            ACCOUNT_ID = "acc-003"  # account_id 固定占位值（另有用途）
            IS_RUN = 1  # is_run 固定值
            GROUP_FMT = "G{:02d}"  # 组名编号：第1个组合 -> 组名01，第2个 -> 组名02 ...

            # 组合级指标列 = 原表全部列，去掉 stg_names（其内容已拆到每行 cl_name）
            metric_cols = [c for c in df.columns if c != "stg_names"]
            if direction == 'long':
                CL_CANSHU = "[1,1]"
            elif direction == 'short':
                CL_CANSHU = "[1,-1]"
            else:
                CL_CANSHU = "[1,1]"
            rows = []
            for ixx, combo in df.iterrows():
                group = GROUP_FMT.format(ixx + 1)
                stg_list = ast.literal_eval(combo["stg_names"])
                metrics_dict0 = {c: combo[c] for c in metric_cols}
                for stg in stg_list:
                    try:
                        rows.append({
                            "account_id": ACCOUNT_ID,
                            "group": group,
                            "direction": direction,
                            "coin_name": coin_name,
                            "inv0": inv0,
                            "cl_name": stg,
                            "cl_canshu": CL_CANSHU,
                            "is_run": IS_RUN,
                            **metrics_dict.get(stg),
                            **metrics_dict0
                        })
                    except Exception as e:
                        print(stg)
                        print(e, traceback.format_exc())
            out = pd.DataFrame(rows)
            return out

        if df_valid.empty:
            return

        out_df = parse_to_g_df(df_valid, freq, code_id, direction, metrics_dict=metrics_data_dict)
        out_df_path = os.path.join(SAVE_PATH, f'实盘参数_group_results.csv')
        out_df.to_csv(out_df_path, index=False, encoding='utf-8-sig')
        logger.info("优化完成!")
        second_opt_config = config["second_opt_config"]
        import ast
        for i, combo in df_valid.iterrows():
            second_opt_config["opt_lable"] = rf"{i}-{freq}-{code_id}-{direction}"
            label0 = combo['label']
            os.makedirs(os.path.join(SAVE_PATH, "plt_show"), exist_ok=True)
            second_opt_config["plt_path"] = os.path.join(SAVE_PATH, "plt_show", f"{label0}-{i}-{freq}-{code_id}-{direction}.png")
            selected_names = ast.literal_eval(combo["stg_names"])
            backtest_config['direction_long'] = (direction in ('long', 'both'))  # 【修复】原 (direction == 'long') 会把 both 判成做空
            backtest_config["resample_rule"] = "1MS"
            # 获取策略净值序列
            selected_jz_series = {name: jz_data_dict[name] for name in selected_names}
            selected_pos_series = {name: pos_data_dict[name] for name in selected_names} if pos_data_dict else {}
            metrics_dict = {name: metrics_data_dict[name] for name in selected_names} if metrics_data_dict else {}
            # 计算组合指标
            portfolio_metrics = compute_portfolio_metrics_from_jz(
                selected_jz_series,
                selected_pos_series,
                mk_data_dict,
                backtest_config,
                metrics_dict,
                is_plot=True,
                second_opt_config=second_opt_config,
            )

            print(portfolio_metrics)

    except Exception as e:
        logger.error(f"优化过程出错: {e}")
        logger.error(traceback.format_exc())

def get_market_data_path( frequency: str) -> str:
    MARKET_DATA_PATHS = {
        "BTCmain": rf"D:\贵金属_data\comex_{frequency}\BTCmain_{frequency}.csv",
        "ETHmain": rf"D:\贵金属_data\comex_{frequency}\ETHmain_{frequency}.csv",
        "DOGEmain": rf"D:\贵金属_data\comex_{frequency}\DOGEmain_{frequency}.csv",
        "AUGCmain": rf"D:\贵金属_data\merge_1min\AUGCmain_{frequency}.csv",
        "USDCNH": rf"D:\贵金属_data\comex_15min\USDCNH_{frequency}.csv",
        "ANTUSDT": rf"D:\贵金属_data\bn_{frequency}\ANTUSDT_{frequency}.csv",

        "DCE_jm": rf"D:\贵金属_data\dec_{frequency}\DCE_jm_{frequency}.csv",
        "DCE_i": rf"D:\贵金属_data\dec_{frequency}\DCE_i_{frequency}.csv",
        "DCE_a": rf"D:\贵金属_data\dec_{frequency}\DCE_a_{frequency}.csv",
        "DCE_b": rf"D:\贵金属_data\dec_{frequency}\DCE_b_{frequency}.csv",
        "DCE_m": rf"D:\贵金属_data\dec_{frequency}\DCE_m_{frequency}.csv",
        "DCE_p": rf"D:\贵金属_data\dec_{frequency}\DCE_p_{frequency}.csv",

        "UCmain": rf"D:\贵金属_data\comex_{frequency}\comex_UCmain_{frequency}.csv",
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
    return MARKET_DATA_PATHS

# ==================== 总入口 ====================
def run_main(config: dict):
    """
    总入口：生成行情数据路径 -> 按 code_ids × directions 分发到 main / maintest

    config 结构:
        use_mode          : 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        frequency         : K线周期（生成行情路径模板用）
        all_symbols       : 全部品种（生成 mk_data_paths 用）
        code_ids          : 本次运行的品种
        directions        : 本次运行的方向 ['long','short']
        csv_file_path     : 候选策略CSV（策略筛选脚本 no_ui 模式的产出）
        output_dir        : 优化结果输出根目录
        choose_n          : 组合优化的目标策略数量
        backtest_config   : 回测配置（direction_long 运行时自动推断）
        optimization_config: NSGA-II 参数
        objectives_config : 优化目标列表
        second_opt_config : 二次优化配置（func_name / N1 / param_grid / 费率）
        enable_visualization: 结果可视化开关（原脚本 if False: 死块）
        enable_save_results : 保存 json/txt/csv 结果开关（原脚本未接线的函数）
        recheck_cl_path   : recheck 模式读取的 top_5_results.csv 路径
        recheck_is_plot   : recheck 模式是否弹出二次优化对比图
    """

    # 按模板生成行情数据路径（保持原脚本模板：D:\贵金属_data\comex_{symbol}_{frequency}.csv）
    frequency = config['frequency']
    MK = get_market_data_path( frequency)
    config["mk_data_paths"] =MK
    for code_id in config["code_ids"]:
        for direction in config["directions"]:
            main(config, code_id, direction)


if __name__ == "__main__":

    code_ids = [
                "GCmain", "BTCmain","ETHmain","CLmain",
                "DOGEmain","SImain",  "HGmain", "NQmain",
                "ANTUSDT","DCE_jm","ZLmain", "ZWmain", "ZSmain", "ZMmain",
                ][:1]

    if 1:
        frequency = "15min"
        backtest_config = {
            "transaction_cost": 0.0008,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值模式
            "resample_rule": "1MS",  # 重采样规则
            "start": datetime(2026, 5, 1, ),
            "end": datetime(2026, 12, 30, ),
        }
        s_label = "all"
        sys.path.append(rf"D:\stg_multi_factor_nick")  # 【修复】包式导入 因子工程.单测试文档.* 需要项目根目录在 sys.path
        r_dir = r'因子工程.单测试文档.'
        m_list = [
            f"{r_dir}exit_pool_2",
            f"{r_dir}filter_pool",
            f"{r_dir}factor_pool_channel_V2_raw",
            # f"{r_dir}factor_pool_channel_V2_bzh",
        ]

        config = {
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图
            "m_list": m_list,
            "save_label": s_label,
            "backtest_config": backtest_config,
            "frequency": frequency,
            # 方向
            "code_ids": code_ids[:],
            "choose_n": 15,
            "num_processes": 0,  # ==0 ,不优化。==1，单进程优化  == >1 ,  多进程
            "optimization_config": {
                "population_size": 100,  # 种群大小
                "n_generations": 100,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },
            # ['累计收益率%', '年化收益率%', '最大回撤%', '最大回撤持续天数', '最大回撤修复天数', 'sharpe比率', 'sortino比率', 'calmar比率', '年化波动率%', '日波动率%', '持仓比率%', '均持bars',
            #  '交易次数', '均持天数', '分段corr一阶', '分段corr方向', 'max_period_sum_rate', '交易胜率%', '盈亏比', 'ln盈亏比', '分段胜率%', 'bar胜率%', '最大连续盈利次数', '最大连续亏损次数',
            #  '交易成本占比%', '2026-09-01+累计收益率%', '2026-09-01+年化收益率%', '2026-09-01+最大回撤%', '2026-09-01+最大回撤持续天数', '2026-09-01+最大回撤修复天数', '2026-09-01+sharpe比率',
            #  '2026-09-01+sortino比率', '2026-09-01+calmar比率', '2026-09-01+年化波动率%', '2026-09-01+日波动率%', '2026-09-01+持仓比率%', '2026-09-01+均持bars', '2026-09-01+交易次数',
            #  '2026-09-01+均持天数', '2026-09-01+分段corr一阶', '2026-09-01+分段corr方向', '2026-09-01+max_period_sum_rate', '2026-09-01+交易胜率%', '2026-09-01+盈亏比', '2026-09-01+ln盈亏比',
            #  '2026-09-01+分段胜率%', '2026-09-01+bar胜率%', '2026-09-01+最大连续盈利次数', '2026-09-01+最大连续亏损次数', '2026-09-01+交易成本占比%', '2026-10-01+累计收益率%',
            #  '2026-10-01+年化收益率%', '2026-10-01+最大回撤%', '2026-10-01+最大回撤持续天数', '2026-10-01+最大回撤修复天数', '2026-10-01+sharpe比率', '2026-10-01+sortino比率', '2026-10-01+calmar比率',
            #  '2026-10-01+年化波动率%', '2026-10-01+日波动率%', '2026-10-01+持仓比率%', '2026-10-01+均持bars', '2026-10-01+交易次数', '2026-10-01+均持天数', '2026-10-01+分段corr一阶',
            #  '2026-10-01+分段corr方向', '2026-10-01+max_period_sum_rate', '2026-10-01+交易胜率%', '2026-10-01+盈亏比', '2026-10-01+ln盈亏比', '2026-10-01+分段胜率%', '2026-10-01+bar胜率%',
            #  '2026-10-01+最大连续盈利次数', '2026-10-01+最大连续亏损次数', '2026-10-01+交易成本占比%', '2026-11-01+累计收益率%', '2026-11-01+年化收益率%', '2026-11-01+最大回撤%',
            #  '2026-11-01+最大回撤持续天数', '2026-11-01+最大回撤修复天数', '2026-11-01+sharpe比率', '2026-11-01+sortino比率', '2026-11-01+calmar比率', '2026-11-01+年化波动率%', '2026-11-01+日波动率%',
            #  '2026-11-01+持仓比率%', '2026-11-01+均持bars', '2026-11-01+交易次数', '2026-11-01+均持天数', '2026-11-01+分段corr一阶', '2026-11-01+分段corr方向', '2026-11-01+max_period_sum_rate',
            #  '2026-11-01+交易胜率%', '2026-11-01+盈亏比', '2026-11-01+ln盈亏比', '2026-11-01+分段胜率%', '2026-11-01+bar胜率%', '2026-11-01+最大连续盈利次数', '2026-11-01+最大连续亏损次数',
            #  '2026-11-01+交易成本占比%']

                "objectives_config": [
                                    # {'name': '2026-12-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '最大回撤%', 'direction': 1, 'weight': 1.0},  # 最小化持仓相关性
                                    {'name': '2026-11-01+累计收益率%', 'direction': -1, 'weight': 2.0},       # 评分
                                    {'name': '2026-11-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-11-01+calmar比率', 'direction': 1, 'weight': 1.0},       # 评分
                                    {'name': '2026-11-01+最大连续亏损次数', 'direction': 1, 'weight': 1.0},  # 评分
                                    {'name': '最大连续亏损次数', 'direction': 1, 'weight': 1.0},  # 评分
                                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 1.0},  # 最小化持仓相关性
                                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                                    # {'name': 'calmar_ratio', 'direction': -1, 'weight': 1.0},
                                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化持仓相关性
                                    # {'name': '2026-04-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-12-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-05-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-04-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': 'per_cm', 'direction': -1, 'weight': 1.0},
                                    # {'name': '2026-10-01+累计收益率%', 'direction': -1, 'weight': 2.0},       # 评分
                                    # {'name': '2026-09-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-07-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-05-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分

                                    # {'name': '2026-05-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-09-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-07-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-06-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分

                                    # {'name': '2026-10-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-09-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-08-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-07-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': '2026-06-01+最大回撤%', 'direction': 1, 'weight': 1.0},       # 评分
                                    # {'name': 'calmar比率', 'direction': -1, 'weight': 1.0},
                                    # {'name': '2026-11-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                                    # {'name': '段收益t值', 'direction': -1, 'weight': 1.0},
                                    # {'name': '前后半一致比', 'direction': -1, 'weight': 1.0},
                                    # {'name': '滚动正sharpe占比%', 'direction': -1, 'weight': 1.0},
                                    # {'name': 'sharpe比率', 'direction': -1, 'weight': 2.0},       # 评分
                                    # {'name': 'max_period_sum_rate', 'direction': 1, 'weight': 1.0},  # 评分
                                    # {'name': '2026-11-01+交易胜率%', 'direction': -1, 'weight': 1.0},  # 评分
                                    # {'name': '2026-10-01+交易次数', 'direction': -1, 'weight': 1.0},  # 评分
                                    # {'name': '2026-05-01+累计收益率%', 'direction': -1, 'weight': 1.0},       # 评分


            ],

            # 本次运行的品种 ×
            'save_cfg': {'save_n': 3,
                         "save_filter_list": [
                                               ('2026-10-01+累计收益率%', -1),
                                               ('2026-11-01+累计收益率%', -1),
                                               # ('2026-12-01+累计收益率%', -1.51),
                                               ('段收益t值', 1.5),
                                               ('前后半一致比', 0.1),
                                               ('滚动正sharpe占比%', 55.0),
                                               ('撤最优段后收益%', 1.0),
                                               ('最差段收益%', -5.0),
                                               ],
                         "long_save_list": ["交易胜率%",'total_return','sortino比率',
                                            'calmar_ratio', 'sharpe_ratio', 'per_cm',
                                            "calmar比率",'段收益t值', '前后半一致比',
                                            ],
                         "short_save_list": ['最大回撤%','max_drawdown', 'avg_correlation',
                                             'avg_pos_correlation', 'per_mmd_max',"最大连续亏损次数"
                                             ],
                         },


            "second_opt_config": {
                "func_name": "second_opt_num_updn",
                "opt_lable": "second_opt_num_updn",
                "N1": 200,
                "param_grid": [[0.1, 0.1]],
                "fees_new": backtest_config.get('transaction_cost',0.0008),
                "fees_raw": backtest_config.get('transaction_cost',0.0008),
            },
        }
        s_label = "all"
        sys.path.append(rf"D:\stg_multi_factor_nick")  # 【修复】包式导入 因子工程.单测试文档.* 需要项目根目录在 sys.path（原先追加的是 因子工程 目录，碰巧靠 cwd/IDE 才生效）
        r_dir = r'因子工程.单测试文档.'  # 【修复】原指向 因子工程.测试文档.，本目录副本未被加载
        m_list = [
            f"{r_dir}exit_pool_2",
            f"{r_dir}filter_pool",
            f"{r_dir}factor_pool_channel_V2_raw",
            # f"{r_dir}factor_pool_channel_V2_bzh",
        ]

        config = {**config,
                  **{"directions": ["both", "long", "short"][:1],
               "num_processes": 10,
               "look_in_dir": [
                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V700-11month-trailing_stop_profit_trend_pro-both-test\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                   # fr"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_5min_2605-2611\opt_stgs\_inverse_GCmain_both_2_2_2_1_newbest\raw_evaluation_cache_filter.csv",
                   # fr"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_DCE_jm_15min_2605-2611\opt_stgs\_inverse_GCmain_both_1_2_2_1_profit\raw_evaluation_cache_filter.csv",
                   fr"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\raw_evaluation_cache_filter.csv",
               ],

               "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果",
                               }}
        run_main(config)
        exit()
        config = {**config, **{"directions": ["both", "long", "short"][:1],
                               "num_processes": 8,
                               "look_in_dir": [
                                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                                   fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                               ],
                               # "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果new",
                               "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果new",
                               # "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果",
                               }}
        run_main(config)
        config = {**config, **{"directions": ["both", "long", "short"][:1],
                               "num_processes": 8,
                               "look_in_dir": [
                                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                                   # fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                                   fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\_inverse_GCmain_both_1_2_2_1\raw_evaluation_cache_filter.csv",
                               ],
                               # "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果new",
                               # "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果",
                               "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\both_1_2_2_1\二次组合策略结果new",
                               }}
        run_main(config)

        exit()

        config = {**config, **{"directions": ["both","long", "short"][:1],
                               "num_processes":4,
            "look_in_dir": [
                fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\_inverse_GCmain_both_1_2_1_1\raw_evaluation_cache_filter.csv",
                            ],
            "output_dir":   rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\both_1_2_1_1\二次组合策略结果",
                               }}
        run_main(config)

        config = {**config, **{"directions": ["both","long", "short"][:1],
                               "num_processes":4,
            "look_in_dir": [
                fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\_inverse_GCmain_both_2_2_1_1\raw_evaluation_cache_filter.csv",
                            ],
            "output_dir":   rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_by_trend1-both-new\opt_stgs\both_2_2_1_1\二次组合策略结果",
                               }}
        run_main(config)


        config = {**config, **{"directions": ["both", "long", "short"][:1],
                               "num_processes": 4,
                               "look_in_dir": [
                                   fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_1_1_1_1\raw_evaluation_cache_filter.csv",
                               ],
                               "output_dir": rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\both_1_1_1_1\二次组合策略结果",
                               }}
        run_main(config)

        config = {**config, **{"directions": ["both","long", "short"][:1],
                               "num_processes":4,
            "look_in_dir": [
                fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_1_2_1_1\raw_evaluation_cache_filter.csv",
                            ],
            "output_dir":   rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\both_1_2_1_1\二次组合策略结果",
                               }}
        run_main(config)
        

        config = {**config, **{"directions": ["both","long", "short"][:1],
                               "num_processes":4,
            "look_in_dir": [
                fr"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\_inverse_GCmain_both_2_2_1_1\raw_evaluation_cache_filter.csv",
                            ],
            "output_dir":   rf"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus-both-new\opt_stgs\both_2_2_1_1\二次组合策略结果",
                               }}
        run_main(config)
        
