# -*- coding: utf-8 -*-

import os
import sys
import time
import traceback
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
from loguru import logger

# 直接运行本文件时, 保证项目根目录在 sys.path(子进程 spawn 也会重新执行到这里)
if __name__ in ("__main__", "__mp_main__"):
    _ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

# 【2026-12-15】评估引擎升级 V700(共享内存+严格注册); V600 保留作回退
try:
    # 阶段运行器以同目录裸模块方式加载本文件（sys.path[0] = 单测试文档），优先同目录裸导入
    from 优化回测_V700 import (
        V600_DEFAULTS,
        import_modules,
        load_market_data,
        precomputed_data_func,
        _mk_eval_arrays,
        compute_subperiod_groups,
        evaluate_single_strategy,
    )
except ImportError:
    # 直接以包路径导入本模块时（如 因子工程.单测试文档.优化回测_V600_pymoo），回退包式导入
    from 因子工程.单测试文档.优化回测_V700 import (
        V600_DEFAULTS,
        import_modules,
        load_market_data,
        precomputed_data_func,
        _mk_eval_arrays,
        compute_subperiod_groups,
        evaluate_single_strategy,
    )

logger.remove()
logger.add(sys.stderr, level="INFO")

# ==================== pymoo ====================
from pymoo.core.problem import Problem
from pymoo.config import Config
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.optimize import minimize
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.core.callback import Callback
from pymoo.termination import get_termination
from pymoo.util.ref_dirs import get_reference_directions

Config.warnings['not_compiled'] = False


# ==================== 解码/编码 ====================
def decode_binary_vector(x: np.ndarray, config: List[Dict]) -> Dict[str, List[str]]:
    """pymoo 二进制决策向量 → 选中的策略组件(纯函数, 与 V500 一致)"""
    offset = 0
    result = {}
    for group in config:
        group_items = group["items"]
        group_bits = x[offset:offset + len(group_items)]
        selected = [group_items[i] for i, bit in enumerate(group_bits) if bit]
        result[group["name"]] = selected
        offset += len(group_items)
    return result


def encode_strategy_to_name(decoded: Dict[str, List[str]], direction: str) -> str:
    """解码组件 → 5 段策略全名 f&e&ex&tr&direction。
    V6: 同时作为评估名与缓存键(V500 是 3 段名, 不含 trail/direction)"""
    filters = "|".join(decoded.get("EntryFilters", []))
    signals = "|".join(decoded.get("EntrySignals", []))
    exits = "|".join(decoded.get("ExitSignals", []))
    trails = "|".join(decoded.get("trail_ExitSignals", []))
    return f"{filters}&{signals}&{exits}&{trails}&{direction}"


def _decoded_to_stg_params(decoded: Dict[str, List[str]], direction: str) -> Dict:
    """解码组件 → V600 evaluate_single_strategy 需要的 stg_decoded0。
    V6 新增: 补 name/direction 两个必需键(V500 寻优路径缺这两键, 从未跑通)"""
    return {
        "name": encode_strategy_to_name(decoded, direction),
        "direction": direction,
        "EntryFilters": decoded.get("EntryFilters", []),
        "EntrySignals": decoded.get("EntrySignals", []),
        "ExitSignals": decoded.get("ExitSignals", []),
        "trail_ExitSignals": decoded.get("trail_ExitSignals", []),
    }


# ==================== 评估 worker(initargs 直传, 无磁盘 pickle) ====================
_OPT_EVAL_CTX = {}


def _init_opt_eval_worker(ctx_dict):
    global _OPT_EVAL_CTX
    _OPT_EVAL_CTX = ctx_dict


def _eval_decoded_worker(decoded):
    """评估 worker: 本进程常驻 ctx 取数据, 只回传 (策略名, metrics)。
    异常不上抛(返回 None), 由主进程置 F=inf —— 与 V310/V500 评估失败语义一致"""
    try:
        ctx = _OPT_EVAL_CTX
        stg_params = _decoded_to_stg_params(decoded, ctx["direction"])
        _, _, _, metrics, _ = evaluate_single_strategy(
            stg_decoded0=stg_params,
            arrays=ctx["arrays"],
            precomputed_data=ctx["precomputed_data"],
            backtest_config=ctx["backtest_config"],
            _SIGNAL_FUNCTIONS=ctx["signal_functions"],
            sub_groups=ctx["sub_groups"],
            return_series=False,
        )
        return stg_params["name"], metrics
    except Exception:
        logger.error(traceback.format_exc())
        return None, None


# ==================== 遗传算子(与 V500 逐行一致) ====================
class ConstrainedRepair3(Repair):
    """按组修复选择数量到 select_count(与 V500 一致)"""

    def __init__(self):
        super().__init__()

    def _do(self, problem, X, **kwargs):
        X_repair = X.copy()
        strategy_config = problem.strategy_config
        start_idx = 0

        for group in strategy_config:
            n_items = len(group["items"])
            k = group["select_count"]
            end_idx = start_idx + n_items

            group_bits = X_repair[:, start_idx:end_idx]
            counts = group_bits.sum(axis=1)
            delta = k - counts
            need_repair = (delta != 0)
            if not np.any(need_repair):
                start_idx = end_idx
                continue

            repair_indices = np.where(need_repair)[0]
            for idx in repair_indices:
                bits = group_bits[idx, :]
                d = delta[idx]

                if d > 0:
                    unselected = np.where(~bits)[0]
                    if len(unselected) >= d:
                        to_select = np.random.choice(unselected, d, replace=False)
                        bits[to_select] = True
                    else:
                        all_indices = np.arange(n_items)
                        new_selected = np.random.choice(all_indices, k, replace=False)
                        bits[:] = False
                        bits[new_selected] = True
                else:
                    selected = np.where(bits)[0]
                    to_deselect = np.random.choice(selected, -d, replace=False)
                    bits[to_deselect] = False

                X_repair[idx, start_idx:end_idx] = bits

            start_idx = end_idx

        return X_repair


class ConstrainedBinarySampling(Sampling):
    """约束感知的二进制采样器: 每组严格选 select_count 个"""

    def _do(self, problem, n_samples, *args, **kwargs):
        strategy_config = problem.strategy_config
        n_var = problem.n_var
        X = np.zeros((n_samples, n_var), dtype=bool)

        start_idx = 0
        for group in strategy_config:
            n_items = len(group["items"])
            k = group["select_count"]

            rand_matrix = np.random.random((n_samples, n_items))
            selected_indices = np.argsort(rand_matrix, axis=1)[:, :k]
            rows = np.repeat(np.arange(n_samples), k)
            cols = start_idx + selected_indices.flatten()
            X[rows, cols] = True

            end_idx = start_idx + n_items
            assert np.all(X[:, start_idx:end_idx].sum(axis=1) == k), "子代不满足k约束"
            start_idx += n_items

        return X


class ConstrainedCrossover(Crossover):
    """约束感知的二进制交叉: 交叉后每组选择数保持 select_count"""

    def __init__(self, prob=0.9, **kwargs):
        super().__init__(n_parents=2, n_offsprings=2, **kwargs)
        self.prob = prob

    def _do(self, problem, X, *args, **kwargs):
        n_parents, n_matings, n_var = X.shape
        Q = X.copy()
        crossover_mask = np.random.random(n_matings) < self.prob
        cross_indices = np.where(crossover_mask)[0]
        n_cross = len(cross_indices)
        if n_cross == 0:
            return Q
        strategy_config = problem.strategy_config

        start_idx = 0
        for group in strategy_config:
            n_items = len(group["items"])
            end_idx = start_idx + n_items
            k = group["select_count"]

            P = X[:, cross_indices, start_idx:end_idx]

            inherit_mask = np.random.random((n_cross, n_items)) < 0.5
            C0 = np.where(inherit_mask, P[0, :, :], P[1, :, :])
            C1 = np.where(~inherit_mask, P[0, :, :], P[1, :, :])
            C = np.stack([C0, C1], axis=0)
            count_selected = C.sum(axis=2)
            delta = k - count_selected
            need_adjust_mask = np.any(delta != 0, axis=0)
            need_adjust_indices = np.where(need_adjust_mask)[0]
            if len(need_adjust_indices) > 0:
                for a in need_adjust_indices:
                    bits0 = C[0, a, :]
                    bits1 = C[1, a, :]
                    d0 = int(delta[0, a])

                    if d0 > 0:
                        swap_candidates = np.where((~bits0) & bits1)[0]
                        if len(swap_candidates) < abs(d0):
                            raise ValueError("请检查边界情况")
                            swap_candidates = np.where(bits0 != bits1)[0]
                        to_swap = np.random.choice(swap_candidates, d0, replace=False)
                        bits0[to_swap] = True
                        bits1[to_swap] = False
                    else:
                        swap_candidates = np.where(bits0 & (~bits1))[0]
                        if len(swap_candidates) < abs(d0):
                            raise ValueError("请检查边界情况")
                            swap_candidates = np.where(bits0 != bits1)[0]
                        to_swap = np.random.choice(swap_candidates, -d0, replace=False)
                        bits0[to_swap] = False
                        bits1[to_swap] = True

                    C[0, a, :] = bits0
                    C[1, a, :] = bits1

            Q[:, cross_indices, start_idx:end_idx] = C[:, :, :]
            assert np.all(Q[:, :, start_idx:end_idx].sum(axis=2) == k), "子代不满足k约束"
            start_idx = end_idx

        return Q


class ConstrainedBitflipMutation(Mutation):
    """约束感知的二进制变异: 变异后每组选择数保持 select_count"""

    def __init__(self, prob=0.1, **kwargs):
        super().__init__(**kwargs)
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        n_individuals, n_var = X.shape
        X_mutated = X.copy()
        strategy_config = problem.strategy_config

        start_idx = 0
        for group in strategy_config:
            n_items = len(group["items"])
            k = group["select_count"]
            end_idx = start_idx + n_items

            group_bits = X_mutated[:, start_idx:end_idx]
            counts = group_bits.sum(axis=1)
            if not np.all(counts == k):
                invalid = np.where(counts != k)[0]
                group_name = group.get("name", f"组{start_idx // n_items}")
                raise ValueError(
                    f"组 '{group_name}' 变异前有非法个体：{invalid.tolist()}，"
                    f"选择数为 {counts[invalid]}，期望 {k}"
                )
            rand_mat = np.random.random((n_individuals, n_items))
            cancel_mask = (group_bits) & (rand_mat < self.prob)
            n_to_cancel = cancel_mask.sum(axis=1)
            mutate_mask = n_to_cancel > 0
            if not np.any(mutate_mask):
                continue
            mutate_indices = np.where(mutate_mask)[0]
            for idx in mutate_indices:
                bits = group_bits[idx, :]
                deselect_indices = np.where(cancel_mask[idx, :])[0]
                n_fill = len(deselect_indices)
                unselected = np.where(~bits)[0]
                if len(unselected) >= n_fill:
                    select_indices = np.random.choice(unselected, n_fill, replace=False)
                    bits[deselect_indices] = False
                    bits[select_indices] = True
                else:
                    pass

            assert np.all(X_mutated[:, start_idx:end_idx].sum(axis=1) == k), "子代不满足k约束"
            start_idx = end_idx

        return X_mutated


class AdaptiveMutation(Callback):
    """自适应变异概率: 代内衰减 + 周期性强脉冲(与 V500 一致)"""

    def __init__(self, mut_high=0.8, mut_low=0.05, decay_duration=30):
        super().__init__()
        self.mut_high = mut_high
        self.mut_low = mut_low
        self.decay_duration = decay_duration
        self.decay_factor = np.log(100)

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

        if gen % self.decay_duration == 0:
            final_prob = self.mut_high
            logger.info(f"[强脉冲触发] gen={gen} | prob↑={final_prob:.4f}")
        else:
            final_prob = base_prob

        algorithm.mating.mutation.prob = final_prob


# ==================== 优化问题定义 ====================
class StrategyOptimizationProblem(Problem):
    """多目标策略优化问题(pymoo Problem 子类, 评估走 V600 numpy 引擎)"""

    def __init__(self,
                 strategy_config: List[Dict],
                 objectives_config: List[Dict],
                 backtest_config: Dict,
                 output_dir: str,
                 direction: str = "both",
                 save_raw_force_filter: Dict = {},
                 eval_pool: Optional = None,
                 _SIGNAL_FUNCTIONS: Dict = {},
                 filter_top_n: int = 30,
                 filter_total_n: int = 200,
                 ):
        if direction not in ("long", "short", "both"):
            raise ValueError(f"direction 必须为 long/short/both, 收到: {direction}")

        n_var = sum(len(g["items"]) for g in strategy_config)
        n_obj = len(objectives_config)
        n_constr = len(strategy_config)

        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr,
                         xl=0, xu=1, vtype=bool)

        self.strategy_config = strategy_config
        self.objectives_config = objectives_config
        self.backtest_config = backtest_config
        self.direction = direction
        self.save_raw_force_filter = save_raw_force_filter
        self.output_dir = output_dir
        self.save_path = os.path.join(self.output_dir, "raw_evaluation_cache.csv")

        if os.path.exists(self.save_path):
            if eval_pool is not None:
                os.remove(self.save_path)
                print(f"Deleted old cache file: {self.save_path}")

        self.evaluation_cache = {}
        self.saved_keys = set()
        self.cache_hits = 0
        self.cache_misses = 0
        self.bt_n = 0
        self.eval_pool = eval_pool
        self._SIGNAL_FUNCTIONS = _SIGNAL_FUNCTIONS
        self.filter_top_n = filter_top_n      # _filter.csv 每个指标列取前 N 名
        self.filter_total_n = filter_total_n  # 去重后超过该数量才触发按列筛选

    def _evaluate(self, X, out, *args, **kwargs):
        """评估一代种群: 主进程解码/约束/cache 查询, 未命中个体并行评估"""
        n = X.shape[0]
        F = np.zeros((n, self.n_obj))
        G = np.zeros((n, self.n_constr))
        c_n = 0

        # ---- 阶段1: 解码/约束/cache 查询(轻量, 不并行) ----
        rows_of_key = {}
        need_eval = []
        for i, x in enumerate(X):
            decoded = decode_binary_vector(x, self.strategy_config)
            for j, group in enumerate(self.strategy_config):
                expected = group["select_count"]
                actual = len(decoded[group["name"]])
                G[i, j] = abs(actual - expected)

            if np.any(G[i] > 0):
                F[i, :] = np.inf
                continue

            strategy_key = encode_strategy_to_name(decoded, self.direction)
            rows_of_key.setdefault(strategy_key, []).append(i)

            first_seen = len(rows_of_key[strategy_key]) == 1
            if strategy_key in self.evaluation_cache or not first_seen:
                self.cache_hits += 1
            else:
                need_eval.append((strategy_key, decoded))

        # ---- 阶段2: 未命中个体评估(并行池 或 串行) ----
        metrics_by_key = {}
        if need_eval:
            if self.eval_pool is not None:
                async_results = [
                    self.eval_pool.apply_async(_eval_decoded_worker, args=(decoded,))
                    for _, decoded in need_eval
                ]
                for (strategy_key, _), ar in zip(need_eval, async_results):
                    try:
                        ret_key, metrics = ar.get()
                    except Exception as e:
                        logger.error(f"策略评估worker异常 {strategy_key}: {e}")
                        metrics_by_key[strategy_key] = None
                        continue
                    if ret_key is None:
                        metrics_by_key[strategy_key] = None
                        continue
                    self.evaluation_cache[strategy_key] = metrics
                    self.cache_misses += 1
                    c_n += 1
                    metrics_by_key[strategy_key] = metrics
            else:
                for strategy_key, decoded in need_eval:
                    try:
                        _, metrics = _eval_decoded_worker(decoded)
                        metrics['n_gen'] = self.bt_n
                        self.evaluation_cache[strategy_key] = metrics
                        self.cache_misses += 1
                        c_n += 1
                        metrics_by_key[strategy_key] = metrics
                    except Exception as e:
                        traceback.print_exc()
                        logger.warning(f"策略评估失败 {strategy_key}: {e}")
                        metrics_by_key[strategy_key] = None

        # ---- 阶段3: 回填 F(同 key 多行填同一份; 失败 → inf) ----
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
        """强制过滤(save_incremental 每代落盘前调用), 支持两种格式:
        1. 列表(推荐): [{"name": 指标, "optimize": "max"/"min", "num": 阈值}, ...]
           optimize=max → 指标 > num; optimize=min → 指标 < num (显式方向, 不按指标名猜)
        2. 字典(旧): {指标: 阈值} — 名字含"最大回撤"的指标取 <, 其余取 >
        多条件之间为 AND; 指标缺失的行跳过(与旧逻辑一致)
        """
        cfg = self.save_raw_force_filter
        if isinstance(cfg, (list, tuple)):
            for row in cfg:
                col = row.get("name")
                if col not in metrics:
                    continue
                th = row.get("num")
                op = row.get("optimize", "max")
                if op == "max":
                    if not (metrics[col] > th):
                        return False
                elif op == "min":
                    if not (metrics[col] < th):
                        return False
                else:
                    raise ValueError(f"force_config 的 optimize 必须为 max/min, 收到: {op} ({col})")
            return True
        # 旧字典格式
        for col, th in cfg.items():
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
        """每代调用: 新 key 过阈值追加写 CSV, cache 只保留 已写 ∪ 收益前20"""
        new_keys = [k for k in self.evaluation_cache if k not in self.saved_keys]
        rows = [v for k, v in self.evaluation_cache.items() if k in set(new_keys) and self._metrics_pass_filter(v)]
        if rows:
            inc_df = pd.DataFrame(rows).drop_duplicates(['策略名称'])
            inc_df.to_csv(self.save_path, header=not os.path.exists(self.save_path), index=False, mode='a')
            self.saved_keys.update(inc_df['策略名称'])
            logger.info(f"增量保存 {len(inc_df)} 条 → {self.save_path}")

        if len(self.evaluation_cache) > 20:
            top20_keys = {k for k, _ in sorted(self.evaluation_cache.items(),
                                               key=lambda kv: kv[1].get('累计收益率%', -1e9),
                                               reverse=True)[:20]}
            keep = self.saved_keys | top20_keys
            before = len(self.evaluation_cache)
            self.evaluation_cache = {k: v for k, v in self.evaluation_cache.items() if k in keep}
            if before != len(self.evaluation_cache):
                logger.debug(f"cache收缩: {before} -> {len(self.evaluation_cache)}")

    def finalize_results(self):
        """优化结束后: 生成 _filter.csv(最终产出, 原第三层 _filter_end 已移除)

        逻辑:
        1. 读 raw_evaluation_cache.csv, 按策略名称去重
        2. 数量 > filter_total_n(默认200) 时, 按 force_config 每个指标列各取前
           filter_top_n(默认30) 名的并集: optimize=max → 数值最大的 N 名,
           optimize=min → 数值最小的 N 名(回撤/连亏类即最小者); 不足则全保留
        3. 按累计收益率% 升序覆盖写出
        """
        if not os.path.exists(self.save_path):
            logger.warning(f"raw 文件不存在, 无结果可落盘: {self.save_path}")
            return
        df = pd.read_csv(self.save_path)
        if df.empty:
            logger.warning(f"raw 文件为空: {self.save_path}")
            return
        df = df.drop_duplicates(['策略名称'])
        if len(df) > self.filter_total_n:
            _fc = self.save_raw_force_filter if isinstance(self.save_raw_force_filter, (list, tuple)) else []
            if _fc:
                keep_pos = []
                for row in _fc:
                    col = row.get("name")
                    if col not in df.columns:
                        continue
                    if row.get("optimize", "max") == "max":
                        keep_pos.extend(df[col].nlargest(self.filter_top_n).index.tolist())
                    else:
                        keep_pos.extend(df[col].nsmallest(self.filter_top_n).index.tolist())
                if keep_pos:
                    df = df.loc[sorted(set(keep_pos))]
        if '累计收益率%' in df.keys():
            df = df.sort_values(by='累计收益率%', ascending=1)
        _filter_path = self.save_path.replace('.csv', "_filter.csv")
        df.to_csv(_filter_path, index=False, mode='w')
        logger.success(f"最终产出 {len(df)} 行 → {_filter_path}")

    def get_cache_stats(self) -> Dict[str, int]:
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "size": len(self.evaluation_cache)
        }


# ==================== 主运行逻辑 ====================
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
        m_list: List[str] = [],
        direction: str = "both",
        filter_top_n: int = 30,
        filter_total_n: int = 200,
) -> Dict:
    """单品种 NSGA3 寻优(评估走 V600 numpy 引擎)。
    【2026-12-16】优化路径强制开启过拟合体检指标(backtest_config['overfit_metrics']=True):
    worker 的 metrics 多出 段收益t值/最差段收益%/前后半一致比/滚动正sharpe占比%/撤最优段后收益% 五键,
    随 evaluation_cache 与 raw_evaluation_cache.csv 落盘, objectives_config/force_config 可直接引用;
    普通回测(run_batch_single_stg)不经过本函数, 指标输出不受影响。

    strategy_config 每组: {"name", "select_count", "combination", "items"}
    objectives_config 每项: {"name": 指标名, "optimize": "max"/"min"} (或 "direction": ±1)
    backtest_config 支持 V600 控制字段(sub_period_last_n 等; return_series 无意义, 忽略)
    save_raw_force_filter_config 支持两种格式(每代 save_incremental 落盘前过滤):
        列表: [{"name": 指标, "optimize": "max"/"min", "num": 阈值}, ...]  max→指标>num, min→指标<num, AND
        字典: {指标: 阈值}  含"最大回撤"取<, 其余取> (旧格式)
    filter_top_n / filter_total_n: finalize 阶段 _filter.csv 筛选参数——去重后数量
        > filter_total_n(默认200) 时, 按 force_config 各指标列取前 filter_top_n(默认30)
        名的并集(max 列取最大 N 名, min 列取最小 N 名)
    """
    _SIGNAL_FUNCTIONS = import_modules(m_list)
    CLEAR_EXIT_CACHE = _SIGNAL_FUNCTIONS.get("clear_exit_cache")
    if CLEAR_EXIT_CACHE is not None:
        CLEAR_EXIT_CACHE()
    base_time_inv = backtest_config.get("base_time_inv", "15min")

    # 【2026-12-16】优化路径强制开启过拟合体检指标(浅拷贝后置 True, 不污染调用方 dict)
    backtest_config = {**backtest_config, 'overfit_metrics': True}

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"开始优化 {code_id} ({start} 至 {end})，净值模式: {backtest_config.get('jz_mode')}，方向: {direction}")

    logger.info("正在加载市场数据...")
    market_df_full = load_market_data(code_id, start, end, market_data_paths)

    # 收集所有信号组(预计算配置)
    all_signals = {config0["name"]: config0 for config0 in strategy_config}

    logger.info("正在预计算所有信号...")
    market_df, precomputed_data, _ = precomputed_data_func(
        market_df_full, all_signals, start, end, base_time_inv, _SIGNAL_FUNCTIONS, num_processes,
        keep_factor_dict=False)

    # ---- V600 常驻评估数据 ----
    arrays = _mk_eval_arrays(market_df)
    sub_groups = compute_subperiod_groups(
        arrays["dt_naive"], backtest_config.get("resample_rule", ""), min_days=5.0,
        last_n=backtest_config.get("sub_period_last_n", V600_DEFAULTS["sub_period_last_n"]))

    opt_ctx = {
        "arrays": arrays,
        "precomputed_data": precomputed_data,
        "backtest_config": backtest_config,
        "signal_functions": _SIGNAL_FUNCTIONS,
        "sub_groups": sub_groups,
        "direction": direction,
    }

    eval_pool = None
    if num_processes > 1:
        logger.info(f"正在创建评估进程池 (workers={num_processes}, initargs 直传)...")
        eval_pool = Pool(processes=num_processes,
                         initializer=_init_opt_eval_worker,
                         initargs=(opt_ctx,))
    else:
        global _OPT_EVAL_CTX
        _OPT_EVAL_CTX = opt_ctx

    logger.info("正在创建优化项目...")
    problem = StrategyOptimizationProblem(
        strategy_config=strategy_config,
        objectives_config=objectives_config,
        backtest_config=backtest_config,
        output_dir=output_dir,
        direction=direction,
        save_raw_force_filter=save_raw_force_filter_config,
        eval_pool=eval_pool,
        _SIGNAL_FUNCTIONS=_SIGNAL_FUNCTIONS,
        filter_top_n=filter_top_n,
        filter_total_n=filter_total_n,
    )

    # ---- NSGA3 装配(种群规模表与 V500 一致) ----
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
    elif 6 <= n_dim <= 8:
        n_partitions = 3
        population_size = max(population_size, 500)
    elif 9 <= n_dim <= 14:
        # 【2026-12-17】高维目标档(如 11 目标的体检增强配置): n_partitions=3 时 das-dennis 参考点数
        # C(11+2,3)=286 / C(14+2,3)=560, 均低于常用种群 800; 原先 >8 直接 raise 只是未配参, 非数学限制
        n_partitions = 3
        population_size = max(population_size, 600)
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

    logger.info(f"正在运行优化 (种群大小={population_size}, 迭代代数={n_generations})...")
    try:
        res = minimize(
            problem,
            algorithm,
            termination=get_termination("n_gen", n_generations),
            callback=AdaptiveMutation(mut_high=0.6, mut_low=0.08, decay_duration=30),
            seed=42,
            verbose=True,
        )
    finally:
        if eval_pool is not None:
            eval_pool.close()
            eval_pool.join()
            logger.info(f"评估进程池已销毁 (workers={num_processes})")

        cache_stats = problem.get_cache_stats()
        logger.info(f"缓存统计 - 命中: {cache_stats['hits']}, 未命中: {cache_stats['misses']}, 大小: {cache_stats['size']}")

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
        m_list: List[str] = [],
        direction: str = "both",
        filter_top_n: int = 30,
        filter_total_n: int = 200,
) -> Dict:
    logger.info(f"正在处理品种 {code_id}...")
    output_dir = os.path.join(output_dir, f"optimization_{code_id}")
    os.makedirs(output_dir, exist_ok=True)

    stg_config = strategy_config.get(code_id)
    objectives = objectives_config
    backtest = backtest_config
    save_raw_force_filter_config = save_raw_force_filter_config or {}

    return run_strategy_optimization(
        code_id=code_id, start=start, end=end,
        strategy_config=stg_config, objectives_config=objectives,
        backtest_config=backtest,
        save_raw_force_filter_config=save_raw_force_filter_config,
        market_data_paths=market_data_paths, output_dir=output_dir,
        population_size=population_size, n_generations=n_generations,
        num_processes=num_processes, m_list=m_list, direction=direction,
        filter_top_n=filter_top_n, filter_total_n=filter_total_n,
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
        save_raw_force_filter_config: Dict = {},
        population_size: int = 100,
        n_generations: int = 50,
        num_processes: int = 6,
        m_list: List[str] = [],
        direction: str = "both",
        filter_top_n: int = 30,
        filter_total_n: int = 200,
) -> List[Dict]:
    results = []
    logger.info(f"正在优化 {len(code_ids)} 个品种（品种串行、每品种内部 {num_processes} 进程评估）...")
    for code_id in code_ids:
        try:
            result = run_optimization_for_single_code(
                code_id=code_id, start=start, end=end, output_dir=output_dir,
                market_data_paths=market_data_paths, strategy_config=strategy_config,
                objectives_config=objectives_config, backtest_config=backtest_config,
                save_raw_force_filter_config=save_raw_force_filter_config,
                population_size=population_size, n_generations=n_generations,
                num_processes=num_processes, m_list=m_list, direction=direction,
                filter_top_n=filter_top_n, filter_total_n=filter_total_n)
            results.append({"code_id": code_id, "status": "success", **(result or {})})
            continue
        except Exception as e:
            logger.error(f"{code_id} 优化失败: {e}")
            traceback.print_exc()
            results.append({"code_id": code_id, "status": "failed", "error": str(e)})
            continue
    return results


# ==================== 最小冒烟测试 ====================
if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()  # Windows 下多进程必须

    MK = {"CLmain": r"D:\贵金属_data\comex_15min\comex_CLmain_15min.csv"}
    M_LIST = ["因子工程.单测试文档.filter_pool",
              "因子工程.单测试文档.factor_pool_channel_V2_raw",
              "因子工程.单测试文档.exit_pool_2"]

    strategy_config = [
        {"name": "EntryFilters", "select_count": 1, "combination": "and", "items": [
            '15min+MOM_left_TSI_direct_long^70^MAMA_plus^49^2.4',
            '30min+MOM_right_RVI_K_direct_short^30^QT^57^2.8',
            '15min+MOM_right_MACD_H_direct_long^92^MAMA_plus^212^3.4',
        ]},
        {"name": "EntrySignals", "select_count": 1, "combination": "or", "items": [
            '15min+right_SMI_J_direct_short^120^QT^180^4.0',
            '15min+right_STOCHRSI_J0_direct_short^130^BB_pro^195^2.2',
            '15min+right_TSI_2madiff_short^200^BB^260^1.0',
        ]},
        {"name": "ExitSignals", "select_count": 1, "combination": "or", "items": [
            'is_false_signal',
            '15min+right_STOCHRSI_K_direct_short^180^QT_pro^306^1.6',
        ]},
        {"name": "trail_ExitSignals", "select_count": 1, "combination": "or", "items": [
            'trailing_stop^40^3.5',
            'trailing_stop^70^4.0',
        ]},
    ]
    objectives_config = [
        {"name": "累计收益率%", "optimize": "max"},
        {"name": "交易次数", "optimize": "max"},
        {"name": "最大回撤%", "optimize": "min"},
    ]
    BACKTEST_CONFIG = {"transaction_cost": 0.0005, "rf": 0.0, "jz_mode": "d",
                       "start": "2026-07-01", "end": "2026-11-25",
                       "resample_rule": "1MS", "base_time_inv": "15min", "his_buff_days": 30}

    run_strategy_optimization(
        code_id="CLmain",
        start=pd.to_datetime("2026-07-01", utc=True),
        end=pd.to_datetime("2026-11-25", utc=True),
        strategy_config=strategy_config,
        backtest_config=BACKTEST_CONFIG,
        objectives_config=objectives_config,
        save_raw_force_filter_config={"累计收益率%": 0},
        market_data_paths=MK,
        output_dir=r"D:\stg_multi_factor_nick\回测结果-test\v600_pymoo_smoke",
        population_size=100,
        n_generations=2,
        num_processes=3,
        m_list=M_LIST,
        direction="both",
    )
    print("== V600_pymoo 冒烟测试完成 ==")
