"""
策略组合优化选择脚本（config 版）
从N个已回测的策略中选择X个策略的组合进行多目标优化
优化目标：低相关性、高收益、低回撤、高夏普比、高卡玛比

流程：
1. 读取CSV获取N个策略名称
2. 回测这N个策略，获取每个策略的净值曲线
3. 使用pymoo优化算法选择最优的X个策略组合
4. 计算组合的相关性、均值净值等统计指标

与原脚本 回测策略-优化组合选择.py 的区别：
- 所有函数全部保留并配合适配（修通 is_plot 二次优化断链），仅剔除未使用的变量/导入
- 所有配置收进单一 config 字典（参考 entry_pool1.py 的 filter_config 结构）
- 入口统一为 run_main(config)，遍历 code_ids × directions
- 修复①：best_solutions 第二组最小化指标由 max() 改为 min()（原日志写"最小"却取最差解）
- 修复②：run_test 中 direction_long 不再写死 False，按 direction 参数推断
"""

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
import matplotlib.pyplot as plt

# ==================== 导入 优化回测_V3.py ====================
# 添加项目根目录到路径（与 策略筛选_分组模式_cfg.py 一致，替代原脚本的 importlib 动态导入）
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from 优化回测_V3 import run_strategy_single
from 因子工程.bak.优化回测_V330_new import run_strategy_single,basic_metricsv3
# Pymoo 多目标优化库导入
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.binx import BinomialCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.sampling import Sampling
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
                debug_plot: Dict = None,  # 调试绘图配置（原脚本全局变量 ENABLE_REALTIME_PLOTTING / PLOT_EVERY_N_EVALUATIONS）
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
            self.debug_plot = debug_plot or {'enable_realtime_plotting': False, 'plot_every_n_evaluations': 10}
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
                    selected_jz_series = {self.strategy_names[idx]: self.jz_data_dict[self.strategy_names[idx]] for idx in selected_indices}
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

                        if portfolio_metrics is None:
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
                                is_plot=False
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

                    value = metrics.get(metric_name, 0)
                    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
                        value = 999.0 if obj_config.get('direction', 1) > 0 else -999.0
                    for i in rows:
                        F[i, obj_idx] = value * direction * weight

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

# ==================== 二次优化层（组合持仓 -> 二次信号） ====================

def second_opt_mean_updn(dfpos, N1=200, N2=0.2,):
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


def second_opt_qt_updn(dfpos, N1=200, N2=0.2, N3=0.2,):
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


def second_opt_num_updn(dfpos, N1=200, N2=0.2, N3=0.2,):
    pos_columns = [col for col in dfpos.columns if col.startswith('strategy_') or ("&" in col)]
    dfpos['portfolio_pos'] = dfpos[pos_columns].mean(axis=1)

    if N3 > 0:

        dfpos.loc[dfpos['portfolio_pos'] > N2, 'pos'] = 1
        dfpos.loc[dfpos['portfolio_pos'] <=N2, 'pos'] = 0
    if N3 < 0:

        dfpos.loc[dfpos['portfolio_pos'] < -N2, 'pos'] = -1
        dfpos.loc[dfpos['portfolio_pos'] >= -N2, 'pos'] = 0


    return dfpos


def second_opt_std_updn(dfpos, N1=200, N2=0.2, N3=0.2,):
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


# 二次优化函数注册表（替代原脚本 on_second_stg_run 里的 eval(fanc_name)，改为字典分发）
SECOND_OPT_FUNCS = {
    'second_opt_mean_updn': second_opt_mean_updn,
    'second_opt_qt_updn': second_opt_qt_updn,
    'second_opt_num_updn': second_opt_num_updn,
    'second_opt_std_updn': second_opt_std_updn,
}

# 二次优化默认配置（与原脚本硬编码一致：qt 窗口150 / 参数组合[0.1,0.2] / new费率万六 / raw费率万五）
SECOND_OPT_CONFIG_DEFAULT = {
    'func_name': 'second_opt_qt_updn',   # 可选 second_opt_mean_updn / second_opt_std_updn
    'N1': 150,
    'param_grid': [[0.1, 0.2]],          # 待遍历的 (n2, n3) 参数组合
    'fees_new': 0.0005,                  # 二次信号(new_jz)回测费率
    'fees_raw': 0.0005,                  # 原始组合持仓(jz_raw)回测费率
}


# ==================== 工具函数 ====================

def on_second_stg_run(dfjz, df_pos, mk_df, is_plot=0, second_opt_config: Dict = None):
    """
    组合二次处理：计算等权组合净值 portfolio_jz；
    is_plot=True 时遍历 second_opt_config['param_grid'] 做二次优化信号回测并绘图对比
    （适配：is_plot 由 eval_sec 透传进来，second_opt_config 由 config 提供）
    """
    from 因子工程.bak.cal_func import trailing_stop_profit,trail_multiple_exit_1,trailing_stop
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
    jz_arr0, res0 = basic_metricsv3(positions=df_pos['portfolio_pos'].to_numpy(), close=close, open_=open_,
                                    datetime_arr=datetime_arr, strategy_name='jz_raw',
                                    fees=second_opt_config['fees_raw'], rf=0.000, jz_mode="d", time_start=None)
    dfjz['raw_jz'] = jz_arr0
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

            # dfpos['entry_signal'] =  np.where(dfpos['pos'].diff() <0,-1,0)
            # mk_df['entry_signal'] = dfpos['entry_signal']
            # exit_signal = trailing_stop(mk_df,  60 , 3.50)
            # exit_signal = trailing_stop_profit(mk_df,  60 , 2.0, 2.0)
            # exit_signal = trail_multiple_exit_1(mk_df,  60,3.05,15,2.05,"EMA")
            # dfpos.loc[dfpos['entry_signal'].abs() > 0,"pos"] = -1
            # dfpos.loc[exit_signal,"pos"] = 0



            jz_arr1, res1 = basic_metricsv3(positions=dfpos['pos'].to_numpy(), close=close, open_=open_,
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

                # 【修复2026-09-03】原 force TkAgg + plt.show 被注释 → Tk 窗口建了不进 mainloop，
                # 进程退出时 Tcl_AsyncDelete 崩溃（退出码 -2147483645）。改用无 GUI 的 Figure 直建：
                # savefig 留档行为不变、不弹窗（原本也未弹），计算逻辑零改动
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
                ax1.vlines(dfjz0[dfjz0['interval_start'] == dfjz0['datetime']].index, 0.9, dfjz0['opt_jz'].max()+0.1, linestyles="dashed", linewidth=1.1, colors='b')
                ax1.set_xticks(mk_df.index[::n_t], mk_df['datetime'].dt.strftime('-%m-%d')[::n_t], rotation=90)
                ax1.grid()
                ax1.legend()
                ax2.plot(close / close[0], label='close')
                ax2.plot(dfjz['opt_jz'], label='new')
                ax2.plot(dfjz['raw_jz'], label='raw')
                ax2.plot(dfjz['portfolio_jz'], label='portfolio_jz')
                ax2.twinx().plot(100*(1-dfjz['opt_jz']/dfjz['opt_jz'].cummax()), label='mmd',alpha=0.35)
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

    return dfjz, df_pos,res1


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


def read_strategy_names_from_csv(csv_path, direction="long", coin_name='', backtest_config: Dict = None) -> List[str]:

    logger.info(f"正在读取CSV文件: {csv_path}")
    df = pd.read_csv(csv_path)
    if 'coin_name' in df.columns:
        df = df[df['coin_name'] == coin_name]
    if 'group' in df.columns:
        df = df[df['group'] == direction]

    if backtest_config is not None:
        if direction == "long":
            backtest_config['direction_long'] = True
        elif direction == "short":
            backtest_config['direction_long'] = False

    if '策略名称' not in df.columns:
        df['策略名称'] = df['cl_name']
    strategy_names = df['策略名称'].tolist()
    logger.info(f"读取到 {len(strategy_names)} 个策略")
    print(df.tail())
    return strategy_names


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
    if len(parts) >= 1 and parts[0] != '_':
        entry_filters = [p for p in parts[0].split('|') if p]

    # Part 1: EntrySignals
    if len(parts) >= 2 and parts[1] != '_':
        entry_signals = [p for p in parts[1].split('|') if p]

    # Part 2: ExitSignals
    if len(parts) >= 3 and parts[2] != '_':
        exit_signals = [p for p in parts[2].split('|') if p]

    # Part 3: trail_ExitSignals (追踪止损信号)
    if len(parts) >= 4 and parts[3] != '_':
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


def metrics_from_jz(
        jz_series,
        time_series=None,
        strategy_name: str = "",
        rf: float | int = 0.00,
        time_start: pd.Timestamp = None,
        annual_days: int = 365,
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

    metrics = {
        "总收益率%": float(round(total_returns * 100, 3)),
        "年化收益率%": float(round(annualized_returns * 100, 3)),
        "最大回撤%": float(round(max_drawdown * 100, 3)),
        "sharpe比率": float(round(sharpe, 3)),
        "sortino比率": float(round(sortino, 3)),
        "calmar比率": float(round(calmar, 3)),
        "年化波动率%": float(round(annualized_std * 100, 3)),
        "日波动率%": float(round(daily_std * 100, 3)),
        "bar胜率%": float(round(bar_win_rate * 100, 3)),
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
) -> Dict:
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
        'direction': backtest_config['direction_long']
    }
    try:
        mk_df = pd.DataFrame(mk_data_dict)
        combined_jz, combined_pos,res_raw = eval_sec(jz_series_list, pos_series_list,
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
                                                )

        def corr_func(per_jz0,per_pos0):



            # 取上三角矩阵（不含对角线）的平均值
            correlation_matrix = per_jz0.pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_correlation = correlation_matrix.where(mask).stack().mean()
            corr_jz=avg_correlation


            correlation_matrix = per_pos0.pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_pos_correlation = correlation_matrix.where(mask).stack().mean()
            corr_pos = avg_pos_correlation


            return corr_jz, corr_pos

        if backtest_config['resample_rule']:
            all_pf = []
            mmdlist=[]
            rtnlist=[]
            calmarlist=[]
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
                rtn0 = sub_metrics['总收益率%']
                # sl0 = sub_metrics['交易胜率%']
                bar_sl0 = sub_metrics['bar胜率%']
                sp = sub_metrics.get('sharpe比率', 0.0)*sub_metrics.get('总收益率%', 0.0)/ sub_metrics.get('最大回撤%', 1.0) if sub_metrics.get('最大回撤%', 1.0) != 0 else 0.0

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

                sub_metrics = {rf'{time_start.strftime("%y-%m-%d")}+{k}': v for k, v in sub_metrics.items() if k in ['总收益率%', '最大回撤%']}
                portfolio_metrics_raw.update(sub_metrics)

        cl_genes =[]
        for clname in jz_columns:
            for cl2 in clname.split('&')[:-2]:
                for cl3 in cl2.split('|'):
                    cl_genes.append(cl3.split('^')[0])
        portfolio_metrics_raw["基因多样性"] = 100*len(set(cl_genes))/len(cl_genes)

        corr_jz, corr_pos = corr_func(combined_jz[jz_columns],combined_pos[jz_columns])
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
            res_min = df_res[[k for k in df_res.keys() if "+总收益率%" in k ]].min().min()
            sl_mean = df_res[[k for k in df_res.keys() if "1+交易胜率%" in k ]].mean().mean()
            portfolio_metrics_raw["cl_min"] = res_min
            portfolio_metrics_raw["sl_mean"] = sl_mean


        result = {
                'total_return': portfolio_metrics_raw.pop('总收益率%', 0.0),
                'annualized_return': portfolio_metrics_raw.pop('年化收益率%', 0.0),
                'max_drawdown': portfolio_metrics_raw.pop('最大回撤%', 0.0),
                'sharpe_ratio': portfolio_metrics_raw.pop('sharpe比率', 0.0),
                'sortino_ratio': portfolio_metrics_raw.pop('sortino比率', 0.0),
                'calmar_ratio': portfolio_metrics_raw.pop('calmar比率', 0.0),
                'annualized_volatility': portfolio_metrics_raw.pop('年化波动率%', 0.0),
                }
        result = {**result, **portfolio_metrics_raw, 'stg_names': jz_columns, 'direction': backtest_config['direction_long']}

        return result

    except Exception as e:
        logger.error(f"计算组合指标失败: {e}")
        logger.error(traceback.format_exc())
        # 返回惩罚值
        return {}

# ==================== 多目标优化问题 ====================
def _eval_portfolio_worker(selected_jz_series, selected_pos_series,metrics_dict,second_opt_config):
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
_EVAL_WORKER_CTX = {}   # 每个worker进程内的常驻数据：market_df/precomputed_data/backtest_config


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
        save_cfg : List[str],
    optimization_config: Dict,
    n_select: int = 10,
    output_dir: str = None,
    pos_data_dict: Dict[str, pd.Series] = None,
    metrics_data_dict: Dict[str, Dict] = None,
    mk_data_dict=None,
    SAVE_PATH: str = None,
    debug_plot: Dict = None,
    num_processes=10

) -> Tuple[Dict, List]:
    """
    运行策略组合优化（NSGA-II）

    Returns:
        Tuple[List, List]: (各维度最优组合列表, 所有Pareto前沿解列表)
    """
    logger.info("="*80)
    logger.info("开始策略组合多目标优化")
    logger.info(f"候选策略数量: {len(jz_data_dict)}")
    logger.info(f"选择策略数量: {n_select}")
    logger.info(f"优化目标数量: {len(objectives_config)}")
    logger.info(f"优化代数: {optimization_config['n_generations']}")
    logger.info(f"种群大小: {optimization_config['population_size']}")
    logger.info("="*80)
    eval_pool = None
    if num_processes and num_processes > 1:
        logger.info(f"正在创建评估进程池 (workers={num_processes})，initializer 常驻行情数据...")
        eval_pool = Pool(
            processes=num_processes,
            initializer=_init_eval_worker,   # 行情/配置只发一次，worker 进程内常驻（V320 同款模式）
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
        debug_plot=debug_plot,
        eval_pool = eval_pool
    )
    if num_processes>0:

        # 初始化算法
        algorithm = NSGA2(
            pop_size=optimization_config['population_size'],
            sampling=FixedSizeBinarySampling(n_select=n_select),  # 使用固定大小采样
            crossover=BinomialCrossover(prob=optimization_config['crossover_prob']),
            mutation=BitflipMutation(prob=optimization_config['mutation_prob']),
            eliminate_duplicates=True,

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
        raw_results_path = problem.save_raw_path
        if os.path.exists(raw_results_path):
            try:
                logger.info(f"正在读取原始结果文件: {raw_results_path}")

                # 读取所有历史评估结果
                df_all_results = pd.read_csv(raw_results_path)

                df_valid = pd.DataFrame([])
                if len(df_all_results) > 0:
                    logger.info(f"共读取到 {len(df_all_results)} 条评估记录")
                    df_valid0 = []
                    # for v in objectives_config[:-2]:
                    #     name0 = v['name']
                    #     des = True if v['direction'] == -1 else False
                    #     df_all_results.sort_values(by=name0, ascending=des, inplace=True)
                    #     df_all_results['name'] = name0
                    #     cols = ['name'] + [k for k in df_all_results.keys() if k not in ['name']]
                    #
                    #     df0 = df_all_results[cols].tail(2).copy()
                    #     df_valid0.append(df0)
                    for ix,v in enumerate(save_cfg):
                        name0 = v
                        des = True
                        df_all_results.sort_values(by=name0, ascending=des, inplace=True)
                        df_all_results['name'] = name0
                        df_all_results['group'] = "G{:02d}".format(ix + 1)
                        cols = ['name'] + [k for k in df_all_results.keys() if k not in ['name']]

                        df0 = df_all_results[cols].tail(1).copy()
                        df_valid0.append(df0)

                    df_valid = pd.concat(df_valid0, ignore_index=True)

                    if len(df_valid) > 0:
                        df_valid = df_valid.drop_duplicates('total_return', keep='last')
                        top_5_results_path = os.path.join(SAVE_PATH, f'top_results.csv')
                        df_valid.to_csv(top_5_results_path, index=False, encoding='utf-8-sig')
                        logger.info(f" \n{df_valid}")
                        logger.info(f"✓ Top5结果已保存至: {top_5_results_path}")

                    else:
                        logger.warning("未找到有效的评估结果")

                else:
                    logger.warning("原始结果文件为空")

                return df_all_results,df_valid

            except Exception as e:
                logger.error(f"处理原始结果文件时出错: {e}")
                logger.error(traceback.format_exc())
                return pd.DataFrame(), pd.DataFrame()


        else:
            logger.warning("原始结果文件不存在:{}".format(raw_results_path))
            return pd.DataFrame(),pd.DataFrame()
    else:
        raise Exception(' 优化结果未保存，无法返回')

    return pd.DataFrame(),pd.DataFrame()




def run_test(
        cl_path,
        jz_data_dict,
        pos_data_dict: Dict[str, pd.Series] = None,
        mk_data_dict=None,
        backtest_config: Dict = {},
        is_plot: bool = True,
        direction: str = 'long',
        second_opt_config: Dict = None,
):
    """
    复检模式：读取 top_5_results.csv 中的组合，逐个计算组合指标
    （适配修复：原脚本写死 direction_long=False，导致 long 组合结果里 direction 标记错误；
      改为按 direction 参数推断 —— 不影响指标数值，仅修正标记）
    """
    df = pd.read_csv(cl_path)

    for names in df['stg_names'].tolist():
        stgs_list = eval(names)
        selected_names = stgs_list

        backtest_config['direction_long'] = (direction == 'long')  # 原：写死 False
        backtest_config["resample_rule"] = "1MS"

        # 获取策略净值序列
        selected_jz_series = {name: jz_data_dict[name] for name in selected_names}
        selected_pos_series = {name: pos_data_dict[name] for name in selected_names} if pos_data_dict else {}

        # 计算组合指标
        portfolio_metrics = compute_portfolio_metrics_from_jz(
                                selected_jz_series,
                                selected_pos_series,
                                mk_data_dict,
                                backtest_config,
            {},
                                is_plot,
                                second_opt_config,
                            )

        print(portfolio_metrics)

    return


# ==================== 主函数 ====================
def print_objectives_config_summary(objectives_config: List[Dict]):
    """打印当前优化配置的摘要（原脚本通过 globals() 反查 OBJECTIVES_CONFIG_* 变量名，改为直接传参）"""
    logger.info("="*80)
    logger.info("当前优化目标配置:")
    logger.info("="*80)

    logger.info(f"优化目标数量: {len(objectives_config)}")
    for i, obj in enumerate(objectives_config, 1):
        direction_str = "最大化" if obj['direction'] < 0 else "最小化"
        logger.info(f"  目标{i}: {obj['name']:20s} | {direction_str:6s} | 权重: {obj.get('weight', 1.0)}")

    logger.info("="*80)


def main(config: dict, code_id: str = "CLmain", direction: str = 'long'):
    """
    主流程（optimize 模式）：读CSV -> 批量回测 -> NSGA-II组合优化 -> top_5
    （适配：CSV_FILE_PATH/CHOOSE_N/OUTPUT_DIR/MK_DATA_PATHS/BACKTEST_CONFIG 等全局变量全部改由 config 提供）
    """
    logger.info("="*80)
    logger.info("策略组合优化选择脚本启动")
    logger.info(f"品种: {code_id}  方向: {direction}")
    logger.info("从N个策略中选择X个策略的组合进行优化")
    logger.info("="*80)

    # 打印当前优化配置
    print_objectives_config_summary(config["objectives_config"])
    # 创建输出目录
    output_dir = config["output_dir"]
    pp = config["look_in_dir"]

    m_list = config["m_list"]

    freq = config["frequency"]
    choose_n = config["choose_n"]
    label_save = config["objectives_config"][0].get('name')
    SAVE_PATH = os.path.join(output_dir,f"{freq}-{label_save}", f'{freq}-{direction}-{code_id}-{choose_n}')
    os.makedirs(SAVE_PATH, exist_ok=True)
    # 1. 读取策略名称（函数内部按 direction 就地修正 backtest_cfg['direction_long']）
    try:
        all_df = []
        for p in [os.path.join(pp, d) for d in os.listdir(pp) if fr'{freq}-{direction}' in d]:
            csv_path = os.path.join(p,rf'策略筛选实盘-{code_id}.csv' )
            print( os.path.join(p,rf'策略筛选实盘-{code_id}.csv' ))
            logger.info(f"正在读取CSV文件: {csv_path}")
            df = pd.read_csv(csv_path)
            if 'coin_name' in df.columns:
                df = df[df['coin_name'] == code_id]
            if 'group' in df.columns:
                df = df[df['group'] == direction]

            if '策略名称' not in df.columns:
                df['策略名称'] = df['cl_name']
            all_df.append(df)
            logger.info(f"读取到 {df.shape} 个策略")
        all_df = pd.concat(all_df)
        all_df.to_csv(os.path.join(SAVE_PATH, f'所有测试策略.csv'), index=False, encoding='utf-8-sig')
        strategy_names = all_df['策略名称'].unique().tolist()
        logger.info(f"最终读取到 {len(strategy_names)} 个策略")

        backtest_cfg = config["backtest_config"]
        if direction == 'long':
            backtest_cfg['direction_long'] = True
        elif direction == 'short':
            backtest_cfg['direction_long'] = False
        else:
            raise ValueError(f"无效的方向: {direction}")
    except Exception as e:
        logger.error(f"读取策略名称失败: {e}-{traceback.format_exc()}")
        return
    if len(strategy_names) < config["choose_n"]:
        logger.error(f"策略数量不足: {len(strategy_names)} < {config['choose_n']}")
        return

    logger.info(f"最终策略数量: {len(strategy_names)}")

    # 2. 设置回测时间范围（原脚本硬编码 datetime(2026,1,1)/datetime(2026,8,12)，收进 config）
    start_date = backtest_cfg['start_date']
    end_date = backtest_cfg['end_date']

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

        (all_stg_names, all_pos_df, all_jz_df), all_metrics = run_strategy_single(
                                        code_id=code_id,
                                        start=start_date,
                                        end=end_date,
                                        market_data_paths=config["mk_data_paths"],
                                        decoded_params=strategy_names,
                                        stg_name_list_cfg=strategy_config,
                                        backtest_config=backtest_cfg,
                                        m_list=m_list
                                    )
        logger.info(f"批量回测完成，成功回测 {len(all_stg_names)} 个策略")
        all_metrics_dict = {v['策略名称']: v for v in all_metrics}

    except Exception as e:
        logger.error(f"批量回测失败: {e}")
        logger.error(traceback.format_exc())
        return

    # 5. 提取每个策略的净值序列、持仓序列和指标数据
    logger.info("提取净值序列、持仓序列和指标数据...")
    metrics_data_dict = {}
    mk_data_dict = {k0: v0 for k0, v0 in all_jz_df.to_dict().items() if k0 in ['datetime', 'open', 'high', 'low', 'close', 'volume', ]}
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
        all_raw_df, df_valid = run_portfolio_optimization(
                    jz_data_dict=jz_data_dict,
                    pos_data_dict=pos_data_dict,
                    backtest_config=backtest_cfg,
                    objectives_config=config["objectives_config"],
                    save_cfg = config["save_cols"],
                    optimization_config=config["optimization_config"],
                    n_select=max(2, actual_choose_n),
                    output_dir=output_dir,
                    metrics_data_dict=metrics_data_dict,
                    mk_data_dict=mk_data_dict,
                    SAVE_PATH=SAVE_PATH,
                    debug_plot=config.get("debug_plot"),
                    num_processes=config.get("num_processes"),
                )

        def parse_to_g_df(df, inv0,  coin_name, direction,metrics_dict={}):
            import ast

            ACCOUNT_ID = "acc-003"  # account_id 固定占位值（另有用途）
            IS_RUN = 1  # is_run 固定值
            GROUP_FMT = "G{:02d}"  # 组名编号：第1个组合 -> 组名01，第2个 -> 组名02 ...

            # 组合级指标列 = 原表全部列，去掉 stg_names（其内容已拆到每行 cl_name）
            metric_cols = [c for c in df.columns if c != "stg_names"]
            if direction=='long':
                CL_CANSHU ="[1,1]"
            elif direction=='short':
                CL_CANSHU ="[1,-1]"
            else:
                CL_CANSHU ="[1,1]"
            rows = []
            for i, combo in df.iterrows():
                group = GROUP_FMT.format(i + 1)
                stg_list = ast.literal_eval(combo["stg_names"])
                metrics_dict0 = {c: combo[c] for c in metric_cols}
                for stg in stg_list:
                    rows.append({
                        "account_id": ACCOUNT_ID,
                        "group": group,
                        "direction": direction,
                        "coin_name": coin_name,
                        "inv0": inv0,
                        "cl_name": stg,
                        "cl_canshu": CL_CANSHU,
                        "is_run": IS_RUN,
                        **metrics_dict[stg],
                        **metrics_dict0
                    })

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
            os.makedirs(os.path.join(SAVE_PATH,"plt_show"), exist_ok=True)
            second_opt_config["plt_path"] = os.path.join(SAVE_PATH,"plt_show",f"{i}-{freq}-{code_id}-{direction}.png")
            selected_names = ast.literal_eval(combo["stg_names"])

            backtest_config['direction_long'] = (direction == 'long')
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


def maintest(config: dict, code_id: str = "CLmain", direction: str = 'long'):
    """主流程（recheck 模式）：批量回测 -> 复检 top_5_results.csv 中的组合（含 is_plot 二次优化对比图）"""
    logger.info("=" * 80)
    logger.info("策略组合优化选择脚本启动")
    logger.info(f"品种: {code_id}  方向: {direction}")
    logger.info("从N个策略中选择X个策略的组合进行优化")
    logger.info("=" * 80)

    # 打印当前优化配置
    print_objectives_config_summary(config["objectives_config"])
    # 创建输出目录
    output_dir = config["output_dir"]
    pp = config["look_in_dir"]
    label_save = config["objectives_config"][0].get('name')
    freq = config["frequency"]
    SAVE_PATH = os.path.join(output_dir,f"{freq}-{label_save}", f'{freq}-{direction}-{code_id}')
    os.makedirs(SAVE_PATH, exist_ok=True)
    logger.info(f"输出目录: {SAVE_PATH}")
    # 1. 读取策略名称（函数内部按 direction 就地修正 backtest_cfg['direction_long']）
    try:
        strategy_names = []
        config["recheck_cl_path"] = os.path.join(SAVE_PATH,rf"top_results.csv")

        all_df = pd.read_csv(config["recheck_cl_path"])
        stg_names = all_df['stg_names'] .to_list()
        for stg_names0 in stg_names:
            strategy_names.extend(eval(stg_names0))

        # all_df = pd.read_csv(os.path.join(SAVE_PATH, f'所有测试策略.csv'))
        strategy_names = list(set(strategy_names))
        logger.info(f"最终读取到 {len(strategy_names)} 个策略")

        backtest_cfg = config["backtest_config"]
        if direction == 'long':
            backtest_cfg['direction_long'] = True
        elif direction == 'short':
            backtest_cfg['direction_long'] = False
        else:
            raise ValueError(f"无效的方向: {direction}")
    except Exception as e:
        logger.error(f"读取策略名称失败: {e}")
        return

    if len(strategy_names) < config["choose_n"]:
        logger.error(f"策略数量不足: {len(strategy_names)} < {config['choose_n']}")
        return

    logger.info(f"最终策略数量: {len(strategy_names)}")

    # 2. 设置回测时间范围（原脚本硬编码 datetime(2026,1,1)/datetime(2026,8,12)，收进 config）
    start_date = backtest_cfg['start_date']
    end_date = backtest_cfg['end_date']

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

        (all_stg_names, all_pos_df, all_jz_df), all_metrics = run_strategy_single(
            code_id=code_id,
            start=start_date,
            end=end_date,
            market_data_paths=config["mk_data_paths"],
            decoded_params=strategy_names,
            stg_name_list_cfg=strategy_config,
            backtest_config=backtest_cfg
        )
        logger.info(f"批量回测完成，成功回测 {len(all_stg_names)} 个策略")
        all_metrics_dict = {v['策略名称']: v for v in all_metrics}
        print(pd.DataFrame(all_metrics))

    except Exception as e:
        logger.error(f"批量回测失败: {e}")
        logger.error(traceback.format_exc())
        return

    # 5. 提取每个策略的净值序列、持仓序列和指标数据
    logger.info("提取净值序列、持仓序列和指标数据...")
    metrics_data_dict = {}

    mk_data_dict = {k0: v0 for k0, v0 in all_jz_df.to_dict().items() if k0 in ['datetime', 'open', 'high', 'low', 'close', 'volume', ]}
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

    # 7. 复检 top_5 组合
    try:
        second_opt_config = config.get("second_opt_config")
        second_opt_config['opt_lable'] = code_id + "+"+direction
        run_test(config["recheck_cl_path"],
                 jz_data_dict=jz_data_dict,
                 pos_data_dict=pos_data_dict,
                 mk_data_dict=mk_data_dict,
                 backtest_config=backtest_cfg,
                 is_plot=config.get("recheck_is_plot", True),
                 direction=direction,
                 second_opt_config=second_opt_config,
                 )

    except Exception as e:
        logger.error(f"优化过程出错: {e}")
        logger.error(traceback.format_exc())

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
        debug_plot        : 优化过程实时绘图调试（默认关闭）
        enable_visualization: 结果可视化开关（原脚本 if False: 死块）
        enable_save_results : 保存 json/txt/csv 结果开关（原脚本未接线的函数）
        recheck_cl_path   : recheck 模式读取的 top_5_results.csv 路径
        recheck_is_plot   : recheck 模式是否弹出二次优化对比图
    """
    # 按模板生成行情数据路径（保持原脚本模板：D:\贵金属_data\comex_{symbol}_{frequency}.csv）
    config["mk_data_paths"] = {
        s: rf"D:\贵金属_data\comex_{config['frequency']}\comex_{s}_{config['frequency']}.csv"
        for s in config["code_ids"]
    }

    for code_id in config["code_ids"]:
        for direction in config["directions"]:
            if config.get("use_mode", "optimize") == "optimize":
                main(config, code_id, direction)
            else:
                print(f"正在处理 {code_id} {direction}...",config.get("use_mode", "optimize"))
                maintest(config, code_id, direction)

if __name__ == "__main__":
    code_ids = [
        "GCmain", "SImain", "CLmain", "HGmain",
        "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
        "ESmain", "NQmain",
    ][:1]
    
    if 1:
        frequency = "15min"
        backtest_config = {
            "transaction_cost": 0.0005,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值模式
            "resample_rule": "1MS",  # 重采样规则
            "direction_long": False,  # 运行时自动检测/按 direction 覆盖
            "start_date": datetime(2026, 1, 1 ,0,0,0),
            "end_date": datetime(2026, 9, 24,0,0,0),
        }
        r_dir = r'cal_func.'
        # m_list= [f"{r_dir}filter_pool1", f"{r_dir}entry_pool1",  f"{r_dir}exit_pool_2"]
        # m_list= [f"{r_dir}filter_pool_diy_kdj", f"{r_dir}entry_pool1", f"{r_dir}exit_pool_2"]
        m_list = [f"{r_dir}filter_pool_diy_all", f"{r_dir}entry_pool1", f"{r_dir}exit_pool_2"]
        m_list = [f"cal_func.filter_pool_trend_l", f"cal_func.entry_pool1", f"cal_func.exit_pool_2"]

        config = {
            "m_list" : m_list,
            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 10,
            "num_processes": 15, # ==0 ,不优化。==1，单进程优化  == >1 ,  多进程
            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 100,  # 种群大小
                "n_generations": 100,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },

            "objectives_config": [
                {'name': 'per_cm', 'direction': -1, 'weight': 1.0},  # 评分
                {'name': 'per_ret_mean', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': '26-09-01+总收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],

            # 本次运行的品种 × 方向
            "code_ids": code_ids[:],
            "directions": ["long", "short"][:],
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio',
                          'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                          'bar胜率%', '26-09-01+总收益率%', '26-08-01+总收益率%',"avg_correlation", "avg_pos_correlation"

                          ],

            # "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-927-trend",
            # "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-9-30-old",
            # "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-9-30-new",
            # "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化-15min-指标+止损-all-V330-20260901-all-8bp-9-30-new",

            "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-_trend_indicator_0+止损-8bp-test",
            "output_dir": rf"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化-15min-_trend_indicator_0-8bp-test",
            # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
            "second_opt_config": {
                "func_name": "second_opt_num_updn",
                "opt_lable": "second_opt_num_updn",
                "N1": 200,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0008,            # 二次信号(new_jz)回测费率
                "fees_raw": 0.0008,            # 原始组合持仓(jz_raw)回测费率
            },
            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)


        exit()

        config = {

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 10,
            "num_processes": 20,
            "optimization_config": {
                "population_size": 101,  # 种群大小
                "n_generations": 80,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                          'bar胜率%', '26-06-01+总收益率%',
                          '26-07-01+总收益率%', '26-08-01+总收益率%',
                          # '基因多样性', 'avg_correlation', 'avg_pos_correlation', 'mean_corr_pos', 'mean_corr_jz',
                          # 'per_mmd_max', 'max_drawdown', 'annualized_volatility','日波动率%','26-06-01+最大回撤%', '26-07-01+最大回撤%', '26-08-01+最大回撤%',
                          ],
            "objectives_config": [
                {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],
            "code_ids": [
                            "GCmain", "SImain", "CLmain", "HGmain",
                         "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                         "ESmain", "NQmain",
                        ][:],
            "directions": ["long", "short"][:],

            "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
            "second_opt_config": {
                "func_name": "second_opt_qt_updn",
                "opt_lable": "second_opt_qt_updn",
                "N1": 150,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0005,
                "fees_raw": 0.0005,
            },

            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)

        if 0:
            config = {

                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],


                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",




                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {
                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)
            config = {
                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'sharpe_ratio', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # # 全部品种（生成 mk_data_paths 行情路径模板）
                # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
                #                 "HSImain", "HTImain"],
                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",

                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)
            config = {
                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    {'name': 'total_return', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # # 全部品种（生成 mk_data_paths 行情路径模板）
                # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
                #                 "HSImain", "HTImain"],
                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                                "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                                "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",





                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)

    if 0:
        frequency = "15min"
        backtest_config = {
            "transaction_cost": 0.0005,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值模式
            "resample_rule": "1MS",  # 重采样规则
            "direction_long": False,  # 运行时自动检测/按 direction 覆盖
            "start_date": datetime(2026, 1, 1 ,0,0,0),
            "end_date": datetime(2026, 9, 14,0,0,0),
        }

        config = {

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 7,
            "num_processes": 0,
            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 100,  # 种群大小
                "n_generations": 200,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },

            "objectives_config": [
                {'name': 'per_cm', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'per_ret_mean', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],

            # 本次运行的品种 × 方向
            "code_ids": code_ids[:],
            "directions": ["long", "short"][:],
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                          'bar胜率%', '26-06-01+总收益率%','26-07-01+总收益率%', '26-08-01+总收益率%',

                          ],
            "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
            # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
            "second_opt_config": {
                "func_name": "second_opt_num_updn",
                "opt_lable": "second_opt_num_updn",
                "N1": 200,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0005,            # 二次信号(new_jz)回测费率
                "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
            },
            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)

        config = {

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 10,
            "num_processes": 20,
            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 100,  # 种群大小
                "n_generations": 200,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },

            # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
            "objectives_config": [
                # {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': 'per_cm', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'per_ret_mean', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                          'bar胜率%', '26-06-01+总收益率%',
                          '26-07-01+总收益率%', '26-08-01+总收益率%',
                          # '基因多样性', 'avg_correlation', 'avg_pos_correlation', 'mean_corr_pos', 'mean_corr_jz',
                          # 'per_mmd_max', 'max_drawdown', 'annualized_volatility','日波动率%','26-06-01+最大回撤%', '26-07-01+最大回撤%', '26-08-01+最大回撤%',
                          ],
            # 本次运行的品种 × 方向
            "code_ids": [
                            "CLmain", "HGmain", "GCmain", "SImain",
                         "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                         "ESmain", "NQmain",
                        ][:],
            "directions": ["long", "short"][:],

            "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
            # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
            "second_opt_config": {
                "func_name": "second_opt_qt_updn",
                "opt_lable": "second_opt_qt_updn",
                "N1": 200,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0005,            # 二次信号(new_jz)回测费率
                "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
            },
            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        # run_main(config)
        exit()

        config = {

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 10,
            "num_processes": 20,
            "optimization_config": {
                "population_size": 101,  # 种群大小
                "n_generations": 80,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                          'bar胜率%', '26-06-01+总收益率%',
                          '26-07-01+总收益率%', '26-08-01+总收益率%',
                          # '基因多样性', 'avg_correlation', 'avg_pos_correlation', 'mean_corr_pos', 'mean_corr_jz',
                          # 'per_mmd_max', 'max_drawdown', 'annualized_volatility','日波动率%','26-06-01+最大回撤%', '26-07-01+最大回撤%', '26-08-01+最大回撤%',
                          ],
            "objectives_config": [
                {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 1.0},       # 评分
                {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],
            "code_ids": [
                            "GCmain", "SImain", "CLmain", "HGmain",
                         "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                         "ESmain", "NQmain",
                        ][:],
            "directions": ["long", "short"][:],

            "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
            "second_opt_config": {
                "func_name": "second_opt_qt_updn",
                "opt_lable": "second_opt_qt_updn",
                "N1": 150,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0005,
                "fees_raw": 0.0005,
            },

            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)

        if 0:
            config = {

                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],


                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",




                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {
                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)
            config = {
                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'sharpe_ratio', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # # 全部品种（生成 mk_data_paths 行情路径模板）
                # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
                #                 "HSImain", "HTImain"],
                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",

                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)
            config = {
                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 18,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 81,  # 种群大小
                    "n_generations": 80,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    {'name': 'total_return', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 1.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # # 全部品种（生成 mk_data_paths 行情路径模板）
                # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
                #                 "HSImain", "HTImain"],
                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                                "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                                "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{frequency}-指标+止损-all-V330-20260101增强-优化diy_02",
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",





                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)

    if 0:
        frequency = "30min"
        backtest_config = {
            "transaction_cost": 0.0005,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值模式
            "resample_rule": "1MS",  # 重采样规则
            "direction_long": False,  # 运行时自动检测/按 direction 覆盖
            "start_date": datetime(2026, 6, 1),
            "end_date": datetime(2026, 9, 14),
        }
        code_list =  [
                         "GCmain", "SImain", "CLmain", "HGmain",
                         "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                         "ESmain", "NQmain",
                        ][:]
        # config = {
        #     # ==================== 基础配置 ====================
        #     "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        #     "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
        #     "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图
        #
        #     "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        #     "frequency":frequency,          # K线周期
        #
        #     "choose_n": 20,
        #     "num_processes": 20,
        #     # ==================== 优化配置 ====================
        #     "optimization_config": {
        #         "population_size": 75,  # 种群大小
        #         "n_generations": 100,  # 迭代代数
        #         "crossover_prob": 0.6,  # 交叉概率
        #         "mutation_prob": 0.4,  # 变异概率
        #     },
        #
        #     # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
        #     "objectives_config": [
        #         {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
        #         # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
        #         # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
        #         {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
        #         {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
        #     ],
        #
        #     # # 全部品种（生成 mk_data_paths 行情路径模板）
        #     # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
        #     #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
        #     #                 "HSImain", "HTImain"],
        #     # 本次运行的品种 × 方向
        #     "code_ids": [
        #                     "GCmain", "SImain", "CLmain", "HGmain",
        #                  "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
        #                  "ESmain", "NQmain",
        #                 ][:],
        #     "directions": ["long", "short"][:],
        #
        #     "look_in_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-30min-指标+止损-all-V330-20250701增强-优化diy_02",
        #     "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
        #
        #     # ==================== 回测配置 ====================
        #     "backtest_config": {
        #         "transaction_cost": 0.0005,   # 单边交易成本
        #         "rf": 0.00,                   # 无风险利率
        #         "jz_mode": "d",               # 净值模式
        #         "resample_rule": "1MS",       # 重采样规则
        #         "direction_long": False,       # 运行时自动检测/按 direction 覆盖
        #         "start_date": datetime(2025, 7, 1),
        #         "end_date": datetime(2026, 8, 25),
        #     },
        #
        #
        #
        #     # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
        #     "second_opt_config": {
        #
        #         "func_name": "second_opt_qt_updn",
        #         "opt_lable": "second_opt_qt_updn",
        #         "N1": 150,
        #         "param_grid": [[0.1, 0.2]],
        #         "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
        #         "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
        #     },
        #
        #     # 调试/可视化开关
        #     "debug_plot": {
        #         "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
        #         "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
        #     },
        #     "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
        #     "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        # }
        # run_main(config)
        #
        # config = {
        #     # ==================== 基础配置 ====================
        #     "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        #     "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
        #     "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图
        #
        #     "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        #     "frequency":frequency,          # K线周期
        #
        #     "choose_n": 20,
        #     "num_processes": 20,
        #     # ==================== 优化配置 ====================
        #     "optimization_config": {
        #         "population_size": 75,  # 种群大小
        #         "n_generations": 100,  # 迭代代数
        #         "crossover_prob": 0.6,  # 交叉概率
        #         "mutation_prob": 0.4,  # 变异概率
        #     },
        #
        #     # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
        #     "objectives_config": [
        #         # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
        #         {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
        #         # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
        #         {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
        #         {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
        #     ],
        #
        #     # # 全部品种（生成 mk_data_paths 行情路径模板）
        #     # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
        #     #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
        #     #                 "HSImain", "HTImain"],
        #     # 本次运行的品种 × 方向
        #     "code_ids": [
        #                     "GCmain", "SImain", "CLmain", "HGmain",
        #                  "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
        #                  "ESmain", "NQmain",
        #                 ][:],
        #     "directions": ["long", "short"][:],
        #
        #     "look_in_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-30min-指标+止损-all-V330-20250701增强-优化diy_02",
        #     "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",
        #
        #     # ==================== 回测配置 ====================
        #     "backtest_config": {
        #         "transaction_cost": 0.0005,   # 单边交易成本
        #         "rf": 0.00,                   # 无风险利率
        #         "jz_mode": "d",               # 净值模式
        #         "resample_rule": "1MS",       # 重采样规则
        #         "direction_long": False,       # 运行时自动检测/按 direction 覆盖
        #         "start_date": datetime(2025, 7, 1),
        #         "end_date": datetime(2026, 8, 25),
        #     },
        #
        #
        #
        #     # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
        #     "second_opt_config": {
        #
        #         "func_name": "second_opt_qt_updn",
        #         "opt_lable": "second_opt_qt_updn",
        #         "N1": 150,
        #         "param_grid": [[0.1, 0.2]],
        #         "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
        #         "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
        #     },
        #
        #     # 调试/可视化开关
        #     "debug_plot": {
        #         "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
        #         "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
        #     },
        #     "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
        #     "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        # }
        # run_main(config)
        config = {
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize'
            "frequency":frequency,          # K线周期

            "choose_n": 7,
            "num_processes": 20,
            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 100,  # 种群大小
                "n_generations": 200,  # 迭代代数
                "crossover_prob": 0.6,  # 交叉概率
                "mutation_prob": 0.4,  # 变异概率
            },
            'save_cols': ['total_return', 'annualized_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                                                                                                                                                                      'bar胜率%', '26-06-01+总收益率%',
                          '26-07-01+总收益率%', '26-08-01+总收益率%',
                          # '基因多样性', 'avg_correlation', 'avg_pos_correlation', 'mean_corr_pos', 'mean_corr_jz',
                          # 'per_mmd_max', 'max_drawdown', 'annualized_volatility','日波动率%','26-06-01+最大回撤%', '26-07-01+最大回撤%', '26-08-01+最大回撤%',
                          ],
            # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
            "objectives_config": [
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 2.0},  # 评分
                {'name': '基因多样性', 'direction': -1, 'weight': 1.0},  # 评分
                {'name': 'cl_min', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'sl_mean', 'direction': -1, 'weight': 1.0},  # 评分
                {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': 'mean_corr_jz', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
                {'name': 'mean_corr_pos', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],

            # # 全部品种（生成 mk_data_paths 行情路径模板）
            # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
            #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
            #                 "HSImain", "HTImain"],
            # 本次运行的品种 × 方向
            "code_ids": code_list,
            "directions": [ "short","long"][:],
            "look_in_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-30min-指标+止损-all-V330-20250701增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,



            # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
            "second_opt_config": {

                "func_name": "second_opt_qt_updn",
                "opt_lable": "second_opt_qt_updn",
                "N1": 150,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
            },

            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)
        # exit()

        config = {
            # ==================== 基础配置 ====================
            "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
            "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

            "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
            "frequency":frequency,          # K线周期

            "choose_n": 10,
            "num_processes": 20,
            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 100,
                "n_generations": 200,
                "crossover_prob": 0.6,
                "mutation_prob": 0.4,
            },
            'save_cols':['total_return', 'annualized_return',  'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'per_ret_mean', 'per_cm', 'bar_sl', '评分', 'cl_min', 'sl_mean',
                        'bar胜率%', '26-06-01+总收益率%', '26-07-01+总收益率%', '26-08-01+总收益率%',
                        # '基因多样性', 'avg_correlation', 'avg_pos_correlation', 'mean_corr_pos', 'mean_corr_jz',
                        # 'per_mmd_max', 'max_drawdown', 'annualized_volatility','日波动率%','26-06-01+最大回撤%', '26-07-01+最大回撤%', '26-08-01+最大回撤%',
                       ],
            # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
            "objectives_config": [
                {'name': '26-08-01+总收益率%', 'direction': -1, 'weight': 2.0},  # 评分
                {'name': '基因多样性', 'direction': -1, 'weight': 1.0},  # 评分
                {'name': 'cl_min', 'direction': -1, 'weight': 1.0},  # 评分
                # {'name': 'sl_mean', 'direction': -1, 'weight': 1.0},  # 评分
                {'name': 'per_mmd_max', 'direction': 1, 'weight': 1.0},  # 评分
                {'name': 'mean_corr_jz', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
                {'name': 'mean_corr_pos', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
            ],

            # # 全部品种（生成 mk_data_paths 行情路径模板）
            # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
            #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
            #                 "HSImain", "HTImain"],
            # 本次运行的品种 × 方向
            "code_ids":code_list,
            "directions": ["short","long", ][:],

            "look_in_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-30min-指标+止损-all-V330-20250701增强-优化diy_02",
            "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",

            # ==================== 回测配置 ====================
            "backtest_config": backtest_config,



            # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
            "second_opt_config": {

                "func_name": "second_opt_qt_updn",
                "opt_lable": "second_opt_qt_updn",
                "N1": 150,
                "param_grid": [[0.1, 0.2]],
                "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
            },

            # 调试/可视化开关
            "debug_plot": {
                "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
            },
            "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
            "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
        }
        run_main(config)

    if 0:
        frequency = "60min"
        backtest_config = {
            "transaction_cost": 0.0005,  # 单边交易成本
            "rf": 0.00,  # 无风险利率
            "jz_mode": "d",  # 净值模式
            "resample_rule": "1MS",  # 重采样规则
            "direction_long": False,  # 运行时自动检测/按 direction 覆盖
            "start_date": datetime(2025, 7, 1),
            "end_date": datetime(2026, 8, 25),
        }
        lookin_path = fr"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-60min-指标+止损-all-V330-20250701增强-优化diy_02"

        if False:

            config = {

                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 20,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 75,  # 种群大小
                    "n_generations": 100,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],


                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": lookin_path,
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",




                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)

            config = {
                # ==================== 回测配置 ====================
                "backtest_config": backtest_config,
                # ==================== 基础配置 ====================
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 20,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 75,  # 种群大小
                    "n_generations": 100,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    # {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'sharpe_ratio', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # # 全部品种（生成 mk_data_paths 行情路径模板）
                # "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                #                 "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain", "ESmain", "NQmain",
                #                 "HSImain", "HTImain"],
                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                             "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                             "ESmain", "NQmain",
                            ][:],
                "directions": ["long", "short"][:],

                "look_in_dir": lookin_path,
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",



                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {

                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)

        if True:
            config = {
                "backtest_config": backtest_config,
                "use_mode": "recheck",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果",
                "recheck_is_plot": True,  # 复检时是否弹出二次优化对比图

                "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
                "frequency":frequency,          # K线周期

                "choose_n": 20,
                "num_processes": 20,
                # ==================== 优化配置 ====================
                "optimization_config": {
                    "population_size": 75,  # 种群大小
                    "n_generations": 50,  # 迭代代数
                    "crossover_prob": 0.6,  # 交叉概率
                    "mutation_prob": 0.4,  # 变异概率
                },

                # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
                "objectives_config": [
                    {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},  # 最小化最大回撤
                    # {'name': '评分', 'direction': -1, 'weight': 1.0},       # 评分
                    # {'name': '基因多样性', 'direction': -1, 'weight': 1.0},       # 评分
                    {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},  # 最小化净值相关性
                    {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 2.0},  # 最小化持仓相关性
                ],

                # 本次运行的品种 × 方向
                "code_ids": [
                                "GCmain", "SImain", "CLmain", "HGmain",
                                "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                                "ESmain", "NQmain",
                            ][:4],
                "directions": ["long", "short"][:],

                "look_in_dir": lookin_path,
                "output_dir": r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\二次组合策略结果-优化diy_02",

                # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
                "second_opt_config": {
                    "func_name": "second_opt_qt_updn",
                    "opt_lable": "second_opt_qt_updn",
                    "N1": 150,
                    "param_grid": [[0.1, 0.2]],
                    "fees_new": 0.0006,            # 二次信号(new_jz)回测费率
                    "fees_raw": 0.0005,            # 原始组合持仓(jz_raw)回测费率
                },

                # 调试/可视化开关
                "debug_plot": {
                    "enable_realtime_plotting": False,   # 优化过程中实时查看选中策略净值（默认关闭，避免性能问题）
                    "plot_every_n_evaluations": 10,      # 每N次评估绘制一次
                },
                "enable_visualization": False,           # 结果可视化（净值曲线/Pareto散点/热图/雷达图；原脚本 if False: 关闭）
                "enable_save_results": False,            # 保存 best_solution.json / pareto_solutions.json / 策略列表 / 摘要csv
            }
            run_main(config)
