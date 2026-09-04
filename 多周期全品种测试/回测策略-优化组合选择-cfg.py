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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 优化回测_V3 import run_strategy_single

# Pymoo 多目标优化库导入
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.binx import BinomialCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.core.sampling import Sampling
from pymoo.config import Config
from pymoo.termination import get_termination

# 禁用 pymoo 编译警告
Config.warnings['not_compiled'] = False

# 配置 loguru 日志系统
logger.remove()
logger.add(sys.stderr, level="INFO")


# ==================== 自定义采样器 ====================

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
        choose_n0 = problem.n_select
        all_num = len(problem.jz_data_dict)
        start_idx = 0

        for _ in [0]:
            n_items = all_num
            end_idx = start_idx + n_items
            k = choose_n0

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
        choose_n0 = problem.n_select
        all_num = len(problem.jz_data_dict)

        start_idx = 0
        for _ in [0]:
            n_items = all_num
            k = choose_n0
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


# ==================== 指标计算 ====================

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
):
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
    fee_arr = fees * (
            is_open_pos.astype(np.float64) + is_close_pos.astype(np.float64)
    ) * np.abs(pos - prev_position)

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

    # --- 基础指标 ---
    total_return = jz_arr[-1] - 1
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
    'second_opt_std_updn': second_opt_std_updn,
}

# 二次优化默认配置（与原脚本硬编码一致：qt 窗口150 / 参数组合[0.1,0.2] / new费率万六 / raw费率万五）
SECOND_OPT_CONFIG_DEFAULT = {
    'func_name': 'second_opt_qt_updn',   # 可选 second_opt_mean_updn / second_opt_std_updn
    'N1': 150,
    'param_grid': [[0.1, 0.2]],          # 待遍历的 (n2, n3) 参数组合
    'fees_new': 0.0006,                  # 二次信号(new_jz)回测费率
    'fees_raw': 0.0005,                  # 原始组合持仓(jz_raw)回测费率
}


# ==================== 工具函数 ====================

def on_second_stg_run(dfjz, df_pos, mk_df, is_plot=0, second_opt_config: Dict = None):
    """
    组合二次处理：计算等权组合净值 portfolio_jz；
    is_plot=True 时遍历 second_opt_config['param_grid'] 做二次优化信号回测并绘图对比
    （适配：is_plot 由 eval_sec 透传进来，second_opt_config 由 config 提供）
    """
    if second_opt_config is None:
        second_opt_config = SECOND_OPT_CONFIG_DEFAULT

    jz_columns = [col for col in dfjz.columns if col.startswith('strategy_') or ("&" in col)]
    dfjz['portfolio_jz'] = dfjz[jz_columns].mean(axis=1)

    if is_plot:
        for (n2, n3) in second_opt_config['param_grid']:
            close = mk_df['close'].values
            open_ = mk_df['open'].values
            datetime_arr = mk_df['datetime'].values
            pos_columns = [col for col in df_pos.columns if col.startswith('strategy_') or ("&" in col)]
            df_pos['portfolio_pos'] = df_pos[pos_columns].mean(axis=1)
            if df_pos['portfolio_pos'].min() < 0:
                n3 = -n3

            func = SECOND_OPT_FUNCS[second_opt_config['func_name']]  # 原 eval(fanc_name)
            dfpos = func(df_pos.copy(), N1=second_opt_config['N1'], N2=n2, N3=n3)
            dfpos['pos'] = dfpos['pos'].shift().ffill().fillna(0)

            jz_arr1, res1 = basic_metricsv3(positions=dfpos['pos'].to_numpy(), close=close, open_=open_,
                                            datetime_arr=datetime_arr, strategy_name='new_jz',
                                            fees=second_opt_config['fees_new'], rf=0.00, jz_mode="d", time_start=None)
            dfjz['opt_jz'] = jz_arr1

            print(n2, n3, res1)

            if 1:

                dfpos['portfolio_pos'] = dfpos['portfolio_pos'].shift().ffill().fillna(0)
                jz_arr0, res0 = basic_metricsv3(positions=dfpos['portfolio_pos'].to_numpy(), close=close, open_=open_,
                                                datetime_arr=datetime_arr, strategy_name='jz_raw',
                                                fees=second_opt_config['fees_raw'], rf=0.00, jz_mode="d", time_start=None)
                dfjz['raw_jz'] = jz_arr0
                dfjz['datetime'] = mk_df['datetime']
                dfjz['close'] = mk_df['close']

                # 类型转换和排序
                dfjz['datetime'] = pd.to_datetime(dfjz['datetime'])
                dfjz = dfjz.sort_values('datetime').reset_index(drop=True)

                def recal(dfjz0, inv='1MS'):
                    grouper = pd.Grouper(key='datetime', freq=inv, closed='left')
                    dfjz0['opt_jz'] = dfjz0.groupby(grouper)['opt_jz'].transform(
                        lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
                    )
                    dfjz0['raw_jz'] = dfjz0.groupby(grouper)['raw_jz'].transform(
                        lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
                    )
                    dfjz0['close'] = dfjz0.groupby(grouper)['close'].transform(
                        lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
                    )
                    dfjz0['interval_start'] = dfjz0.groupby(grouper)['datetime'].transform('first')
                    return dfjz0

                dfjz0 = recal(dfjz.copy(), '1MS')

                import matplotlib
                # 确保使用交互式后端
                matplotlib.use('TkAgg', force=True)
                plt.title(rf"{second_opt_config['func_name']}-{n2},{n3}")
                plt.subplot(411)
                plt.plot(dfjz0['close'], label='close')
                plt.plot(dfjz0['opt_jz'], label='new')
                plt.plot(dfjz0['raw_jz'], label='raw')
                plt.vlines(dfjz0[dfjz0['interval_start'] == dfjz0['datetime']].index, 0.9, 1.1, linestyles="dashed", linewidth=1.1, colors='b')
                plt.xticks(mk_df.index[::300], mk_df['datetime'].dt.strftime('%Y-%m-%d')[::300], rotation=50)
                plt.legend()
                plt.subplot(412)
                plt.plot(close / close[0], label='close')
                plt.plot(dfjz['opt_jz'], label='new')
                plt.plot(dfjz['raw_jz'], label='raw')
                plt.xticks(mk_df.index[::300], mk_df['datetime'].dt.strftime('%Y-%m-%d')[::300], rotation=50)
                plt.legend()

                plt.subplot(413)
                plt.plot(dfpos['portfolio_pos'], label='portfolio_pos')
                plt.plot(dfpos['pos'] + 2, label='pos')
                plt.xticks(mk_df.index[::300], mk_df['datetime'].dt.strftime('%Y-%m-%d')[::300], rotation=50)

                plt.legend()
                plt.subplot(414)
                plt.text(0.01, 0.75, 'jz_raw:' + " |".join([f'{k.split("+")[-1]}:{v}' for k, v in res0.items()][3:-1]), ha='left', va='center', transform=plt.gca().transAxes)
                plt.text(0.01, 0.25, 'new_jz:' + " |".join([f'{k.split("+")[-1]}:{v}' for k, v in res1.items()][3:-1]), ha='left', va='center', transform=plt.gca().transAxes)
                plt.show()

    return dfjz, df_pos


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
    """
    从CSV文件中读取策略名称
    （适配：原脚本通过 global 改写 BACKTEST_CONFIG，改为就地更新调用方传入的 backtest_config 副本）
    """
    logger.info(f"正在读取CSV文件: {csv_path}")
    df = pd.read_csv(csv_path)
    if 'coin_name' in df.columns:
        df = df[df['coin_name'] == coin_name]
    if 'group' in df.columns:
        df = df[df['group'] == direction]

    # 按 direction 修正回测方向（与原脚本逻辑一致）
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
    """
    组合净值/持仓组装 + 二次处理
    （适配修复：原脚本调用 on_second_stg_run 时不传 is_plot，导致 opt_jz 列永远不生成、
      compute_portfolio_metrics_from_jz(is_plot=True) 取 opt_jz 时 KeyError 落入惩罚值；
      现将 is_plot 与 second_opt_config 透传，修通断链）
    """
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
    combined_jz, combined_pos = on_second_stg_run(combined_jz, combined_pos, mk_df, is_plot, second_opt_config)

    return combined_jz, combined_pos


def compute_portfolio_metrics_from_jz(
        jz_series_list,
        pos_series_list,
        mk_data_dict={},
        backtest_config={},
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
        combined_jz, combined_pos = eval_sec(jz_series_list, pos_series_list, mk_data_dict, backtest_config,
                                             is_plot, second_opt_config)
        jz_columns = [col for col in combined_jz.columns if col.startswith('strategy_') or ("&" in col)]
        if combined_jz['portfolio_jz'].isna().all() or len(combined_jz['portfolio_jz'].dropna()) < 2:
            logger.warning("组合净值数据不足，返回惩罚值")
            return res00

        # 使用metrics_from_jz计算组合指标
        portfolio_jz_series = combined_jz['portfolio_jz']
        if is_plot:
            portfolio_jz_series = combined_jz['opt_jz']  # 断链修复后，is_plot=True 时该列已生成

        portfolio_metrics_raw = metrics_from_jz(
            jz_series=portfolio_jz_series,
            time_series=mk_df['datetime'],
            strategy_name="portfolio",
            rf=backtest_config['rf'],
            time_start=None,
            annual_days=365,
        )

        if backtest_config['resample_rule']:
            for time_start, sub_df in mk_df.resample(backtest_config['resample_rule'], on='datetime', closed="left", label="left"):
                if sub_df['datetime'].max() - sub_df['datetime'].min() < pd.Timedelta(days=5):
                    continue

                sub_metrics = metrics_from_jz(
                    jz_series=portfolio_jz_series[sub_df.index],
                    time_series=mk_df['datetime'],
                    strategy_name="portfolio",
                    rf=backtest_config['rf'],
                    time_start=None,
                    annual_days=365
                )
                sub_metrics = {rf'{time_start.strftime("%y-%m-%d")}+{k}': v for k, v in sub_metrics.items() if k in ['总收益率%', '最大回撤%']}
                portfolio_metrics_raw.update(sub_metrics)

        # 计算策略间平均相关性
        if len(jz_columns) > 1:
            # 取上三角矩阵（不含对角线）的平均值
            correlation_matrix = combined_jz[jz_columns].pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_correlation = correlation_matrix.where(mask).stack().mean()
            correlation_matrix = combined_pos[jz_columns].pct_change().corr()
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
            avg_pos_correlation = correlation_matrix.where(mask).stack().mean()
        else:
            avg_correlation = 1.0
            avg_pos_correlation = 1.0

        # 转换为与原格式兼容的字典  metrics_from_jz 返回的键是中文，需要转换为英文键
        result = {
                'total_return': portfolio_metrics_raw.pop('总收益率%', 0.0),
                'annualized_return': portfolio_metrics_raw.pop('年化收益率%', 0.0),
                'max_drawdown': portfolio_metrics_raw.pop('最大回撤%', 0.0),
                'sharpe_ratio': portfolio_metrics_raw.pop('sharpe比率', 0.0),
                'sortino_ratio': portfolio_metrics_raw.pop('sortino比率', 0.0),
                'calmar_ratio': portfolio_metrics_raw.pop('calmar比率', 0.0),
                'annualized_volatility': portfolio_metrics_raw.pop('年化波动率%', 0.0),
                'avg_correlation': avg_correlation,
                'avg_pos_correlation': avg_pos_correlation,
                }
        result = {**result, **portfolio_metrics_raw, 'stg_names': jz_columns, 'direction': backtest_config['direction_long']}

        return result

    except Exception as e:
        logger.error(f"计算组合指标失败: {e}")
        logger.error(traceback.format_exc())
        # 返回惩罚值
        return res00

# ==================== 多目标优化问题 ====================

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
        metrics_data_dict: Dict[str, Dict] = None,   # {策略名称: 指标字典}
        save_dir_path: str = None,
        debug_plot: Dict = None,   # 调试绘图配置（原脚本全局变量 ENABLE_REALTIME_PLOTTING / PLOT_EVERY_N_EVALUATIONS）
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
            logger.info(f"  目标{i+1}: {obj['name']} ({direction_str}, 权重={obj.get('weight', 1.0)})")

    def _evaluate(self, X, out, *args, **kwargs):
        """评估目标函数 - 根据objectives_config动态计算"""
        n_samples = X.shape[0]
        result_all = []

        # 初始化目标函数值矩阵
        n_obj = len(self.objectives_config)
        F = np.zeros((n_samples, n_obj))

        # 约束值：选择数量约束（应该等于n_select）
        G = np.zeros((n_samples, 1))

        for i in range(n_samples):
            x = X[i, :]
            selected_indices = np.where(x > 0.5)[0]

            # 约束：选择数量必须严格等于n_select（使用绝对值约束）
            G[i, 0] = abs(len(selected_indices) - self.n_select)

            if len(selected_indices) < 2:
                # 如果选择的策略少于2个，给予惩罚值
                penalty_value = 999.0
                F[i, :] = [penalty_value if obj['direction'] > 0 else -penalty_value
                           for obj in self.objectives_config]
                continue

            # 获取选中的策略净值序列
            selected_jz_series = {self.strategy_names[idx]: self.jz_data_dict[self.strategy_names[idx]] for idx in selected_indices}

            # 获取选中的策略持仓序列（如果需要用于其他接口）
            if self.pos_data_dict and len(self.pos_data_dict) > 0:
                selected_pos_series = {self.strategy_names[idx]: self.pos_data_dict[self.strategy_names[idx]] for idx in selected_indices}
            else:
                selected_pos_series = None

            # 可选：调试模式下绘制选中策略的净值（config["debug_plot"] 控制，默认关闭）
            if self.debug_plot.get('enable_realtime_plotting') and (i % self.debug_plot.get('plot_every_n_evaluations', 10) == 0):
                try:
                    import matplotlib
                    matplotlib.use('TkAgg', force=True)
                    import matplotlib.pyplot as plt_plot
                    plt_plot.figure(figsize=(12, 6))
                    for jz0 in selected_jz_series.values():
                        plt_plot.plot(jz0.values, alpha=0.7, linewidth=1)
                    plt_plot.title(f'评估 #{i} - 选中{len(selected_jz_series)}个策略的净值')
                    plt_plot.xlabel('时间步')
                    plt_plot.ylabel('净值')
                    plt_plot.legend([f'策略{j}' for j in range(len(selected_jz_series))], fontsize=8)
                    plt_plot.grid(True, alpha=0.3)
                    plt_plot.show()
                    plt_plot.pause(0.5)
                    plt_plot.close()
                except Exception as e:
                    logger.warning(f"实时绘图失败: {e}")

            try:
                # 计算组合指标
                portfolio_metrics = compute_portfolio_metrics_from_jz(
                    selected_jz_series,
                    selected_pos_series,
                    self.mk_data_dict,
                    self.backtest_config,
                    is_plot=False
                )
                # 根据objectives_config动态计算目标函数值
                for obj_idx, obj_config in enumerate(self.objectives_config):
                    metric_name = obj_config['name']
                    direction = obj_config['direction']
                    weight = obj_config.get('weight', 1.0)

                    # 获取指标值
                    value = portfolio_metrics.get(metric_name, 0)

                    # 应用方向和权重
                    F[i, obj_idx] = value * direction * weight

                if portfolio_metrics.get('total_return', 0) > self.total_return_val:
                    result_all.append(portfolio_metrics)

            except Exception as e:
                errstr = traceback.format_exc()
                logger.warning(f"评估第{i}个解时出错: {e}\n{errstr}")
                # 给予惩罚值
                penalty_value = 999.0
                F[i, :] = [penalty_value if obj['direction'] > 0 else -penalty_value
                           for obj in self.objectives_config]
        res_df_all = pd.DataFrame(result_all)
        res_df_all.to_csv(self.save_raw_path, index=False, mode='a', header=not os.path.exists(self.save_raw_path))

        out["F"] = F
        out["G"] = G


# ==================== 主优化流程 ====================

def run_portfolio_optimization(
    jz_data_dict: Dict[str, pd.Series],
    backtest_config: Dict,
    objectives_config: List[Dict],
    optimization_config: Dict,
    n_select: int = 10,
    output_dir: str = None,
    pos_data_dict: Dict[str, pd.Series] = None,
    metrics_data_dict: Dict[str, Dict] = None,
    mk_data_dict=None,
    SAVE_PATH: str = None,
    debug_plot: Dict = None,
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
    )

    # 初始化算法
    algorithm = NSGA2(
        pop_size=optimization_config['population_size'],
        sampling=FixedSizeBinarySampling(n_select=n_select),  # 使用固定大小采样
        crossover=BinomialCrossover(prob=optimization_config['crossover_prob']),
        mutation=ConstrainedBitflipMutation(prob=optimization_config['mutation_prob']),
        eliminate_duplicates=True,
        repair=ConstrainedRepair(),
    )

    # 将algorithm对象传递给problem，使其在_evaluate中可以访问
    problem.algorithm = algorithm

    # 终止条件
    termination = get_termination("n_gen", optimization_config['n_generations'])

    # 运行优化
    logger.info("开始运行NSGA-II优化算法...")
    res = minimize(
        problem,
        algorithm,
        termination,
        verbose=True
    )

    logger.info("优化完成!")
    logger.info(f"找到 {len(res.X)} 个Pareto最优解")

    # 处理优化结果，生成best_solution和pareto_solutions
    strategy_names = list(jz_data_dict.keys())
    pareto_solutions = []
    best_solution = None

    for i, x in enumerate(res.X):
        selected_indices = np.where(x > 0.5)[0]
        n_selected = len(selected_indices)

        # 只处理满足约束的解（恰好n_select个策略）
        if n_selected == n_select:
            selected_names = [strategy_names[idx] for idx in selected_indices]

            # 获取策略净值序列
            selected_jz_series = {name: jz_data_dict[name] for name in selected_names}
            selected_pos_series = {name: pos_data_dict[name] for name in selected_names} if pos_data_dict else {}

            # 计算组合指标
            portfolio_metrics = compute_portfolio_metrics_from_jz(
                selected_jz_series,
                selected_pos_series,
                mk_data_dict,
                backtest_config
            )

            # 构建解对象
            solution = {
                'rank': i + 1,
                'selected_strategies': selected_names,
                'n_strategies': n_selected,
                'metrics': portfolio_metrics,
                'objectives': {obj_config['name']: float(res.F[i, j]) for j, obj_config in enumerate(objectives_config)}
            }

            pareto_solutions.append(solution)

    # 按 8 个维度各选一个代表组合
    best_solutions = []
    if pareto_solutions:

        # 第一组：越大越好的指标 -> max
        ms = ['total_return', 'sharpe_ratio', 'sortino_ratio', 'calmar_ratio', ]
        for c0 in ms:
            best_solution = max(pareto_solutions, key=lambda x: x['metrics'][c0])
            logger.info("="*80)
            logger.info(f"最优策略组合（Pareto前沿中{c0}最高）:")
            logger.info(f"策略数量: {len(best_solution['selected_strategies'])}:{best_solution['metrics']}")
            best_solutions.append(best_solution)

        # 第二组：越小越好的指标 -> min
        # 【适配修复】原脚本此处误用 max()，日志却写"最小"，实际取到的是最差组合；改为 min() 与语义一致
        ms = ['max_drawdown', 'annualized_volatility', 'avg_correlation', 'avg_pos_correlation', ]
        for c0 in ms:
            best_solution = min(pareto_solutions, key=lambda x: x['metrics'][c0])
            logger.info("="*80)
            logger.info(f"最优策略组合（Pareto前沿中{c0} 最小）:")
            logger.info(f"策略数量: {len(best_solution['selected_strategies'])}:{best_solution['metrics']}")
            best_solutions.append(best_solution)

    # 读取并处理 raw_results.csv 文件，选择最优的前5名结果
    if output_dir:
        raw_results_path = problem.save_raw_path

        if os.path.exists(raw_results_path):
            try:
                logger.info(f"正在读取原始结果文件: {raw_results_path}")

                # 读取所有历史评估结果
                df_all_results = pd.read_csv(raw_results_path)

                if len(df_all_results) > 0:
                    logger.info(f"共读取到 {len(df_all_results)} 条评估记录")

                    # 按卡玛比率排序，选择最优的前5名结果
                    df_valid = df_all_results[df_all_results['calmar_ratio'] < 999].copy()

                    if len(df_valid) > 0:
                        # 选择卡玛比率最高的前5个结果
                        top_5_results = df_valid.nlargest(5, 'calmar_ratio')

                        logger.info("="*80)
                        logger.info("卡玛比率最高的前5个结果:")
                        for idx, (row_idx, row) in enumerate(top_5_results.iterrows()):
                            logger.info(f"  排名{idx+1}: 卡玛比率={row['calmar_ratio']:.4f}, "
                                       f"夏普比率={row['sharpe_ratio']:.4f}, "
                                       f"年化收益={row['annualized_return']*100:.2f}%, "
                                       f"最大回撤={row['max_drawdown']*100:.2f}%")
                        logger.info("="*80)

                        # 保存top5结果
                        top_5_results_path = os.path.join(SAVE_PATH, f'top_5_results.csv')
                        top_5_results.to_csv(top_5_results_path, index=False, encoding='utf-8-sig')
                        logger.info(f"✓ Top5结果已保存至: {top_5_results_path}")

                    else:
                        logger.warning("未找到有效的评估结果（卡玛比率 < 999）")

                else:
                    logger.warning("原始结果文件为空")

            except Exception as e:
                logger.error(f"处理原始结果文件时出错: {e}")
                logger.error(traceback.format_exc())

    return best_solutions, pareto_solutions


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
                                is_plot,
                                second_opt_config,
                            )

        print(portfolio_metrics)

    return


def plot_generation_progress(gen_stats: pd.DataFrame, output_dir: str):
    """
    绘制优化过程中各代的表现进展
    （保留工具函数：当前主流程无逐代统计数据源，未接线；需要时外部构造 gen_stats 调用）
    """
    try:
        import matplotlib.pyplot as plt

        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('优化过程中各代表现进展', fontsize=16, fontweight='bold')

        generations = gen_stats.index

        # 1. 卡玛比率进展
        ax1 = axes[0, 0]
        ax1.plot(generations, gen_stats[('calmar_ratio', 'max')], 'b-o', label='最大值', linewidth=2)
        ax1.plot(generations, gen_stats[('calmar_ratio', 'mean')], 'g--s', label='平均值', linewidth=2)
        ax1.fill_between(generations,
                        gen_stats[('calmar_ratio', 'mean')] - gen_stats[('calmar_ratio', 'std')],
                        gen_stats[('calmar_ratio', 'mean')] + gen_stats[('calmar_ratio', 'std')],
                        alpha=0.2, color='green', label='±1标准差')
        ax1.set_xlabel('代数', fontsize=12)
        ax1.set_ylabel('卡玛比率', fontsize=12)
        ax1.set_title('卡玛比率进展', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # 2. 夏普比率进展
        ax2 = axes[0, 1]
        ax2.plot(generations, gen_stats[('sharpe_ratio', 'max')], 'r-o', label='最大值', linewidth=2)
        ax2.plot(generations, gen_stats[('sharpe_ratio', 'mean')], 'm--s', label='平均值', linewidth=2)
        ax2.set_xlabel('代数', fontsize=12)
        ax2.set_ylabel('夏普比率', fontsize=12)
        ax2.set_title('夏普比率进展', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        # 3. 有效解数量进展
        ax3 = axes[1, 0]
        ax3.bar(generations, gen_stats[('calmar_ratio', 'count')], color='steelblue', alpha=0.7, edgecolor='black')
        ax3.set_xlabel('代数', fontsize=12)
        ax3.set_ylabel('有效解数量', fontsize=12)
        ax3.set_title('各代有效解数量', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. 年化收益率和最大回撤进展
        ax4 = axes[1, 1]
        ax4_twin = ax4.twinx()

        line1 = ax4.plot(generations, gen_stats[('annualized_return', 'max')] * 100,
                        'g-o', label='最大年化收益率', linewidth=2)
        line2 = ax4_twin.plot(generations, gen_stats[('max_drawdown', 'min')] * 100,
                              'r-s', label='最小最大回撤', linewidth=2)

        ax4.set_xlabel('代数', fontsize=12)
        ax4.set_ylabel('年化收益率 (%)', fontsize=12, color='green')
        ax4_twin.set_ylabel('最大回撤 (%)', fontsize=12, color='red')
        ax4.set_title('收益率与回撤进展', fontsize=14, fontweight='bold')
        ax4.tick_params(axis='y', labelcolor='green')
        ax4_twin.tick_params(axis='y', labelcolor='red')
        ax4.grid(True, alpha=0.3)

        # 合并图例
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax4.legend(lines, labels, fontsize=10, loc='best')

        plt.tight_layout()
        progress_chart_path = os.path.join(output_dir, 'generation_progress.png')
        plt.savefig(progress_chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ 代数进展图已保存至: {progress_chart_path}")

    except Exception as e:
        logger.warning(f"绘制代数进展图时出错: {e}")
        logger.warning(traceback.format_exc())


def visualize_optimization_results(
    pareto_solutions: List[Dict],
    best_solution: Dict,
    output_dir: str,
    jz_data_dict: Dict[str, pd.Series]
):
    """可视化优化结果（净值曲线 / Pareto前沿散点矩阵 / 相关性热图 / 雷达图）"""
    logger.info("正在生成可视化图表...")

    try:
        # 1. 绘制最优组合的净值曲线
        if best_solution and len(best_solution['selected_strategies']) > 0:
            fig, ax = plt.subplots(figsize=(14, 7))

            # 绘制每个策略的净值
            for i, strategy_name in enumerate(best_solution['selected_strategies']):
                if strategy_name in jz_data_dict:
                    jz_series = jz_data_dict[strategy_name]
                    ax.plot(jz_series.values, alpha=0.3, linewidth=1, label=f'策略{i+1}: {strategy_name[:30]}')

            ax.set_xlabel('时间步', fontsize=12)
            ax.set_ylabel('净值', fontsize=12)
            ax.set_title('最优策略组合净值曲线', fontsize=14, fontweight='bold')
            ax.legend(fontsize=8, loc='best')
            ax.grid(True, alpha=0.3)

            # 添加统计信息
            info_text = f"年化收益: {best_solution['metrics']['annualized_return']*100:.2f}%\n"
            info_text += f"最大回撤: {best_solution['metrics']['max_drawdown']*100:.2f}%\n"
            info_text += f"夏普比率: {best_solution['metrics']['sharpe_ratio']:.4f}\n"
            info_text += f"卡玛比率: {best_solution['metrics']['calmar_ratio']:.4f}\n"
            info_text += f"平均相关性: {best_solution['metrics']['avg_correlation']:.4f}"

            ax.text(0.02, 0.98, info_text,
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'best_portfolio_nav.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("✓ 最优组合净值曲线已保存")

        # 2. 绘制Pareto前沿目标函数关系图
        if len(pareto_solutions) > 1:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Pareto前沿目标函数关系图', fontsize=16, fontweight='bold')

            # 提取目标函数值
            objectives = []
            for sol in pareto_solutions:
                objectives.append([
                    sol['metrics']['annualized_return'] * 100,
                    sol['metrics']['max_drawdown'] * 100,
                    sol['metrics']['sharpe_ratio'],
                    sol['metrics']['calmar_ratio'],
                    sol['metrics']['avg_correlation']
                ])

            objectives = np.array(objectives)
            obj_names = ['年化收益率%', '最大回撤%', '夏普比率', '卡玛比率', '平均相关性']

            # 绘制散点图矩阵
            for i in range(5):
                for j in range(5):
                    ax = axes[i // 3, i % 3] if i < 3 else axes[i // 3, i % 3 - 3]

                    if i == j:
                        # 对角线：直方图
                        ax.hist(objectives[:, i], bins=15, alpha=0.7, color='steelblue', edgecolor='black')
                        ax.set_xlabel(obj_names[i])
                        ax.set_ylabel('频数')
                    else:
                        # 非对角线：散点图
                        scatter = ax.scatter(objectives[:, j], objectives[:, i],
                                           c=range(len(objectives)), cmap='viridis',
                                           alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
                        ax.set_xlabel(obj_names[j])
                        ax.set_ylabel(obj_names[i])

                        # 标记最优解
                        if best_solution:
                            best_obj = [
                                best_solution['metrics']['annualized_return'] * 100,
                                best_solution['metrics']['max_drawdown'] * 100,
                                best_solution['metrics']['sharpe_ratio'],
                                best_solution['metrics']['calmar_ratio'],
                                best_solution['metrics']['avg_correlation']
                            ]
                            ax.scatter(best_obj[j], best_obj[i],
                                      c='red', s=200, marker='*',
                                      edgecolors='darkred', linewidths=2, zorder=10)

            # 删除多余的子图
            if len(axes.flat) > 5:
                for idx in range(5, len(axes.flat)):
                    fig.delaxes(axes.flat[idx])

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'pareto_front_objectives.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("Pareto前沿目标函数关系图已保存")

        # 3. 绘制策略相关性热图
        if best_solution and len(best_solution['selected_strategies']) > 1:
            # 准备净值数据
            selected_names = best_solution['selected_strategies']
            jz_matrix = pd.DataFrame()

            for name in selected_names:
                if name in jz_data_dict:
                    jz_matrix[name] = jz_data_dict[name]

            # 计算相关性矩阵
            correlation_matrix = jz_matrix.pct_change().corr()

            # 绘制热图
            fig, ax = plt.subplots(figsize=(10, 8))

            im = ax.imshow(correlation_matrix, cmap='RdYlBu_r', vmin=-1, vmax=1, aspect='auto')

            # 设置刻度
            strategy_labels = [f"策略{i+1}" for i in range(len(selected_names))]
            ax.set_xticks(range(len(selected_names)))
            ax.set_yticks(range(len(selected_names)))
            ax.set_xticklabels(strategy_labels, rotation=45, ha='right')
            ax.set_yticklabels(strategy_labels)

            # 添加数值标注
            for i in range(len(selected_names)):
                for j in range(len(selected_names)):
                    text = ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontsize=9)

            ax.set_title('策略组合相关性矩阵', fontsize=14, fontweight='bold', pad=15)
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('相关系数', rotation=270, labelpad=20)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("策略相关性热图已保存")

        # 4. 绘制前5个Pareto解的雷达图
        if len(pareto_solutions) >= 5:
            top5_solutions = pareto_solutions[:5]

            # 准备数据
            metrics_names = ['年化收益率%', '最大回撤%', '夏普比率', '卡玛比率']
            n_metrics = len(metrics_names)

            angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
            angles += angles[:1]  # 闭合雷达图

            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']

            for idx, sol in enumerate(top5_solutions):
                values = [
                    sol['metrics']['annualized_return'] * 100,
                    -sol['metrics']['max_drawdown'] * 100,  # 取负值，越小越好
                    sol['metrics']['sharpe_ratio'],
                    sol['metrics']['calmar_ratio']
                ]

                # 归一化
                values = np.array(values)
                normalized_values = (values - values.min()) / (values.max() - values.min() + 1e-8)
                normalized_values = normalized_values.tolist() + [normalized_values[0]]

                ax.plot(angles, normalized_values, 'o-', linewidth=2,
                       label=f"解{idx+1}", color=colors[idx])
                ax.fill(angles, normalized_values, alpha=0.15, color=colors[idx])

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metrics_names)
            ax.set_ylim(0, 1)
            ax.set_title('前5个Pareto解的雷达图比较', fontsize=14, fontweight='bold', pad=20)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
            ax.grid(True, linestyle='--', alpha=0.7)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'top5_solutions_radar.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info("雷达图已保存")

        logger.info("所有可视化图表生成完成!")

    except Exception as e:
        logger.error(f"生成可视化图表时出错: {e}")
        logger.error(traceback.format_exc())


def save_optimization_results(pareto_solutions: List[Dict], best_solution: Dict, output_dir: str,
                              config: dict = None, generation_history: List[Dict] = None):
    """
    保存优化结果到本地文件
    （适配：原脚本引用全局 CSV_FILE_PATH/CHOOSE_N/BACKTEST_CONFIG/OPTIMIZATION_CONFIG/OBJECTIVES_CONFIG，
      改为从 config 参数读取）
    """
    config = config or {}
    logger.info("正在保存优化结果...")

    try:
        # 1. 保存最优解详细信息
        if best_solution:
            best_solution_file = os.path.join(output_dir, 'best_solution.json')

            # 准备可序列化的数据
            best_data = {
                'selected_strategies': best_solution['selected_strategies'],
                'n_strategies': best_solution['n_strategies'],
                'metrics': {
                    'total_return': float(best_solution['metrics']['total_return']),
                    'annualized_return': float(best_solution['metrics']['annualized_return']),
                    'max_drawdown': float(best_solution['metrics']['max_drawdown']),
                    'sharpe_ratio': float(best_solution['metrics']['sharpe_ratio']),
                    'sortino_ratio': float(best_solution['metrics']['sortino_ratio']),
                    'calmar_ratio': float(best_solution['metrics']['calmar_ratio']),
                    'annualized_volatility': float(best_solution['metrics']['annualized_volatility']),
                    'avg_correlation': float(best_solution['metrics']['avg_correlation']),
                },
                'objectives': {k: float(v) for k, v in best_solution['objectives'].items()},
                'rank': best_solution['rank']
            }

            with open(best_solution_file, 'w', encoding='utf-8') as f:
                json.dump(best_data, f, indent=2, ensure_ascii=False)
            logger.info(f"✓ 最优解已保存: {best_solution_file}")

        # 2. 保存所有Pareto解
        pareto_solutions_file = os.path.join(output_dir, 'pareto_solutions.json')

        # 准备可序列化的数据
        pareto_data = []
        for sol in pareto_solutions:
            solution_data = {
                'rank': sol['rank'],
                'selected_strategies': sol['selected_strategies'],
                'n_strategies': sol['n_strategies'],
                'metrics': {
                    'total_return': float(sol['metrics']['total_return']),
                    'annualized_return': float(sol['metrics']['annualized_return']),
                    'max_drawdown': float(sol['metrics']['max_drawdown']),
                    'sharpe_ratio': float(sol['metrics']['sharpe_ratio']),
                    'sortino_ratio': float(sol['metrics']['sortino_ratio']),
                    'calmar_ratio': float(sol['metrics']['calmar_ratio']),
                    'annualized_volatility': float(sol['metrics']['annualized_volatility']),
                    'avg_correlation': float(sol['metrics']['avg_correlation']),
                },
                'objectives': {k: float(v) for k, v in sol['objectives'].items()}
            }
            pareto_data.append(solution_data)

        with open(pareto_solutions_file, 'w', encoding='utf-8') as f:
            json.dump(pareto_data, f, indent=2, ensure_ascii=False)
        logger.info(f"✓ Pareto前沿解已保存: {pareto_solutions_file} (共{len(pareto_data)}个解)")

        # 3. 保存最优解策略列表（便于复制使用）
        strategies_file = os.path.join(output_dir, 'best_strategies.txt')
        with open(strategies_file, 'w', encoding='utf-8') as f:
            f.write(f"最优策略组合 (共{len(best_solution['selected_strategies'])}个策略)\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"组合指标:\n")
            f.write(f"  年化收益率: {best_solution['metrics']['annualized_return']*100:.2f}%\n")
            f.write(f"  总收益率: {best_solution['metrics']['total_return']*100:.2f}%\n")
            f.write(f"  最大回撤: {best_solution['metrics']['max_drawdown']*100:.2f}%\n")
            f.write(f"  夏普比率: {best_solution['metrics']['sharpe_ratio']:.4f}\n")
            f.write(f"  索提诺比率: {best_solution['metrics']['sortino_ratio']:.4f}\n")
            f.write(f"  卡玛比率: {best_solution['metrics']['calmar_ratio']:.4f}\n")
            f.write(f"  平均相关性: {best_solution['metrics']['avg_correlation']:.4f}\n\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"策略列表:\n")
            for i, strategy in enumerate(best_solution['selected_strategies'], 1):
                f.write(f"{i}. {strategy}\n")
        logger.info(f"✓ 策略列表已保存: {strategies_file}")

        # 4. 保存Pareto解摘要到CSV
        pareto_summary_file = os.path.join(output_dir, 'pareto_solutions_summary.csv')
        summary_data = []
        for sol in pareto_solutions:
            summary_data.append({
                'rank': sol['rank'],
                'n_strategies': sol['n_strategies'],
                'total_return_%': sol['metrics']['total_return'] * 100,
                'annualized_return_%': sol['metrics']['annualized_return'] * 100,
                'max_drawdown_%': sol['metrics']['max_drawdown'] * 100,
                'sharpe_ratio': sol['metrics']['sharpe_ratio'],
                'sortino_ratio': sol['metrics']['sortino_ratio'],
                'calmar_ratio': sol['metrics']['calmar_ratio'],
                'annualized_volatility_%': sol['metrics']['annualized_volatility'] * 100,
                'avg_correlation': sol['metrics']['avg_correlation'],
            })

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(pareto_summary_file, index=False, encoding='utf-8-sig')
        logger.info(f"✓ Pareto解摘要已保存: {pareto_summary_file}")

        # 5. 保存配置信息
        config_file = os.path.join(output_dir, 'optimization_config.json')
        config_data = {
            'csv_file_path': config.get('csv_file_path'),
            'choose_n': config.get('choose_n'),
            'backtest_config': config.get('backtest_config'),
            'optimization_config': config.get('optimization_config'),
            'objectives_config': config.get('objectives_config'),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"✓ 优化配置已保存: {config_file}")

        # 6. 保存每一代的进化历史（真实指标）
        if generation_history and len(generation_history) > 0:
            generation_file = os.path.join(output_dir, 'generation_evolution.csv')
            gen_data = []
            for gen in generation_history:
                gen_info = {
                    'generation': gen['generation'],
                    'individual_idx': gen['individual_idx'],
                    'n_strategies': gen['n_strategies'],
                    # 真实指标
                    'total_return_%': gen['real_metrics']['total_return'] * 100,
                    'annualized_return_%': gen['real_metrics']['annualized_return'] * 100,
                    'max_drawdown_%': gen['real_metrics']['max_drawdown'] * 100,
                    'sharpe_ratio': gen['real_metrics']['sharpe_ratio'],
                    'sortino_ratio': gen['real_metrics']['sortino_ratio'],
                    'calmar_ratio': gen['real_metrics']['calmar_ratio'],
                    'avg_correlation': gen['real_metrics']['avg_correlation'],
                }
                gen_data.append(gen_info)

            gen_df = pd.DataFrame(gen_data)
            gen_df.to_csv(generation_file, index=False, encoding='utf-8-sig')
            logger.info(f"✓ 进化历史已保存: {generation_file} (共{len(generation_history)}条记录)")

            # 保存每一代选中的策略详情
            generation_strategies_file = os.path.join(output_dir, 'generation_strategies.json')
            simplified_history = []
            for gen in generation_history:
                simplified_history.append({
                    'generation': gen['generation'],
                    'individual_idx': gen['individual_idx'],
                    'selected_strategies': gen['selected_strategies'],
                    'real_metrics': gen['real_metrics']
                })
            with open(generation_strategies_file, 'w', encoding='utf-8') as f:
                json.dump(simplified_history, f, indent=2, ensure_ascii=False)
            logger.info(f"✓ 每一代策略详情已保存: {generation_strategies_file}")
        else:
            logger.warning("⚠ 没有进化历史数据可保存")

        logger.info("="*80)
        logger.info(f"所有结果已保存到目录: {output_dir}")
        logger.info("="*80)

    except Exception as e:
        logger.error(f"保存结果时出错: {e}")
        logger.error(traceback.format_exc())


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
    output_dir = setup_output_directory(config["output_dir"])

    # 0. 自动配置回测参数（每次运行用独立副本，从CSV路径检测方向）
    backtest_cfg = auto_configure_backtest_from_csv(config["csv_file_path"], {**config["backtest_config"]})

    # 1. 读取策略名称（函数内部按 direction 就地修正 backtest_cfg['direction_long']）
    try:
        strategy_names = read_strategy_names_from_csv(config["csv_file_path"], direction, code_id, backtest_cfg)
    except Exception as e:
        logger.error(f"读取策略名称失败: {e}")
        return

    if len(strategy_names) < config["choose_n"]:
        logger.error(f"策略数量不足: {len(strategy_names)} < {config['choose_n']}")
        return

    logger.info(f"为加快测试，限制策略数量为: {len(strategy_names)}")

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
        SAVE_PATH = os.path.join(output_dir, f'{code_id}-{direction}')
        os.makedirs(SAVE_PATH, exist_ok=True)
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
        best_solutions, pareto_solutions = run_portfolio_optimization(
                        jz_data_dict=jz_data_dict,
                        pos_data_dict=pos_data_dict,
                        backtest_config=backtest_cfg,
                        objectives_config=config["objectives_config"],
                        optimization_config=config["optimization_config"],
                        n_select=max(2, actual_choose_n),
                        output_dir=output_dir,
                        metrics_data_dict=metrics_data_dict,
                        mk_data_dict=mk_data_dict,
                        SAVE_PATH=SAVE_PATH,
                        debug_plot=config.get("debug_plot"),
                    )

        # 8. 输出最优结果（原脚本 if False: 死块，接线到 config["enable_visualization"]；
        #    is_plot 断链修复后，on_second_stg_run(...,True) 可正常弹出二次优化对比图）
        if best_solutions and config.get("enable_visualization", False):
            for best_solution in best_solutions:
                logger.info("="*80)
                logger.info("最优策略组合:")
                logger.info("="*80)

                combined_jz = pd.DataFrame()
                combined_pos = pd.DataFrame()
                for i, strategy in enumerate(best_solution['selected_strategies'], 1):
                    logger.info(f"{i}. {strategy}")
                    # 创建净值DataFrame
                    combined_jz[strategy] = jz_data_dict[strategy]
                    combined_pos[strategy] = pos_data_dict[strategy]

                combined_jz = combined_jz.ffill().fillna(1.0)
                combined_pos = combined_pos.ffill().fillna(0)

                mk_df = pd.DataFrame(mk_data_dict)
                combined_jz, combined_pos = on_second_stg_run(combined_jz, combined_pos, mk_df, True,
                                                              config.get("second_opt_config"))
                logger.info("="*80)
                logger.info("组合指标:")
                logger.info(f"年化收益率: {best_solution['metrics']['annualized_return']:.2f}%")
                logger.info(f"最大回撤: {best_solution['metrics']['max_drawdown']:.2f}%")
                logger.info(f"夏普比率: {best_solution['metrics']['sharpe_ratio']:.4f}")
                logger.info(f"索提诺比率: {best_solution['metrics']['sortino_ratio']:.4f}")
                logger.info(f"卡玛比率: {best_solution['metrics']['calmar_ratio']:.4f}")
                logger.info(f"平均相关性: {best_solution['metrics']['avg_correlation']:.4f}")
                logger.info("="*80)

        # 生成详细可视化图表（原脚本 if False: 关闭，接线到 config["enable_visualization"]）
        logger.info("正在生成可视化图表...")
        try:
            if config.get("enable_visualization", False):
                import matplotlib
                matplotlib.use('TkAgg', force=True)
                import matplotlib.pyplot as plt_final
                plt_final.rcParams['font.sans-serif'] = ['SimHei']
                plt_final.rcParams['axes.unicode_minus'] = False

                # 代表组合取 calmar 最高的 best_solutions[0]（原脚本用循环遗留变量，语义不明）
                best_solution = best_solutions[0] if best_solutions else None
                visualize_optimization_results(pareto_solutions, best_solution, output_dir, jz_data_dict)

                # 显示最优组合图表（交互式）
                if best_solution:
                    plt_final.figure(figsize=(14, 7))
                    selected_names = best_solution['selected_strategies']

                    # 绘制每个策略的净值
                    all_jzs = []
                    for i, strategy_name in enumerate(selected_names):
                        if strategy_name in jz_data_dict:
                            jz_series = jz_data_dict[strategy_name]
                            all_jzs.append(jz_series)
                            plt_final.plot(jz_series.values, alpha=0.4, linewidth=1, label=f'策略{i+1}')

                    # 绘制组合净值
                    plt_final.plot(np.mean(all_jzs, axis=0), linewidth=3, color='red', label='组合净值', alpha=0.8)

                    plt_final.xlabel('时间步', fontsize=12)
                    plt_final.ylabel('净值', fontsize=12)
                    plt_final.title('最优策略组合净值曲线（可关闭窗口继续）', fontsize=14, fontweight='bold')
                    plt_final.legend(fontsize=8, loc='best')
                    plt_final.grid(True, alpha=0.3)

                    # 添加统计信息
                    info_text = f"收益率: {best_solution['metrics']['total_return']:.2f}%\n"
                    info_text += f"年化收益: {best_solution['metrics']['annualized_return']:.2f}%\n"
                    info_text += f"最大回撤: {best_solution['metrics']['max_drawdown']:.2f}%\n"
                    info_text += f"夏普比率: {best_solution['metrics']['sharpe_ratio']:.4f}\n"
                    info_text += f"卡玛比率: {best_solution['metrics']['calmar_ratio']:.4f}"

                    plt_final.text(0.02, 0.98, info_text,
                               transform=plt_final.gca().transAxes, fontsize=10,
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                    plt_final.tight_layout()
                    plt_final.show()
                    logger.info("✓ 交互式图表已显示（关闭图表窗口后脚本继续）")

        except Exception as e:
            logger.error(f"交互式图表显示失败: {e}")
            logger.warning("图表已保存到文件，可以手动查看")

        # 保存优化结果（原脚本未调用 save_optimization_results，接线到 config["enable_save_results"]）
        if config.get("enable_save_results", False) and best_solutions:
            # 代表组合取 calmar 最高的 best_solutions[0]
            save_optimization_results(pareto_solutions, best_solutions[0], output_dir, config)

        logger.info("优化完成!")

    except Exception as e:
        logger.error(f"优化过程出错: {e}")
        logger.error(traceback.format_exc())


def maintest(config: dict, code_id: str = "CLmain", direction: str = 'long'):
    """主流程（recheck 模式）：批量回测 -> 复检 top_5_results.csv 中的组合（含 is_plot 二次优化对比图）"""
    logger.info("="*80)
    logger.info("策略组合优化选择脚本启动（复检模式）")
    logger.info(f"品种: {code_id}  方向: {direction}")
    logger.info("="*80)

    # 打印当前优化配置
    print_objectives_config_summary(config["objectives_config"])

    # 创建输出目录
    output_dir = setup_output_directory(config["output_dir"])

    # 0. 自动配置回测参数（每次运行用独立副本）
    backtest_cfg = auto_configure_backtest_from_csv(config["csv_file_path"], {**config["backtest_config"]})

    # 1. 读取策略名称
    try:
        strategy_names = read_strategy_names_from_csv(config["csv_file_path"], direction, code_id, backtest_cfg)
    except Exception as e:
        logger.error(f"读取策略名称失败: {e}")
        return

    if len(strategy_names) < config["choose_n"]:
        logger.error(f"策略数量不足: {len(strategy_names)} < {config['choose_n']}")
        return

    logger.info(f"为加快测试，限制策略数量为: {len(strategy_names)}")

    # 2. 设置回测时间范围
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
        SAVE_PATH = os.path.join(output_dir, f'{code_id}')
        os.makedirs(SAVE_PATH, exist_ok=True)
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
        run_test(config["recheck_cl_path"],
                 jz_data_dict=jz_data_dict,
                 pos_data_dict=pos_data_dict,
                 mk_data_dict=mk_data_dict,
                 backtest_config=backtest_cfg,
                 is_plot=config.get("recheck_is_plot", True),
                 direction=direction,
                 second_opt_config=config.get("second_opt_config"),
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
        s: rf"D:\贵金属_data\comex_{s}_{config['frequency']}.csv"
        for s in config["all_symbols"]
    }

    for code_id in config["code_ids"]:
        for direction in config["directions"]:
            if config.get("use_mode", "optimize") == "optimize":
                main(config, code_id, direction)
            else:
                maintest(config, code_id, direction)


if __name__ == "__main__":

    config = {
        # ==================== 基础配置 ====================
        "use_mode": "optimize",        # 'optimize' -> main（NSGA-II组合优化+top5） | 'recheck' -> maintest（复检top_5组合）
        "frequency": "15min",          # K线周期

        # 全部品种（生成 mk_data_paths 行情路径模板）
        "all_symbols": ["GCmain", "SImain", "CLmain", "HGmain",
                        "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
                        "HSImain", "HTImain", "ESmain", "NQmain"],
        # 本次运行的品种 × 方向
        "code_ids": ["HGmain", "CLmain"],
        "directions": ["long", "short"],

        # 候选策略CSV（策略筛选_分组模式_cfg.py 的 no_ui 模式产出）
        "csv_file_path": r"D:\nick01\stg_multi_factor_nick\多周期全品种测试\15min-2026-03-01_2026-07-30-指标+止损-v3-结果\15min_strategy_real-多stop-铜油.csv",

        # 输出目录
        "output_dir": r"D:\nick01\stg_multi_factor_nick\多周期全品种测试\铜油-策略组合优化结果-test",

        # 组合优化的目标策略数量（从候选中选X个）
        "choose_n": 15,

        # ==================== 回测配置 ====================
        "backtest_config": {
            "transaction_cost": 0.0005,   # 单边交易成本
            "rf": 0.00,                   # 无风险利率
            "jz_mode": "d",               # 净值模式
            "resample_rule": "1MS",       # 重采样规则
            "direction_long": None,       # 运行时自动检测/按 direction 覆盖
            "start_date": datetime(2026, 1, 1),
            "end_date": datetime(2026, 8, 12),
        },

        # ==================== 优化配置 ====================
        "optimization_config": {
            "population_size": 10,        # 种群大小
            "n_generations": 20,          # 迭代代数
            "crossover_prob": 0.9,       # 交叉概率
            "mutation_prob": 0.15,        # 变异概率
        },

        # 优化目标（direction: -1最大化 / 1最小化；weight: 权重）
        "objectives_config": [
            {'name': 'max_drawdown', 'direction': 1, 'weight': 1.0},       # 最小化最大回撤
            {'name': 'avg_correlation', 'direction': 1, 'weight': 2.0},    # 最小化净值相关性
            {'name': 'avg_pos_correlation', 'direction': 1, 'weight': 1.0},  # 最小化持仓相关性
        ],

        # 二次优化配置（on_second_stg_run is_plot 分支；func_name 可选 second_opt_mean_updn/second_opt_qt_updn/second_opt_std_updn）
        "second_opt_config": {
            "func_name": "second_opt_qt_updn",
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

        # ==================== recheck 模式配置 ====================
        "recheck_cl_path": r"D:\nick01\stg_multi_factor_nick\多周期全品种测试\铜油-策略组合优化结果-test\optimization_20260818\CLmain-long\top_5_results.csv",
        "recheck_is_plot": True,                 # 复检时是否弹出二次优化对比图
    }

    # 主入口
    run_main(config)
