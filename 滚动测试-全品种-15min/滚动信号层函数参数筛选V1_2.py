"""
滚动信号层函数参数筛选 - 滚动窗口回测框架

对各类信号层（entry）函数在全量数据上预计算信号，
再按滚动窗口切分回测评价，筛选最佳参数组合。

主要优化点：
- 信号预计算：技术指标只算一次，后续按窗口切分
- 预切片 & 预分组：每个窗口只做一次 DataFrame 切片和 resample
- Numpy 优化信号绩效：避免 pandas 逐行操作
"""

import os
import sys
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from typing import Any, Dict, List, Tuple

import matplotlib as mpl
mpl.use('tkAgg')  # 必须在 pyplot 之前设置 backend
mpl.rcParams['font.family']='SimHei'  # 显示中文
mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

# 添加项目根目录到 Python 路径
PROJECT_ROOT = "D:/lizhaoxu/code/quick_backtest_3"
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

# 本地模块导入
from cal_func.indicators import *
from cal_func.entry_pool import *
from entry_all_param import test_entries_long, test_entries_short, test_entries_vol


# =====================================================================
# 全局配置
# =====================================================================

# 多进程配置
USE_MULTIPROCESSING = True       # 是否启用多进程加速（信号数量较多时建议开启）
MP_NUM_WORKERS = 20              # 多进程工作进程数

# 品种与频率配置
CODE_IDS = ["GCmain", "SImain", "CLmain", "HGmain", "ZSmain",
            "ZLmain", "ZMmain", "ZWmain", "ZCmain"][:]
FREQUENCY = "15min"

# 市场数据路径配置
frequency = FREQUENCY
MARKET_DATA_PATHS = {
    "GCmain": rf"D:\贵金属_data\comex_GCmain_{frequency}.csv",
    "SImain": rf"D:\贵金属_data\comex_SImain_{frequency}.csv",
    "CLmain": rf"D:\贵金属_data\comex_CLmain_{frequency}.csv",
    "HGmain": rf"D:\贵金属_data\comex_HGmain_{frequency}.csv",
    "ZSmain": rf"D:\贵金属_data\comex_ZSmain_{frequency}.csv",
    "ZLmain": rf"D:\贵金属_data\comex_ZLmain_{frequency}.csv",
    "ZMmain": rf"D:\贵金属_data\comex_ZMmain_{frequency}.csv",
    "ZWmain": rf"D:\贵金属_data\comex_ZWmain_{frequency}.csv",
    "ZCmain": rf"D:\贵金属_data\comex_ZCmain_{frequency}.csv",
    "USDCNH": rf"D:\IB_CTA_SYS\ib_data_sv\USDCNH_15m_UTC.csv",
}

# 测试时间范围
TEST_START = datetime(2025, 10, 1)
TEST_END = datetime(2026, 6, 30)

# 回测窗口模式配置
WINDOW_MODE = "rolling"  # 可选值: "rolling" (滚动窗口) | "full" (全量单窗口)
ROLL_MONTHS = 1       # 每次滚动的回看周期（月数），仅 rolling 模式生效
STEP_MONTHS = 1       # 每次滚动的步长（月数），仅 rolling 模式生效
TIME_LIST = [
    # ("2025-09-30 22:00:00", "2025-12-31 22:00:00"),
    ("2025-10-31 22:00:00", "2026-01-31 22:00:00"),
    ("2025-11-30 22:00:00", "2026-02-28 22:00:00"),
    ("2025-12-31 22:00:00", "2026-03-31 22:00:00"),
    ("2026-01-31 22:00:00", "2026-04-30 22:00:00"),
    ("2026-02-28 22:00:00", "2026-05-31 22:00:00"),
    ("2026-03-31 22:00:00", "2026-06-30 22:00:00"),
    # ("2026-04-30 22:00:00", "2026-12-31 22:00:00"),
    # ("2026-05-31 22:00:00", "2026-12-31 22:00:00"),
]
TIME_LIST = [
    ("2025-10-31 22:00:00", "2026-02-28 22:00:00"),
    ("2025-11-30 22:00:00", "2026-03-31 22:00:00"),
    ("2025-12-31 22:00:00", "2026-04-30 22:00:00"),
    ("2026-01-31 22:00:00", "2026-05-31 22:00:00"),
    ("2026-02-28 22:00:00", "2026-06-30 22:00:00"),
    # ("2026-04-30 22:00:00", "2026-12-31 22:00:00"),
    # ("2026-05-31 22:00:00", "2026-12-31 22:00:00"),
]
# TIME_LIST = [
#     ("2025-10-31 22:00:00", "2025-11-30 22:00:00"),
#     ("2025-11-30 22:00:00", "2025-12-31 22:00:00"),
#     ("2025-12-31 22:00:00", "2026-01-31 22:00:00"),
#     ("2026-01-31 22:00:00", "2026-02-28 22:00:00"),
#     ("2026-02-28 22:00:00", "2026-03-31 22:00:00"),
#     ("2026-03-31 22:00:00", "2026-04-30 22:00:00"),
#     ("2026-04-30 22:00:00", "2026-05-31 22:00:00"),
#     ("2026-05-31 22:00:00", "2026-06-30 22:00:00"),
# ]

# 数据缓冲配置
BUFFER_DAYS = 20      # 历史数据缓冲天数（用于指标预热）

# 输出目录
OUTPUT_DIR = r"D:\nick01\stg_multi_factor_nick\滚动测试-全品种-15min\滚动测试文件\entry_test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# 回测配置
BACKTEST_CONFIG = {
    "fees": 0.0002,
}

# 统计窗口/bar: 打分权重
STAT_WINDOWS = {20: 0.5, 40: 0.3, 60: 0.2}

# entry_name 筛选强过滤
SCORE_FILTERS = {"交易次数": ROLL_MONTHS * 4, }

# entry_name 筛选打分权重
SCORE_WEIGHTS = {"累计收益率%": 0.6, "稳定性": 0.4}

# entry_name 最多筛选参数
MAX_PARAMS = 2

# 相关性去重阈值：信号相关系数超过此值时，同簇只保留收益率最高者（越大组数越多）
CORR_THRESHOLD = 0.5

# 测试配置
TEST_ENTRIES = {**test_entries_long, **test_entries_short, **test_entries_vol}


# =====================================================================
# 市场数据加载
# =====================================================================

def load_market_data(
    code_id: str,
    start: datetime,
    end: datetime,
    market_data_paths: Dict[str, str],
    buffer_days: int,
) -> pd.DataFrame:
    """加载并准备市场数据（纯函数）

    读取 CSV 数据，移除时区，裁剪到 [start - buffer_days, end) 范围。

    Args:
        code_id: 品种标识（如 "GCmain"）
        start: 测试起始时间
        end: 测试结束时间
        market_data_paths: 品种 -> CSV 路径映射
        buffer_days: 历史数据缓冲天数（用于指标预热）

    Returns:
        包含 datetime/open/high/low/close/volume 的 DataFrame
    """
    market_path = market_data_paths.get(code_id)
    if market_path is None:
        raise ValueError(f"未找到 {code_id} 的市场数据路径")

    market_data = pd.read_csv(market_path)
    market_data["datetime"] = pd.to_datetime(
        market_data["candle_begin_time"]
    ).dt.tz_localize(None)
    market_data = market_data[
        ["datetime", "open", "high", "low", "close", "volume"]
    ].copy()

    buffer_start = start - pd.Timedelta(days=buffer_days)
    market_data = market_data[
        (market_data["datetime"] >= buffer_start)
        & (market_data["datetime"] < end)
    ].reset_index(drop=True)

    print(market_data.head(3))
    print(market_data.tail(3))

    return market_data


# =====================================================================
# Entry 信号预计算
# =====================================================================

def compute_entry_signals(
    market_df: pd.DataFrame,
    entry_func,
    entry_params: Tuple[Any],
) -> np.ndarray:
    """在全量市场数据上计算 entry 信号（只算一次）

    entry 函数计算的技术指标不依赖回测窗口，
    因此可以预先算好，后续按窗口切分做绩效评价。

    Args:
        market_df: 全量市场数据（含 buffer）
        entry_func: entry 函数
        entry_params: 参数列表

    Returns:
        np.ndarray: 信号数组，长度与 market_df 一致（float64）
    """
    return entry_func(market_df, *entry_params)


# =====================================================================
# 信号绩效计算（Numpy 优化）
# =====================================================================

def calculate_signal_performance(
    signal: np.ndarray,
    close: np.ndarray,
    datetime_arr: np.ndarray,
    fees: float,
    direction: str,
    windows: List[int],
    signal_id: str,
) -> Dict[str, Any]:
    """Numpy 优化版信号绩效计算

    计算信号点后的表现统计（未来 N 根 bar 的收益率分布）。

    Args:
        signal: 信号序列（boolean 或 0/1 数组）
        close: 收盘价序列
        datetime_arr: 时间序列
        windows: 统计窗口列表
        signal_id: 信号标识

    Returns:
        绩效指标字典
    """
    n = len(signal)
    if n == 0:
        return {}

    signal_bool = signal != 0
    n_signals = int(np.sum(signal_bool))

    metrics = {
        "策略名称": signal_id,
        "first_bar": datetime_arr[0],
        "end_bar": datetime_arr[-1],
        "交易次数": n_signals,
        "信号密度": float(round(n_signals / n, 3)) if n > 0 else 0.0,
    }

    for window in windows:
        prefix = f"w{window}_"

        # 判断有效信号数
        is_valid_signal = signal_bool.copy()
        is_valid_signal[n - window:] = 0
        valid_signals_num = np.sum(is_valid_signal)

        if valid_signals_num == 0:
            metrics.update({
                f"{prefix}有效信号数": 0,
                f"{prefix}累计收益率%": 0.0,
                # f"{prefix}平均收益率%": 0.0,
                # f"{prefix}收益标准差%": 0.0,
                f'{prefix}稳定性': 0.0,
                # f'{prefix}最大涨幅': 0.0,
                # f'{prefix}最大跌幅': 0.0,
                # f"{prefix}胜率%": 0.0,
                # f"{prefix}盈亏比": 0.0,
            })
        else:
            # 前移 close 计算未来收益
            pct_changes = np.zeros_like(close, dtype=np.float64)
            if direction == "long":
                pct_changes[:n - window] = (close[window:] / close[:n - window] - 1 - 2 * fees) * 100
            elif direction == "short":
                pct_changes[:n - window] = (close[window:] / close[:n - window] - 1 + 2 * fees) * 100
            elif direction == "vol":
                pct_changes[:n - window] = (close[window:] / close[:n - window] - 1) * 100
            else:
                raise ValueError(f"Invalid direction: {direction}")
            final_returns = pct_changes[is_valid_signal]
            sum_return = np.sum(final_returns)
            mean_return = np.mean(final_returns)
            std_return = np.std(final_returns)
            # 稳定性指标（变异系数CV = std/mean，稳定性 = 1/CV = mean/std）
            stability = mean_return / std_return if std_return > 1e-11 else 0.0

            # 未来 window 根 bar 的最大涨幅 / 最大跌幅
            future_windows = np.lib.stride_tricks.sliding_window_view(close[1:], window)
            max_changes = np.zeros_like(close, dtype=np.float64)
            min_changes = np.zeros_like(close, dtype=np.float64)
            max_changes[:n - window] = (future_windows.max(axis=1) / close[:n - window] - 1) * 100
            min_changes[:n - window] = (future_windows.min(axis=1) / close[:n - window] - 1) * 100
            final_max = max_changes[is_valid_signal]
            final_min = min_changes[is_valid_signal]
            mean_max = np.mean(final_max)
            mean_min = np.mean(final_min)

            profit_con = final_returns > 0
            loss_con = final_returns <= 0
            win_count = int(np.sum(profit_con))
            loss_count = int(np.sum(loss_con))
            trade_win_rate = win_count / valid_signals_num * 100
            avg_win = np.mean(final_returns[profit_con]) if win_count > 0 else 0.0
            avg_loss = np.mean(final_returns[loss_con]) if loss_count > 0 else 0.0
            profit_loss_ratio = -avg_win / avg_loss if avg_loss != 0 else 100

            metrics.update({
                f"{prefix}有效信号数": valid_signals_num,
                f"{prefix}累计收益率%": float(round(sum_return, 3)),
                # f"{prefix}平均收益率%": float(round(mean_return, 3)),
                # f"{prefix}收益标准差%": float(round(std_return, 3)),
                f'{prefix}稳定性': float(round(stability, 3)),
                # f'{prefix}最大涨幅': float(round(mean_max, 3)),
                # f'{prefix}最大跌幅': float(round(mean_min, 3)),
                # f"{prefix}胜率%": float(round(trade_win_rate, 3)),
                # f"{prefix}盈亏比": float(round(profit_loss_ratio, 3)),
            })

    return metrics


# =====================================================================
# 单信号评估
# =====================================================================

def evaluate_single_signal(entry_id, signal_arr, datetime_arr, close_arr, direction, fees, windows_dict) -> Dict[str, Any] | None:
    """评估单个信号在单个窗口内的表现

    Args:
        entry_id, signal_arr, datetime_arr, close_arr, direction, fees, windows_dict

    Returns:
        结果字典，若无有效结果则返回 None
    """
    windows = list(windows_dict.keys())

    # 全时段绩效
    all_metrics = calculate_signal_performance(signal_arr, close_arr, datetime_arr, fees, direction, windows, entry_id)
    if not all_metrics:
        return None

    return all_metrics


# =====================================================================
# 回测窗口生成
# =====================================================================

def generate_backtest_windows(
    start: datetime,
    end: datetime,
    mode: str = WINDOW_MODE,
    roll_months: int = ROLL_MONTHS,
    step_months: int = STEP_MONTHS,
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


# =====================================================================
# 筛选逻辑
# =====================================================================

def winsorize(df: pd.Series, qrange: list=[0.1, 0.9]) -> pd.Series:
    # 百分位去极值
    df_clean = df.replace([np.inf, -np.inf], np.nan).dropna()
    p = df_clean.quantile(qrange)
    return np.clip(df, p.iloc[0], p.iloc[1])

def normalize(df: pd.Series) -> pd.Series:
    # 归一化处理
    df_max = df.max()
    df_min = df.min()
    max_min = df_max - df_min
    return (df - df_min) / max_min if max_min != 0 else df

def standardize_series(rank_series: pd.Series) -> pd.Series:
    if True:
        rank_series = rank_series.rank(method="average", ascending=True)
    else:
        rank_series = winsorize(rank_series, qrange=[0.001, 0.999])
        rank_series = normalize(rank_series)
        rank_series = rank_series
    return rank_series

def evaluate_entries(
    results_df: pd.DataFrame,
    window_dict: Dict[int, float],
) -> pd.DataFrame:
    """针对单个滚动窗口的回测结果，筛选最佳 entry 参数组合

    Args:
        results_df: 该窗口内所有 entry 参数组合的回测结果
        window_dict: 窗口权重字典

    Returns:
        筛选后的最佳结果 DataFrame
    """
    if results_df.empty:
        return results_df

    # 强过滤
    cond_values = []
    for column_name, column_filter in SCORE_FILTERS.items():
        cond_series = results_df[column_name] > column_filter
        cond_values.append(cond_series)
    filter_cond = pd.DataFrame(cond_values).all(axis=0)
    _results_df = results_df[filter_cond].copy()

    # 打分
    total_scores = []
    total_returns = []
    for column_name, column_weight in SCORE_WEIGHTS.items():
        if column_name == "交易次数":
            rank_series = np.sqrt(_results_df[column_name])
            rank_series = standardize_series(rank_series) * column_weight
            total_scores.append(rank_series)
        else:
            window_scores = []
            for window, window_weight in window_dict.items():
                prefix = f"w{window}_"
                _column_name = prefix + column_name
                rank_series = _results_df[_column_name]
                rank_series = standardize_series(rank_series) * column_weight
                window_scores.append(rank_series)
            total_score = pd.DataFrame(window_scores).sum(axis=0) * window_weight
            total_scores.append(total_score)
            # 计算单窗口累计收益打分
            window_returns = _results_df[f'{prefix}累计收益率%'] * window_weight
            total_returns.append(window_returns)
    _results_df['score'] = pd.DataFrame(total_scores).sum(axis=0)
    _results_df['加权累计收益%'] = pd.DataFrame(total_returns).sum(axis=0)

    return _results_df

def select_by_correlation(
    results_df: pd.DataFrame,
    precomputed_signals: Dict,
    window_indices: np.ndarray,
    direction: str,
):
    # 相关性去重：对筛选后的信号做层次聚类，移除高相关信号
    entry_signals = {}
    for idx, row in results_df.iterrows():
        entry_id = row['策略名称']
        # 使用预位移后的窗口内信号
        entry_signals[idx] = precomputed_signals[entry_id][window_indices]
    entry_df = pd.DataFrame(entry_signals)
    entry_columns = entry_df.columns

    condensed_dist = pdist(entry_df.T, metric='correlation')  # 计算列与列之间的相关系数距离，返回只包含上三角部分的压缩距离矩阵
    linkage_mat = linkage(condensed_dist, method='average')  # 对距离矩阵执行层次聚类，返回链接矩阵
    entry_clusters = fcluster(linkage_mat, t=1 - CORR_THRESHOLD, criterion='distance')  # 从链接矩阵中切割出扁平聚类标签
    entry_clusters = pd.Series(entry_clusters, index=entry_columns)

    # 每个聚类只保留总收益率最高(long)/最低(short)的信号
    results_df['_cluster'] = results_df.index.map(entry_clusters)
    if direction == 'long':
        best_idx = results_df.dropna(subset=['_cluster']).groupby('_cluster')['加权累计收益%'].idxmax()
    else:
        best_idx = results_df.dropna(subset=['_cluster']).groupby('_cluster')['加权累计收益%'].idxmin()
    # 保留无聚类分配的行 + 每聚类最优行
    no_cluster = results_df[results_df['_cluster'].isna()].index
    keep_idx = no_cluster.union(best_idx)
    results_df = results_df.loc[keep_idx].drop(columns=['_cluster']).reset_index(drop=True)

    return results_df


# =====================================================================
# 主程序
# =====================================================================

def process_one_entry(
        entry_name,
        entry_params_config,
        market_df,
        backtest_windows,
        window_periods,
        fees,
        max_params):
    """单个 entry 的预计算 + 全窗口评估（多进程工作函数）

    将原来 main() 中内层循环整体封装，使每个 entry 可以独立并行执行。

    Args:
        entry_name,            # str
        entry_params_config,   # List[Tuple/List]
        market_df,              # pd.DataFrame
        backtest_windows,       # List[Tuple[pd.Timestamp, pd.Timestamp]]
        window_periods,         # Dict[str, np.ndarray]
        fees,                   # float
        max_params,             # int

    Returns:
        (entry_window_results, entry_precomputed_signals)
        - entry_window_results: List[pd.DataFrame]，该 entry 在所有窗口上的最佳参数
        - entry_precomputed_signals: Dict[str, np.ndarray]，仅包含被选中参数的预位移信号
    """

    entry_func = globals().get(entry_name)
    if entry_func is None:
        raise ValueError(f"  ✗ 未找到函数: {entry_name}")

    if entry_name in test_entries_long:
        direction = 'long'
    elif entry_name in test_entries_short:
        direction = 'short'
    elif entry_name in test_entries_vol:
        direction = 'vol'
    else:
        raise ValueError(f"  ✗ 未找到分类: {entry_name}")

    dt_arr = market_df["datetime"].values
    close_arr = market_df["close"].values
    param_column = "param_0"

    # 1) 预计算该 entry 下所有参数的信号
    precomputed_signals = {}
    for entry_params in entry_params_config:
        entry_params = tuple(entry_params)
        signal_arr = compute_entry_signals(
            market_df=market_df,
            entry_func=entry_func,
            entry_params=entry_params
        )
        precomputed_signals[entry_params] = signal_arr
    # print(f"  ✓ {entry_name}: {len(entry_params_config)} 组信号已计算")

    entry_window_results = []
    entry_precomputed_signals = {}
    for window_start, window_end in backtest_windows:
        if WINDOW_MODE == "full":
            window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}_full"
        else:
            window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"

        # 2) 对每个窗口评估
        window_indices = window_periods.get(window_label)
        if window_indices is None or len(window_indices) == 0:
            continue
        _datetime_arr = dt_arr[window_indices]
        _close_arr = close_arr[window_indices]

        window_eval_results = []
        for entry_params, signal_arr in precomputed_signals.items():
            entry_id = "^".join([entry_name] + [str(p) for p in entry_params])
            _signal_arr = signal_arr[window_indices]
            if np.all(_signal_arr == _signal_arr[0]):
                continue

            metrics = evaluate_single_signal(
                entry_id, _signal_arr, _datetime_arr, _close_arr, direction, fees, STAT_WINDOWS
            )
            if metrics is not None:
                # 添加 entry 信息
                metrics["entry_name"] = entry_name
                metrics["entry_params"] = entry_params
                for i, value in enumerate(entry_params):
                    metrics[f"param_{i}"] = value
                # 添加 window 信息
                metrics['window_start'] = window_start
                metrics['window_end'] = window_end
                metrics['window_label'] = window_label

                window_eval_results.append(metrics)

        if len(window_eval_results) == 0:
            # print(f"  ⚠ {entry_name}: 窗口 {window_label} 的信号评估无结果")
            continue
        # else:
        #     print(f"  ✓ {entry_name}: 窗口 {window_label} 开始过滤筛选打分")

        # 3) 对每个窗口强过滤和打分
        window_eval_results = pd.DataFrame(window_eval_results)
        window_eval_results = evaluate_entries(window_eval_results, STAT_WINDOWS)
        if window_eval_results.empty:
            # print(f"  ⚠ {entry_name}: 窗口 {window_label} 的强过滤筛选结果为空")
            continue
        # else:
        #     print(f"  ✓ {entry_name}: 窗口 {window_label} 开始排序选择最佳参数")

        # 4) 对每个窗口排序筛选最佳参数
        group_df = window_eval_results.sort_values(by='score', ascending=True).groupby(param_column)

        if direction == 'long':
            group_best = group_df.tail(1).sort_values(by='score', ascending=True).tail(max_params).copy()
            group_best['direction'] = 'long'
            entry_window_results.append(group_best)
            for p, id in zip(group_best["entry_params"], group_best["策略名称"]):
                entry_precomputed_signals[id] = precomputed_signals[p]
        elif direction == 'short':
            group_worst = group_df.head(1).sort_values(by='score', ascending=True).head(max_params).copy()
            group_worst['direction'] = 'short'
            entry_window_results.append(group_worst)
            for p, id in zip(group_worst["entry_params"], group_worst["策略名称"]):
                entry_precomputed_signals[id] = precomputed_signals[p]
        else:  # 'vol'
            group_best = group_df.tail(1).sort_values(by='score', ascending=True).tail(max_params).copy()
            group_best['direction'] = 'long'
            entry_window_results.append(group_best)
            for p, id in zip(group_best["entry_params"], group_best["策略名称"]):
                entry_precomputed_signals[id] = precomputed_signals[p]
            group_worst = group_df.head(1).sort_values(by='score', ascending=True).head(max_params).copy()
            group_worst['direction'] = 'short'
            entry_window_results.append(group_worst)
            for p, id in zip(group_worst["entry_params"], group_worst["策略名称"]):
                entry_precomputed_signals[id] = precomputed_signals[p]

    return entry_window_results, entry_precomputed_signals


def main():
    """主程序入口：信号评估 + 筛选（支持全量/滚动模式）"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 生成回测窗口
    backtest_windows = generate_backtest_windows(
        TEST_START, TEST_END, WINDOW_MODE, ROLL_MONTHS, STEP_MONTHS
    )
    if WINDOW_MODE == "full":
        print(f"回测模式: 全量回测，1 个窗口 [{TEST_START:%Y-%m-%d %H:%M:%S} ~ {TEST_END:%Y-%m-%d %H:%M:%S})")
    else:
        print(
            f"回测模式: 滚动回测，共 {len(backtest_windows)} 个窗口"
            f"（每 {STEP_MONTHS} 个月滚动一次，每次回看 {ROLL_MONTHS} 个月）："
        )
        for i, (ws, we) in enumerate(backtest_windows):
            print(f"  窗口 {i}: {ws:%Y-%m-%d %H:%M:%S} ~ {we:%Y-%m-%d %H:%M:%S}")

    for code_id in CODE_IDS:
        mode_label = "全量回测" if WINDOW_MODE == "full" else "滚动回测"
        print("\n" + "=" * 80)
        print(f"品种: {code_id}  —  {mode_label}")
        print("=" * 80)

        # --- 步骤1：加载市场数据，并切片滚动回测窗口 ---
        print("\n[1/3] 加载市场数据...")
        market_df = load_market_data(
            code_id=code_id,
            start=TEST_START,
            end=TEST_END,
            market_data_paths=MARKET_DATA_PATHS,
            buffer_days=BUFFER_DAYS,
        )

        print(f"✓ 品种: {code_id}  —  已加载 {len(market_df)} 条市场数据")

        dt_arr = market_df["datetime"].values

        # 预切片市场数据
        window_periods = {}
        for window_start, window_end in backtest_windows:
            if WINDOW_MODE == "full":
                window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}_full"
            else:
                window_label = f"{window_start:%Y%m%d}_{window_end:%Y%m%d}"

            # 预切片市场数据（每个窗口只做一次 DataFrame 切片）
            window_indices = np.where(
                (dt_arr >= np.datetime64(window_start))
                & (dt_arr < np.datetime64(window_end))
            )[0]
            if len(window_indices) == 0:
                print(f"  ⚠ 品种: {code_id}  —  窗口: {window_label} 切片无数据")
                continue
            else:
                window_periods[window_label] = window_indices
                # print(f"  ✓ 品种: {code_id}  —  窗口: {window_label} 切片完成")

        # --- 步骤2：计算并筛选 entry 信号 ---
        print("\n[2/3] 计算并筛选 entry 信号...")
        fees = BACKTEST_CONFIG.get('fees', 0.0005)

        worker_func = partial(
            process_one_entry,
            market_df=market_df,
            backtest_windows=backtest_windows,
            window_periods=window_periods,
            fees=fees,
            max_params=MAX_PARAMS
        )

        # 可选多进程并行评估
        all_entry_window_results = []
        all_entry_precomputed_signals = {}
        test_entries_num = len(TEST_ENTRIES)
        progress_bar = tqdm(total=test_entries_num, desc=f"品种: {code_id}")
        if USE_MULTIPROCESSING:
            def tianjia(results):
                entry_window_results, entry_precomputed_signals = results
                all_entry_window_results.extend(entry_window_results)
                all_entry_precomputed_signals.update(entry_precomputed_signals)
                progress_bar.update(1)

            pool = Pool(processes=MP_NUM_WORKERS)
            for entry_name, entry_params_config in TEST_ENTRIES.items():

                pool.apply_async(worker_func, args=(entry_name, entry_params_config),
                                 callback=partial(tianjia), error_callback=lambda e: print(f"Error occurred: {e}"), )
            pool.close()
            pool.join()
        else:
            # 单进程评估
            for entry_name, entry_params_config in TEST_ENTRIES.items():
                entry_window_results, entry_precomputed_signals = worker_func(entry_name, entry_params_config)
                all_entry_window_results.extend(entry_window_results)
                all_entry_precomputed_signals.update(entry_precomputed_signals)
                progress_bar.update(1)
        progress_bar.close()

        if len(all_entry_window_results) == 0:
            print(f"  ⚠ 品种: {code_id}  —  无结果")
            continue
        # else:
        #     print(f"  ✓ 品种: {code_id}  —  开始相关性去重")

        # --- 步骤3：相关性去重并保存 entry 信号 ---
        print("\n[3/3] 相关性去重并保存 entry 信号...")
        all_entry_window_results = pd.concat(
            all_entry_window_results, join='outer', ignore_index=True
        )
        all_window_best_df = []
        for window_label, window_df in all_entry_window_results.groupby('window_label'):
            window_indices = window_periods[window_label]

            window_best_df = []
            for direction, window_direction_df in window_df.groupby('direction'):

                window_best_num = len(window_direction_df)
                if window_best_num == 0:
                    print(f"  ⚠ 品种: {code_id}  —  窗口 {window_label} [{direction}] 无结果")
                    continue
                elif window_best_num == 1:
                    print(f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 只剩 1 个结果, 跳过相关性去重")
                else:
                    print(f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 有 {window_best_num} 个结果，开始按相关性去重")

                    # 按相关性去重
                    window_direction_df = select_by_correlation(
                        window_direction_df, all_entry_precomputed_signals, window_indices, direction)
                    print(
                        f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 相关性去重剩余 {len(window_direction_df)} 个结果 (阈值={CORR_THRESHOLD})")


                # # 跨函数对比
                # print(f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 各函数最佳表现:")
                # if direction == 'long':
                #     best_by_func = window_direction_df.loc[window_direction_df.groupby('entry_name')['score'].idxmax()]
                #     print(best_by_func[['entry_name', 'entry_params', '交易次数', '加权累计收益%']].sort_values(
                #         by='加权累计收益%', ascending=True).to_string(index=False))
                # else:
                #     best_by_func = window_direction_df.loc[window_direction_df.groupby('entry_name')['score'].idxmin()]
                #     print(best_by_func[['entry_name', 'entry_params', '交易次数', '加权累计收益%']].sort_values(
                #         by='加权累计收益%', ascending=False).to_string(index=False))

                window_best_df.append(window_direction_df)

            if not window_best_df:
                print(f"  ⚠   ✓ 品种: {code_id}  —  窗口 {window_label} 的 long 和 short 均无结果，跳过")
                continue
            # else:
            #     print(f"  ✓ 品种: {code_id}  —  窗口 {window_label} 开始保存结果")

            # 合并到最终结果
            window_best_df = pd.concat(window_best_df, join='outer', ignore_index=True)

            # # 保存结果
            # window_path = os.path.join(
            #     OUTPUT_DIR,
            #     f"{code_id}_entries_{window_label}.csv"
            # )
            # window_best_df.to_csv(
            #     window_path, index=False, encoding='utf-8-sig'
            # )
            # print(f"  ✓ 窗口 {window_label} 筛选结果已保存: {window_path}")

            all_window_best_df.append(window_best_df)

        # 汇总所有窗口的结果
        if not all_window_best_df:
            print(f"  ⚠   ✓ 品种: {code_id} 的所有窗口均无结果，跳过")
            continue
        # else:
        #     print(f"  ✓ 品种: {code_id} 开始汇总保存所有窗口结果")

        all_window_best_df = pd.concat(all_window_best_df, join='outer', ignore_index=True)
        all_window_best_df = all_window_best_df.sort_values(by=['window_label', 'direction', '策略名称'], ascending=True)

        window_path = os.path.join(
            OUTPUT_DIR,
            f"{code_id}_entries_{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{WINDOW_MODE}_{ROLL_MONTHS}_{STEP_MONTHS}_全量滚动窗口筛选结果_2.csv"
        )
        all_window_best_df.to_csv(
            window_path, index=False, encoding='utf-8-sig'
        )
        print(f"✓ 品种: {code_id}  —  全量滚动窗口筛选结果已保存: {window_path}")

        # print(f"✓ 品种: {code_id}  —  各窗口筛选数量:")
        # print(all_window_best_df.groupby('window_label').size().to_string())

        print("\n" + "=" * 80)
        print(f"✓ 品种: {code_id}  —  回测完成！")


if __name__ == "__main__":
    main()
