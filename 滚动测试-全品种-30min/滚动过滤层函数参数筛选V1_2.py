"""
滚动过滤层函数参数筛选 - 滚动窗口回测框架

对各类过滤层（filter）函数在全量数据上预计算信号，
再按滚动窗口切分回测评价，筛选最佳参数组合。

主要优化点：
- 信号预计算：技术指标只算一次，后续按窗口切分
- 预切片 & 预分组：每个窗口只做一次 DataFrame 切片和 resample
- Numpy 优化回测指标：避免 pandas 逐行操作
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
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

# 添加项目根目录到 Python 路径
PROJECT_ROOT = r"D:\nick01\stg_multi_factor_nick\滚动测试-全品种-15min"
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
from cal_func.new.filter_pool import *
from filter_all_param import test_filters_long, test_filters_short, test_filters_vol


# =====================================================================
# 全局配置
# =====================================================================

# 多进程配置
USE_MULTIPROCESSING = True       # 是否启用多进程加速（信号数量较多时建议开启）
MP_NUM_WORKERS = 8              # 多进程工作进程数（降低至4避免内存溢出）


# 品种与频率配置
CODE_IDS = ["GCmain", "SImain", "CLmain", "HGmain", "ZSmain",
            "ZLmain", "ZMmain", "ZWmain", "ZCmain"][:]
FREQUENCY = "30min"

# 市场数据路径配置
frequency = FREQUENCY
MARKET_DATA_PATHS = {
    "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
    "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
    "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
    "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
    "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
    "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
    "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
    "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
    "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
    "USDCNH": rf"D:\IB_CTA_SYS\ib_data_sv\USDCNH_15m_UTC.csv",
}

# 测试时间范围
TEST_START = datetime(2025, 10, 1)
TEST_END = datetime(2026, 7, 1)
WINDOW_MODE = "rolling"  # 可选值: "rolling" (滚动窗口) | "full" (全量单窗口)
ROLL_MONTHS = 4       # 每次滚动的回看周期（月数），仅 rolling 模式生效
STEP_MONTHS = 1       # 每次滚动的步长（月数），仅 rolling 模式生效
TIME_LIST0 = [
    # ("2025-09-30 22:00:00", "2025-12-31 22:00:00"),
    # ("2025-10-31 22:00:00", "2026-01-31 22:00:00"),
    ("2025-11-30 22:00:00", "2026-02-28 22:00:00"),
    ("2025-12-31 22:00:00", "2026-03-31 22:00:00"),
    ("2026-01-31 22:00:00", "2026-04-30 22:00:00"),
    ("2026-02-28 22:00:00", "2026-05-31 22:00:00"),
    ("2026-03-31 22:00:00", "2026-06-30 22:00:00"),
    # ("2026-04-30 22:00:00", "2026-12-31 22:00:00"),
    # ("2026-05-31 22:00:00", "2026-12-31 22:00:00"),
]
TIME_LIST = [
    # ("2025-10-31 22:00:00", "2026-02-28 22:00:00"),
    ("2025-11-30 22:00:00", "2026-03-31 22:00:00"),
    ("2025-12-31 22:00:00", "2026-04-30 22:00:00"),
    ("2026-01-31 22:00:00", "2026-05-31 22:00:00"),
    ("2026-02-28 22:00:00", "2026-06-30 22:00:00"),
    # ("2026-04-30 22:00:00", "2026-12-31 22:00:00"),
    # ("2026-05-31 22:00:00", "2026-12-31 22:00:00"),
]
TIME_LIST0 = [
    # ("2025-10-31 22:00:00", "2025-11-30 22:00:00"),
    # ("2025-11-30 22:00:00", "2025-12-31 22:00:00"),
    ("2025-12-31 22:00:00", "2026-01-31 22:00:00"),
    ("2026-01-31 22:00:00", "2026-02-28 22:00:00"),
    ("2026-02-28 22:00:00", "2026-03-31 22:00:00"),
    ("2026-03-31 22:00:00", "2026-04-30 22:00:00"),
    ("2026-04-30 22:00:00", "2026-05-31 22:00:00"),
    ("2026-05-31 22:00:00", "2026-06-30 22:00:00"),
]
# 数据缓冲配置
BUFFER_DAYS = 10     # 历史数据缓冲天数（10min数据：500天≈72000条，支持长周期嵌套指标）
OUTPUT_DIR = rf"{os.path.dirname(__file__)}\滚动测试文件\filter_test_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 回测配置
BACKTEST_CONFIG = {
    "pos_mode": 9,
    "fees": 0.0002   # 0.0005
}

# filter_name 筛选强过滤
SCORE_FILTERS = {"交易次数": ROLL_MONTHS * 3, }

# filter_name 筛选打分权重
SCORE_WEIGHTS = {"累计收益率%": 0.5, "稳定性": 0.5}

# filter_name 最多筛选参数
MAX_PARAMS = 3

# 相关性去重阈值：信号相关系数超过此值时，同簇只保留收益率最高者（越大组数越多）
CORR_THRESHOLD = 0.75

# 测试配置
TEST_FILTERS = {**test_filters_long, **test_filters_short, **test_filters_vol}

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
# Filter 信号预计算
# =====================================================================

def compute_filter_signals(
    market_df: pd.DataFrame,
    filter_func,
    filter_params: Tuple[Any],
    pos_mode: int,
) -> np.ndarray:
    """在全量市场数据上计算 filter 信号（只算一次）

    filter 函数计算的技术指标不依赖回测窗口，
    因此可以预先算好，后续按窗口切分做回测评价。

    Args:
        market_df: 全量市场数据（含 buffer）
        filter_func: filter 函数
        filter_params: 参数列表
        pos_mode: 持仓模式 (1=多头/空仓, 9=多头/空头)

    Returns:
        np.ndarray: 信号数组，长度与 market_df 一致（float64）
    """
    filter_result = filter_func(market_df, *filter_params)

    if pos_mode == 1:
        signal_arr = np.where(filter_result, 1.0, 0.0)
    elif pos_mode == -1:
        signal_arr = np.where(filter_result, 0.0, -1.0)
    elif pos_mode == 9:
        signal_arr = np.where(filter_result, 1.0, -1.0)
    elif pos_mode == -9:
        signal_arr = np.where(filter_result, -1.0, 1.0)
    else:
        raise ValueError("pos_mode 必须是 1, -1, 9 或 -9")

    return signal_arr


# =====================================================================
# 信号绩效计算（Numpy 优化）
# =====================================================================

def ffill_numpy(arr: np.ndarray) -> np.ndarray:
    """Numpy 版前向填充（等效于 pandas ffill）

    对 NaN 值用最近的有效值填充；全 NaN 的前缀部分保留 NaN。

    Args:
        arr: 含 NaN 的 numpy 数组

    Returns:
        前向填充后的数组副本
    """
    mask = np.isnan(arr)
    if not mask.any():
        return arr.copy()

    idx = np.arange(len(arr))
    last_valid = np.where(~mask, idx, 0)
    np.maximum.accumulate(last_valid, out=last_valid)
    result = arr[last_valid]

    # 全 NaN 前缀保留 NaN
    first_valid = int(np.argmax(~mask))
    if first_valid > 0 and mask[0]:
        result[:first_valid] = np.nan

    return result

def compute_backtest_metrics(
    positions: np.ndarray,
    close: np.ndarray,
    open_: np.ndarray,
    datetime_arr: np.ndarray,
    strategy_name: str,
    fees: float = 0.000,
    rf: float = 0.00,
    jz_mode: str = "d",
    time_start: pd.Timestamp | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Numpy 优化版回测指标计算

    Args:
        positions: 持仓序列（1=多头, -1=空头, 0=空仓）
        close: 收盘价序列
        open_: 开盘价序列
        datetime_arr: 时间序列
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
    ) * np.abs(pos)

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
    open_price = ffill_numpy(open_price)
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
    total_days = (
        (datetime_arr[-1] - datetime_arr[0]).astype('timedelta64[s]')
        .astype(np.float64) / (24 * 3600)
    )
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
    max_drawdown = np.nanmax(drawdown)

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
    open_index_arr = ffill_numpy(open_index_arr)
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
        "累计收益率%":  float(round(total_return * 100, 3)),
        "年化收益率%":  float(round(annualized_return * 100, 3)),
        "最大回撤%":    float(round(max_drawdown * 100, 3)),
        "sharpe比率":  float(round(sharpe, 3)),
        "sortino比率": float(round(sortino, 3)),
        "calmar比率":  float(round(calmar, 3)),
        "年化波动率%":  float(round(annualized_std * 100, 3)),
        "日波动率%":    float(round(daily_std * 100, 3)),
        "交易次数":     float(trades_count),
        "均持天数":     float(round(avg_hold_days, 3)),
        "交易胜率%":    float(round(trade_win_rate * 100, 3)),
        "盈亏比":      float(round(profit_factor, 3)),
        "bar胜率%":    float(round(bar_win_rate * 100, 3)),
        "总交易成本%":  float(round(total_cost * 100, 3)),
    }

    if time_start is None:
        metrics = {f"{k}": v for k, v in metrics.items()}
        metrics = {
            **{
                "策略名称": strategy_name,
                "first_bar": datetime_arr[0],
                "end_bar": datetime_arr[-1],
            },
            **metrics,
        }
    else:
        metrics = {f"{time_start:%Y-%m-%d}+{k}": v for k, v in metrics.items()}

    return jz_arr, metrics

def calculate_filter_performance(
    positions: np.ndarray,
    close: np.ndarray,
    open_: np.ndarray,
    datetime_arr: np.ndarray,
    fees: float,
    direction: str,
    filter_id: str,
) -> Dict[str, Any]:
    """Numpy 优化版信号绩效计算

    Args:
        positions: 持仓序列（1=direction的方向, -1=direction的反向, 0=空仓）
        close: 收盘价序列
        open_: 开盘价序列
        datetime_arr: 时间序列
        filter_id: 信号标识

    Returns:
        绩效指标字典
    """
    n = len(positions)
    if n == 0:
        return {}

    # --- 前后位移持仓，用于检测开仓/平仓 ---
    prev_pos = np.empty(n, dtype=np.float64)
    prev_pos[0] = 0.0
    prev_pos[1:] = positions[:-1]

    next_pos = np.empty(n, dtype=np.float64)
    next_pos[:-1] = positions[1:]
    next_pos[-1] = 0.0

    is_open_pos = (positions != prev_pos) & (positions != 0)
    is_close_pos = (positions != next_pos) & (positions != 0)

    bar_index = np.arange(n)
    open_index_arr = np.where(is_open_pos, bar_index, np.nan)
    open_index_arr = ffill_numpy(open_index_arr)
    trade_duration = np.where(
        is_close_pos, bar_index - open_index_arr + 1, np.nan
    )
    trades_count = int(np.sum(~np.isnan(trade_duration)))

    if trades_count == 0:
        sum_return = 0.0
        mean_return = 0.0
        std_return = 0.0
        stability = 0.0
        avg_hold_bars = 0.0
        trade_win_rate = 0.0
        profit_factor = 0.0
    else:
        open_price = np.where(is_open_pos, open_, np.nan)
        open_price = ffill_numpy(open_price)
        with np.errstate(divide='ignore', invalid='ignore'):
            cum_return_no_fee = (close / open_price - 1) * positions

        avg_hold_bars = np.nansum(trade_duration) / trades_count
        if direction == 'long':
            trade_pnl = np.where(
                is_close_pos, cum_return_no_fee - 2 * fees, np.nan
            )
        elif direction == 'short':
            trade_pnl = np.where(
                is_close_pos, cum_return_no_fee + 2 * fees, np.nan
            )
        elif direction == 'vol':
            trade_pnl = np.where(
                is_close_pos, cum_return_no_fee, np.nan
            )
        else:
            raise ValueError(f"无效的 direction: {direction}")
        valid_mask = ~np.isnan(trade_pnl)
        sum_return = np.sum(trade_pnl[valid_mask]) * 100
        mean_return = sum_return / trades_count
        std_return = np.std(trade_pnl[valid_mask]) * 100
        # 稳定性指标（变异系数CV = std/mean，稳定性 = 1/CV = mean/std）
        stability = mean_return / std_return if std_return > 1e-11 else 0.0
        is_profit = (trade_pnl > 0) & valid_mask
        is_loss = (trade_pnl <= 0) & valid_mask
        win_count = int(np.sum(is_profit))
        loss_count = int(np.sum(is_loss))
        trade_win_rate = win_count / trades_count * 100
        avg_win = np.mean(trade_pnl[is_profit]) if win_count > 0 else 0.0
        avg_loss = np.mean(trade_pnl[is_loss]) if loss_count > 0 else 0.0
        profit_factor = -avg_win / avg_loss if avg_loss != 0 else 100

    # --- 组装结果 ---
    metrics = {
        "累计收益率%": float(round(sum_return, 3)),
        "平均收益率%": float(round(mean_return, 3)),
        "收益标准差%": float(round(std_return, 3)),
        '稳定性': float(round(stability, 3)),
        "交易次数": float(trades_count),
        "均持bars": float(round(avg_hold_bars, 3)),
        "交易胜率%": float(round(trade_win_rate, 3)),
        "盈亏比":   float(round(profit_factor, 3)),
    }

    metrics = {
        **{
            "策略名称": filter_id,
            "first_bar": datetime_arr[0],
            "end_bar": datetime_arr[-1],
        },
        **metrics,
    }

    return metrics


# =====================================================================
# 子周期分组
# =====================================================================

def compute_subperiod_groups(
    datetime_arr: np.ndarray,
    resample_rule: str = '1MS',
) -> List[Tuple[pd.Timestamp, np.ndarray]]:
    """预计算子周期分组的索引（每个窗口只需算一次）

    Args:
        datetime_arr: 时间序列
        resample_rule: 重采样规则（如 '1MS' = 月初）

    Returns:
        [(time_start, index_array), ...] 子周期分组列表
    """
    ts = pd.Series(
        np.arange(len(datetime_arr)),
        index=pd.DatetimeIndex(datetime_arr),
    )
    groups = []
    for time_start, group in ts.resample(resample_rule, closed="left", label="left"):
        if len(group) > 0:
            groups.append((time_start, group.values.astype(np.intp)))
    return groups


# =====================================================================
# 单信号评估
# =====================================================================

def evaluate_single_signal(filter_id, pos_arr, datetime_arr, close_arr, open_arr, direction, fees) -> Dict[str, Any] | None:
    """评估单个信号在单个窗口内的回测

    Args:
        pos, direction, filter_name, filter_params, datetime, close, open_, fees

    Returns:
        指标字典，若无有效结果则返回 None
    """

    # # 全时段绩效
    all_metrics = calculate_filter_performance(pos_arr, close_arr, open_arr, datetime_arr, fees, direction, filter_id)
    if not all_metrics:
        return None

    # 全时段指标
    # jz_arr, all_metrics = compute_backtest_metrics(
    #     pos_arr, close_arr, open_arr, datetime_arr,
    #     filter_id, fees,
    # )
    # if not all_metrics:
    #     return None

    # # 子时段指标
    # for time_start, indices in sub_groups:
    #     _, sub_metrics = compute_backtest_metrics(
    #         pos_arr[indices], close_arr[indices], open_arr[indices], datetime_arr[indices],
    #         filter_id, fees, rf, jz_mode, time_start,
    #     )
    #     if sub_metrics:
    #         all_metrics.update(sub_metrics)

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

def evaluate_filters(
    results_df: pd.DataFrame,
) -> pd.DataFrame:
    """针对单个滚动窗口的回测结果，筛选最佳 filter 参数组合

    Args:
        results_df: 该窗口内所有 filter 参数组合的回测结果

    Returns:
        筛选后的最佳结果 DataFrame
    """
    if results_df.empty:
        return results_df

    # 强过滤
    cond_values = []
    for column_name, column_filter in SCORE_FILTERS.items():
        cond_series = results_df[column_name] >= column_filter
        cond_values.append(cond_series)
    filter_cond = pd.DataFrame(cond_values).all(axis=0)
    _results_df = results_df[filter_cond].copy()

    # 打分
    rank_values = []
    for column_name, column_weight in SCORE_WEIGHTS.items():
        if column_name.endswith("交易次数"):
            rank_series = np.sqrt(_results_df[column_name])
        else:
            rank_series = _results_df[column_name]
        rank_series = standardize_series(rank_series) * column_weight
        rank_values.append(rank_series)
    _results_df['score'] = pd.DataFrame(rank_values).sum(axis=0)

    return _results_df


def select_by_correlation(
    results_df: pd.DataFrame,
    precomputed_signals: Dict,
    window_indices: np.ndarray,
    direction: str,
):
    # 相关性去重：对筛选后的信号做层次聚类，移除高相关信号
    filter_signals = {}
    for idx, row in results_df.iterrows():
        filter_id = row['策略名称']
        # 使用预位移后的窗口内信号
        filter_signals[idx] = precomputed_signals[filter_id][window_indices]
    filter_df = pd.DataFrame(filter_signals)
    filter_columns = filter_df.columns

    condensed_dist = pdist(filter_df.T, metric='correlation')  # 计算列与列之间的相关系数距离，返回只包含上三角部分的压缩距离矩阵
    linkage_mat = linkage(condensed_dist, method='average')  # 对距离矩阵执行层次聚类，返回链接矩阵
    filter_clusters = fcluster(linkage_mat, t=1 - CORR_THRESHOLD, criterion='distance')  # 从链接矩阵中切割出扁平聚类标签
    filter_clusters = pd.Series(filter_clusters, index=filter_columns)

    # 每个聚类只保留总收益率最高(long)/最低(short)的信号
    results_df['_cluster'] = results_df.index.map(filter_clusters)
    if direction == 'long':
        best_idx = results_df.dropna(subset=['_cluster']).groupby('_cluster')['累计收益率%'].idxmax()
    else:
        best_idx = results_df.dropna(subset=['_cluster']).groupby('_cluster')['累计收益率%'].idxmin()
    # 保留无聚类分配的行 + 每聚类最优行
    no_cluster = results_df[results_df['_cluster'].isna()].index
    keep_idx = no_cluster.union(best_idx)
    results_df = results_df.loc[keep_idx].drop(columns=['_cluster']).reset_index(drop=True)

    return results_df


# =====================================================================
# 主程序
# =====================================================================

def process_one_filter(
        filter_name,
        filter_params_config,
        market_df,
        backtest_windows,
        window_periods,
        pos_mode,
        fees,
        max_params):
    """单个 filter 的预计算 + 全窗口评估（多进程工作函数）

    将原来 main() 中内层循环整体封装，使每个 filter 可以独立并行执行。

    Args:
        filter_name,            # str
        filter_params_config,   # List[Tuple/List]
        market_df,              # pd.DataFrame
        backtest_windows,       # List[Tuple[pd.Timestamp, pd.Timestamp]]
        window_periods,         # Dict[str, np.ndarray]
        pos_mode,               # int
        fees,                   # float
        max_params,             # int

    Returns:
        (filter_window_results, filter_precomputed_signals)
        - filter_window_results: List[pd.DataFrame]，该 filter 在所有窗口上的最佳参数
        - filter_precomputed_signals: Dict[str, np.ndarray]，仅包含被选中参数的预位移信号
    """

    filter_func = globals().get(filter_name)
    if filter_func is None:
        raise ValueError(f"  ✗ 未找到函数: {filter_name}")

    if filter_name in test_filters_long:
        direction = 'long'
    elif filter_name in test_filters_short:
        direction = 'short'
    elif filter_name in test_filters_vol:
        direction = 'vol'
    else:
        raise ValueError(f"  ✗ 未找到分类: {filter_name}")

    dt_arr = market_df["datetime"].values
    close_arr = market_df["close"].values
    open_arr = market_df["open"].values
    param_column = "param_0"

    # 1) 预计算该 filter 下所有参数的信号
    precomputed_signals = {}
    failed_params = []
    nan_params = []
    for filter_params in filter_params_config:
        filter_params = tuple(filter_params)
        try:
            signal_arr = compute_filter_signals(
                market_df=market_df,
                filter_func=filter_func,
                filter_params=filter_params,
                pos_mode=pos_mode,
            )
            # 检查结果是否全为无效值（NaN 或 0，表示没有交易信号）
            if np.all(np.isnan(signal_arr)) or (np.all(signal_arr == signal_arr[0]) and signal_arr[0] == 0):
                nan_params.append(filter_params)
                continue

            pos_arr = np.zeros_like(signal_arr)
            pos_arr[1:] = signal_arr[:-1]
            precomputed_signals[filter_params] = pos_arr
        except Exception as e:
            failed_params.append((filter_params, str(e)))

    # 汇总失败信息（减少输出噪音）
    total_failed = len(failed_params) + len(nan_params)
    if total_failed > 0:
        success_rate = len(precomputed_signals) / len(filter_params_config) * 100
        print(f"  ⚠ {filter_name}: {total_failed}/{len(filter_params_config)} 参数无效，成功率 {success_rate:.1f}%")

    if not precomputed_signals:
        print(f"  ✗ {filter_name}: 所有参数组合均失败，跳过")
        return [], {}

    filter_window_results = []
    filter_precomputed_signals = {}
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
        _open_arr = open_arr[window_indices]

        window_eval_results = []
        for filter_params, pos_arr in precomputed_signals.items():
            filter_id = "^".join([filter_name] + [str(p) for p in filter_params])
            _pos_arr = pos_arr[window_indices]
            if np.all(_pos_arr == _pos_arr[0]):
                continue

            metrics = evaluate_single_signal(
                filter_id, _pos_arr, _datetime_arr, _close_arr, _open_arr, direction, fees
            )
            if metrics is not None:
                # 添加 filter 信息
                metrics["filter_name"] = filter_name
                metrics["filter_params"] = filter_params
                for i, value in enumerate(filter_params):
                    metrics[f"param_{i}"] = value
                # 添加 window 信息
                metrics['window_start'] = window_start
                metrics['window_end'] = window_end
                metrics['window_label'] = window_label

                window_eval_results.append(metrics)

        if len(window_eval_results) == 0:
            # print(f"  ⚠ {filter_name}: 窗口 {window_label} 的信号评估无结果")
            continue
        # else:
        #     print(f"  ✓ {filter_name}: 窗口 {window_label} 开始过滤筛选打分")

        # 3) 对每个窗口强过滤和打分
        window_eval_results = pd.DataFrame(window_eval_results)
        window_eval_results = evaluate_filters(window_eval_results)
        if window_eval_results.empty:
            # print(f"  ⚠ {filter_name}: 窗口 {window_label} 的强过滤筛选结果为空")
            continue
        # else:
        #     print(f"  ✓ {filter_name}: 窗口 {window_label} 开始排序选择最佳参数")

        # 4) 对每个窗口排序筛选最佳参数
        group_df = window_eval_results.sort_values(by='score', ascending=True).groupby(param_column)

        if direction == 'long':
            group_best = group_df.tail(1).sort_values(by='score', ascending=True).tail(max_params).copy()
            group_best['direction'] = 'long'
            filter_window_results.append(group_best)
            for p, id in zip(group_best["filter_params"], group_best["策略名称"]):
                filter_precomputed_signals[id] = precomputed_signals[p]
        elif direction == 'short':
            group_worst = group_df.head(1).sort_values(by='score', ascending=True).head(max_params).copy()
            group_worst['direction'] = 'short'
            filter_window_results.append(group_worst)
            for p, id in zip(group_worst["filter_params"], group_worst["策略名称"]):
                filter_precomputed_signals[id] = precomputed_signals[p]
        else:  # 'vol'
            group_best = group_df.tail(1).sort_values(by='score', ascending=True).tail(max_params).copy()
            group_best['direction'] = 'long'
            filter_window_results.append(group_best)
            for p, id in zip(group_best["filter_params"], group_best["策略名称"]):
                filter_precomputed_signals[id] = precomputed_signals[p]
            group_worst = group_df.head(1).sort_values(by='score', ascending=True).head(max_params).copy()
            group_worst['direction'] = 'short'
            filter_window_results.append(group_worst)
            for p, id in zip(group_worst["filter_params"], group_worst["策略名称"]):
                filter_precomputed_signals[id] = precomputed_signals[p]

    return filter_window_results, filter_precomputed_signals


def main():
    """主程序入口：回测 + 筛选（支持全量/滚动模式）"""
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
            #     print(f"  ✓ 品种: {code_id}  —  窗口: {window_label} 切片完成")

        # --- 步骤2：计算并筛选 filter 信号 ---
        print("\n[2/3] 计算并筛选 filter 信号...")
        pos_mode = BACKTEST_CONFIG.get('pos_mode', 9)
        fees = BACKTEST_CONFIG.get('fees', 0.0005)
        # rf = BACKTEST_CONFIG.get('rf', 0.00)
        # jz_mode = BACKTEST_CONFIG.get('jz_mode', 'd')
        # resample_rule = BACKTEST_CONFIG.get('resample_rule', '1MS')

        worker_func = partial(
            process_one_filter,
            market_df=market_df,
            backtest_windows=backtest_windows,
            window_periods=window_periods,
            pos_mode=pos_mode,
            fees=fees,
            max_params=MAX_PARAMS
        )

        # 可选多进程并行评估
        all_filter_window_results = []
        all_filter_precomputed_signals = {}
        test_filters_num = len(TEST_FILTERS)
        progress_bar = tqdm(total=test_filters_num, desc=f"品种: {code_id}")
        if USE_MULTIPROCESSING:
            def tianjia(results):
                filter_window_results, filter_precomputed_signals = results
                all_filter_window_results.extend(filter_window_results)
                all_filter_precomputed_signals.update(filter_precomputed_signals)
                progress_bar.update(1)

            pool = Pool(processes=MP_NUM_WORKERS)
            for filter_name, filter_params_config in TEST_FILTERS.items():
                def error_handler(e):
                    print(f"✗ Error in {filter_name}: {e}")

                pool.apply_async(worker_func, args=(filter_name, filter_params_config),
                                 callback=partial(tianjia), error_callback=error_handler, )
            pool.close()
            pool.join()
        else:
            # 单进程评估
            for filter_name, filter_params_config in TEST_FILTERS.items():
                filter_window_results, filter_precomputed_signals = worker_func(filter_name, filter_params_config)
                all_filter_window_results.extend(filter_window_results)
                all_filter_precomputed_signals.update(filter_precomputed_signals)
                progress_bar.update(1)
        progress_bar.close()

        if len(all_filter_window_results) == 0:
            print(f"  ⚠ 品种: {code_id}  —  无结果")
            continue
        # else:
        #     print(f"  ✓ 品种: {code_id}  —  开始相关性去重")

        # --- 步骤3：相关性去重并保存 filter 信号 ---
        print("\n[3/3] 相关性去重并保存 filter 信号...")
        all_filter_window_results = pd.concat(
            all_filter_window_results, join='outer', ignore_index=True
        )
        all_window_best_df = []
        for window_label, window_df in all_filter_window_results.groupby('window_label'):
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
                        window_direction_df, all_filter_precomputed_signals, window_indices, direction)
                    print(
                        f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 相关性去重剩余 {len(window_direction_df)} 个结果 (阈值={CORR_THRESHOLD})")


                # # 跨函数对比
                # print(f"  ✓ 品种: {code_id}  —  窗口 {window_label} [{direction}] 各函数最佳表现:")
                # if direction == 'long':
                #     best_by_func = window_direction_df.loc[window_direction_df.groupby('filter_name')['score'].idxmax()]
                #     print(best_by_func[['filter_name', 'filter_params', '交易次数', '累计收益率%']].sort_values(
                #         by='累计收益率%', ascending=True).to_string(index=False))
                # else:
                #     best_by_func = window_direction_df.loc[window_direction_df.groupby('filter_name')['score'].idxmin()]
                #     print(best_by_func[['filter_name', 'filter_params', '交易次数', '累计收益率%']].sort_values(
                #         by='累计收益率%', ascending=False).to_string(index=False))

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
            #     f"{code_id}_filters_{window_label}.csv"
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
            f"{code_id}_filters_{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_{WINDOW_MODE}_{ROLL_MONTHS}_{STEP_MONTHS}_全量滚动窗口筛选结果_2.csv"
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
