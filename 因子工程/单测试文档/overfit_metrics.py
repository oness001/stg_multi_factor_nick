# -*- coding: utf-8 -*-
"""段级一致性 / 持久性指标(净值曲线过拟合体检)。

2026-12-16 从 策略-组合优化选择V600-both.py 抽出为独立模块, 供两处共用:
  - 优化中心(优化回测_V600_pymoo)经 backtest_config['overfit_metrics']=True 开启, 优化路径的
    metrics/cache/落盘/objectives 可用这五个键; 普通回测不传该键则完全不计算(指标输出不变)。
  - 组合层(策略-组合优化选择)的 metrics_from_jz 语义同源。
仅依赖 numpy/pandas, 无内部依赖环。
"""
import numpy as np
import pandas as pd


def _segment_returns(per_ret, period_num: int = 10) -> np.ndarray:
    """
    将逐 bar 收益序列按时间顺序等分为 period_num 段，返回各段收益（段内收益加总）。
    净值曲线逐 bar 连续，等分 bar 数≈等分时间；口径与回测引擎的 period_num=10 分段一致。
    """
    ret = pd.Series(per_ret).reset_index(drop=True).to_numpy(dtype="float64")
    period_num = max(2, min(period_num, len(ret)))
    chunks = np.array_split(ret, period_num)
    return np.array([np.nansum(c) for c in chunks])


def segment_metrics_from_returns(per_ret, period_num: int = 10) -> tuple:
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


def compute_overfit_metrics(cum_curve, dt_naive, period_num: int = 10, annual_days: int = 365) -> dict:
    """从累计净值曲线 + naive datetime 数组 → 五键指标 dict。

    逐bar收益口径与组合层 metrics_from_jz 完全一致(jz.pct_change().fillna(0))——不是算术差分,
    两者相差 ÷当期净值 的因子(已实测对齐)。净值含非有限值(如点数模式 jz 过零)返回空 dict。
    键: 段收益t值 / 最差段收益% / 前后半一致比 / 滚动正sharpe占比% / 撤最优段后收益%
    """
    jz = pd.Series(np.asarray(cum_curve, dtype=np.float64))
    if len(jz) < 3 or not np.isfinite(jz).all():
        return {}
    per_ret = jz.pct_change().fillna(0)

    # delta_inv = 平均每根 bar 的天数(与组合层 metrics_from_jz 同口径; 退化时按 1 天/bar)
    dt = pd.Series(pd.to_datetime(np.asarray(dt_naive)))
    diffs_s = dt.diff().dropna().dt.total_seconds()
    delta_inv = float(diffs_s.mean() / 86400.0) if len(diffs_s) else 0.0
    if not np.isfinite(delta_inv) or delta_inv <= 0:
        delta_inv = 1.0

    seg_t, worst_seg = segment_metrics_from_returns(per_ret, period_num=period_num)
    persist = persistence_metrics_from_returns(
        per_ret, delta_inv=delta_inv, annual_days=annual_days, period_num=period_num)

    return {
        "段收益t值": float(round(seg_t, 3)),
        "最差段收益%": float(round(worst_seg * 100, 3)),
        **persist,
    }
