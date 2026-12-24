# -*- coding: utf-8 -*-
"""
信号点统计 15min Demo
====================
依据:《因子工程/单测试文档/15分钟信号点统计检验Demo-流程设计V1.md》

用法:
    直接运行本文件。所有可调项集中在底部 CONFIG,不要写死在流程代码里。
    因子链由现有因子池(factor_pool_channel_V2_raw 等)的 generate_signal_ids 展开,
    每个信号列调用因子函数得到 bool 信号点(多头=1;未来空头因子=−1 统计层天然支持),
    与 basedata(逐 bar 前瞻原语)对齐后直接统计,不跑回测引擎。

流程:
    15min K线 → basedata 预计算(未来N的close/max/min/argmax/argmin) →
    因子信号列(逐列) → 逐列统计(主指标=全窗口口径) →
    强过滤 → score+聚类 → 每组前3 → 最终名单
    (时间切分仅产出 训练均值/测试均值/衰减差 三个一致性验证列,不参与筛选)

注意:
    - 统计口径:基准价=信号bar收盘价,前瞻窗口 t+1..t+N,尾部不足N置NaN;
    - 净收益 = 方向×毛收益 − round_trip_cost(默认taker双边,与现有回测一致);
    - 分块一致性在全评估窗内按事件位置等分实现(basedata 不含 block 列)。
"""
from typing import Dict, List, Tuple, Union
import os

# ==================== 必须放在所有 import 前面,强制单线程防止多进程死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import importlib
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from numpy.lib.stride_tricks import sliding_window_view
from loguru import logger

try:
    from tqdm import tqdm
except ImportError:   # 环境无 tqdm 时降级为普通迭代,不影响运行
    tqdm = None

logger.remove()
logger.add(__import__("sys").stderr, level="INFO")

pd.set_option('display.max_rows', 300)
pd.set_option('display.max_columns', 100)
pd.set_option('display.width', 400)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)


# ==================== 数据层(与现有 demo 同源) ====================
def get_market_data_path(code_id: str, frequency: str) -> str:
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
    return MARKET_DATA_PATHS[code_id]


def load_market_data(start, end, market_path: str, buffer_days: int) -> pd.DataFrame:
    market_df = pd.read_csv(market_path)
    if "volume" not in market_df.columns:
        market_df["volume"] = 0.0
    if np.any(np.isnan(market_df["close"])):
        print(market_df[np.isnan(market_df["close"])])


        raise ValueError("close 存在空值")
    for col in ['open', 'high', 'low']:
        market_df[col] = np.where(market_df[col].isna(), market_df['close'], market_df[col])
    market_df['volume'] = np.where(market_df['volume'].isna(), 0, market_df['volume'])
    market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"], utc=True)
    market_df['volume'] = market_df['volume'].astype('float')
    market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()
    buffer_start = start - pd.Timedelta(days=buffer_days)
    market_df = market_df[(market_df["datetime"] >= pd.to_datetime(buffer_start, utc=True)) &
                          (market_df["datetime"] <= pd.to_datetime(end, utc=True))].reset_index(drop=True)
    return market_df


def split_signal_name(signal_name: str):
    func_name, *_func_params = signal_name.split("^")
    func_params = []
    for param in _func_params:
        if param in ("True", "False"):
            func_params.append(param == "True")
        elif "." in param:
            func_params.append(round(float(param), 5))
        elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
            func_params.append(int(param))
        else:
            func_params.append(param)
    return func_name, *func_params


# ==================== basedata:逐 bar 前瞻原语(方向无关) ====================
def build_basedata(market_df: pd.DataFrame, n_set, atr_period: int = 14) -> pd.DataFrame:
    """
    每根 bar 一行,列:
        date / atr_14pct
        fwd_close_ret_{N}  = close[t+N]/close[t] − 1
        fwd_max_ret_{N}    = max(high[t+1..t+N])/close[t] − 1   (MFE原语)
        fwd_min_ret_{N}    = min(low[t+1..t+N])/close[t] − 1    (MAE原语)
        fwd_argmax_pos_{N} / fwd_argmin_pos_{N} = 窗口内最高/最低价位置(0..N−1),尾部不足N为 −1
    尾部不足 N 的 bar 全部置 NaN / −1。纯向量化。
    """
    T = len(market_df)
    close = market_df["close"].to_numpy(dtype=np.float64)
    high = market_df["high"].to_numpy(dtype=np.float64)
    low = market_df["low"].to_numpy(dtype=np.float64)

    base = pd.DataFrame(index=market_df.index)
    base["datetime"] = market_df["datetime"].values
    base["date"] = market_df["datetime"].dt.strftime("%Y-%m-%d").values
    atr = talib.ATR(high, low, close, timeperiod=atr_period)
    base["atr_14pct"] = atr / close

    for N in n_set:
        fcr = np.full(T, np.nan)
        fcr[:T - N] = close[N:] / close[:T - N] - 1.0
        base[f"fwd_close_ret_{N}"] = fcr

        wh = sliding_window_view(high, N)   # wh[j] = high[j .. j+N-1]
        wl = sliding_window_view(low, N)
        fmax = np.full(T, np.nan)
        fmin = np.full(T, np.nan)
        amax = np.full(T, -1, dtype=np.int32)
        amin = np.full(T, -1, dtype=np.int32)
        if T - N > 0:
            fmax[:T - N] = wh[1:].max(axis=1) / close[:T - N] - 1.0
            fmin[:T - N] = wl[1:].min(axis=1) / close[:T - N] - 1.0
            amax[:T - N] = wh[1:].argmax(axis=1).astype(np.int32)
            amin[:T - N] = wl[1:].argmin(axis=1).astype(np.int32)
        base[f"fwd_max_ret_{N}"] = fmax
        base[f"fwd_min_ret_{N}"] = fmin
        base[f"fwd_argmax_pos_{N}"] = amax
        base[f"fwd_argmin_pos_{N}"] = amin
    return base


# ==================== 逐列统计 ====================
_CTX = {}  # 串行/多进程 worker 共用的常驻上下文


def _init_worker(market_df, basedata, eval_mask, train_mask, test_mask, cfg, factor_module_name):
    """进程初始化(串行模式在主进程内直接调用一次):行情、basedata、配置常驻,任务只传 signal_id"""
    global _CTX
    mod = importlib.import_module(factor_module_name)
    arrs = {"date": basedata["date"].to_numpy()}
    for N in cfg["n_set"]:
        for stem in ("fwd_close_ret", "fwd_max_ret", "fwd_min_ret", "fwd_argmax_pos", "fwd_argmin_pos"):
            arrs[f"{stem}_{N}"] = basedata[f"{stem}_{N}"].to_numpy()
    arrs["atr_14pct"] = basedata["atr_14pct"].to_numpy()
    _CTX = {
        "mod": mod,
        "market_df": market_df,
        "arrs": arrs,
        "eval_mask": eval_mask,
        "train_mask": train_mask,
        "test_mask": test_mask,
        "cfg": cfg,
    }


def _t_stat(values: np.ndarray) -> float:
    v = values[~np.isnan(values)]
    if len(v) < 3:
        return 0.0
    s = np.std(v, ddof=1)
    if s < 1e-12:
        return 0.0
    return float(np.mean(v) / s * np.sqrt(len(v)))


def _t_by_day(values: np.ndarray, dates: np.ndarray) -> float:
    """按日聚类校正 t:先聚合到日均值,再对日均值做 t(重叠信号的主要修正)"""
    v = values[~np.isnan(values)]
    if len(v) < 3:
        return 0.0
    daily = pd.Series(values).groupby(dates).mean().dropna().to_numpy()
    if len(daily) < 3:
        return 0.0
    s = np.std(daily, ddof=1)
    if s < 1e-12:
        return 0.0
    return float(np.mean(daily) / s * np.sqrt(len(daily)))


def _block_consistency(net_values: np.ndarray, positions: np.ndarray, n_blocks: int) -> Tuple[int, int]:
    """训练窗内事件按位置等分成 n_blocks 块,返回 (净均值为正的块数, 有事件的块数)"""
    if len(positions) == 0:
        return 0, 0
    groups = np.array_split(np.arange(len(positions)), n_blocks)
    pos_cnt, used = 0, 0
    for g in groups:
        if len(g) == 0:
            continue
        vals = net_values[g]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        used += 1
        if np.mean(vals) > 0:
            pos_cnt += 1
    return pos_cnt, used


def _overlap_density(positions: np.ndarray, window: int) -> float:
    """每个事件之后 window 根 bar 内的平均同向事件数"""
    if len(positions) == 0:
        return 0.0
    right = np.searchsorted(positions, positions + window, side="right")
    left = np.searchsorted(positions, positions + 1, side="left")
    return float(np.mean(right - left))


def _strategy_str(signal_id: str, direction: str, frequency: str) -> str:
    """按方向生成回测引擎格式的策略串(出口位留空,由后续实盘/出场流程补)
    both : is_signal_true&{freq}+多头信号&{freq}+空头信号&&both
    long : is_signal_true&{freq}+多头信号&is_false_signal&&long
    short: is_signal_true&{freq}+空头信号&is_false_signal&&short
    """
    f0 = f"{frequency}+"
    if direction == "both":
        return f"is_signal_true&{f0}{signal_id}&{f0}{signal_id.replace('long', 'short')}&&both"
    if direction == "long":
        return f"is_signal_true&{f0}{signal_id}&is_false_signal&&long"
    if direction == "short":
        return f"is_signal_true&{f0}{signal_id.replace('long', 'short')}&is_false_signal&&short"
    return ""


def evaluate_chain(signal_id: str, chain: np.ndarray) -> List[dict]:
    """对一个信号列(int8: 1/−1/0)输出统计行。
    方向行按链内实际内容自动决定,无需配置:
        多空都有 → both(混测) + long(单侧多) + short(单侧空) 三行
        只有 +1  → 仅 long 一行(混测与单侧完全重复,不重复出)
        只有 −1  → 仅 short 一行
        评估窗内无事件 → 不出行
    """
    cfg = _CTX["cfg"]
    arrs = _CTX["arrs"]
    N = cfg["primary_n"]
    cost = cfg["round_trip_cost"]
    n_blocks = cfg["n_blocks"]
    fcr_N = arrs[f"fwd_close_ret_{N}"]
    fmax_N = arrs[f"fwd_max_ret_{N}"]
    fmin_N = arrs[f"fwd_min_ret_{N}"]
    amax_N = arrs[f"fwd_argmax_pos_{N}"]
    amin_N = arrs[f"fwd_argmin_pos_{N}"]
    atr = arrs["atr_14pct"]
    dates = arrs["date"]

    ev = _CTX["eval_mask"]
    has_long = bool(((chain == 1) & ev).any())
    has_short = bool(((chain == -1) & ev).any())
    if has_long and has_short:
        directions = ["both", "long", "short"]
    elif has_long:
        directions = ["long"]
    elif has_short:
        directions = ["short"]
    else:
        return []

    rows = []
    for direction in directions:
        if direction == "long":
            sel = _CTX["eval_mask"] & (chain == 1)
            dir_of = lambda pos: np.ones(len(pos), dtype=np.float64)
        elif direction == "short":
            sel = _CTX["eval_mask"] & (chain == -1)
            dir_of = lambda pos: -np.ones(len(pos), dtype=np.float64)
        else:  # both:多空混测,按链内方向符号聚合
            sel = _CTX["eval_mask"] & (chain != 0)
            dir_of = lambda pos: chain[pos].astype(np.float64)

        all_pos = np.where(sel)[0]                       # 全评估窗事件(主指标口径)
        tr_pos = np.where(sel & _CTX["train_mask"])[0]   # 仅供前后一致性验证列
        te_pos = np.where(sel & _CTX["test_mask"])[0]

        if len(all_pos) == 0:
            continue
        row = {"信号列": signal_id, "方向": direction,
               "策略名称": _strategy_str(signal_id, direction, cfg.get("frequency", "15min")),
               "n_全期": 0, "n_train": int(len(tr_pos)), "n_test": int(len(te_pos))}

        dv = dir_of(all_pos)
        net = dv * fcr_N[all_pos] - cost
        valid = ~np.isnan(net)
        net_v = net[valid]
        pos_v = all_pos[valid]
        row["n_全期"] = int(len(net_v))

        # ---- 全期核心统计(primary N) ----
        row["均值净%"] = round(float(np.mean(net_v)) * 100, 4)
        row["中位数净%"] = round(float(np.median(net_v)) * 100, 4)
        row["t_朴素"] = round(_t_stat(net_v), 3)
        row["t_按日"] = round(_t_by_day(net_v, dates[pos_v]), 3)
        row["胜率%"] = round(float(np.mean(net_v > 0)) * 100, 2)
        # ---- 盈亏分布补充:累计 / 波动 / 单笔极值 / 单笔夏普 ----
        row["累计净%"] = round(float(np.sum(net_v)) * 100, 4)
        _sd = float(np.std(net_v, ddof=1)) if len(net_v) > 1 else np.nan
        row["标准差%"] = round(_sd * 100, 4) if np.isfinite(_sd) else np.nan
        row["单笔夏普"] = round(float(np.mean(net_v)) / _sd, 4) if (np.isfinite(_sd) and _sd > 1e-12) else np.nan
        row["最大单笔净%"] = round(float(np.max(net_v)) * 100, 4)
        row["最小单笔净%"] = round(float(np.min(net_v)) * 100, 4)

        favorable = np.where(dv[valid] > 0, fmax_N[pos_v], -fmin_N[pos_v])
        adverse = np.where(dv[valid] > 0, fmin_N[pos_v], -fmax_N[pos_v])
        vfa = favorable[~np.isnan(favorable) & ~np.isnan(adverse)]
        vad = adverse[~np.isnan(favorable) & ~np.isnan(adverse)]
        if len(vfa) > 0:
            row["MFE均值%"] = round(float(np.mean(vfa)) * 100, 4)
            row["MAE均值%"] = round(float(np.mean(vad)) * 100, 4)
            long_side = dv[valid][~np.isnan(favorable) & ~np.isnan(adverse)] > 0
            first_fa = np.where(long_side, amax_N[pos_v] < amin_N[pos_v],
                                amin_N[pos_v] < amax_N[pos_v])
            row["先有利占比%"] = round(float(np.mean(first_fa)) * 100, 2)
        else:
            row["MFE均值%"], row["MAE均值%"], row["先有利占比%"] = np.nan, np.nan, np.nan

        with np.errstate(divide="ignore", invalid="ignore"):
            atr_norm = net_v / atr[pos_v]
        row["ATR归一均值"] = round(float(np.nanmean(atr_norm)) if np.isfinite(np.nanmean(atr_norm)) else np.nan, 4)

        blocks_pos, blocks_used = _block_consistency(net, all_pos, n_blocks)
        row["分块一致"], row["分块可用"] = blocks_pos, blocks_used
        row["重叠度"] = round(_overlap_density(pos_v, N), 2)

        # ---- 衰减:各 N 的净均值(全期) ----
        for Nk in cfg["n_set"]:
            fcr_k = arrs[f"fwd_close_ret_{Nk}"]
            netk = dv * fcr_k[all_pos] - cost
            row[f"N{Nk}均值净%"] = round(float(np.nanmean(netk)) * 100, 4) if np.any(~np.isnan(netk)) else np.nan

        # ---- 前后一致性验证(切分口径,仅标注,不参与任何筛选) ----
        if len(tr_pos) > 0:
            tr_net = dir_of(tr_pos) * fcr_N[tr_pos] - cost
            row["训练均值净%"] = round(float(np.nanmean(tr_net)) * 100, 4) if np.any(~np.isnan(tr_net)) else np.nan
        else:
            row["训练均值净%"] = np.nan
        if len(te_pos) > 0:
            dvt = dir_of(te_pos)
            nett = dvt * fcr_N[te_pos] - cost
            nett_v = nett[~np.isnan(nett)]
            row["测试均值净%"] = round(float(np.mean(nett_v)) * 100, 4) if len(nett_v) > 0 else np.nan
            row["测试t_朴素"] = round(_t_stat(nett_v), 3)
        else:
            row["测试均值净%"], row["测试t_朴素"] = np.nan, np.nan
        if np.isfinite(row["训练均值净%"]) and np.isfinite(row["测试均值净%"]):
            row["衰减差%"] = round(row["测试均值净%"] - row["训练均值净%"], 4)
        else:
            row["衰减差%"] = np.nan

        rows.append(row)
    return rows


def _eval_signal_id(signal_id: str):
    """worker 任务:signal_id → 因子函数(按 pair_mode 配对) → 信号链 → 统计行
    pair_mode:
        long_only  只调多头函数,链=+1(原有行为)
        short_only 只调对应的 _short 函数,链=−1
        both       同一组参数,多头函数→+1、空头函数→−1,合成一条链;
                   同 bar 多空同时触发 → 置 0 相互取消;
                   evaluate_chain 输出 both(混测)/long(单侧多)/short(单侧空)三口径
    """
    try:
        func_name, *params = split_signal_name(signal_id)
        pair_mode = _CTX["cfg"].get("pair_mode", "long_only")

        def _bool_of(fname):
            fn = getattr(_CTX["mod"], fname)
            res = fn(_CTX["market_df"], *params)
            return np.asarray(res["price^signal_bool"], dtype=bool)

        chain = np.zeros(len(_CTX["market_df"]), dtype=np.int8)
        if pair_mode == "long_only":
            chain[_bool_of(func_name)] = 1
        elif pair_mode == "short_only":
            chain[_bool_of(func_name.replace("long", "short"))] = -1

        elif pair_mode == "both":
            lb = _bool_of(func_name)
            sb = _bool_of(func_name.replace("long", "short"))
            lb = np.diff((lb).astype(float), prepend=0)
            sb = np.diff((sb).astype(float), prepend=0)

            # import matplotlib
            # import matplotlib.pyplot as plt
            # matplotlib.use('TkAgg', force=True)
            # plt.plot(lb)
            # plt.plot(sb)
            # plt.show()

            lb = np.array(lb,dtype=bool)
            sb = np.array(sb,dtype=bool)

            conflict = lb & sb
            chain[lb & ~conflict] = 1
            chain[sb & ~conflict] = -1
        else:
            raise ValueError(f"不支持的 pair_mode: {pair_mode}")
        return signal_id, evaluate_chain(signal_id, chain), None
    except Exception as e:
        return signal_id, None, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)}"


# ==================== 终选(强制规则 + 聚类;每个函数独立一次) ====================
def _select_one(df, sel):
    """
    单个函数内部:强过滤 → score → 聚类 → 每组前 per_cluster_top。
    返回 (幸存者df[含score/cluster], 最终名单df);无幸存者时两个都为空 df。
    聚类骨架参考 run_entris 的 force_evaluate_signals + find_cluster_structure。
    """
    pool = df.copy()
    con = (pool["均值净%"] > sel["mean_net_min"]) & (pool["胜率%"] > sel["win_rate_min"])
    count_col = "n_全期" if "n_全期" in pool.columns else "n_train"
    if sel.get("n_min", 0):
        con &= pool[count_col] >= sel["n_min"]
    for hcol in sel["horizon_cols"]:
        if hcol not in pool.columns:
            logger.warning(f"终选:持有期列缺失,跳过 {hcol}")
            continue
        con &= pool[hcol] > sel["horizon_min"]
    surv = pool[con].copy()
    if surv.empty:
        return surv, surv

    # ---- score(参考 force_evaluate_signals:winsorize + 标准化 + 加权和) ----
    score_series = [pd.Series(0.0, index=surv.index)]
    for col_name, weight in sel["score_config"].items():
        v = np.asarray(surv[col_name], dtype=float)
        v = np.where(np.isinf(v), np.nan, v)
        lo, hi = np.nanpercentile(v, 0.1), np.nanpercentile(v, 99.9)
        v = np.clip(v, lo, hi)
        mu, sd = np.nanmean(v), np.nanstd(v)
        sd = sd if sd > 1e-12 else 1.0
        score_series.append(pd.Series((v - mu) / sd, index=surv.index) * weight)
    surv["score"] = pd.concat(score_series, axis=1).sum(axis=1)

    # ---- 聚类(参考 find_cluster_structure:全有限列 + 标准化 + KMeans) ----
    from sklearn.cluster import KMeans
    cols = [c for c in sel["cluster_cols"] if c in surv.columns]
    feat = surv[cols].astype(float)
    finite_cols = feat.columns[np.all(np.isfinite(feat.values), axis=0)]
    feat = feat[finite_cols]
    if feat.shape[1] == 0:
        logger.warning("聚类列全部含 NaN,退化为不聚类直接取 score 前 per_cluster_top*n_clusters")
        surv["cluster"] = 0
    else:
        scaled = (feat - feat.mean()) / feat.std().replace(0, 1.0)
        arr = scaled.to_numpy(dtype=float)
        if len(surv) < 3 or not np.isfinite(arr).all():
            # 单行幸存者 std(ddof=1)=NaN 等场景:标准化后含非有限值,KMeans 拒收 → 单组处理
            surv["cluster"] = 0
        else:
            k = int(min(len(np.unique(arr, axis=0)), sel["n_clusters"], len(surv)))
            k = max(k, 1)
            km = KMeans(n_clusters=k, random_state=42)
            surv["cluster"] = km.fit_predict(arr)

    # ---- 按组内 score 均值选组,每组取 score 前 per_cluster_top ----
    best_clusters = surv.groupby("cluster")["score"].mean().nlargest(sel["max_clusters"]).index.tolist()
    parts = []
    for cl in best_clusters:
        grp = surv[surv["cluster"] == cl].sort_values("score", ascending=False)
        parts.append(grp.head(int(sel["per_cluster_top"])))
    final_df = pd.concat(parts).sort_values(["cluster", "score"],
                                            ascending=[True, False]).reset_index(drop=True)
    return surv, final_df


def _append_csv(df: pd.DataFrame, path: str, overwrite: bool):
    """统一文件追加写:首次 overwrite=True 重写建头,之后追加不带头(每次运行重建,不与历史重复)"""
    df.to_csv(path, mode="w" if overwrite else "a",
              header=overwrite, index=False, encoding="utf-8-sig")


def final_select(summary_df, sel, save_dir, code_id, frequency, label):
    """
    终选:按函数分组,每个函数独立走一遍 强过滤→score→聚类→每组前3,
    汇总各函数的最终名单(带"函数"列)= 总候选池。大函数族不挤占小函数的名额。
    """
    work = summary_df.copy()
    # work0 = work[list(sel.keys())]
    # print(list(sel.keys()))
    # print(work.describe([0.99,0.999]))
    # exit()
    work["函数"] = work["信号列"].astype(str).str.split("^").str[0]
    surv_parts, final_parts = [], []
    for func_name, gdf in work.groupby("函数", sort=False):
        surv, final = _select_one(gdf, sel)
        n_s = 0 if surv is None else len(surv)
        n_f = 0 if final is None else len(final)
        if n_s:
            surv["函数"] = func_name
            surv_parts.append(surv)
        if n_f:
            final["函数"] = func_name
            final_parts.append(final)
        logger.info(f"终选[{func_name}]: {len(gdf)} 行 → 幸存 {n_s} → 最终名单 {n_f} 名")
    surv_df = pd.concat(surv_parts, ignore_index=True) if surv_parts else pd.DataFrame()
    final_df = pd.concat(final_parts, ignore_index=True) if final_parts else pd.DataFrame()
    surv_path = os.path.join(save_dir, f"幸存者_{code_id}_{frequency}_{label}.csv")
    surv_df.to_csv(surv_path, index=False, encoding="utf-8-sig")
    final_path = os.path.join(save_dir, f"最终名单_{code_id}_{frequency}_{label}.csv")
    final_df.to_csv(final_path, index=False, encoding="utf-8-sig")
    logger.info(f"终选汇总: 幸存者 {len(surv_df)} 行 → {surv_path} | "
                f"最终名单 {len(final_df)} 行 → {final_path}")
    return final_df


# ==================== 主流程 ====================
def main(config: dict):
    code_id = config["code_id"]
    frequency = config["frequency"]
    start = pd.to_datetime(config["time_range"][0], utc=True)
    end = pd.to_datetime(config["time_range"][1], utc=True)
    n_set = list(config["n_set"])
    label = f"{start:%Y%m%d}_{end:%Y%m%d}"
    run_label = f"{label}_{config.get('pair_mode', 'long_only')}"   # 产出文件带 pair_mode,不同模式互不覆盖
    os.makedirs(config["save_dir"], exist_ok=True)

    # ---- 1. 行情 ----
    data_path = get_market_data_path(code_id, frequency)
    market_df = load_market_data(start, end, data_path, config["his_buff_days"])
    logger.info(f"行情加载完成: {code_id} {frequency} {len(market_df)} bars "
                f"({market_df['datetime'].iloc[0]} ~ {market_df['datetime'].iloc[-1]})")

    # ---- 2. basedata(带缓存) ----
    cache_path = os.path.join(config["save_dir"],
                              f"basedata_{code_id}_{frequency}_{label}_N{'-'.join(map(str, n_set))}.pkl")
    if config.get("use_cache", True) and os.path.exists(cache_path):
        basedata = pd.read_pickle(cache_path)
        logger.info(f"basedata 命中缓存: {cache_path}")
    else:
        basedata = build_basedata(market_df, n_set, config["atr_period"])
        basedata.to_pickle(cache_path)
        logger.info(f"basedata 预计算完成并缓存: {cache_path}")


    # ---- 3. 训练/验证切分(评估窗内按时间前70%/后30%) ----
    dt = market_df["datetime"]
    eval_mask = ((dt >= start) & (dt <= end)).to_numpy()
    span = end - start
    split_dt = start + span * config["train_ratio"]
    train_mask = ((dt >= start) & (dt < split_dt)).to_numpy()
    test_mask = ((dt >= split_dt) & (dt <= end)).to_numpy()
    logger.info(f"评估窗 {eval_mask.sum()} bars | 训练 {train_mask.sum()} | 验证 {test_mask.sum()} "
                f"(切分点 {split_dt:%Y-%m-%d %H:%M})")

    cfg = {
        "n_set": n_set,
        "primary_n": config["primary_n"],
        "round_trip_cost": config["round_trip_cost"],
        "n_blocks": config["n_blocks"],
        "pair_mode": config.get("pair_mode", "long_only"),
        "frequency": frequency,
    }
    logger.info(f"配对模式 pair_mode={cfg['pair_mode']}"
                f"(both=同参数多空配对一条链 / long_only / short_only)")

    # ---- 4. 信号列清单(按函数分组,逐函数处理) ----
    factor_ns = importlib.import_module(config["factor_module"])
    func_filter = set(config.get("factor_funcs_filter") or [])
    func_groups = []   # [(func_name, 该函数的全部信号列)]
    for dict_name in config["factor_dicts"]:
        func_cfg_dict = getattr(factor_ns, dict_name)
        for func_name, func_cfg in func_cfg_dict.items():
            if func_filter and func_name not in func_filter:
                continue
            ids = generate_signal_ids_from(factor_ns, func_name, func_cfg)
            limit = config.get("col_limit_per_func", 0)
            if limit and len(ids) > limit:
                ids = ids[:limit]
            func_groups.append((func_name, ids))
            logger.info(f"{dict_name}/{func_name}: {len(ids)} 列")
    n_total = sum(len(ids) for _, ids in func_groups)
    n_funcs = len(func_groups)
    t_suggest = float(np.sqrt(2 * np.log(max(n_total, 2))))
    logger.info(f"信号列总数: {n_total} | 函数数: {n_funcs} | 多重检验 t 参考(√(2lnN)): {t_suggest:.2f}"
                f"(仅作 t_按日 列的参考标注;按函数逐个处理,统计统一汇总到一个文件)")

    # ---- 5. 逐函数统计:一个函数一个函数地跑(串行/多进程),结果统一汇总到一个文件 ----
    _init_worker(market_df, basedata, eval_mask, train_mask, test_mask, cfg, config["factor_module"])
    errors = []
    final_parts = []   # 各函数最终名单(结尾汇总打印用)
    stats_path = os.path.join(config["save_dir"], f"信号点统计_{code_id}_{frequency}_{run_label}.csv")
    surv_path = os.path.join(config["save_dir"], f"幸存者_{code_id}_{frequency}_{run_label}.csv")
    final_path = os.path.join(config["save_dir"], f"最终名单_{code_id}_{frequency}_{run_label}.csv")
    file_started = {"stats": False, "surv": False, "final": False}   # 统一文件:首次重写建头,之后追加
    num_workers = config.get("num_workers", 0)
    t_start = datetime.now()
    eval_pool = None
    if num_workers and num_workers > 1:
        logger.info(f"创建评估进程池 workers={num_workers}(行情/basedata 每个 worker 只传一次;"
                    f"任务按函数分批,不一次性全开)...")
        eval_pool = ProcessPoolExecutor(max_workers=num_workers,
                                        initializer=_init_worker,
                                        initargs=(market_df, basedata, eval_mask, train_mask,
                                                  test_mask, cfg, config["factor_module"]))
    try:
        done_cols = 0
        for fi, (func_name, ids) in enumerate(func_groups, 1):
            n_f = len(ids)
            logger.info(f"===== 函数 {fi}/{n_funcs}: {func_name} 共 {n_f} 列 | "
                        f"全局 {done_cols}/{n_total} 列已完成 | 剩余函数 {n_funcs - fi} 个 =====")
            t0f = datetime.now()
            func_rows = []
            if eval_pool is not None:
                futures = [eval_pool.submit(_eval_signal_id, sid) for sid in ids]
                mp_iter = as_completed(futures)
                if tqdm is not None:
                    mp_iter = tqdm(mp_iter, total=len(futures), unit="列", ncols=110,
                                   desc=f"[{fi}/{n_funcs}] {func_name[:20]}")
                for j, fut in enumerate(mp_iter, 1):
                    sid, rows, err = fut.result()
                    if err:
                        errors.append((sid, err))
                    else:
                        func_rows.extend(rows)
                    if j % config["log_every"] == 0 or j == n_f:
                        el = (datetime.now() - t0f).total_seconds() / 60
                        eta = el / max(j, 1) * (n_f - j)
                        # 多进程并行无单一"当前",以最近完成的一列为锚
                        logger.info(f"[{func_name} {j}/{n_f}] 最近完成: {sid.split('^')[0]} | "
                                    f"剩余 {n_f - j} 列 | 已用 {el:.1f} min | "
                                    f"预计还需 {eta:.1f} min | 异常 {len(errors)}")
            else:
                ser_iter = ids
                if tqdm is not None:
                    ser_iter = tqdm(ids, total=n_f, unit="列", ncols=110,
                                    desc=f"[{fi}/{n_funcs}] {func_name[:20]}")
                for j, sid in enumerate(ser_iter, 1):
                    if (j - 1) % config["log_every"] == 0 or j == n_f:
                        el = (datetime.now() - t0f).total_seconds() / 60
                        eta = el / max(j - 1, 1) * (n_f - j + 1)
                        logger.info(f"[{func_name} {j}/{n_f}] 正在: {sid.split('^')[0]} | "
                                    f"剩余 {n_f - j + 1} 列 | 已用 {el:.1f} min | "
                                    f"预计还需 {eta:.1f} min | 异常 {len(errors)}")
                    _, rows, err = _eval_signal_id(sid)
                    if err:
                        errors.append((sid, err))
                    else:
                        func_rows.extend(rows)
            # ---- 本函数完成:统计先落盘,再立即终选(强过滤→score→聚类→每组前3) ----
            func_df = pd.DataFrame(func_rows)
            if not func_df.empty:
                _append_csv(func_df, stats_path, not file_started["stats"])
                file_started["stats"] = True
            try:
                surv, final = _select_one(func_df, config["select"])
            except Exception as e:
                logger.error(f"终选异常[{func_name}]: {type(e).__name__}: {e} | 统计已保存,该函数跳过终选")
                surv, final = pd.DataFrame(), pd.DataFrame()
            if not surv.empty:
                surv["函数"] = func_name
                _append_csv(surv, surv_path, not file_started["surv"])
                file_started["surv"] = True
            if not final.empty:
                final["函数"] = func_name
                final_parts.append(final)
                _append_csv(final, final_path, not file_started["final"])
                file_started["final"] = True
            done_cols += n_f
            logger.info(f"===== 函数完成 {func_name}: 统计 {len(func_df)} 行 → 幸存 {len(surv)} → "
                        f"最终名单 {len(final)} 名(已写入统一文件) | "
                        f"本函数 {(datetime.now() - t0f).total_seconds() / 60:.1f} min | "
                        f"全局 {done_cols}/{n_total} 列 | 剩余函数 {n_funcs - fi} 个 =====")
    finally:
        if eval_pool is not None:
            eval_pool.shutdown(wait=True, cancel_futures=True)
            logger.info("评估进程池已关闭回收")

    if errors:
        err_path = os.path.join(config["save_dir"], f"异常_{code_id}_{frequency}_{run_label}.txt")
        with open(err_path, "w", encoding="utf-8") as f:
            for sid, err in errors[:200]:
                f.write(f"{sid}\n{err}\n{'=' * 80}\n")
        logger.info(f"异常明细(前200)已保存: {err_path}")

    # ---- 6. 汇总(终选已在每个函数完成时立即做过并写入统一文件) ----
    final_df = pd.concat(final_parts, ignore_index=True) if final_parts else pd.DataFrame()
    logger.info(f"全部完成: 总耗时 {(datetime.now() - t_start).total_seconds() / 60:.1f} min | "
                f"最终名单累计 {len(final_df)} 名 | 三个统一文件在 {config['save_dir']}")
    if not final_df.empty:
        show_cols = [c for c in ["函数", "cluster", "信号列", "方向", "n_全期", "均值净%", "胜率%",
                                 "N20均值净%", "N30均值净%", "单笔夏普", "标准差%",
                                 "最大单笔净%", "最小单笔净%", "分块一致", "衰减差%"]
                     if c in final_df.columns]
        logger.info(f"\n{final_df[show_cols].head(30).to_string(index=False)}")

    # ---- 7. 结束时按方向拆分另存:多头/空头/双向(both) 各一个文件 ----
    for prefix, src_path in (("信号点统计", stats_path), ("幸存者", surv_path), ("最终名单", final_path)):
        if not os.path.exists(src_path):
            continue
        try:
            src_df = pd.read_csv(src_path)
        except Exception as e:
            logger.warning(f"按方向拆分跳过 {src_path}: {e}")
            continue
        if "方向" not in src_df.columns or src_df.empty:
            continue
        for direction, ddf in src_df.groupby("方向"):
            dpath = os.path.join(config["save_dir"],
                                 f"{prefix}_{direction}_{code_id}_{frequency}_{run_label}.csv")
            ddf.to_csv(dpath, index=False, encoding="utf-8-sig")
            logger.info(f"按方向拆分: {prefix} × {direction} 共 {len(ddf)} 行 → {dpath}")


def reselect(config: dict):
    """【2026-12-17】重筛模式: 不重算统计, 只对已保存的 信号点统计_*.csv 重跑
    强过滤→score→聚类→每组前N(复用 final_select 同一套逻辑, 结果语义与首跑一致)。
    用法: CONFIG 里设 "reselect_from" = 统计csv路径, 改好 "select" 阈值后直接运行;
    产出 幸存者/最终名单 文件名自动带 _重筛{reselect_label} 后缀, 不覆盖首跑结果。
    """
    stats_csv = config["reselect_from"]
    code_id = config["code_id"]
    frequency = config["frequency"]
    label = f"{Path(stats_csv).stem.split('_', 3)[3]}_重筛{config.get('reselect_label', '')}"
    df = pd.read_csv(stats_csv)
    logger.info(f"重筛模式: 读取 {stats_csv} 共 {len(df)} 行 | 筛选条件: {config['select']}")
    final_df = final_select(df, config["select"], config["save_dir"], code_id, frequency, label)
    if not final_df.empty:
        show_cols = [c for c in ["函数", "cluster", "信号列", "方向", "n_全期", "均值净%", "胜率%",
                                 "N20均值净%", "N30均值净%", "单笔夏普", "标准差%",
                                 "最大单笔净%", "最小单笔净%", "分块一致", "衰减差%"]
                     if c in final_df.columns]
        final_df0 = final_df[show_cols].sort_values(["方向",  "均值净%"])
        logger.info(f"\n{final_df0.to_string(index=False)}")
    return final_df


def generate_signal_ids_from(factor_ns, signal_name: str, signal_params_config: dict) -> List[str]:
    """优先用因子池自带的 generate_signal_ids;没有则本地实现一份等价的"""
    if hasattr(factor_ns, "generate_signal_ids"):
        return factor_ns.generate_signal_ids(signal_name, signal_params_config)
    from 因子工程.单测试文档.factor_pool_channel_V2_raw import generate_signal_ids
    return generate_signal_ids(signal_name, signal_params_config)


# "DCE_jm": rf"D:\贵金属_data\dec_{frequency}\DCE_jm_{frequency}.csv",
# "DCE_i": rf"D:\贵金属_data\dec_{frequency}\DCE_i_{frequency}.csv",
# "DCE_a": rf"D:\贵金属_data\dec_{frequency}\DCE_a_{frequency}.csv",
# "DCE_b": rf"D:\贵金属_data\dec_{frequency}\DCE_b_{frequency}.csv",
# "DCE_m": rf"D:\贵金属_data\dec_{frequency}\DCE_m_{frequency}.csv",
# "DCE_p": rf"D:\贵金属_data\dec_{frequency}\DCE_p_{frequency}.csv",

if __name__ == "__main__":
    from filter_pool import *

    # frequency= "1h"
    # code_id = "DCE_jm"
    frequency= "15min"
    code_id = "ANTUSDT"
    save_dir= rf"D:\stg_multi_factor_nick\run_data_result\f_signal_point_lab_{code_id}_{frequency}_2605-2611"
    os.makedirs(save_dir, exist_ok=True)
    CONFIG = {
        # ---- 品种与窗口 ----
        "code_id": code_id,                    # 只测黄金
        "frequency": frequency ,
        "time_range": ("2026-11-01", "2026-11-30"),
        "save_dir": save_dir,
        "his_buff_days": 30,                       # 指标预热缓冲
        # ---- basedata ----
        "n_set": [ 20, 30, 40, 50, 60],             # 前瞻窗口集合
        "primary_n": 20,                           # 主统计窗口
        "atr_period": 30,
        "use_cache": True,                         # basedata 缓存,改 n_set/窗口后自动重算
        # ---- 统计口径 ----
        "round_trip_cost": 0.0000,                 # taker 双边,与现有回测一致
        "train_ratio": 0.7,                        # 切分仅产出前后一致性验证列(主指标为全期口径)
        "n_blocks": 10,                            # 分块一致性块数
        "pair_mode": "both",                  # both=同参数多空配对(池需有 _short 函数) / long_only / short_only
                                                    # 方向行自动按链内容出:多空都有→both/多/空三行;单边→单行
        # ---- 因子来源 ----
        "factor_module": "filter_pool",
        "factor_dicts": ["MOM_right_direct_long", "MOM_left_direct_long"],
        "factor_funcs_filter": [],                 # 空=字典内全部函数;填函数名列表=只测指定函数
        "col_limit_per_func": 0,                   # 0=全量;试跑可设 200~500
        # ---- 执行 ----
        "num_workers": 10,                          # 0/1=串行,>1=多进程(按函数逐个处理)
        "log_every": 1000,
        # ---- 终选规则(强制) + 聚类(参考 run_entris 的 force_evaluate/cluster 骨架) ----

        # "reselect_from": rf"{save_dir}\信号点统计_ANTUSDT_5min_20261101_20261130_both.csv",
        # "reselect_label": "v1",     # 可选, 区分多轮重筛
        "select": {
            "mean_net_min": 0.000,                          # 均值净% > 万分之五(列单位为%,0.05=0.05%)
            "horizon_cols": ["N20均值净%","N30均值净%", "N40均值净%"],   # 持有期死要求列(需加 N10/N40/N50 自行增列)
            "horizon_min": 0.000,                           # 各持有期列同样 > 万分之五
            "win_rate_min": 40.0,                          # 胜率% > 40
            "n_min":10,                                   # 交易笔数 ≥ 20(全期口径 n_全期)
            "score_config": {"均值净%": 1 /5,              # score:收益性
                             "单笔夏普": 1 / 5,            #       稳定性
                             "分块一致": 1 / 5,
                             "胜率%":1/5,
                             "最小单笔净%":1/5,
        },
            "n_clusters": 7,                               # 聚类组数(自动收缩到唯一样本数)
            "max_clusters": 6,                             # 按组内score均值入选的组数上限
            "per_cluster_top":2 ,                          # 每组按 score 取前 3 → ≈15 名
            "cluster_cols": ["n_train", "标准差%", "胜率%",
                             "单笔夏普", "MFE均值%", "MAE均值%",
                             "最小单笔净%", "分块一致", "重叠度"],   # 行为画像列(仅保留全有限列)
        },
    }

if __name__ == "__main__":
    if CONFIG.get("reselect_from"):
        reselect(CONFIG)   # 重筛模式: 只重跑筛选段, 读已保存的统计csv, 不重算
    else:
        main(CONFIG)
