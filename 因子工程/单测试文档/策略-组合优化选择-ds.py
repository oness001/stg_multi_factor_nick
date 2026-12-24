
"""
策略组合选择优化（pymoo）+ 多维最优结果可视化
--------------------------------------------------------------------
用法：
  1) 修改顶部 CONFIG 区的文件路径与参数
  2) 直接运行本文件（IDE 里 Run 即可，无需命令行参数）
输出：
  OUTPUT_DIR/pareto_front.csv                   Pareto 前沿所有解
  OUTPUT_DIR/convergence_history.csv            每代收敛历史
  OUTPUT_DIR/convergence.png                    收敛曲线
  OUTPUT_DIR/best_per_dimension_summary.csv     每个维度最优组的汇总
  OUTPUT_DIR/dim_{i}_{obj}_nav.csv              该维度最优组的组合净值
  OUTPUT_DIR/dim_{i}_{obj}_nav.png              该维度最优组的净值/回撤/滚动 Sharpe 图
  OUTPUT_DIR/all_dimensions_nav_comparison.png  所有维度最优组净值对比
  OUTPUT_DIR/final_selected.csv                 综合最优组策略列表
  OUTPUT_DIR/final_evaluation.csv               综合最优组的完整评估
"""

import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from pymoo.termination import get_termination

warnings.filterwarnings("ignore")

# =====================================================================
# CONFIG —— 只改这里
# =====================================================================
METRICS_CSV = r"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果\15min-per_cm\15min-both-GCmain-15\所有测试策略.csv"
NAV_CSV     = r"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果\15min-per_cm\15min-both-GCmain-15\所有测试策略jz.csv"
POS_CSV     = r"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果\15min-per_cm\15min-both-GCmain-15\所有测试策略pos.csv"
OUTPUT_DIR  = r"D:\stg_multi_factor_nick\run_data_result\signal_point_lab_GCmain_15min_05_12\opt_stgs\_inverse_GCmain_both_1_1_1_1_plus\二次组合策略结果\output"

N_SELECT      = 5
POP_SIZE      = 120
N_GEN         = 200
SEED          = 42
SPLIT_RATIO   = 0.8
TOP_K         = 5
BARS_PER_YEAR = None       # None=自动推断

# 1~5 个目标
OBJECTIVES = [
    "rolling_sharpe_positive_ratio",
    "loo_sharpe_max_drop_ratio",
    "max_drawdown",
    "avg_pairwise_corr",
    "avg_position_corr",
]

OBJ_DIRECTION = {
    "sharpe": -1,
    "avg_pairwise_corr": 1,
    "avg_position_corr": 1,
    "rolling_sharpe_positive_ratio": -1,
    "loo_sharpe_max_drop_ratio": 1,
    "sharpe_decay": 1,
    "enb": -1,
    "max_drawdown": -1,
}

# 综合最优组的硬约束
FINAL_AVG_CORR_THRESHOLD = 0.5
FINAL_POS_CORR_THRESHOLD = 0.7


# =====================================================================
# 工具函数
# =====================================================================
def fmt(v, nd=3):
    if v is None:
        return "NA"
    try:
        f = float(v)
        return "NA" if not np.isfinite(f) else f"{f:.{nd}f}"
    except Exception:
        return str(v)


def load_data():
    nav = pd.read_csv(NAV_CSV, index_col=0)
    nav.index = pd.to_datetime(nav.index)
    pos = pd.read_csv(POS_CSV, index_col=0)
    pos.index = pd.to_datetime(pos.index)

    stats = pd.read_csv(METRICS_CSV) if os.path.exists(METRICS_CSV) else None

    price_cols = {"open", "high", "low", "close", "volume"}
    pos_cols = [c for c in pos.columns if c not in price_cols]

    common = sorted(set(nav.columns) & set(pos_cols))
    nav = nav[common]
    pos = pos[common]
    print(f"[load] nav={nav.shape}, pos={pos.shape}, strategies={len(common)}")
    return nav, pos, stats, common


def to_return(nav: pd.DataFrame) -> pd.DataFrame:
    nav = nav.astype(float).copy()
    first_abs = nav.iloc[0].abs().median()
    if np.isfinite(first_abs) and first_abs < 0.5:
        nav = 1.0 + nav / 100.0
    return nav.pct_change().fillna(0.0)


def infer_bars_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 252.0
    span = (index[-1] - index[0]).total_seconds()
    if span <= 0:
        return 252.0
    return len(index) / (span / (365.0 * 86400.0))


# =====================================================================
# 完整评估器
# =====================================================================
def _perf(r: pd.Series, bpy: float):
    ann = r.mean() * bpy
    vol = r.std() * np.sqrt(bpy)
    sharpe = ann / vol if vol > 1e-12 else np.nan
    cum = (1.0 + r).cumprod()
    dd = cum / cum.cummax() - 1.0
    mdd = dd.min() if len(dd) else np.nan
    return ann, vol, sharpe, mdd


def evaluate_group(nav, pos, stats=None, bars_per_year=None, split_ratio=0.7):
    from scipy.stats import spearmanr

    cols = list(nav.columns)
    n = len(cols)
    if n == 0:
        return {"error": "empty group"}

    nav = nav.dropna(how="all")
    pos = pos.reindex(nav.index).fillna(0.0)
    ret = to_return(nav)

    if bars_per_year is None:
        bars_per_year = infer_bars_per_year(ret.index)

    R = ret.mean(axis=1)
    ann, vol, sharpe, mdd = _perf(R, bars_per_year)

    corr = ret.corr().fillna(0.0)
    off = corr.values[np.triu_indices(n, 1)] if n > 1 else np.array([])
    avg_corr = float(np.nanmean(off)) if off.size else 0.0

    pos_corr = pos.corr().fillna(0.0)
    poff = pos_corr.values[np.triu_indices(n, 1)] if n > 1 else np.array([])
    avg_pos_corr = float(np.nanmean(poff)) if poff.size else 0.0

    w = np.ones(n) / n
    C = corr.values.copy()
    np.fill_diagonal(C, 1.0)
    denom = float(w @ C @ w)
    enb = 1.0 / denom if denom > 1e-12 else np.nan

    split_idx = int(len(ret) * split_ratio)
    ret_in, ret_out = ret.iloc[:split_idx], ret.iloc[split_idx:]
    R_in, R_out = R.iloc[:split_idx], R.iloc[split_idx:]
    _, _, sharpe_in, _ = _perf(R_in, bars_per_year)
    _, _, sharpe_out, _ = _perf(R_out, bars_per_year)
    sharpe_decay = (
        float((sharpe_out - sharpe_in) / abs(sharpe_in))
        if np.isfinite(sharpe_in) and abs(sharpe_in) > 1e-9
        else np.nan
    )

    try:
        def _ss(df):
            return df.mean() / (df.std() + 1e-12) * np.sqrt(bars_per_year)
        rs = (
            spearmanr(_ss(ret_in).values, _ss(ret_out).values).statistic
            if n >= 3 and len(ret_in) > 2 and len(ret_out) > 2
            else np.nan
        )
    except Exception:
        rs = np.nan

    loo_max_drop = np.nan
    if n >= 2:
        loo = []
        for i in range(n):
            rr = ret.drop(columns=[cols[i]]).mean(axis=1)
            _, _, s, _ = _perf(rr, bars_per_year)
            loo.append(s)
        loo_min = float(np.nanmin(loo))
        if np.isfinite(sharpe) and abs(sharpe) > 1e-9:
            loo_max_drop = float((sharpe - loo_min) / abs(sharpe))

    win = max(20, min(120, len(R) // 5)) if len(R) > 20 else max(5, len(R) // 3)
    sR = pd.Series(R)
    roll = sR.rolling(win).mean() / (sR.rolling(win).std() + 1e-12) * np.sqrt(bars_per_year)
    rv = roll.dropna()
    rolling_pos = float((rv > 0).mean()) if len(rv) else np.nan

    cost_ratio = np.nan
    if stats is not None and "交易成本占比%" in stats.columns:
        st = stats.copy()
        if "策略名称" in st.columns:
            st = st.set_index("策略名称")
        common_s = [c for c in cols if c in st.index]
        if common_s:
            cost_ratio = float(
                st.loc[common_s, "交易成本占比%"].astype(float).mean() / 100.0
            )

    return {
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "max_drawdown": float(mdd) if np.isfinite(mdd) else None,
        "avg_pairwise_corr": float(avg_corr) if np.isfinite(avg_corr) else None,
        "avg_position_corr": float(avg_pos_corr) if np.isfinite(avg_pos_corr) else None,
        "enb": float(enb) if np.isfinite(enb) else None,
        "sharpe_decay": float(sharpe_decay) if np.isfinite(sharpe_decay) else None,
        "rank_stability": float(rs) if np.isfinite(rs) else None,
        "loo_sharpe_max_drop_ratio": float(loo_max_drop) if np.isfinite(loo_max_drop) else None,
        "rolling_sharpe_positive_ratio": float(rolling_pos) if np.isfinite(rolling_pos) else None,
        "cost_ratio": float(cost_ratio) if np.isfinite(cost_ratio) else None,
        "meta": {
            "n_strategies": n,
            "n_bars": int(len(ret)),
            "bars_per_year": float(bars_per_year),
            "split_idx": int(split_idx),
            "sharpe_in": float(sharpe_in) if np.isfinite(sharpe_in) else None,
            "sharpe_out": float(sharpe_out) if np.isfinite(sharpe_out) else None,
        },
    }


# =====================================================================
# 快速评估器（含缓存）
# =====================================================================
class FastEvaluator:
    def __init__(self, ret: pd.DataFrame, pos: pd.DataFrame, bpy: float, objectives: list):
        self.ret_values = ret.values.astype(np.float64)
        self.corr_matrix = ret.corr().fillna(0.0).values.astype(np.float64)
        self.pos_corr_matrix = pos.corr().fillna(0.0).values.astype(np.float64)
        self.bpy = bpy
        self.n_bars = self.ret_values.shape[0]
        self.cache = {}

        self.need_rolling = "rolling_sharpe_positive_ratio" in objectives
        self.need_loo     = "loo_sharpe_max_drop_ratio" in objectives
        self.need_enb     = "enb" in objectives
        self.need_decay   = "sharpe_decay" in objectives
        self.need_mdd     = "max_drawdown" in objectives
        if self.need_decay:
            self.split_idx = int(self.n_bars * 0.7)

    def _sharpe_of(self, r):
        ann = r.mean() * self.bpy
        vol = r.std() * np.sqrt(self.bpy)
        return float(ann / vol) if vol > 1e-12 else 0.0

    def eval(self, idx_tuple):
        if idx_tuple in self.cache:
            return self.cache[idx_tuple]

        idx = np.array(list(idx_tuple), dtype=int)
        k = len(idx)
        if k < 2:
            res = {key: 0.0 for key in [
                "sharpe", "avg_pairwise_corr", "avg_position_corr",
                "rolling_sharpe_positive_ratio", "loo_sharpe_max_drop_ratio",
                "sharpe_decay", "enb", "max_drawdown"]}
            self.cache[idx_tuple] = res
            return res

        sub_ret = self.ret_values[:, idx]
        R = sub_ret.mean(axis=1)
        sharpe = self._sharpe_of(R)

        mdd = 0.0
        if self.need_mdd:
            cum = np.cumprod(1.0 + R)
            rm = np.maximum.accumulate(cum)
            mdd = float((cum / rm - 1.0).min())

        sub_corr = self.corr_matrix[np.ix_(idx, idx)]
        mask = np.triu(np.ones_like(sub_corr, dtype=bool), 1)
        avg_corr = float(sub_corr[mask].mean()) if mask.any() else 0.0

        sub_pc = self.pos_corr_matrix[np.ix_(idx, idx)]
        avg_pos_corr = float(sub_pc[mask].mean()) if mask.any() else 0.0

        rolling_pos = 0.5
        if self.need_rolling:
            win = max(20, min(120, self.n_bars // 5))
            if self.n_bars > win:
                s = pd.Series(R)
                rm = s.rolling(win).mean().values
                rs = s.rolling(win).std().values
                roll = rm[win - 1:] / (rs[win - 1:] + 1e-12) * np.sqrt(self.bpy)
                rolling_pos = float((roll > 0).mean())

        loo_max_drop = 0.0
        if self.need_loo:
            loo_sh = []
            for j in range(k):
                other = np.delete(idx, j)
                loo_sh.append(self._sharpe_of(self.ret_values[:, other].mean(axis=1)))
            loo_max_drop = (
                (sharpe - min(loo_sh)) / abs(sharpe) if abs(sharpe) > 1e-9 else 0.0
            )

        enb = float(k)
        if self.need_enb:
            w = np.ones(k) / k
            C = sub_corr.copy()
            np.fill_diagonal(C, 1.0)
            d = float(w @ C @ w)
            enb = 1.0 / d if d > 1e-12 else float(k)

        decay = 0.0
        if self.need_decay:
            R_in = self.ret_values[:self.split_idx, :][:, idx].mean(axis=1)
            R_out = self.ret_values[self.split_idx:, :][:, idx].mean(axis=1)
            s_in = self._sharpe_of(R_in)
            s_out = self._sharpe_of(R_out)
            if abs(s_in) > 1e-9:
                decay = (s_out - s_in) / abs(s_in)

        res = {
            "sharpe": float(sharpe),
            "avg_pairwise_corr": avg_corr,
            "avg_position_corr": avg_pos_corr,
            "rolling_sharpe_positive_ratio": rolling_pos,
            "loo_sharpe_max_drop_ratio": float(loo_max_drop),
            "sharpe_decay": float(decay),
            "enb": float(enb),
            "max_drawdown": mdd,
        }
        self.cache[idx_tuple] = res
        return res


# =====================================================================
# pymoo Problem
# =====================================================================
class StrategySelectionProblem(ElementwiseProblem):
    def __init__(self, evaluator, n_strategies, n_select, objectives):
        self.evaluator = evaluator
        self.n_select = n_select
        self.objectives = objectives
        super().__init__(
            n_var=n_strategies,
            n_obj=len(objectives),
            n_ieq_constr=0,
            vtype=bool,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        idx = np.where(x)[0]
        if len(idx) != self.n_select:
            out["F"] = np.array([1e6] * len(self.objectives))
            return

        res = self.evaluator.eval(tuple(sorted(idx.tolist())))
        f = []
        for obj in self.objectives:
            val = res.get(obj, None)
            if val is None or not np.isfinite(val):
                f.append(1e6)
                continue
            if obj == "sharpe_decay":
                f.append(abs(float(val)))
                continue
            direction = OBJ_DIRECTION.get(obj, 1)
            f.append(-float(val) if direction == -1 else float(val))
        out["F"] = np.array(f, dtype=float)


# =====================================================================
# 自定义算子
# =====================================================================
class SubsetSampling(Sampling):
    def __init__(self, n_select):
        super().__init__()
        self.n_select = n_select

    def _do(self, problem, n_samples, **kwargs):
        X = np.zeros((n_samples, problem.n_var), dtype=bool)
        for k in range(n_samples):
            X[k, np.random.permutation(problem.n_var)[:self.n_select]] = True
        return X


class SubsetCrossover(Crossover):
    def __init__(self, n_select):
        super().__init__(2, 1)
        self.n_select = n_select

    def _do(self, problem, X, **kwargs):
        n_matings = X.shape[1]
        n_var = problem.n_var
        n_sel = self.n_select
        out = np.zeros((1, n_matings, n_var), dtype=bool)
        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
            both = np.logical_and(p1, p2)
            out[0, k, both] = True
            remaining = n_sel - int(both.sum())
            if remaining > 0:
                xor = np.where(np.logical_xor(p1, p2))[0]
                if len(xor) >= remaining:
                    pick = np.random.permutation(xor)[:remaining]
                else:
                    pool = np.where(p1 & ~both)[0]
                    pick = np.random.permutation(pool)[:remaining]
                out[0, k, pick] = True
        return out


class SubsetMutation(Mutation):
    def __init__(self, n_select, rate=1.0):
        super().__init__()
        self.n_select = n_select
        self.rate = rate

    def _do(self, problem, X, **kwargs):
        for k in range(X.shape[0]):
            if np.random.random() > self.rate:
                continue
            sel = np.where(X[k])[0]
            unsel = np.where(~X[k])[0]
            if len(sel) > 0 and len(unsel) > 0:
                X[k, np.random.choice(sel)] = False
                X[k, np.random.choice(unsel)] = True
        return X


# =====================================================================
# 收敛回调
# =====================================================================
class ConvergenceCallback(Callback):
    def __init__(self, objectives):
        super().__init__()
        self.objectives = objectives
        self.history = []

    def notify(self, algorithm):
        F = algorithm.pop.get("F")
        if F is None or len(F) == 0:
            return
        row = {"gen": int(algorithm.n_gen), "n_pop": int(len(F))}
        for i, obj in enumerate(self.objectives):
            row[f"min_{obj}"] = float(np.nanmin(F[:, i]))
            row[f"mean_{obj}"] = float(np.nanmean(F[:, i]))
        self.history.append(row)


# =====================================================================
# 画图
# =====================================================================
def plot_convergence(conv_df, objectives, out_png):
    n_obj = len(objectives)
    fig, axes = plt.subplots(n_obj, 1, figsize=(12, 4 * n_obj), sharex=True)
    if n_obj == 1:
        axes = [axes]
    for i, obj in enumerate(objectives):
        ax = axes[i]
        ax.plot(conv_df["gen"], conv_df[f"min_{obj}"], lw=1.6, label="min")
        ax.plot(conv_df["gen"], conv_df[f"mean_{obj}"], lw=1.0, alpha=0.6, label="mean")
        ax.set_ylabel(obj, fontsize=10)
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Generation")
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close()


def plot_group_performance(R: pd.Series, split_idx: int,
                            bpy: float, metrics: dict,
                            out_path: str, title: str):
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 10),
        gridspec_kw={"height_ratios": [2, 1, 1]}, sharex=True
    )

    nav_curve = (1 + R).cumprod()
    split_dt = nav_curve.index[min(split_idx, len(nav_curve) - 1)]

    # 净值
    ax = axes[0]
    ax.plot(nav_curve.index, nav_curve.values, lw=1.5, color="black")
    ax.axvline(split_dt, color="red", ls="--", alpha=0.6)
    ax.axhline(1.0, color="gray", lw=0.5)
    ax.set_ylabel("Cumulative NAV")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)

    # 回撤
    rm = nav_curve.cummax()
    dd = nav_curve / rm - 1.0
    ax = axes[1]
    ax.fill_between(dd.index, dd.values, 0, color="red", alpha=0.3)
    ax.plot(dd.index, dd.values, color="red", lw=0.8)
    ax.axvline(split_dt, color="red", ls="--", alpha=0.6)
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)

    # 滚动 Sharpe
    win = max(20, min(120, len(R) // 5))
    sR = pd.Series(R)
    roll = (
        sR.rolling(win).mean()
        / (sR.rolling(win).std() + 1e-12)
        * np.sqrt(bpy)
    )
    ax = axes[2]
    ax.plot(roll.index, roll.values, lw=0.8, color="steelblue")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(split_dt, color="red", ls="--", alpha=0.6)
    ax.set_ylabel(f"Rolling Sharpe (win={win})")
    ax.set_xlabel("Datetime")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_all_dimensions_comparison(groups, out_png):
    """groups: list of (label, R_series)"""
    fig, ax = plt.subplots(figsize=(14, 7))
    for label, R in groups:
        nav = (1 + R).cumprod()
        ax.plot(nav.index, nav.values, lw=1.4, label=label)
    ax.axhline(1.0, color="gray", lw=0.5)
    ax.set_title("Best group per dimension - cumulative NAV comparison")
    ax.set_ylabel("Cumulative NAV")
    ax.set_xlabel("Datetime")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close()


# =====================================================================
# 主流程
# =====================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 72)
    print(f"[start] {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 72)

    if len(OBJECTIVES) > 5:
        print(f"[warn] OBJECTIVES 有 {len(OBJECTIVES)} 个，建议 ≤5")

    nav, pos, stats, cols = load_data()
    n_strategies = len(cols)
    if n_strategies < N_SELECT:
        raise ValueError(f"策略数 {n_strategies} < N_SELECT {N_SELECT}")

    ret_full = to_return(nav)
    bpy = BARS_PER_YEAR if BARS_PER_YEAR is not None else infer_bars_per_year(ret_full.index)
    print(f"[data] n_strategies={n_strategies}, n_bars={len(ret_full)}, bpy={bpy:.1f}")
    print(f"[data] range: {ret_full.index[0]} ~ {ret_full.index[-1]}")
    print(f"[config] N_SELECT={N_SELECT}, POP_SIZE={POP_SIZE}, N_GEN={N_GEN}")
    print(f"[config] OBJECTIVES={OBJECTIVES}")

    # 优化只用训练期
    split_idx = int(len(ret_full) * SPLIT_RATIO)
    ret_train = ret_full.iloc[:split_idx]
    pos_train = pos.reindex(ret_full.index).iloc[:split_idx].fillna(0.0)

    fast_eval = FastEvaluator(ret_train, pos_train, bpy, OBJECTIVES)

    problem = StrategySelectionProblem(
        evaluator=fast_eval,
        n_strategies=n_strategies,
        n_select=N_SELECT,
        objectives=OBJECTIVES,
    )

    callback = ConvergenceCallback(OBJECTIVES)

    if len(OBJECTIVES) == 1:
        algorithm = GA(
            pop_size=POP_SIZE,
            sampling=SubsetSampling(N_SELECT),
            crossover=SubsetCrossover(N_SELECT),
            mutation=SubsetMutation(N_SELECT),
            eliminate_duplicates=True,
        )
        print("[algo] 单目标 GA")
    else:
        algorithm = NSGA2(
            pop_size=POP_SIZE,
            sampling=SubsetSampling(N_SELECT),
            crossover=SubsetCrossover(N_SELECT),
            mutation=SubsetMutation(N_SELECT),
            eliminate_duplicates=True,
        )
        print(f"[algo] 多目标 NSGA2 ({len(OBJECTIVES)} objectives)")

    print("[optimize] running ...")
    res = minimize(
        problem, algorithm,
        get_termination("n_gen", N_GEN),
        seed=SEED, verbose=False, callback=callback,
    )

    if res.F is None or len(res.F) == 0:
        print("[warn] 无可行解，退出")
        return

    # ---------- 收敛历史 ----------
    conv_df = pd.DataFrame(callback.history)
    conv_df.to_csv(os.path.join(OUTPUT_DIR, "convergence_history.csv"),
                   index=False, encoding="utf-8-sig")
    if len(conv_df) > 0:
        plot_convergence(conv_df, OBJECTIVES,
                         os.path.join(OUTPUT_DIR, "convergence.png"))
        print(f"[output] convergence_history.csv / convergence.png")

    # ---------- Pareto 前沿 ----------
    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    front_rows = []
    for i in range(len(F)):
        idx = np.where(X[i])[0]
        if len(idx) != N_SELECT:
            continue
        row = {"rank": i, "selected": "|".join(cols[j] for j in idx)}
        for k, obj in enumerate(OBJECTIVES):
            row[f"f_{obj}"] = F[i, k]
        front_rows.append(row)
    front_df = pd.DataFrame(front_rows)
    front_df.to_csv(os.path.join(OUTPUT_DIR, "pareto_front.csv"),
                    index=False, encoding="utf-8-sig")
    print(f"[output] pareto_front.csv ({len(front_df)} solutions)")

    # ---------- 每个目标维度取最优 ----------
    print("\n" + "=" * 72)
    print("[per-dimension best groups]")
    print("=" * 72)

    dim_summary_rows = []
    all_group_curves = []   # (label, R)

    for dim_i, obj in enumerate(OBJECTIVES):
        best_i = int(np.argmin(F[:, dim_i]))
        idx = np.where(X[best_i])[0]
        if len(idx) != N_SELECT:
            continue
        selected = [cols[j] for j in idx]

        ev = evaluate_group(
            nav[selected], pos[selected],
            stats=stats, bars_per_year=bpy, split_ratio=SPLIT_RATIO,
        )

        R_full = ret_full[selected].mean(axis=1)
        nav_series = (1 + R_full).cumprod()

        # 保存净值序列
        pd.DataFrame({
            "datetime": nav_series.index,
            "nav": nav_series.values,
        }).to_csv(
            os.path.join(OUTPUT_DIR, f"dim_{dim_i}_{obj}_nav.csv"),
            index=False, encoding="utf-8-sig",
        )

        # 保存图
        title = (
            f"[dim {dim_i}] best {obj} | "
            f"Sharpe={fmt(ev['sharpe'],2)} MDD={fmt(ev['max_drawdown'],4)} "
            f"avg_corr={fmt(ev['avg_pairwise_corr'],2)} "
            f"pos_corr={fmt(ev['avg_position_corr'],2)}"
        )
        plot_group_performance(
            R_full, split_idx, bpy, ev,
            os.path.join(OUTPUT_DIR, f"dim_{dim_i}_{obj}_nav.png"),
            title,
        )

        # 保存组信息与指标
        row = {
            "dim_idx": dim_i,
            "dimension": obj,
            "selected_count": len(selected),
            "selected_strategies": "|".join(selected),
        }
        for k, v in ev.items():
            if k == "meta":
                for kk, vv in v.items():
                    row[f"meta_{kk}"] = vv
            else:
                row[k] = v
        dim_summary_rows.append(row)

        all_group_curves.append((f"dim{dim_i}:{obj}", R_full))

        # 打印
        print(f"\n--- [dim {dim_i}] {obj} best ---")
        print(f"  sharpe={fmt(ev['sharpe'],3)} mdd={fmt(ev['max_drawdown'],4)} "
              f"avg_corr={fmt(ev['avg_pairwise_corr'],3)} "
              f"pos_corr={fmt(ev['avg_position_corr'],3)} "
              f"enb={fmt(ev['enb'],2)}")
        print(f"  sharpe_in={fmt(ev['meta']['sharpe_in'],3)} "
              f"sharpe_out={fmt(ev['meta']['sharpe_out'],3)} "
              f"decay={fmt(ev['sharpe_decay'],3)} "
              f"rank_stab={fmt(ev['rank_stability'],3)}")
        print(f"  loo_drop={fmt(ev['loo_sharpe_max_drop_ratio'],3)} "
              f"roll_pos={fmt(ev['rolling_sharpe_positive_ratio'],3)} "
              f"cost={fmt(ev['cost_ratio'],3)}")
        print(f"  selected ({len(selected)}):")
        for s in selected:
            print(f"    - {s[:120]}{'...' if len(s) > 120 else ''}")

    # 保存维度汇总
    if dim_summary_rows:
        pd.DataFrame(dim_summary_rows).to_csv(
            os.path.join(OUTPUT_DIR, "best_per_dimension_summary.csv"),
            index=False, encoding="utf-8-sig",
        )
        print(f"\n[output] best_per_dimension_summary.csv")

    # 全部维度净值对比
    if len(all_group_curves) > 1:
        plot_all_dimensions_comparison(
            all_group_curves,
            os.path.join(OUTPUT_DIR, "all_dimensions_nav_comparison.png"),
        )
        print(f"[output] all_dimensions_nav_comparison.png")

    # ---------- 综合最优（原逻辑）----------
    candidates = []
    for i in range(len(X)):
        idx = np.where(X[i])[0]
        if len(idx) != N_SELECT:
            continue
        r = fast_eval.eval(tuple(sorted(idx.tolist())))
        if r["avg_pairwise_corr"] > FINAL_AVG_CORR_THRESHOLD:
            continue
        if r["avg_position_corr"] > FINAL_POS_CORR_THRESHOLD:
            continue
        candidates.append({
            "sharpe": r["sharpe"],
            "avg_pairwise_corr": r["avg_pairwise_corr"],
            "avg_position_corr": r["avg_position_corr"],
            "enb": r["enb"],
            "selected": [cols[j] for j in idx],
        })

    if not candidates:
        print("\n[warn] 无满足阈值的解，回退到按 Sharpe 排序取前 K")
        for i in range(len(X)):
            idx = np.where(X[i])[0]
            if len(idx) != N_SELECT:
                continue
            r = fast_eval.eval(tuple(sorted(idx.tolist())))
            candidates.append({
                "sharpe": r["sharpe"],
                "avg_pairwise_corr": r["avg_pairwise_corr"],
                "avg_position_corr": r["avg_position_corr"],
                "enb": r["enb"],
                "selected": [cols[j] for j in idx],
            })

    candidates.sort(key=lambda d: d["sharpe"], reverse=True)
    top = candidates[:TOP_K]

    top_rows = []
    for rank, c in enumerate(top):
        top_rows.append({
            "rank": rank,
            "sharpe": c["sharpe"],
            "avg_pairwise_corr": c["avg_pairwise_corr"],
            "avg_position_corr": c["avg_position_corr"],
            "enb": c["enb"],
            "selected": "|".join(c["selected"]),
        })
    pd.DataFrame(top_rows).to_csv(
        os.path.join(OUTPUT_DIR, "top_k.csv"),
        index=False, encoding="utf-8-sig",
    )

    best_selected = top[0]["selected"]
    final_ev = evaluate_group(
        nav[best_selected], pos[best_selected],
        stats=stats, bars_per_year=bpy, split_ratio=SPLIT_RATIO,
    )

    print("\n" + "=" * 72)
    print("[overall best]")
    print("=" * 72)
    print(f"  sharpe={fmt(final_ev['sharpe'],3)} "
          f"mdd={fmt(final_ev['max_drawdown'],4)} "
          f"avg_corr={fmt(final_ev['avg_pairwise_corr'],3)} "
          f"pos_corr={fmt(final_ev['avg_position_corr'],3)}")
    print(f"  sharpe_in={fmt(final_ev['meta']['sharpe_in'],3)} "
          f"sharpe_out={fmt(final_ev['meta']['sharpe_out'],3)}")
    for s in best_selected:
        print(f"    - {s[:120]}{'...' if len(s) > 120 else ''}")

    pd.DataFrame({"selected": best_selected}).to_csv(
        os.path.join(OUTPUT_DIR, "final_selected.csv"),
        index=False, encoding="utf-8-sig",
    )

    row = {"selected": "|".join(best_selected)}
    for k, v in final_ev.items():
        if k == "meta":
            for kk, vv in v.items():
                row[f"meta_{kk}"] = vv
        else:
            row[k] = v
    pd.DataFrame([row]).to_csv(
        os.path.join(OUTPUT_DIR, "final_evaluation.csv"),
        index=False, encoding="utf-8-sig",
    )

    print("\n" + "=" * 72)
    print(f"[end] {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 72)


if __name__ == "__main__":
    main()