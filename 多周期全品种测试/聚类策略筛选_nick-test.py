import sys
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

pd.set_option('display.max_rows', 1000)
pd.set_option('display.max_columns', 100)
pd.set_option('display.width', 1000)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)
# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r'D:\nick01\stg_multi_factor_nick\全流程运行文档')
from 优化回测_V320 import run_strategy_single ,logger,compute_backtest_metrics_with_jz

# V320 模块级 matplotlib.use('Agg')（防多进程冲突，不能删）会在导入时覆盖后端，
# 此处切回 TkAgg 以恢复 plt.show() 弹窗；绘图仍会先 savefig 留档到 plots 目录
matplotlib.use('TkAgg')



# ==================== Layer 1: 数据预处理 ====================

def winsorize(series: pd.Series, qrange: Tuple[float, float] = (0.1, 0.9)) -> pd.Series:
    """百分位去极值"""
    series_values = series.replace([np.inf, -np.inf], np.nan).values
    finite = series_values[~np.isnan(series_values)]
    if len(finite) == 0:
        return series.copy()
    lower = np.percentile(finite, qrange[0] * 100)
    upper = np.percentile(finite, qrange[1] * 100)
    clipped = np.clip(series_values, lower, upper)
    return pd.Series(clipped, index=series.index, name=series.name)


def normalize(series: pd.Series) -> pd.Series:
    """归一化处理"""
    values = series.values
    finite = values[~np.isnan(values)]
    if len(finite) == 0:
        return series.copy()
    min_val, max_val = np.min(finite), np.max(finite)
    range_val = max_val - min_val
    if range_val == 0:
        return series.copy()
    normalized = (values - min_val) / range_val
    return pd.Series(normalized, index=series.index, name=series.name)


def standardize_series(ori_series: pd.Series) -> pd.Series:
    """先去极值再归一化"""
    rank_series = winsorize(ori_series, qrange=(0.001, 0.999))
    return normalize(rank_series)


# ==================== Layer 2: 评分与聚类 ====================

def evaluate_signals(
    results_df: pd.DataFrame,
    score_filters: Dict[str, float],
    score_weights: Dict[str, float],
) -> pd.DataFrame:
    """强过滤 + 加权综合打分"""
    cond_values = [pd.Series([True] * len(results_df), index=results_df.index)]
    for column_name, column_filter in score_filters.items():
        if column_name not in results_df.columns:
            continue
        if "回撤" in column_name:
            cond_series = results_df[column_name] <= abs(column_filter)
        else:
            cond_series = results_df[column_name] >= column_filter
        cond_values.append(cond_series)

    filter_cond = pd.DataFrame(cond_values).all(axis=0)
    _results_df = results_df[filter_cond].copy()
    if _results_df.empty:
        return _results_df

    rank_values = [pd.Series([0] * len(_results_df), index=_results_df.index)]
    for column_name, column_weight in score_weights.items():
        if column_name not in _results_df.columns:
            continue
        if column_name.endswith("交易次数"):
            ori_series = np.sqrt(_results_df[column_name])
        elif "回撤" in column_name:
            ori_series = _results_df[column_name] * -1
        else:
            ori_series = _results_df[column_name]
        rank_series = standardize_series(ori_series) * column_weight
        rank_values.append(rank_series)

    _results_df['score'] = pd.DataFrame(rank_values).sum(axis=0)
    return _results_df


def plot_radar(group_means: pd.DataFrame) -> None:
    """雷达图可视化策略风格"""
    categories = group_means.columns.tolist()
    index = group_means.index.tolist()
    values = group_means.values.tolist()
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw=dict(polar=True))
    for i, val_list in enumerate(values):
        val = val_list + val_list[:1]
        ax.plot(angles, val, linewidth=2, label=f'Cluster {index[i]}')
        ax.fill(angles, val, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=9)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.0))
    plt.title('各组策略风格雷达图', size=13)
    plt.tight_layout()
    plt.show()


def find_cluster_structure(
    metrics_df: pd.DataFrame,
    n_clusters: int,
    max_clusters: int,
    n_per_cluster: int,
    col_clusters: List[str],
    is_plot: bool = False,
) -> pd.DataFrame:
    """KMeans 聚类筛选出具有代表性的优质策略"""
    # 过滤出 DataFrame 实际存在的指标列
    valid_cols = [c for c in col_clusters if c in metrics_df.columns]
    if len(metrics_df) <= n_clusters:
        metrics_df['cluster'] = 0
        return metrics_df

    _metrics_df = metrics_df.copy()
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(_metrics_df[valid_cols])

    if is_plot:
        feature_df = pd.DataFrame(scaled_features, index=_metrics_df.index, columns=valid_cols)
        inertia_list, silhouettes = [], []
        clusters_range = range(2, min(n_clusters + 2, len(_metrics_df)))
        for nc in clusters_range:
            kmeans = KMeans(n_clusters=nc, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(scaled_features)
            feature_df['cluster'] = clusters
            inertia_list.append(kmeans.inertia_)
            silhouettes.append(silhouette_score(scaled_features, clusters))

            group_means = feature_df.groupby('cluster').mean()
            plot_radar(group_means)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(clusters_range, inertia_list, 'bo-')
        ax1.set_title('肘部法则 (Inertia)')
        ax2.plot(clusters_range, silhouettes, 'ro-')
        ax2.set_title('轮廓系数 (Silhouette)')
        plt.show()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    _metrics_df['cluster'] = kmeans.fit_predict(scaled_features)

    # 抽取分数最高的簇，并按每个簇取前 N 个策略
    clusters_list = (
        _metrics_df.groupby('cluster')['score']
        .mean()
        .nlargest(max_clusters)
        .index.tolist()
    )
    group_best = (
        _metrics_df[_metrics_df['cluster'].isin(clusters_list)]
        .sort_values(['score'], ascending=False)
        .groupby('cluster')
        .head(n_per_cluster)
    )
    return group_best


# ==================== Layer 3: 管道处理与 IO ====================

def load_metrics_df(input_path: str) -> Optional[pd.DataFrame]:
    """加载策略回测结果 CSV"""
    if not os.path.exists(input_path):
        print(f"  ⚠ 文件不存在: {input_path}")
        return None
    for enc in ['utf-8', 'gbk', 'gb2312']:
        try:
            return pd.read_csv(input_path, encoding=enc)
        except Exception:
            continue
    print(f"  ⚠ 无法解析文件: {input_path}")
    return None


def format_result_df(
    group_best: pd.DataFrame,
    code_id: str,
    frequency: str,
    direction: str,
    account_id: str,
) -> pd.DataFrame:
    """格式化聚类筛选结果"""
    result_df = group_best.rename(columns={'策略名称': 'cl_name'}).copy()
    result_df['account_id'] = account_id
    result_df['group'] = direction
    result_df['coin_name'] = code_id
    result_df['inv0'] = frequency
    result_df['cl_canshu'] = "[1,1]" if direction == 'long' else "[1,-1]"
    result_df['is_run'] = 1

    fixed_cols = ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run', 'cluster']
    other_cols = [c for c in result_df.columns if c not in fixed_cols]
    return result_df[fixed_cols + other_cols]


def process_single_code(
    in_path_base: str,
    code_id: str,
    frequency: str,
    direction: str,
    score_filters: Dict[str, float],
    score_weights: Dict[str, float],
    cluster_config: Dict[str, Any],
    account_id: str,
    is_plot: bool = False,
) -> Optional[pd.DataFrame]:
    """单品种全流程：读取 -> 评估过滤 -> 聚类筛选 -> 整理导出格式"""
    input_file = os.path.join(in_path_base, f"optimization_{code_id}", "raw_evaluation_cache.csv")
    metrics_df = load_metrics_df(input_file)
    if metrics_df is None or metrics_df.empty:
        return None

    metrics_df = evaluate_signals(metrics_df, score_filters, score_weights)
    if metrics_df.empty:
        print(f"  ⚠ [{code_id}] 强过滤后策略为空")
        return None

    group_best = find_cluster_structure(
        metrics_df=metrics_df,
        n_clusters=cluster_config['n_clusters'],
        max_clusters=cluster_config['max_clusters'],
        n_per_cluster=cluster_config['n_per_cluster'],
        col_clusters=cluster_config['col_clusters'],
        is_plot=is_plot,
    )
    if group_best.empty:
        return None

    return format_result_df(group_best, code_id, frequency, direction, account_id)


def filter_strategies(
    in_path: str,
    code_ids: List[str],
    frequency: str,
    direction: str,
    score_filters_map: Dict[str, Dict[str, float]],
    score_weights: Dict[str, float],
    cluster_config: Dict[str, Any],
    default_score_filters: Optional[Dict[str, float]] = None,
    account_id: str = "acc-003",
    is_plot: bool = False,
) -> List[pd.DataFrame]:
    """多品种批量筛选主管道"""
    default_score_filters = default_score_filters or {}
    all_results = []

    for i, code_id in enumerate(code_ids, 1):
        print(f"\n{'='*60}\n[{i}/{len(code_ids)}] 开始筛选品种: {code_id} ({direction})\n{'='*60}")
        filters = score_filters_map.get(code_id, default_score_filters)
        res_df = process_single_code(
            in_path_base=in_path,
            code_id=code_id,
            frequency=frequency,
            direction=direction,
            score_filters=filters,
            score_weights=score_weights,
            cluster_config=cluster_config,
            account_id=account_id,
            is_plot=is_plot,
        )
        if res_df is not None:
            all_results.append(res_df)

    return all_results


# ==================== Layer 4: 回测二次验证模块 ====================

def run_backtest_validation(
    dir_path: str,
    code_ids: List[str],
    mk_data_paths: Dict[str, str],
) -> None:
    """读取保存的聚类策略进行组合回测二次验证与绘图"""
    try:
        pass
    except ImportError:
        print("⚠ 无法加载 '优化回测_V3' 模块，跳过二次验证流程")
        return

    result_path = os.path.join(dir_path, "long_short_132_15min_group.csv")
    if not os.path.exists(result_path):
        print(f"⚠ 未找到策略结果列表文件: {result_path}")
        return

    df_all = pd.read_csv(result_path)
    direction = 'short' if 'short' in dir_path else 'long'

    for code_id in code_ids:
        # 修复逻辑漏洞：每次循环建立副本，不破坏外层数据
        df_code = df_all[df_all['coin_name'] == code_id].copy()
        if df_code.empty:
            continue

        if 'cluster' not in df_code.columns:
            df_code['cluster'] = 1
        n_cs = df_code.groupby('cluster')
        fig,axs = plt.subplots(len(n_cs),1,figsize=(14, 14))
        for ix, (cluster_id, df_cluster) in enumerate(n_cs):
            logger.info(f"正在校验品种 [{code_id}] - 聚类组 [{cluster_id}]")
            cl_names = df_cluster['cl_name'].tolist()

            cfg = {
                "transaction_cost": 0.0005,
                "direction_long": (direction == 'long'),
                "ignore_new_entry": True,
                "resample_rule": "",
                "rf": 0.00,
                "jz_mode": "d",
            }
            stg_cfg = {
                "EntryFilters": {"select_count": 1, 'combination': 'and', 'items': []},
                'EntrySignals': {"select_count": 1, 'combination': 'or', 'items': []},
                'ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                'trail_ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
            }

            (combo_name, market_df0, _), metrics = run_strategy_single(
                code_id=code_id,
                start=datetime(2025, 7, 1),
                end=datetime(2026, 7, 28),
                market_data_paths=mk_data_paths,
                decoded_params=cl_names,
                stg_name_list_cfg=stg_cfg,
                backtest_config=cfg,
            )

            ax0 = axs[ix]
            ress = []
            for clname in combo_name:
                is_long = cfg['direction_long']
                if market_df0[clname].min() < 0:
                    is_long = True

                cum_curve, ress0 = compute_backtest_metrics_with_jz(
                    market_df=market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume', clname]],
                    position_series=market_df0[clname],
                    combo_name=clname,
                    transaction_cost=0.0005,
                    rf=0.00,
                    jz_mode="d",
                    resample_rule="1MS",
                    direction_long=is_long,
                )
                ax0.plot(cum_curve, alpha=0.6)
                ress.append(ress0)

            dsc_res = pd.DataFrame(ress).describe()
            dsc_res = dsc_res[['total+总收益率%', 'total+年化收益率%', 'total+最大回撤%', 'total+最大回撤持续天数', 'total+sharpe比率', 'total+calmar比率', 'total+交易胜率%', 'total+交易次数', ]].iloc[[1,4,5,6]]
            print(dsc_res)
            # 绘制标的资产收盘价基准线
            ax0.set_title(f"Code: {code_id} | Cluster: {cluster_id}")
            benchmark = market_df0['close'] / market_df0['close'].iloc[0]
            ax0.plot(benchmark, color ='r', label='Benchmark')

            step = max(1, len(market_df0) // 10)
            ax0.set_xticks(market_df0.index[::step], market_df0['datetime'].dt.strftime('%m-%d')[::step], rotation=45)
            ax0.text(0.01, 0.95, dsc_res.to_string(), transform=ax0.transAxes, verticalalignment='top', fontsize=8, alpha=0.5)
            ax0.grid(True)


        fig.tight_layout()
        plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        plt.savefig(os.path.join(plot_dir, f'{code_id}_cluster{cluster_id}.png'), dpi=400, bbox_inches='tight')
        plt.show()



# ==================== 主入口 ====================

if __name__ == "__main__":
    FREQUENCY = "15min"

    MK_DATA_PATHS = {
        "GCmain": rf"D:\贵金属_data\comex_{FREQUENCY}\comex_GCmain_{FREQUENCY}.csv",
        "SImain": rf"D:\贵金属_data\comex_{FREQUENCY}\comex_SImain_{FREQUENCY}.csv",
        "CLmain": rf"D:\贵金属_data\comex_{FREQUENCY}\comex_CLmain_{FREQUENCY}.csv",
        "HGmain": rf"D:\贵金属_data\comex_{FREQUENCY}\comex_HGmain_{FREQUENCY}.csv",
    }

    CODE_IDS = ["GCmain", "SImain", "CLmain", "HGmain"][:1]

    SCORE_WEIGHTS = {"total+总收益率%": 0.5, "total+最大回撤%": 0.5}
    SCORE_FILTERS_DEFAULT = {"total+总收益率%": 15, "total+calmar比率": 2, "total+最大回撤%": 5}
    SCORE_FILTERS_MAP = {
        'GCmain': {"total+总收益率%": 18, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5},
        'SImain': {"total+总收益率%": 30, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 6},
    }

    CLUSTER_CONFIG = {
        'n_clusters': 5,
        'max_clusters':5 ,
        'n_per_cluster': 10,
        'col_clusters': [
            'total+总收益率%',  'total+最大回撤%', 'total+最大回撤持续天数',
            'total+sharpe比率',  'total+calmar比率', 'total+均持天数',
            'total+交易次数', 'total+交易胜率%', 'total+盈亏比',
            '2026-01-01+总收益率%',  '2026-01-01+最大回撤%',
            '2026-02-01+总收益率%',  '2026-02-01+最大回撤%',
            '2026-03-01+总收益率%',  '2026-03-01+最大回撤%',

        ],
    }

    BASE_DIRS = [
        # rf'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{FREQUENCY}-指标+止损-all-V320\roll-2_s-3_e-2_jzmode-d-2026-03-01_2026-07-30-long-多stop',
        rf'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{FREQUENCY}-指标+止损-all-V320-20260101增强\roll-2_s-3_e-3_jzmode-d-2026-03-01_2026-07-30-long-多stop',
    ]

    # 1. 批量策略过滤与聚类筛选
    for dir_path in BASE_DIRS:
        direction = 'short' if 'short' in dir_path else 'long'
        all_dfs = filter_strategies(
            in_path=dir_path,
            code_ids=CODE_IDS,
            frequency=FREQUENCY,
            direction=direction,
            score_filters_map=SCORE_FILTERS_MAP,
            score_weights=SCORE_WEIGHTS,
            cluster_config=CLUSTER_CONFIG,
            default_score_filters=SCORE_FILTERS_DEFAULT,
            account_id="acc-003",
            is_plot=False,
        )

        if all_dfs:
            df0 = pd.concat(all_dfs, ignore_index=True)
            meta_cols = ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run', 'cluster']
            metric_cols = [c for c in df0.columns if c not in meta_cols and '+总收益率%' in c]

            out_df = df0[[c for c in meta_cols if c in df0.columns] + metric_cols]
            save_path = os.path.join(dir_path, "long_short_132_15min_group.csv")
            out_df.to_csv(save_path, index=False, encoding='utf-8')
            print(f"策略筛选导出完成: {save_path}")

    # 2. 结合二次回测验证模块
    for dir_path in BASE_DIRS:
        run_backtest_validation(dir_path, CODE_IDS, MK_DATA_PATHS)