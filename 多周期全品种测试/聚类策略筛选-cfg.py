"""
聚类策略筛选脚本（config 版）

在原脚本 聚类策略筛选_nick.py 基础上 config 化改造（原脚本一行不动），风格对齐 策略筛选_分组模式_cfg.py：
- 所有配置收进单一 config 字典，入口统一 run_main(config)：目录循环 -> 方向推断 -> use_mode 分发
    'plot_ui' : 第一段（筛选+保存CSV） + 第二段（读CSV逐簇回测+绘图弹窗），与原脚本一致
    'no_ui'   : 仅第一段（筛选+保存CSV）
- MK_DATA_PATHS 按模板生成：D:\\贵金属_data\\comex_{frequency}\\comex_{s}_{frequency}.csv（all_symbols 全品种）
- 全部函数保留只做适配接线；find_cluster_structure 的肘部/轮廓扫描区间 clusters_range 提入 cluster_config
- 每目录/每簇用 config 干净副本，防止跨品种、跨目录、跨策略污染
- 修正原脚本第二段三处笔误（原行为实际只有第1个品种、每簇重复回测全量策略）：
    A 品种循环内 df00 = df00[df00['coin_name']==code_id] 重复赋值 -> 改为 df_code 独立切片
    B groupby('cluster') 循环内回测列表用整个 df00['cl_name'] -> 改为当前簇 df['cl_name']
    C direction_long 置 True 后不清除污染后续策略 -> 改为每策略局部判断
- BASE_OUTPUT_DIR / DATE_RANGE / JZ_MODE / USE_STRICT_STOP 等仅作文档的配置收进 config["doc_config"]，
  build_io_paths 函数保留可随时接线
- print 输出风格保持原样（未换 loguru）
"""

from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

import matplotlib as mpl


def setup_backend():
    """探测可用 GUI 后端；用 switch_backend 兼容 pyplot 已加载的场景（可重入）"""
    import importlib
    backend_to_module = {
        'Qt5Agg': 'PyQt5',
        'Qt6Agg': 'PyQt6',
        'TkAgg': 'tkinter',
        'GTK3Agg': 'gi',
        'WXAgg': 'wx',
    }
    chosen = 'Agg'
    for backend, mod in backend_to_module.items():
        try:
            importlib.import_module(mod)
            chosen = backend
            break
        except ImportError:
            continue
    try:
        import matplotlib.pyplot as _plt
        _plt.switch_backend(chosen)
    except Exception:
        mpl.use(chosen)
    if chosen == 'Agg':
        print("[matplotlib] 无交互后端，仅能保存不能显示图形")
    else:
        print(f"[matplotlib] 使用交互后端: {chosen}")
    return chosen != 'Agg'


HAS_INTERACTIVE = setup_backend()

mpl.rcParams['font.family'] = 'SimHei'
mpl.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import os
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import f_oneway

# 添加项目根目录到路径（引擎 优化回测_V3.py 在项目根）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 优化回测_V3 import run_strategy_single, compute_backtest_metrics_with_jz

# pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


# ==================== Layer 1: 数据预处理 ====================

def winsorize(series: pd.Series, qrange: tuple = (0.1, 0.9)) -> pd.Series:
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
    min_val = np.min(finite)
    max_val = np.max(finite)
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
    """
    先强过滤，再打分

    Args:
        results_df: 所有参数组合的回测结果
        score_filters: 强过滤条件
        score_weights: 打分权重
    """
    # 强过滤
    cond_values = [pd.Series([True] * len(results_df), index=results_df.index)]
    for column_name, column_filter in score_filters.items():
        if "回撤" in column_name:
            cond_series = results_df[column_name] <= abs(column_filter)
        else:
            cond_series = results_df[column_name] >= column_filter
        cond_values.append(cond_series)
    filter_cond = pd.DataFrame(cond_values).all(axis=0)
    _results_df = results_df[filter_cond].copy()
    if _results_df.empty:
        return _results_df

    # 打分
    rank_values = [pd.Series([0] * len(_results_df), index=_results_df.index)]
    for column_name, column_weight in score_weights.items():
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
    """雷达图可视化"""
    categories = group_means.columns.tolist()
    index = group_means.index.tolist()
    values = group_means.values.tolist()
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(12, 8), subplot_kw=dict(polar=True))
    for i in range(len(values)):
        value = values[i] + values[i][:1]
        ax.plot(angles, value, linewidth=2, label=f'Cluster {index[i]}')
        ax.fill(angles, value, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.title('各组策略风格雷达图', size=14)
    plt.show()


def find_cluster_structure(
        metrics_df: pd.DataFrame,
        n_clusters: int,
        max_clusters: int,
        n_per_cluster: int,
        col_clusters: List[str],
        is_plot: bool = False,
        clusters_range: Tuple[int, int] = (5, 6),
) -> pd.DataFrame:
    """
    KMeans 聚类筛选

    Args:
        metrics_df: 每组参数的评价序列
        n_clusters: 分组数
        max_clusters: 最多筛选组数
        n_per_cluster: 每组保留策略数量
        col_clusters: 分组依据
        is_plot: 可视化（用于优化参数）
        clusters_range: 肘部法则/轮廓系数扫描区间（is_plot=True 时生效，来自 config）
    """
    if len(metrics_df) <= n_clusters:
        metrics_df['cluster'] = 0
        return metrics_df

    _metrics_df = metrics_df.copy()
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(_metrics_df[col_clusters])

    if is_plot:
        # 画图研究分析聚类逻辑
        index = _metrics_df.index
        feature_df = pd.DataFrame(scaled_features, index=index, columns=col_clusters)
        inertia_list, silhouettes = [], []
        scan_range = range(clusters_range[0], clusters_range[1])
        for n_cluster in scan_range:
            kmeans = KMeans(n_clusters=n_cluster, random_state=42)
            clusters = kmeans.fit_predict(scaled_features)
            feature_df['cluster'] = clusters
            # Inertia: 簇内距离平方和，随 n_cluster 单调递减
            inertia_list.append(kmeans.inertia_)
            # 轮廓系数：簇内紧密度 vs 簇间分离度，[-1, 1]，越接近 1 越好
            silhouettes.append(silhouette_score(scaled_features, clusters))
            # ANOVA：观察每个特征总贡献度
            feature_names = feature_df.columns[:-1]  # 去掉 'cluster' 列
            anova_results = []
            for feat in feature_names:
                groups = [feature_df[feature_df['cluster'] == c][feat].values for c in range(n_cluster)]
                f_stat, p_val = f_oneway(*groups)
                anova_results.append({'Feature': feat, 'F_Statistic': f_stat, 'P_Value': p_val})
            anova_results.sort(key=lambda x: x['F_Statistic'], reverse=True)
            # 雷达图：观察每组在每个特征上的均值
            group_means = feature_df.groupby('cluster').mean()
            print(group_means)
            plot_radar(group_means)
        # 肘部法则 + 轮廓系数
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(scan_range, inertia_list, 'bo-')
        ax1.set_xlabel('n_clusters');
        ax1.set_ylabel('Inertia');
        ax1.set_title('肘部法则')
        ax2.plot(scan_range, silhouettes, 'ro-')
        ax2.set_xlabel('n_clusters');
        ax2.set_ylabel('Silhouette Score');
        ax2.set_title('轮廓系数')

    # KMeans 聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(scaled_features)
    _metrics_df['cluster'] = clusters

    clusters_list = (_metrics_df.groupby('cluster')['score'].mean()
                     .nlargest(max_clusters).index.tolist())
    group_best = (_metrics_df[_metrics_df['cluster'].isin(clusters_list)]
                  .sort_values(['score'], ascending=False)
                  .groupby('cluster').head(n_per_cluster))

    return group_best


# ==================== Layer 3: 策略筛选主流程 ====================

def build_io_paths(
        base_dir: str,
        params: Tuple[int, int, int],
        direction: str,
        code_id: str,
        date_range: str = "2026-04-01_2026-06-30",
        jz_mode: str = "d",
        use_strict_stop: bool = False,
) -> Tuple[str, str]:
    """
    构建单品种单方向的输入/输出路径（保留可接线，当前主流程用 config["base_dirs"] 直连）

    Args:
        base_dir: 滚动信号结果根目录（如 ...\\滚动信号结果-15min-diy-指标+止损-v3）
        params: (n_roll, n_start, n_end)
        direction: 'long' / 'short'
        code_id: 品种代码
        date_range: 回测日期区间（影响路径名）
        jz_mode: 净值模式（影响路径名）
        use_strict_stop: 是否拼 -严格stop 后缀
    """
    suffix = "-严格stop" if use_strict_stop else ""
    roll_tag = (f"roll-{params[0]}_s-{params[1]}_e-{params[2]}"
                f"_jzmode-{jz_mode}-{date_range}-{direction}{suffix}")
    output_dir = rf"{base_dir}\{roll_tag}"
    input_path = rf"{output_dir}\optimization_{code_id}\raw_evaluation_cache.csv"
    return input_path, output_dir


def load_metrics_df(input_path: str) -> Optional[pd.DataFrame]:
    """加载策略回测结果 CSV（utf-8 失败则尝试 gbk）"""
    if not os.path.exists(input_path):
        print(f"  ⚠ 文件不存在，跳过 {input_path}")
        return None
    try:
        return pd.read_csv(input_path, encoding='utf-8')
    except Exception:
        return pd.read_csv(input_path, encoding='gbk')


def format_result_df(
        group_best: pd.DataFrame,
        code_id: str,
        frequency: str,
        direction: str,
        account_id: str,
        col_clusters: List[str],
) -> pd.DataFrame:
    """整理聚类结果为输出 DataFrame"""
    df_g_best = (
        group_best[['cluster', '策略名称']
                   + [c for c in group_best.columns if c not in ['cluster', '策略名称']]]
        .sort_values(by='cluster')
    )
    print(df_g_best.groupby('cluster')[col_clusters].mean(numeric_only=True))

    result_df = df_g_best.rename(columns={'策略名称': 'cl_name'})
    result_df['account_id'] = account_id
    result_df['group'] = direction
    result_df['coin_name'] = code_id
    result_df['inv0'] = frequency
    result_df['cl_canshu'] = "[1,1]" if direction == 'long' else "[1,-1]"
    result_df['is_run'] = 1

    fixed_cols = ['account_id', 'group', 'coin_name', 'inv0',
                  'cl_name', 'cl_canshu', 'is_run']
    result_df = result_df[fixed_cols + [c for c in result_df.columns if c not in fixed_cols]]
    return result_df


def save_result_df(
        result_df: pd.DataFrame,
        output_dir: str,
        direction: str,
        code_id: str,
        frequency: str,
) -> str:
    """保存结果 CSV"""
    result_path = os.path.join(
        output_dir,
        f"{direction}_{code_id}_{frequency}_group.csv",
    )
    result_df = result_df[result_df['account_id'] != 'account_id'].reset_index(drop=True)
    result_df.to_csv(result_path, index=False, encoding='utf-8', mode='a')
    print(result_path, 'done')
    return result_path


def process_single(
        input_path: str,
        code_id: str,
        frequency: str,
        direction: str,
        score_filters: Dict[str, float],
        score_weights: Dict[str, float],
        cluster_config: Dict[str, Any],
        account_id: str,
        col_clusters: List[str],
        is_plot: bool = False,
) -> Optional[pd.DataFrame]:
    """单品种单方向流水线：加载 → 过滤打分 → 聚类 → 整理"""
    metrics_df = load_metrics_df(input_path)
    if metrics_df is None or metrics_df.empty:
        print(f"  ⚠ 策略无结果")
        return None
    print(f"  ✓ 共有 {len(metrics_df)} 个策略，开始强过滤和评分")

    metrics_df = evaluate_signals(metrics_df, score_filters, score_weights)
    if metrics_df.empty:
        print(f"  ⚠ 策略强过滤后无结果")
        return None
    print(f"  ✓ 强过滤后剩余 {len(metrics_df)} 个策略，开始筛选最佳参数")

    group_best = find_cluster_structure(
        metrics_df=metrics_df,
        n_clusters=cluster_config['n_clusters'],
        max_clusters=cluster_config['max_clusters'],
        n_per_cluster=cluster_config['n_per_cluster'],
        col_clusters=col_clusters,
        is_plot=is_plot,
        clusters_range=cluster_config.get('clusters_range', (5, 6)),
    )
    if group_best.empty:
        print(f"  ⚠ 策略筛选无结果")
        return None
    print(f" 筛选最佳 {len(group_best)} 个策略，开始策略整理")

    result_df = format_result_df(
        group_best, code_id, frequency, direction, account_id, col_clusters,
    )
    print(result_df)
    return result_df


def filter_strategies(
        in_path,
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

    default_score_filters = default_score_filters or {}
    col_clusters = cluster_config['col_clusters']
    all_results: List[pd.DataFrame] = []
    n_codes = len(code_ids)

    for i_code, code_id in enumerate(code_ids):
        score_filters = score_filters_map.get(code_id, default_score_filters)
        print("\n" + "=" * 80)
        print(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {frequency}")
        print("=" * 80)
        in_path0 = os.path.join(
            in_path,
            rf"optimization_{code_id}\raw_evaluation_cache.csv",
        )

        print("\n" + "=" * 80)
        print(f"开始筛选:  {direction}")
        print("=" * 80)

        result_df = process_single(
            input_path=in_path0,
            code_id=code_id,
            frequency=frequency,
            direction=direction,
            score_filters=score_filters,
            score_weights=score_weights,
            cluster_config=cluster_config,
            account_id=account_id,
            col_clusters=col_clusters,
            is_plot=is_plot,
        )
        if result_df is not None:
            all_results.append(result_df)

    return all_results


# ==================== 第一段：筛选 + 保存 CSV ====================

def run_screen_stage(config: dict, dir_path: str, direction: str) -> Optional[str]:
    """第一段：全品种聚类筛选 -> 汇总 -> 保存结果 CSV（加空结果保护，原版全空时 concat 会崩）"""
    screen = config["screen_config"]
    frequency = config["frequency"]

    alldf = filter_strategies(
        in_path=dir_path,
        code_ids=config["code_ids"],
        frequency=frequency,
        direction=direction,
        score_filters_map=screen["score_filters_map"],
        score_weights=screen["score_weights"],
        cluster_config=screen["cluster_config"],
        default_score_filters=screen["score_filters_default"],
        account_id=config.get("account_id", "acc-003"),
        is_plot=config.get("is_plot", False),
    )
    if not alldf:
        print(f"  ⚫ {dir_path} 无任何品种产出结果，跳过保存")
        return None

    df0 = pd.concat([*alldf], ignore_index=True)
    fixed_cols = ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run']
    cl_cols = [i for i in df0.columns if (i not in fixed_cols) and '+总收益率%' in i]
    df0 = df0[fixed_cols + cl_cols].reset_index(drop=True)

    result_path = save_result_df(
        df0, dir_path,
        config["result_file_parts"][0], config["result_file_parts"][1], frequency,
    )
    print(f"结果保存路径: {result_path}")
    return result_path


# ==================== 第二段：读 CSV 逐簇回测 + 绘图 ====================

def run_backtest_stage(config: dict, dir_path: str, direction: str, mk_data_paths: Dict[str, str]) -> None:
    """
    第二段：读第一段结果 CSV -> 按品种独立切片 -> 逐簇回测 -> 逐策略净值绘图 -> 按品种弹窗展示

    修正原脚本三处笔误（见模块 docstring A/B/C）：品种切片不重复赋值、每簇只回测本簇策略、
    direction_long 每策略局部判断不跨策略污染
    """
    frequency = config["frequency"]
    result_path = os.path.join(
        dir_path,
        f"{'_'.join(config['result_file_parts'])}_{frequency}_group.csv",
    )
    if not os.path.exists(result_path):
        print(f"  ⚠ 结果文件不存在，跳过回测: {result_path}")
        return

    df_all = pd.read_csv(result_path)
    df_all = df_all[df_all['cl_name'] != 'cl_name']  # 去重复表头行

    for code_id in config["code_ids"]:
        df_code = df_all[df_all['coin_name'] == code_id].copy()  # 修正 A：独立切片，不重复赋值
        if df_code.empty:
            print(f"  ⚠ {code_id} 无筛选结果，跳过回测")
            continue
        if 'cluster' not in df_code.columns:
            df_code['cluster'] = '1'

        print("\n" + "=" * 80)
        print(f"回测: {code_id} {direction} 共 {len(df_code)} 条，逐簇进行")
        print("=" * 80)

        for cluster0, df in df_code.groupby('cluster'):
            decoded_params = df['cl_name'].tolist()  # 修正 B：只回测当前簇策略

            # 每簇干净副本，防跨簇/跨品种污染
            backtest_cfg = {**config["backtest_config"], "mk_data_paths": mk_data_paths}
            backtest_cfg['direction_long'] = (direction == 'long')
            if 'short' in direction:
                backtest_cfg["direction_long"] = False

            stg_name_list_cfg = {"EntryFilters": {"select_count": 1, 'combination': 'and', 'items': []},
                                 'EntrySignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                 'ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                 'trail_ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                                 }
            (combo_name, market_df0, market_jz), metrics = run_strategy_single(
                code_id=code_id,
                start=backtest_cfg['start_date'],
                end=backtest_cfg['end_date'],
                market_data_paths=backtest_cfg['mk_data_paths'],
                decoded_params=decoded_params,
                stg_name_list_cfg=stg_name_list_cfg,
                backtest_config=backtest_cfg,
            )

            print(f"策略组合: {combo_name}\n{pd.DataFrame(metrics)}")
            plt.title(code_id)

            all_ms = []
            for clname in combo_name:
                # 修正 C：每策略局部判断方向，不回写 backtest_cfg
                direction_long_cl = market_df0[clname].min() < 0
                print(market_df0[clname].min(), market_df0[clname].max())
                cum_curve, all_metrics = compute_backtest_metrics_with_jz(
                    market_df=market_df0[['datetime', 'open', 'high', 'low', 'close', 'volume', clname]],
                    position_series=market_df0[clname],
                    combo_name=clname,
                    transaction_cost=backtest_cfg['transaction_cost'],
                    rf=backtest_cfg['rf'],
                    jz_mode=backtest_cfg['jz_mode'],
                    resample_rule=config["backtest_config"]["plot_resample_rule"],
                    direction_long=direction_long_cl,
                )
                all_ms.append(all_metrics)
                plt.plot(cum_curve)

            plt.plot(market_df0['close'] / market_df0['close'].iloc[0], 'r')
            plt.xticks(market_df0.index[::500],
                       market_df0['datetime'].dt.strftime('%m-%d')[::500], rotation=45)
            plt.grid()
        plt.show()


# ==================== 总入口 ====================

def infer_direction(dir_path: str) -> str:
    """从目录名推断方向（与原脚本一致：long 优先）"""
    if 'long' in dir_path:
        return 'long'
    if 'short' in dir_path:
        return 'short'
    raise ValueError(f"目录名中不含 long/short，无法推断方向: {dir_path}")


def run_main(config: dict):
    """
    总入口：目录循环 -> 方向推断 -> use_mode 分发

    config 结构:
        frequency        : K线周期（行情路径模板与 inv0 列、结果CSV文件名）
        use_mode         : 'plot_ui' -> 第一段+第二段（回测绘图弹窗） | 'no_ui' -> 仅第一段
        all_symbols      : 全部品种（生成 mk_data_paths 用）
        code_ids         : 本次运行的品种
        base_dirs        : 回测结果目录列表（按目录名推断 long/short）
        account_id       : 输出表 account_id 列
        is_plot          : 聚类过程可视化开关（肘部法则/轮廓系数/雷达图）
        result_file_parts: 结果 CSV 文件名前缀两部分 -> {parts}_{frequency}_group.csv
        screen_config    : 筛选配置（score_weights / score_filters_default / score_filters_map / cluster_config）
        backtest_config  : 第二段回测配置（direction_long 按目录名写入副本）
        doc_config       : 仅作文档（date_range / jz_mode / use_strict_stop，配合 build_io_paths 可随时接线）
    """
    frequency = config["frequency"]
    use_mode = config.get("use_mode", "plot_ui")

    # 按模板生成行情数据路径
    mk_data_paths = {
        s: rf"D:\贵金属_data\comex_{frequency}\comex_{s}_{frequency}.csv"
        for s in config["all_symbols"]
    }

    for dir_path in config["base_dirs"]:
        direction = infer_direction(dir_path)
        print("\n" + "#" * 80)
        print(f"目录: {dir_path}\n方向: {direction}  use_mode: {use_mode}")
        print("#" * 80)

        run_screen_stage(config, dir_path, direction)

        if use_mode == 'plot_ui':
            run_backtest_stage(config, dir_path, direction, mk_data_paths)


if __name__ == "__main__":

    FREQUENCY = "15min"

    config = {
        # ==================== 基础配置 ====================
        "frequency": FREQUENCY,        # K线周期
        "use_mode": "plot_ui",         # 'plot_ui' -> 筛选+回测绘图弹窗 | 'no_ui' -> 仅筛选保存

        # 全部品种（用于生成 mk_data_paths 行情路径模板）
        "all_symbols": [
            "GCmain", "SImain", "CLmain", "HGmain",
            "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZRmain", "ZCmain",
            "NQmain", "ESmain", "HSImain", "HTImain",
        ],
        # 本次运行的品种（[:4] -> GCmain, SImain, CLmain, HGmain）
        "code_ids": [
            "GCmain", "SImain", "CLmain", "HGmain",
            "ZSmain", "ZLmain", "ZMmain", "ZWmain", "ZCmain",
            "HSImain", "HTImain", "ESmain", "NQmain",
        ][:4],

        # 数据路径配置（目录名含 long/short 用于推断方向）
        "base_dirs": [
            rf'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-{FREQUENCY}-指标+止损-all-V320\roll-2_s-2_e-2_jzmode-d-2026-03-01_2026-07-30-long-多stop',
        ],

        "account_id": "acc-003",       # 输出表 account_id 列
        "is_plot": False,              # 聚类过程可视化（肘部法则/轮廓系数/雷达图）
        # 结果 CSV 文件名前缀 -> long_short_132_15min_group.csv
        "result_file_parts": ("long_short", "132"),

        # ==================== 筛选配置 ====================
        "screen_config": {
            # 打分权重
            "score_weights": {"total+总收益率%": 0.5, "total+最大回撤%": 0.5},

            # 默认强过滤阈值（品种不在 score_filters_map 时使用）
            "score_filters_default": {"total+总收益率%": 15, "total+calmar比率": 2, "total+最大回撤%": 5},

            # 按品种强过滤阈值
            "score_filters_map": {
                'GCmain': {"total+总收益率%": 18, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'HGmain': {"total+总收益率%": 18, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'SImain': {"total+总收益率%": 30, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 6, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 5},
                'CLmain': {"total+总收益率%": 45, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 8, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 5},
                'HSImain': {"total+总收益率%": 15, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'HTImain': {"total+总收益率%": 15, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ESmain': {"total+总收益率%": 10, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'NQmain': {"total+总收益率%": 10, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ZCmain': {"total+总收益率%": 10, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ZSmain': {"total+总收益率%": 12, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ZLmain': {"total+总收益率%": 15, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ZMmain': {"total+总收益率%": 15, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
                'ZWmain': {"total+总收益率%": 15, "2026-07-01+总收益率%": 0.1, "total+calmar比率": 2, "total+最大回撤%": 5, "2026-07-01+最大回撤%": 4, "2026-01-01+最大回撤%": 4},
            },

            # 聚类参数
            "cluster_config": {
                'n_clusters': 6,       # 分组数
                'max_clusters': 3,     # 筛选组数
                'n_per_cluster': 15,   # 每组保留策略数
                'clusters_range': (5, 6),  # 肘部法则/轮廓系数扫描区间（is_plot=True 时生效）
                'col_clusters': [
                    'total+总收益率%', 'total+年化收益率%', 'total+最大回撤%', 'total+最大回撤持续天数', 'total+sharpe比率', 'total+sortino比率', 'total+calmar比率',
                    'total+年化波动率%', 'total+日波动率%', 'total+均持天数', 'total+交易次数', 'total+交易胜率%', 'total+盈亏比', 'total+bar胜率%', 'total+总交易成本%',
                    "2026-02-01+最大回撤%", "2026-01-01+最大回撤%", "total+最大回撤%", "total+bar胜率%",
                ],
            },
        },

        # ==================== 第二段回测配置 ====================
        "backtest_config": {
            "transaction_cost": 0.0005,     # 单边交易成本（万三）
            "direction_long": True,         # 做多方向（循环中按目录名 long/short 覆盖）
            "ignore_new_entry": True,       # 持仓时不更新出场条件
            "resample_rule": "",            # 重采样规则（run_strategy_single 用，空=不重采样）
            "rf": 0.00,                     # 无风险利率
            "jz_mode": "d",                 # 净值模式
            "metrics_type": "future",       # 指标类型（仅文档）
            "plot_resample_rule": "1MS",    # 第二段净值指标计算的重采样规则
            "start_date": datetime(2025, 7, 1),
            "end_date": datetime(2026, 7, 28),
        },

        # ==================== 仅作文档（当前主流程未直接使用）====================
        # 配合 build_io_paths(base_dir, params, direction, code_id, date_range, jz_mode, use_strict_stop) 可随时接线
        "doc_config": {
            "date_range": "2026-04-01_2026-07-30",       # 回测日期区间（影响路径名）
            "jz_mode": "d",                              # 净值模式（影响路径名）
            # long 写入非严格stop目录，short 写入严格stop目录（保留原脚本差异）
            "use_strict_stop": {'long': False, 'short': True},
        },
    }

    # 主入口
    run_main(config)
