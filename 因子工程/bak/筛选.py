import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


def parse_strategy_components(strategy_str):
    """
    按 & 和 | 拆分策略名称，保留包含参数的完整表达组件
    """
    tokens = re.split(r'[&|]', str(strategy_str))
    return set(token.strip() for token in tokens if token.strip())


def extract_metric_cols(all_columns, mode='total_month'):
    """
    根据模式精确匹配列名
    """
    base_exclude = {'策略名称', '开始时间', '结束时间', 'parsed_components'}

    if mode == 'global':
        return [c for c in all_columns if c.startswith('total+') and c not in base_exclude]
    elif mode == 'monthly':
        return [c for c in all_columns if not c.startswith('total+') and c not in base_exclude]
    elif mode == 'total_month':
        return [c for c in all_columns if c not in base_exclude]
    else:
        raise ValueError("mode 必须是 'global', 'monthly', 或 'total_month'")


def apply_strong_filter_by_columns(df, filter_config):
    """
    指定多个强过滤列，根据正负值决定排序方向与比例截取并去重。

    filter_config 格式:
    [
        ('total+sharpe比率', 0.3),   # >0: 正向排序，取数值最大前 30%
        ('total+最大回撤%', -0.3),   # <0: 反向排序，取数值最小前 30%
    ]
    """
    selected_indices = set()

    for col, ratio_val in filter_config:
        if col not in df.columns:
            print(f"[警告] 列 {col} 不在数据集中，已跳过")
            continue

        ratio = abs(ratio_val)
        is_positive = ratio_val > 0

        # >0 (正向)：按降序 (ascending=False)，取数值较大者
        # <0 (反向)：按升序 (ascending=True)，取数值较小者
        is_ascending = not is_positive
        sorted_df = df.sort_values(by=col, ascending=is_ascending)

        top_k = int(len(sorted_df) * ratio)
        top_k = max(1, top_k)  # 确保至少保留 1 条

        col_selected = sorted_df.iloc[:top_k].index.tolist()
        selected_indices.update(col_selected)

    # 根据索引汇总取并集，并按策略名称去重
    filtered_df = df.loc[list(selected_indices)].drop_duplicates(subset=['策略名称']).reset_index(drop=True)
    print(f"[强过滤完成] 原始策略数: {len(df)} -> 多列比率筛选去重后剩余策略数: {len(filtered_df)}")
    return filtered_df


def build_multimodal_features(df, logic_weight=0.3, mode='total_month'):
    """
    构建融合特征矩阵：[策略表达 One-Hot 向量] + [选定模式的统计指标]
    """
    # ---- Part 1: 解析策略名称组件 ----
    df['parsed_components'] = df['策略名称'].apply(parse_strategy_components)
    mlb = MultiLabelBinarizer()
    logic_matrix = mlb.fit_transform(df['parsed_components'])

    # 逻辑特征标准化与加权
    scaler_logic = StandardScaler()
    logic_scaled = scaler_logic.fit_transform(logic_matrix) * logic_weight

    # ---- Part 2: 动态提取选定模式的统计指标列 ----
    metric_cols = extract_metric_cols(df.columns, mode=mode)
    metrics_matrix = df[metric_cols].values

    # 指标特征标准化与加权
    scaler_metrics = StandardScaler()
    metrics_scaled = scaler_metrics.fit_transform(metrics_matrix) * (1 - logic_weight)

    # ---- Part 3: 特征横向拼接 ----
    combined_features = np.hstack([logic_scaled, metrics_scaled])
    return combined_features


def select_uncorrelated_strategies(df, combined_features, max_corr=0.30, top_n=15):
    """
    贪心算法：按 Total Sharpe 比率从高到低优先选择，过滤掉相关系数大于 max_corr 的策略
    """
    corr_matrix = np.corrcoef(combined_features)
    corr_matrix = np.nan_to_num(corr_matrix, nan=1.0)

    # 优先按 total+sharpe比率 排序
    sorted_indices = df["total+sharpe比率"].sort_values(ascending=False).index

    selected_indices = []
    for idx in sorted_indices:
        if len(selected_indices) >= top_n:
            break

        # 检查是否与已选入策略的相关性都低于阈值
        is_low_corr = all(
            abs(corr_matrix[idx, s_idx]) < max_corr
            for s_idx in selected_indices
        )

        if is_low_corr or len(selected_indices) == 0:
            selected_indices.append(idx)

    return df.loc[selected_indices].copy()


# ==================== 使用入口 ====================
if __name__ == "__main__":
    file_path = rf"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-30min-指标+止损-all-V320-2\roll-2_s-2_e-2_jzmode-d-2026-02-01_2026-07-30-long-多stop\optimization_CLmain\raw_evaluation_cache.csv"

    # 1. 读取 CSV 文件
    raw_df = pd.read_csv(file_path)
    print(list(raw_df.columns))
    ['策略名称', '开始时间', '结束时间', 'total+总收益率%', 'total+年化收益率%', 'total+最大回撤%', 'total+最大回撤持续天数', 'total+sharpe比率', 'total+sortino比率', 'total+calmar比率',
     'total+年化波动率%', 'total+日波动率%', 'total+均持天数', 'total+交易次数', 'total+交易胜率%', 'total+盈亏比', 'total+bar胜率%', 'total+总交易成本%', '2025-07-01+总收益率%',
     '2025-07-01+年化收益率%', '2025-07-01+最大回撤%', '2025-07-01+sharpe比率', '2025-07-01+sortino比率', '2025-07-01+calmar比率', '2025-07-01+年化波动率%', '2025-07-01+日波动率%',
     '2025-07-01+均持天数', '2025-07-01+交易次数', '2025-07-01+交易胜率%', '2025-07-01+盈亏比', '2025-07-01+bar胜率%', '2025-07-01+总交易成本%', '2025-08-01+总收益率%', '2025-08-01+年化收益率%',
     '2025-08-01+最大回撤%', '2025-08-01+sharpe比率', '2025-08-01+sortino比率', '2025-08-01+calmar比率', '2025-08-01+年化波动率%', '2025-08-01+日波动率%', '2025-08-01+均持天数', '2025-08-01+交易次数',
     '2025-08-01+交易胜率%', '2025-08-01+盈亏比', '2025-08-01+bar胜率%', '2025-08-01+总交易成本%', '2025-09-01+总收益率%', '2025-09-01+年化收益率%', '2025-09-01+最大回撤%', '2025-09-01+sharpe比率',
     '2025-09-01+sortino比率', '2025-09-01+calmar比率', '2025-09-01+年化波动率%', '2025-09-01+日波动率%', '2025-09-01+均持天数', '2025-09-01+交易次数', '2025-09-01+交易胜率%', '2025-09-01+盈亏比',
     '2025-09-01+bar胜率%', '2025-09-01+总交易成本%', '2025-10-01+总收益率%', '2025-10-01+年化收益率%', '2025-10-01+最大回撤%', '2025-10-01+sharpe比率', '2025-10-01+sortino比率',
     '2025-10-01+calmar比率', '2025-10-01+年化波动率%', '2025-10-01+日波动率%', '2025-10-01+均持天数', '2025-10-01+交易次数', '2025-10-01+交易胜率%', '2025-10-01+盈亏比', '2025-10-01+bar胜率%',
     '2025-10-01+总交易成本%', '2025-11-01+总收益率%', '2025-11-01+年化收益率%', '2025-11-01+最大回撤%', '2025-11-01+sharpe比率', '2025-11-01+sortino比率', '2025-11-01+calmar比率',
     '2025-11-01+年化波动率%', '2025-11-01+日波动率%', '2025-11-01+均持天数', '2025-11-01+交易次数', '2025-11-01+交易胜率%', '2025-11-01+盈亏比', '2025-11-01+bar胜率%', '2025-11-01+总交易成本%',
     '2025-12-01+总收益率%', '2025-12-01+年化收益率%', '2025-12-01+最大回撤%', '2025-12-01+sharpe比率', '2025-12-01+sortino比率', '2025-12-01+calmar比率', '2025-12-01+年化波动率%',
     '2025-12-01+日波动率%', '2025-12-01+均持天数', '2025-12-01+交易次数', '2025-12-01+交易胜率%', '2025-12-01+盈亏比', '2025-12-01+bar胜率%', '2025-12-01+总交易成本%', '2026-01-01+总收益率%',
     '2026-01-01+年化收益率%', '2026-01-01+最大回撤%', '2026-01-01+sharpe比率', '2026-01-01+sortino比率', '2026-01-01+calmar比率', '2026-01-01+年化波动率%', '2026-01-01+日波动率%',
     '2026-01-01+均持天数', '2026-01-01+交易次数', '2026-01-01+交易胜率%', '2026-01-01+盈亏比', '2026-01-01+bar胜率%', '2026-01-01+总交易成本%', '2026-02-01+总收益率%', '2026-02-01+年化收益率%',
     '2026-02-01+最大回撤%', '2026-02-01+sharpe比率', '2026-02-01+sortino比率', '2026-02-01+calmar比率', '2026-02-01+年化波动率%', '2026-02-01+日波动率%', '2026-02-01+均持天数', '2026-02-01+交易次数',
     '2026-02-01+交易胜率%', '2026-02-01+盈亏比', '2026-02-01+bar胜率%', '2026-02-01+总交易成本%', '2026-03-01+总收益率%', '2026-03-01+年化收益率%', '2026-03-01+最大回撤%', '2026-03-01+sharpe比率',
     '2026-03-01+sortino比率', '2026-03-01+calmar比率', '2026-03-01+年化波动率%', '2026-03-01+日波动率%', '2026-03-01+均持天数', '2026-03-01+交易次数', '2026-03-01+交易胜率%', '2026-03-01+盈亏比',
     '2026-03-01+bar胜率%', '2026-03-01+总交易成本%', '2026-04-01+总收益率%', '2026-04-01+年化收益率%', '2026-04-01+最大回撤%', '2026-04-01+sharpe比率', '2026-04-01+sortino比率',
     '2026-04-01+calmar比率', '2026-04-01+年化波动率%', '2026-04-01+日波动率%', '2026-04-01+均持天数', '2026-04-01+交易次数', '2026-04-01+交易胜率%', '2026-04-01+盈亏比', '2026-04-01+bar胜率%',
     '2026-04-01+总交易成本%', '2026-05-01+总收益率%', '2026-05-01+年化收益率%', '2026-05-01+最大回撤%', '2026-05-01+sharpe比率', '2026-05-01+sortino比率', '2026-05-01+calmar比率',
     '2026-05-01+年化波动率%', '2026-05-01+日波动率%', '2026-05-01+均持天数', '2026-05-01+交易次数', '2026-05-01+交易胜率%', '2026-05-01+盈亏比', '2026-05-01+bar胜率%', '2026-05-01+总交易成本%',
     '2026-06-01+总收益率%', '2026-06-01+年化收益率%', '2026-06-01+最大回撤%', '2026-06-01+sharpe比率', '2026-06-01+sortino比率', '2026-06-01+calmar比率', '2026-06-01+年化波动率%',
     '2026-06-01+日波动率%', '2026-06-01+均持天数', '2026-06-01+交易次数', '2026-06-01+交易胜率%', '2026-06-01+盈亏比', '2026-06-01+bar胜率%', '2026-06-01+总交易成本%', '2026-07-01+总收益率%',
     '2026-07-01+年化收益率%', '2026-07-01+最大回撤%', '2026-07-01+sharpe比率', '2026-07-01+sortino比率', '2026-07-01+calmar比率', '2026-07-01+年化波动率%', '2026-07-01+日波动率%',
     '2026-07-01+均持天数', '2026-07-01+交易次数', '2026-07-01+交易胜率%', '2026-07-01+盈亏比', '2026-07-01+bar胜率%', '2026-07-01+总交易成本%', '2026-08-01+总收益率%', '2026-08-01+年化收益率%',
     '2026-08-01+最大回撤%', '2026-08-01+sharpe比率', '2026-08-01+sortino比率', '2026-08-01+calmar比率', '2026-08-01+年化波动率%', '2026-08-01+日波动率%', '2026-08-01+均持天数', '2026-08-01+交易次数',
     '2026-08-01+交易胜率%', '2026-08-01+盈亏比', '2026-08-01+bar胜率%', '2026-08-01+总交易成本%']

    ['总收益率%', '最大回撤%', '最大回撤持续天数',
     'sharpe比率', 'sortino比率', 'calmar比率',
      '日波动率%', '均持天数', '交易次数',
     '交易胜率%', '盈亏比', 'bar胜率%', '总交易成本%',]
    # 2. 指定强过滤配置 (正值: 取最大 Top N%; 负值: 取最小 Top N%)
    STRONG_FILTER_CONFIG = [
        ('total+sharpe比率', 0.3),  # 取 Sharpe 最高的前 30%
        ('total+总收益率%', 0.3),  # 取 总收益率 最高的前 30%
        ('total+最大回撤%', -0.3),  # 取 最大回撤 最低的前 30%
        ('total+calmar比率', 0.3)  # 取 卡玛比率 最高的前 30%
    ]

    # 执行强过滤截取并汇总去重
    df = apply_strong_filter_by_columns(raw_df, filter_config=STRONG_FILTER_CONFIG)

    # 3. 选择计算模式： 'global' | 'monthly' | 'total_month'
    CURRENT_MODE = 'total_month'

    # 4. 生成融合特征矩阵 (logic_weight 为策略表达式文本占用的权重比例)
    features = build_multimodal_features(df, logic_weight=0.2, mode=CURRENT_MODE)

    # 5. 筛选互相关系小于 0.30 的前 20 个策略
    result_df = select_uncorrelated_strategies(df, combined_features=features, max_corr=0.30, top_n=20)

    # 清理临时列并输出
    if 'parsed_components' in result_df.columns:
        result_df = result_df.drop(columns=['parsed_components'])

    print(result_df)