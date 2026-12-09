"""
策略筛选脚本（config 版） - 三阶段流程
1. 多维度筛选：从回测结果中筛选高质量策略（强制过滤 + 综合得分 + 四象限分组）
2. 单策略回测：对筛选出的策略进行逐个回测
3. 结果展示：plot_ui 模式逐组 5 联图弹窗展示 / no_ui 模式产出实盘参数 CSV

与原脚本 策略筛选_分组模式.py 的区别：
- 剔除未调用的死代码（低相关筛选、净值绘图链、模拟回测等）
- 所有配置收进单一 config 字典（参考 entry_pool1.py 的 filter_config 结构）
- 入口统一为 run_main(config)
- 修复 Force_CONFIG 跨品种累积污染：每个品种使用 基础force_config + 该品种score_filters_map 的干净副本
"""

import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple
import matplotlib
import matplotlib.pyplot as plt
from loguru import logger

# 添加项目根目录到路径
# from 优化回测_V330 import run_strategy_single
from 因子工程.bak.优化回测_V330_new import run_strategy_single

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
matplotlib.rcParams['axes.unicode_minus'] = False    # 负号显示

# 配置 loguru 日志系统
logger.remove()  # 移除默认处理器
logger.add(sys.stderr,  level="INFO")


# ==================== 第一阶段：策略筛选 ====================

def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    """加载并准备数据"""
    logger.info(f"加载数据: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    df = pd.read_csv(file_path)
    logger.info(f"加载完成，共 {len(df)} 行数据")
    return df


def get_strategy_column(df: pd.DataFrame) -> str:
    """获取策略名称列名"""
    for col in ['策略名称', 'strategy_name', 'StrategyName']:
        if col in df.columns:
            return col
    raise ValueError(f"找不到策略名称列，数据列: {list(df.columns)}")


def calculate_rank_score(series: pd.Series, direction: str) -> pd.Series:
    """计算排名分数（0-100）"""
    n = len(series)
    if n <= 1:
        return pd.Series([50] * n, index=series.index)

    if direction == 'positive':
        ranks = series.rank(ascending=True, method='average')
    else:
        ranks = series.rank(ascending=False, method='average')

    scores = (ranks - 1) / (n - 1) * 100
    return scores


def calculate_composite_score(df: pd.DataFrame, metrics_config: Dict) -> pd.DataFrame:
    """计算综合得分"""
    df = df.copy()

    # 计算各项指标的排名分数
    for col, (direction, _) in metrics_config.items():
        if col in df.columns:
            df[f'{col}_score'] = calculate_rank_score(df[col], direction)

    # 获取可用的指标
    available_cols = [col for col in metrics_config.keys() if col in df.columns]

    if not available_cols:
        raise ValueError("数据中未找到任何配置的指标列")

    # 计算综合得分
    score_cols = [f'{col}_score' for col in available_cols]
    weights = [metrics_config[col][1] for col in available_cols]
    weights_array = np.array(weights) / sum(weights)

    df['composite_score'] = df[score_cols].mul(weights_array, axis=1).sum(axis=1)

    return df


def force_filter_strategies(df: pd.DataFrame,
                            force_config: Dict,
                            force_n: int) -> pd.DataFrame:
    """
    强制过滤：根据force_config中的严格阈值筛选策略

    Args:
        df: 原始数据DataFrame
        force_config: 强制过滤配置 {指标名: (方向, 最小阈值)}
        force_n: 数量阈值，满足时提前跳出

    Returns:
        过滤后的DataFrame
    """
    logger.info("\n" + "="*100)
    logger.info("强制过滤阶段")
    logger.info("="*100)

    df_original = df.copy()

    # 1. 先去重
    df_clean = df_original.drop_duplicates(subset=[list(force_config.keys())[0]])
    logger.info(f"去重前: {len(df_original)} 行, 去重后: {len(df_clean)} 行")

    # 2. 构建过滤条件（使用原始数据）
    condition = pd.Series([True] * len(df_clean), index=df_clean.index)

    for metric_col, (direction, threshold) in force_config.items():
        if metric_col not in df_clean.columns:
            logger.warning(f"指标 {metric_col} 不在数据中，跳过")
            continue

        if direction == 'positive':
            if threshold < 0:
                condition &= df_clean[metric_col] >= df_clean[metric_col].quantile(abs(threshold))
            if threshold > 0:
                condition &= df_clean[metric_col] >= threshold
        else:
            logger.info(f"处理指标: {metric_col}-{direction}-{threshold}")


            if threshold < 0:
                condition &= df_clean[metric_col] <= df_clean[metric_col].quantile(abs(threshold))
            if threshold > 0:
                condition &= df_clean[metric_col] <= threshold

        # 合并条件
        condition &= condition
        if len(df_clean[condition]) <= force_n:
            logger.warning(f"运行到：{metric_col}，已经数量满足：{force_n}，跳出")
            break

    # 3. 应用过滤条件
    df_filtered = df_clean[condition].copy()
    logger.info(f"\n强制过滤完成: {len(df_original)} -> {len(df_filtered)} 个策略")
    # logger.info(f"强制过滤后数据头: \n{df_filtered.head()}")
    # exit()

    return df_filtered


def stage1_strategy_screening(file_path: str,
                              SYMBOL_CODE: str,
                              metrics_config: Dict,
                              force_config: Dict,
                              force_n: int,
                              limit_n: int,
                              col1='total+交易次数',
                              col2='total+交易胜率%',
                              r_name=rf'total+总收益率%',
                              ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    第一阶段：策略筛选
    强制过滤 -> 按交易次数/交易胜率四象限分组，各组按总收益率取前 limit_n
    """
    global m_list

    logger.info("\n" + "="*100)
    logger.info("第一阶段：策略筛选")

    try:
        df = load_and_prepare_data(file_path)

    except Exception as e:
        logger.error("数据为空，返回空DataFrame")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if len(df) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), df.tail(limit_n*2)

    # 获取策略名称列
    strategy_col = get_strategy_column(df)

    df = df.rename(columns={strategy_col: 'strategy_name'})

    # 1.5 强制过滤
    df = force_filter_strategies(df, force_config, force_n)
    if len(df) >= force_n:
        df = df.sort_values('total+总收益率%', ascending=1)
        df = df.iloc[-500:]
    if len(df) == 0:
        logger.warning("强制过滤后无策略剩余，返回空DataFrame")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # 解析策略名，统计各信号因子并写出 json
    cl_names = set(df['strategy_name'].tolist())
    cl_name_factor = [
        {'name': 'EntryFilters', 'select_count': "n1", 'combination': 'and',
         'items': []},
        {'name': 'EntrySignals', 'select_count': "n2", 'combination': 'or',
         'items': []},
        {'name': 'ExitSignals', 'select_count': "n3", 'combination': 'or',
         'items': []},
        {'name': 'trail_ExitSignals', 'select_count': "n3", 'combination': 'or',
         'items': []},

    ]
    f_set = set()
    s_set = set()
    e_set = set()
    t_set = set()
    for cl0 in cl_names:
        if len(cl0.split("&")) == 3:

            f, ins, outs = cl0.split("&")
            f = f.split("|")
            ins = ins.split("|")
            outs = outs.split("|")
            for f0 in f:
                f_set.add(f0)
            for ins0 in ins:
                s_set.add(ins0)
            for outs0 in outs:
                e_set.add(outs0)
            cl_name_factor[0]['items'].extend(f_set)
            cl_name_factor[1]['items'].extend(s_set)
            cl_name_factor[2]['items'].extend(e_set)
        if len(cl0.split("&")) == 4:
            f, ins, outs, out_trail = cl0.split("&")
            f = f.split("|")
            ins = ins.split("|")
            outs = outs.split("|")
            out_trail = out_trail.split("|")
            for f0 in f:
                f_set.add(f0)
            for ins0 in ins:
                s_set.add(ins0)
            for outs0 in outs:
                e_set.add(outs0)
            for t_outs0 in out_trail:
                t_set.add(t_outs0)

            cl_name_factor[0]['items'].extend(f_set)
            cl_name_factor[1]['items'].extend(s_set)
            cl_name_factor[2]['items'].extend(e_set)
            cl_name_factor[3]['items'].extend(t_set)

    cl_cfg_factor = {SYMBOL_CODE: cl_name_factor}

    json_path = file_path.replace(".csv", f'_force_filtered.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(cl_cfg_factor, f, ensure_ascii=False, indent=2)

    if len(df) <= limit_n*2:
        logger.info(f"策略数量不足 {limit_n*2}，返回")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), df.tail(limit_n*2)

    f_path = file_path.replace('.csv', '_force_filtered.csv')
    df.to_csv(f_path, index=False, mode='w')
    # 2. 计算综合得分
    logger.info(f"\n计算综合得分...{df.tail()}")
    logger.info(f"\n计算综合得分...{df.columns}")
    logger.info(f"\n计算综合得分...{f_path}")
    df = calculate_composite_score(df, metrics_config)

    col20 = 'total+calmar比率'

    df0 = df[(df[col20] > df[col20].quantile(0.1))]
    con1 = df0[col1] < df0[col1].quantile(0.5)
    con2 = df0[col2] < df0[col2].quantile(0.5)
    df_g1 = df0[con1 & con2].sort_values(r_name).tail(limit_n)  # 低交易次数且低交易胜率
    df_g2 = df0[con1 & ~con2].sort_values(r_name).tail(limit_n)  # 低交易次数且高交易胜率
    df_g3 = df0[~con1 & con2].sort_values(r_name).tail(limit_n)   # 高交易次数且低交易胜率
    df_g4 = df0[~con1 & ~con2].sort_values(r_name).tail(limit_n)  # 高交易次数且高交易胜率

    logger.info(f"低交易次数且低交易胜率\n{df_g1.describe([0.1,0.5,0.9],include=['number','datetime64','object'])}\n{df_g1['strategy_name'].to_list()}")
    logger.info(f"低交易次数且高交易胜率\n{df_g2.describe([0.1,0.5,0.9],include=['number','datetime64','object'])}\n{df_g2['strategy_name'].to_list()}")
    logger.info(f"高交易次数且低交易胜率\n{df_g3.describe([0.1,0.5,0.9],include=['number','datetime64','object'])}\n{df_g3['strategy_name'].to_list()}")
    logger.info(f"高交易次数且高交易胜率\n{df_g4.describe([0.1,0.5,0.9],include=['number','datetime64','object'])}\n{df_g4['strategy_name'].to_list()}")

    return df_g1, df_g2, df_g3, df_g4


def exit_func_screener(file_path: str,
                              metrics_config: Dict,
                              force_config: Dict,
                              force_n: int,
                              limit_n: int,
                              r_name=rf'total+总收益率%',
                              ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    第一阶段：策略筛选
    强制过滤 -> 按交易次数/交易胜率四象限分组，各组按总收益率取前 limit_n
    """
    logger.info("\n" + "="*100)
    logger.info("第一阶段：策略筛选")

    try:
        df = load_and_prepare_data(file_path)

    except Exception as e:
        logger.error("数据为空，返回空DataFrame")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if len(df) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), df.tail(limit_n*2)

    # 获取策略名称列
    strategy_col = get_strategy_column(df)

    df = df.rename(columns={strategy_col: 'strategy_name'})

    # 1.5 强制过滤
    df = force_filter_strategies(df, force_config, force_n)
    if len(df) >= force_n:
        df = df.sort_values('total+总收益率%', ascending=1)
        df = df.iloc[-500:]
    if len(df) == 0:
        logger.warning("强制过滤后无策略剩余，返回空DataFrame")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df['exit_trail_func'] = df['strategy_name'].apply(lambda x: (x.split("&")[-1]).split("^")[0])

    df = calculate_composite_score(df, metrics_config)
    new_df = []
    for g0,df_group in df.groupby('exit_trail_func'):
        df0 = df_group.sort_values(r_name).tail(limit_n)
        new_df.append([g0,df0])
        logger.info(f"g0\n{g0}\n{df0.describe([0.1,0.5,0.9],include=['number','datetime64','object'])}")



    return new_df


# ==================== 第二阶段：单策略回测 ====================

def stage2_single_backtest(strategies: List[str],
                           code_id: str,
                           start_date: datetime,
                           end_date: datetime,
                           backtest_config: dict) -> Dict[str, dict]:
    """
    第二阶段：单个策略回测

    Args:
        strategies: 策略名称列表
        code_id: 品种代码
        start_date: 开始日期
        end_date: 结束日期
        backtest_config: 回测配置

    Returns:
        {'df_jz': 净值DataFrame, 'df_pos': 持仓DataFrame, 'metrics': 指标}
    """
    global m_list
    logger.info("\n" + "="*100)
    logger.info("第二阶段：单个策略回测")
    logger.info("="*100)

    # 市场数据路径配置
    MK_DATA_PATHS = backtest_config.get("mk_data_paths", {})

    results = {}
    total = len(strategies)

    try:
        logger.info(f"开始批量回测，策略数量: {total}")

        # 直接传入策略列表进行回测
        stg_name_list_cfg = {"EntryFilters": {"select_count": 1, 'combination': 'and', 'items': []},
                             'EntrySignals': {"select_count": 1, 'combination': 'or', 'items': []},
                             'ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                             'trail_ExitSignals': {"select_count": 1, 'combination': 'or', 'items': []},
                             }
        # print(code_id)
        # print(start_date)
        # print(end_date)
        # print(MK_DATA_PATHS)
        # print(strategies)
        # print(backtest_config)
        # print(m_list)
        # input()
        (all_stg_names, df_pos, df_jz), all_metrics = run_strategy_single(
                                                                            code_id=code_id,
                                                                            start=start_date,
                                                                            end=end_date,
                                                                            market_data_paths=MK_DATA_PATHS,
                                                                            decoded_params=strategies,
                                                                            stg_name_list_cfg=stg_name_list_cfg,
                                                                            backtest_config=backtest_config,
                                                                            m_list = m_list



        )
        # print(all_stg_names)
        # print(pd.DataFrame(all_metrics))
        # exit()

        # 处理回测结果 - 提取每个策略的净值曲线、持仓和指标
        logger.info(f"回测完成，共 {len(all_stg_names)} 个策略")
        if len(all_stg_names) == 0:
            return {}
        results = {'df_jz': df_jz, 'df_pos': df_pos, 'metrics': all_metrics}

    except Exception as e:
        logger.error(f"批量回测失败: {e}")
        import traceback
        traceback.print_exc()
        raise e

    logger.info(f"回测完成，成功回测 {len(results)}/{total} 个策略")

    return results


# ==================== 主流程 ====================

def main(SYMBOL_CODE: str,
         BASE_DIR: str,
         METRICS_CONFIG: Dict,
         Force_CONFIG: Dict,
         Force_N: int,
         LIMIT_N: int,
         LOW_CORR_N: int,
         direction: str,
         BACKTEST_CONFIG: dict,
         frequency: str,
         output_csv_lable:str) -> pd.DataFrame:
    """主流程（no_ui 模式）：筛选 -> 汇总回测 -> 产出实盘参数表"""
    # 数据文件路径
    all_save = os.path.join(BASE_DIR, f'save_all_png-{output_csv_lable}')
    os.makedirs(all_save, exist_ok=True)
    DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache.csv')

    if not os.path.exists(DATA_FILE):
        logger.info(f"数据文件不存在: {DATA_FILE}")
        DATA_FILE0 = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')
        if not os.path.exists(DATA_FILE0):
            logger.info(f"数据文件不存在: {DATA_FILE0}")
        else:
            DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')

    # ==================== 执行三阶段流程 ====================
    try:
        matplotlib.use('tkAgg')
        try:
            col1 = 'total+交易次数'
            col2 = 'total+交易胜率%'
            # 第一阶段：策略筛选
            logger.info(f"开始执行策略筛选{DATA_FILE}")
            df_g1, df_g2, df_g3, df_g4 = stage1_strategy_screening(DATA_FILE, SYMBOL_CODE, METRICS_CONFIG, Force_CONFIG,
                                                                    Force_N, LIMIT_N,
                                                                   col1=col1,
                                                                   col2=col2,
                                                                   r_name=rf'total+总收益率%'
                                                                   )

        except Exception as e:
            logger.error(f"策略筛选失败: {e}")
            return

        # all_g_strategies_mean = [df_g1['total+总收益率%'].mean(), df_g2['total+总收益率%'].mean(),
        #                         df_g3['total+总收益率%'].mean(), df_g4['total+总收益率%'].mean()]
        # all_summean =  np.sum(all_g_strategies_mean)
        # all_g_strategies = [int(LOW_CORR_N*(df_g1['total+总收益率%'].mean()/all_summean)),
        #                     int(LOW_CORR_N*(df_g2['total+总收益率%'].mean()/all_summean)),
        #                     int(LOW_CORR_N*(df_g3['total+总收益率%'].mean()/all_summean)),
        #                     int(LOW_CORR_N*(df_g4['total+总收益率%'].mean()/all_summean))]

        all_g_strategies = [df_g1, df_g2, df_g3, df_g4]

        df_all = pd.concat(all_g_strategies, ignore_index=True)
        if df_all.empty:
            return df_all
        logger.info(f" 筛选出数量：{df_all.shape}")

        df_all = df_all.drop_duplicates(subset=['strategy_name'])
        # df_all = df_all[df_all['total+总收益率%'] > df_all['total+总收益率%'].quantile(0.5)]
        df_all = df_all.sort_values(by=['total+总收益率%']).tail(LOW_CORR_N)

        logger.info(f" 最后筛选出数量：{df_all.shape}")

        all_g_strategies_list = df_all['strategy_name'].to_list()
        # 第二阶段：单策略回测
        start_date = BACKTEST_CONFIG.get('start_date')
        end_date = BACKTEST_CONFIG.get('end_date')
        logger.info(fr"{len(all_g_strategies_list)}")

        backtest_results = stage2_single_backtest(
                                                    strategies=all_g_strategies_list,
                                                    code_id=SYMBOL_CODE,
                                                    start_date=start_date,
                                                    end_date=end_date,
                                                    backtest_config=BACKTEST_CONFIG  # 用户配置
                                                )
        if not backtest_results:
            return

        df_metrics_end = pd.DataFrame(backtest_results.get('metrics'))


        result_df = df_metrics_end.rename(columns={'策略名称': 'cl_name'})
        result_df['account_id'] = "acc-003"
        result_df['group'] = direction
        result_df['coin_name'] = SYMBOL_CODE
        result_df['inv0'] = frequency
        result_df['cl_canshu'] = "[1,1]" if direction == 'long' else "[1,-1]"
        result_df['is_run'] = 1
        cl_cols = [i for i in result_df.columns if (i not in ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run']) and '+总收益率%' in i]
        result_df = result_df[['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run'] + cl_cols].reset_index(drop=True)

    except Exception as e:
        logger.error(f"策略筛选失败: {e}")
        import traceback
        traceback.print_exc()

    return result_df


def main_group(SYMBOL_CODE: str,
               BASE_DIR: str,
               METRICS_CONFIG: Dict,
               Force_CONFIG: Dict,
               Force_N: int,
               LIMIT_N: int,
               LOW_CORR_N: int,
               direction: str,
               BACKTEST_CONFIG: dict,
               frequency: str,
               output_csv_lable:str,
               col1='total+交易次数',
               col2='total+交易胜率%',
               r_name = '') -> pd.DataFrame  :
    """主流程（plot_ui 模式）：四象限分组逐组回测绘图，最后汇总回测第五张图，plt.show() 弹窗展示"""
    # 数据文件路径
    global m_list

    all_save = os.path.join(BASE_DIR, f'save_all_png-{output_csv_lable}')
    os.makedirs(all_save, exist_ok=True)
    DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache.csv')

    if not os.path.exists(DATA_FILE):
        logger.info(f"数据文件不存在: {DATA_FILE}")
        DATA_FILE0 = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')
        if not os.path.exists(DATA_FILE0):
            logger.info(f"数据文件不存在: {DATA_FILE0}")
        else:
            DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')


    logger.warning(f"使用数据文件: {DATA_FILE}")
    # ==================== 执行三阶段流程 ====================
    fig , axs = plt.subplots(5,1, figsize=(10,15))
    try:

        def recal(dfjz0,cl_list, inv='1MS'):
            dfjz0 = dfjz0.copy()
            grouper = pd.Grouper(key='datetime', freq=inv, closed='left')
            dfjz0[cl_list] = dfjz0.groupby(grouper)[cl_list].transform(
                lambda x: x / x.iloc[0] if len(x) > 0 else np.nan
            )
            dfjz0 = dfjz0.copy()
            dfjz0['interval_start'] = dfjz0.groupby(grouper)['datetime'].transform('first')
            return dfjz0


        matplotlib.use('tkAgg')
        try:

            # 第一阶段：策略筛选
            logger.info(f"开始执行策略筛选{DATA_FILE}")
            df_g1, df_g2, df_g3, df_g4 = stage1_strategy_screening(DATA_FILE, SYMBOL_CODE,
                                                                   METRICS_CONFIG, Force_CONFIG,
                                                                   Force_N, LIMIT_N,
                                                                   col1=col1,
                                                                   col2=col2,
                                                                   r_name=r_name
                                                                   )



        except Exception as e:
            logger.error(f"策略筛选失败: {e}")
            return

        all_g_strategies0 = [df_g1, df_g2, df_g3, df_g4]
        all_g_strategies = []

        ll = [['低','低'], ['低','高'],['高','低'], ['高','高']]
        for ix, df_g in enumerate(all_g_strategies0):
            ax0 = axs[ix]
            if df_g.empty:
                continue

            strategy_list = df_g['strategy_name'].tolist()


            # 第二阶段：单策略回测
            start_date = BACKTEST_CONFIG.get('start_date')
            end_date = BACKTEST_CONFIG.get('end_date')

            backtest_results = stage2_single_backtest(
                strategies=strategy_list,
                code_id=SYMBOL_CODE,
                start_date=start_date,
                end_date=end_date,
                backtest_config=BACKTEST_CONFIG  # 用户配置
            )
            df_metrics_end = pd.DataFrame(backtest_results.get('metrics'))
            df_metrics_end = df_metrics_end.sort_values(by=['total+总收益率%']).tail(LOW_CORR_N)
            df_metrics_end = force_filter_strategies(df_metrics_end, Force_CONFIG, LOW_CORR_N)

            all_g_strategies.append(df_metrics_end)
            df_jz_end = pd.DataFrame(backtest_results.get('df_jz'))
            cl_list = list(df_metrics_end['策略名称'].to_list())
            df_jz_end = df_jz_end[cl_list+['close','datetime']]


            dsc_res = df_metrics_end[['total+总收益率%', 'total+年化波动率%', 'total+最大回撤%', 'total+均持天数', 'total+sharpe比率', 'total+calmar比率', 'total+交易胜率%','total+交易次数', ]].describe().iloc[[1, 4, 5, 6]]
            dsc_res.rename(columns = {k:k.replace('total+','总+') for k in dsc_res.columns}, inplace=True)

            df_jz_end = recal(df_jz_end,cl_list=cl_list+['close'])


            ax0.set_title(f'{SYMBOL_CODE}-{direction} ：group:{ix}:{col1}:{ll[ix][0]} - {col2}:{ll[ix][1]}')
            ax0.plot(df_jz_end['close'] / df_jz_end.iloc[0]['close'], color='black')
            ax0.plot(df_jz_end[cl_list])
            ax0.plot(df_jz_end[cl_list].mean(axis=1))
            ax0.text(0.01, 0.95, dsc_res.to_string(), transform=ax0.transAxes, verticalalignment='top', fontsize=7, alpha=0.5)
            ax0.grid()
        else:

            if not all_g_strategies:
                return pd.DataFrame()

            df_all = pd.concat(all_g_strategies, ignore_index=True)

            if df_all.empty:
                return df_all
            logger.info(f" 筛选出数量：{df_all.shape}")

            df_all = df_all.drop_duplicates(subset=['策略名称'])
            df_all = df_all.sort_values(by=['total+总收益率%'])
            logger.info(f" 最后筛选出数量：{df_all.shape}")

            all_g_strategies_list = df_all['策略名称'].to_list()
            # 第二阶段：单策略回测
            start_date = BACKTEST_CONFIG.get('start_date')
            end_date = BACKTEST_CONFIG.get('end_date')
            logger.info(fr"{len(all_g_strategies_list)}")
            print(BACKTEST_CONFIG)

            backtest_results = stage2_single_backtest(
                strategies=all_g_strategies_list,
                code_id=SYMBOL_CODE,
                start_date=start_date,
                end_date=end_date,
                backtest_config=BACKTEST_CONFIG  # 用户配置
            )
            if not backtest_results:
                return pd.DataFrame()
            df_metrics_end = pd.DataFrame(backtest_results.get('metrics'))
            df_jz_end = pd.DataFrame(backtest_results.get('df_jz'))
            # print(df_metrics_end)
            # print(df_jz_end)
            # exit()


            cl_list = list(df_metrics_end['策略名称'].to_list())
            dsc_res = df_metrics_end[['total+总收益率%','total+年化波动率%', 'total+最大回撤%', 'total+均持天数', 'total+sharpe比率', 'total+calmar比率', 'total+交易胜率%', 'total+交易次数', ]].describe().iloc[[1,4,5,6]]
            dsc_res.rename(columns = {k:k.replace('total+','总+') for k in dsc_res.columns}, inplace=True)

            axs[-1].set_title(f'{SYMBOL_CODE}-{direction} 各项{LOW_CORR_N} ,总{len(cl_list)}个')
            axs[-1].plot(df_jz_end['close'] / df_jz_end.iloc[0]['close'])
            axs[-1].plot(df_jz_end[cl_list])
            axs[-1].plot(df_jz_end[cl_list].mean(axis=1))
            axs[-1].text(0.01, 0.95, dsc_res.to_string(), transform=plt.gca().transAxes, verticalalignment='top', fontsize=7, alpha=0.5)
            axs[-1].set_xticks(df_jz_end['datetime'].index[::500], df_jz_end['datetime'].dt.strftime('%y-%m-%d')[::500], rotation=45)

            axs[-1].grid()

            result_df = df_metrics_end.rename(columns={'策略名称': 'cl_name'})
            result_df['account_id'] = "acc-003"
            result_df['group'] = direction
            result_df['coin_name'] = SYMBOL_CODE
            result_df['inv0'] = frequency
            result_df['cl_canshu'] = "[1,1]" if direction == 'long' else "[1,-1]"
            result_df['is_run'] = 1
            cl_cols = [i for i in result_df.columns if (i not in ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run']) and '+总收益率%' in i]
            result_df = result_df[['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run'] + cl_cols].reset_index(drop=True)

        if config['is_plot_save']:
            plt.savefig(os.path.join(all_save, f'策略筛选-{SYMBOL_CODE}-{direction}.png'),dpi = 500,)
            plt.close()
        else:
            matplotlib.use('tkagg')
            plt.show()
            plt.show()
            plt.close()

    except Exception as e:
        logger.error(f"策略筛选失败: {e}")
        import traceback
        traceback.print_exc()

    return result_df



def main_group_by_exit(SYMBOL_CODE: str,
               BASE_DIR: str,
               METRICS_CONFIG: Dict,
               Force_CONFIG: Dict,
               Force_N: int,
               LIMIT_N: int,
               LOW_CORR_N: int,
               direction: str,
               BACKTEST_CONFIG: dict,
               frequency: str,
               output_csv_lable:str,
               col1='total+交易次数',
               col2='total+交易胜率%',
               r_name = '') -> pd.DataFrame  :
    """主流程（plot_ui 模式）：四象限分组逐组回测绘图，最后汇总回测第五张图，plt.show() 弹窗展示"""
    # 数据文件路径
    all_save = os.path.join(BASE_DIR, f'save_all_png-{output_csv_lable}')
    os.makedirs(all_save, exist_ok=True)
    DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache.csv')

    if not os.path.exists(DATA_FILE):
        logger.info(f"数据文件不存在: {DATA_FILE}")
        DATA_FILE0 = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')
        if not os.path.exists(DATA_FILE0):
            logger.info(f"数据文件不存在: {DATA_FILE0}")
        else:
            DATA_FILE = os.path.join(BASE_DIR, f'optimization_{SYMBOL_CODE}', 'raw_evaluation_cache_force_filtered.csv')


    logger.warning(f"使用数据文件: {DATA_FILE}")
    # ==================== 执行三阶段流程 ====================
    try:
        matplotlib.use('tkAgg')
        try:

            # 第一阶段：策略筛选
            logger.info(f"开始执行策略筛选{DATA_FILE}")

            df_all_list = exit_func_screener(DATA_FILE, METRICS_CONFIG, Force_CONFIG,Force_N, LIMIT_N,r_name=r_name)



        except Exception as e:
            logger.error(f"策略筛选失败: {e}")
            return

        fig , axs = plt.subplots(len(df_all_list),1, figsize=(10,15))
        all_g_strategies = []

        for ix, (exit_name,df_g) in enumerate(df_all_list):
            ax0 = axs[ix]
            if df_g.empty:
                continue

            strategy_list = df_g['strategy_name'].tolist()

            # 第二阶段：单策略回测
            start_date = BACKTEST_CONFIG.get('start_date')
            end_date = BACKTEST_CONFIG.get('end_date')

            backtest_results = stage2_single_backtest(
                strategies=strategy_list,
                code_id=SYMBOL_CODE,
                start_date=start_date,
                end_date=end_date,
                backtest_config=BACKTEST_CONFIG  # 用户配置
            )
            df_metrics_end = pd.DataFrame(backtest_results.get('metrics'))
            df_metrics_end = df_metrics_end.sort_values(by=['total+总收益率%']).tail(LOW_CORR_N)

            all_g_strategies.append(df_metrics_end)
            df_jz_end = pd.DataFrame(backtest_results.get('df_jz'))
            cl_list = list(df_metrics_end['策略名称'].to_list())
            dsc_res = df_metrics_end[['total+总收益率%', 'total+年化波动率%', 'total+最大回撤%', 'total+均持天数', 'total+sharpe比率', 'total+calmar比率', 'total+交易胜率%','total+交易次数', ]].describe().iloc[[1, 4, 5, 6]]
            dsc_res.rename(columns = {k:k.replace('total+','总+') for k in dsc_res.columns}, inplace=True)
            print(dsc_res)
            ax0.set_title(f'{SYMBOL_CODE}-{direction} ：group:{ix}:{exit_name}')
            ax0.plot(df_jz_end['close'] / df_jz_end.iloc[0]['close'])
            ax0.plot(df_jz_end[cl_list])
            ax0.plot(df_jz_end[cl_list].mean(axis=1))
            ax0.text(0.01, 0.95, dsc_res.to_string(), transform=ax0.transAxes, verticalalignment='top', fontsize=7, alpha=0.5)
            ax0.grid()
        else:

            df_all = pd.concat(all_g_strategies, ignore_index=True)

            if df_all.empty:
                return df_all
            logger.info(f" 筛选出数量：{df_all.shape}")

            df_all = df_all.drop_duplicates(subset=['策略名称'])
            # df_all = df_all[df_all['total+总收益率%'] > df_all['total+总收益率%'].quantile(0.5)]
            df_all = df_all.sort_values(by=['total+总收益率%'])

            logger.info(f" 最后筛选出数量：{df_all.shape}")

            all_g_strategies_list = df_all['策略名称'].to_list()
            # 第二阶段：单策略回测
            start_date = BACKTEST_CONFIG.get('start_date')
            end_date = BACKTEST_CONFIG.get('end_date')
            logger.info(fr"{len(all_g_strategies_list)}")

            backtest_results = stage2_single_backtest(
                strategies=all_g_strategies_list,
                code_id=SYMBOL_CODE,
                start_date=start_date,
                end_date=end_date,
                backtest_config=BACKTEST_CONFIG  # 用户配置
            )
            if not backtest_results:
                return pd.DataFrame()
            df_metrics_end = pd.DataFrame(backtest_results.get('metrics'))
            df_jz_end = pd.DataFrame(backtest_results.get('df_jz'))

            cl_list = list(df_metrics_end['策略名称'].to_list())
            dsc_res = df_metrics_end[['total+总收益率%','total+年化波动率%', 'total+最大回撤%', 'total+均持天数', 'total+sharpe比率', 'total+calmar比率', 'total+交易胜率%', 'total+交易次数', ]].describe().iloc[[1,4,5,6]]
            dsc_res.rename(columns = {k:k.replace('total+','总+') for k in dsc_res.columns}, inplace=True)

            axs[-1].set_title(f'{SYMBOL_CODE}-{direction} 各项{LOW_CORR_N} ,总{len(cl_list)}个')
            axs[-1].plot(df_jz_end['close'] / df_jz_end.iloc[0]['close'])
            axs[-1].plot(df_jz_end[cl_list])
            axs[-1].plot(df_jz_end[cl_list].mean(axis=1))
            axs[-1].text(0.01, 0.95, dsc_res.to_string(), transform=plt.gca().transAxes, verticalalignment='top', fontsize=7, alpha=0.5)
            axs[-1].set_xticks(df_jz_end['datetime'].index[::500], df_jz_end['datetime'].dt.strftime('%y-%m-%d')[::500], rotation=45)

            axs[-1].grid()

            result_df = df_metrics_end.rename(columns={'策略名称': 'cl_name'})
            result_df['account_id'] = "acc-003"
            result_df['group'] = direction
            result_df['coin_name'] = SYMBOL_CODE
            result_df['inv0'] = frequency
            result_df['cl_canshu'] = "[1,1]" if direction == 'long' else "[1,-1]"
            result_df['is_run'] = 1
            cl_cols = [i for i in result_df.columns if (i not in ['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run']) and '+总收益率%' in i]
            result_df = result_df[['account_id', 'group', 'coin_name', 'inv0', 'cl_name', 'cl_canshu', 'is_run'] + cl_cols].reset_index(drop=True)

        if config['is_plot_save']:
            plt.savefig(os.path.join(all_save, f'策略筛选-{SYMBOL_CODE}-{direction}.png'),dpi = 500,)
            plt.close()
        else:
            matplotlib.use('tkagg')
            plt.show()
            plt.show()
            plt.close()

    except Exception as e:
        logger.error(f"策略筛选失败: {e}")
        import traceback
        traceback.print_exc()



# ==================== 总入口 ====================

def run_main(config: dict):
    """
    总入口：编排 目录循环 -> 品种循环 -> 按 use_mode 分发到 main / main_group

    config 结构:
        frequency      : K线周期，用于生成行情路径与 inv0 列
        use_mode       : 'plot_ui' -> main_group（分组回测+5联图弹窗） | 'no_ui' -> main（产出实盘参数CSV）
        all_symbols    : 全部品种（生成 mk_data_paths 用）
        code_ids       : 本次运行的品种
        base_dirs      : 回测结果目录列表（按目录名推断 long/short）
        output_csv     : no_ui 模式汇总输出路径
        backtest_config: 回测配置（direction_long 在循环中按目录名写入副本）
        screen_config  : 筛选配置（metrics_config / force_config / score_filters_map / force_n / limit_n / low_corr_n）
    """
    global m_list
    use_mode = config.get("use_mode", "plot_ui")
    code_ids = config["code_ids"]
    base_dirs = config["base_dirs"]
    output_dir = config.get("output_dir")
    frequency = config["frequency"]
    screen = config["screen_config"]
    col1,col2,r_name = screen['bt_cons']
    output_csv_lable = "+".join([col1,col2])
    m_list = config.get("m_list", [])

    # 按模板生成行情数据路径
    mk_data_paths = {
        s: rf"D:\贵金属_data\comex_{frequency}\comex_{s}_{frequency}.csv" for s in code_ids
    }

    for BASE_DIR in base_dirs:
        if fr"{frequency}-long-" in BASE_DIR:
            continue
        if fr"{frequency}-short-" in BASE_DIR:
            continue

        backtest_cfg = {**config["backtest_config"], "mk_data_paths": mk_data_paths}

        if 'long' in BASE_DIR:
            backtest_cfg['direction_long'] = True
            direction = 'long'
        if 'short' in BASE_DIR:
            backtest_cfg['direction_long'] = False
            direction = 'short'
        output_dir1 = os.path.join(output_dir, f'{frequency}-{direction}-{output_csv_lable}')
        os.makedirs(output_dir1, exist_ok=True)

        for SYMBOL_CODE in code_ids:
            output_csv = os.path.join(output_dir1, f'策略筛选实盘-{SYMBOL_CODE}.csv')
            force_cfg = {**screen["force_config"], **screen["score_filters_map"].get(SYMBOL_CODE, {})}

            if use_mode == 'plot_ui':
                if 'long' in BASE_DIR:
                    backtest_cfg['direction_long'] = True
                    direction = 'long'

                if 'short' in BASE_DIR:
                    backtest_cfg['direction_long'] = False
                    direction = 'short'
                result_df = main_group(SYMBOL_CODE, BASE_DIR,screen["metrics_config"], force_cfg,
                                       screen["force_n"], screen["limit_n"], screen["low_corr_n"],
                                       direction, backtest_cfg, frequency,output_csv_lable,col1,col2,r_name)

                if result_df.empty:
                    continue

                result_df.to_csv(output_csv, mode='a', index=False)

    # no_ui 模式收尾：去重复表头行 -> 排序 -> 覆盖回写
    if output_csv:
        df = pd.read_csv(output_csv)
        if not df.empty:
            df = df[df['account_id'] != 'account_id']
            df = df.sort_values(['coin_name', 'group'])
            df.to_csv(output_csv, mode='w', index=False)

if __name__ == '__main__':

    b_p = r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-925-233'
    b_p = r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp'
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-924"
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-927-trend"
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-925"
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-9-30-old"
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-9-30-new"
    b_p = r"D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果\滚动信号结果-15min-指标+止损-all-V330-20260901-all-8bp-9-15-new-peter"
    code_ids = ['GCmain', 'SImain',
                 'HGmain', 'CLmain',
                 'ZSmain', 'ZLmain', 'ZMmain', 'ZCmain',
                 'ZWmain',
                 "NQmain", "ESmain"
                 # "HSImain", "HTImain",
                 ][:]
    frequency = "15min"
    if 1:
        bt_cons = ['total+交易次数', 'total+交易胜率%', 'total+calmar比率']
        config = {
            "code_ids":code_ids,
            "base_dirs": [os.path.join(b_p, d) for d in os.listdir(b_p) if ('1_s' in d)],  # if ('1_s' not in d)
            'output_dir': b_p,
            # "m_list": [f"cal_func.filter_pool1", f"cal_func.entry_pool1", f"cal_func.exit_pool_2"],  # filter_pool_diy_all
            "m_list": [f"cal_func.filter_pool_diy_all", f"cal_func.entry_pool1", f"cal_func.exit_pool_2"],  # filter_pool_diy_all

            "use_mode": "plot_ui",
            "backtest_config": {
                "transaction_cost": 0.0008,  # 单边交易成本（万三）
                "direction_long": True,  # 做多方向（循环中按目录名 long/short 覆盖）
                "ignore_new_entry": True,  # 持仓时不更新出场条件
                "resample_rule": "1MS",  # 重采样规则
                "rf": 0.00,  # 无风险利率
                "jz_mode": "d",  # 净值模式
                "start_date": datetime(2026, 7, 1),
                "end_date": datetime(2026, 10, 10),
            },
            "screen_config": {
                # 综合得分配置 {指标: (方向, 权重)}
                "metrics_config": {
                    'total+总收益率%': ('positive', 3),
                    'total+交易胜率%': ('positive', 2),
                    'total+盈亏比': ('positive', 2),
                    'total+均持天数': ('positive', 1.5),
                    'total+sharpe比率': ('positive', 1.5),
                    'total+calmar比率': ('positive', 2.5),
                    'total+最大回撤持续天数': ('positive', 70),
                    'total+最大回撤%': ('negative', 4),
                    'total+年化波动率%': ('negative', 4),
                },
                # 强制过滤基础配置 {指标: (方向, 阈值)}
                "force_config": {
                    'total+交易次数': ('positive', 3),
                    'total+总收益率%': ('positive', 15),
                    'total+最大回撤%': ('negative', 5.0),
                    'total+交易胜率%': ('positive', 40),
                    'total+盈亏比': ('positive', 2),
                    'total+sharpe比率': ('positive', 2.0),
                    # '2026-07-01+最大回撤%': ('negative', 4),
                    # '2026-08-01+总收益率%': ('positive', 0.02),
                    # '2026-07-01+总收益率%': ('positive', 0.02),
                    # '2026-02-01+总收益率%': ('positive', 0.02),
                    # '2026-01-01+总收益率%': ('positive', 0.02),
                },
                # 按品种附加的强制过滤阈值 {品种: {指标: (方向, 阈值)}}
                "score_filters_map": {
                    'GCmain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 6)},
                    'HGmain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 6)},
                    'SImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 7)},
                    'CLmain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 7)},
                    'ESmain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'NQmain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'ZCmain': {"total+总收益率%": ('positive', 10), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'ZSmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'HSImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'HTImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'ZLmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'ZMmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    # 'ZWmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                },

                'bt_cons': bt_cons,
                "force_n": 200,  # 强制过滤数量阈值
                "limit_n": 15,  # 每个分组保留策略数
                "low_corr_n": 10,  # 每组最终保留策略数
            },
            "frequency": frequency,
            "is_plot_save": True,


        }
        run_main(config)

    if 0:
        bt_cons = ['2026-07-01+总收益率%', '2026-01-01+总收益率%', 'total+总收益率%']
        bt_cons = ['total+最大回撤%',  'total+calmar比率','2026-08-01+总收益率%']
        config = {
            "code_ids": code_ids,

            "use_mode": "plot_ui",
            "backtest_config": {
                "transaction_cost": 0.0005,  # 单边交易成本（万三）
                "direction_long": True,  # 做多方向（循环中按目录名 long/short 覆盖）
                "ignore_new_entry": True,  # 持仓时不更新出场条件
                "resample_rule": "1MS",  # 重采样规则
                "rf": 0.00,  # 无风险利率
                "jz_mode": "d",  # 净值模式
                "start_date": datetime(2025, 7, 1),
                "end_date": datetime(2026, 9, 1),
            },
            "screen_config": {
                # 综合得分配置 {指标: (方向, 权重)}
                "metrics_config": {
                    'total+总收益率%': ('positive', 3),
                    'total+交易胜率%': ('positive', 2),
                    'total+盈亏比': ('positive', 2),
                    'total+均持天数': ('positive', 1.5),
                    'total+sharpe比率': ('positive', 1.5),
                    'total+calmar比率': ('positive', 2.5),
                    'total+最大回撤持续天数': ('positive', 70),
                    'total+最大回撤%': ('negative', 4),
                    'total+年化波动率%': ('negative', 4),
                    '2026-07-01+总收益率%': ('positive', 0.01),
                    '2026-02-01+总收益率%': ('positive', 0.01),
                },
                # 强制过滤基础配置 {指标: (方向, 阈值)}
                "force_config": {
                    '2026-07-01+最大回撤%': ('negative', 4),
                    '2026-07-01+总收益率%': ('positive', 0.02),
                    '2026-02-01+总收益率%': ('positive', 0.02),
                    '2026-01-01+总收益率%': ('positive', 0.02),
                    'total+总收益率%': ('positive', 10.5),
                    'total+交易次数': ('positive', 3),
                    'total+交易胜率%': ('positive', 40),
                    'total+盈亏比': ('positive', 2),
                    'total+sharpe比率': ('positive', 2.0),
                    'total+最大回撤%': ('negative', 5.0),
                },
                # 按品种附加的强制过滤阈值 {品种: {指标: (方向, 阈值)}}
                "score_filters_map": {
                    'GCmain': {"total+总收益率%": ('positive', 20), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 4)},
                    'HGmain': {"total+总收益率%": ('positive', 20), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'SImain': {"total+总收益率%": ('positive', 35), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'CLmain': {"total+总收益率%": ('positive', 40), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 6)},
                    'HSImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'HTImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ESmain': {"total+总收益率%": ('positive', 10), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'NQmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ZCmain': {"total+总收益率%": ('positive', 10), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ZSmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ZLmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ZMmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                    'ZWmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                },

                'bt_cons': bt_cons,
                "force_n": 200,  # 强制过滤数量阈值
                "limit_n": 15,  # 每个分组保留策略数
                "low_corr_n": 10,  # 每组最终保留策略数
            },
            "frequency": frequency,
            "is_plot_save": True,
            "base_dirs": [os.path.join(b_p, d) for d in os.listdir(b_p)],
            'output_dir': b_p,
        }
        run_main(config)
    if 0:
        bt_cons = ['total+最大回撤%', 'total+均持天数', 'total+calmar比率']
        config = {
        "use_mode": "plot_ui",
        "code_ids": ['GCmain', 'SImain',
                     'HGmain', 'CLmain',
                     'ZSmain', 'ZLmain', 'ZMmain',
                     'ZWmain', 'ZCmain',
                     "NQmain", "ESmain"
                     # "HSImain", "HTImain",
                     ][:],

        "backtest_config": {
                        "transaction_cost": 0.0005,     # 单边交易成本（万三）
                        "direction_long": True,         # 做多方向（循环中按目录名 long/short 覆盖）
                        "ignore_new_entry": True,       # 持仓时不更新出场条件
                        "resample_rule": "1MS",         # 重采样规则
                        "rf": 0.00,                     # 无风险利率
                        "jz_mode": "d",                 # 净值模式
                        "start_date": datetime(2025, 12, 1),
            "end_date": datetime(2026, 9, 1),
        },
        "screen_config": {
            # 综合得分配置 {指标: (方向, 权重)}
            "metrics_config": {
                'total+总收益率%': ('positive', 3),
                'total+交易胜率%': ('positive', 2),
                'total+盈亏比': ('positive', 2),
                'total+均持天数': ('positive', 1.5),
                'total+sharpe比率': ('positive', 1.5),
                'total+calmar比率': ('positive', 2.5),
                'total+最大回撤持续天数': ('positive', 70),
                'total+最大回撤%': ('negative', 4),
                'total+年化波动率%': ('negative', 4),
            },
            # 强制过滤基础配置 {指标: (方向, 阈值)}
            "force_config": {
                '2026-07-01+最大回撤%': ('negative', 4),
                '2026-07-01+总收益率%': ('positive', 0.02),
                '2026-03-01+总收益率%': ('positive', 0.02),
                '2026-02-01+总收益率%': ('positive', 0.02),
                '2026-01-01+总收益率%': ('positive', 0.02),
                'total+总收益率%': ('positive', 10.5),
                'total+交易次数': ('positive', 3),
                'total+交易胜率%': ('positive', 40),
                'total+盈亏比': ('positive', 2),
                'total+sharpe比率': ('positive', 2.0),
                "total+最大回撤%": ('negative', 5)
            },
            # 按品种附加的强制过滤阈值 {品种: {指标: (方向, 阈值)}}
            "score_filters_map": {
                'GCmain': {"total+总收益率%": ('positive', 20), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'HGmain': {"total+总收益率%": ('positive', 20), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'SImain': {"total+总收益率%": ('positive', 35), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 6)},
                'CLmain': {"total+总收益率%": ('positive', 40), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 6)},
                'HSImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'HTImain': {"total+总收益率%": ('positive', 15), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ESmain': {"total+总收益率%": ('positive', 10), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'NQmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ZCmain': {"total+总收益率%": ('positive', 10), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ZSmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ZLmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ZMmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
                'ZWmain': {"total+总收益率%": ('positive', 12), "total+calmar比率": ('positive', 2), "total+最大回撤%": ('negative', 5)},
            },

            "code_ids": ['GCmain', 'SImain',
                         'HGmain', 'CLmain',
                         'ZSmain', 'ZLmain', 'ZMmain',
                         'ZWmain', 'ZCmain',
                         "NQmain", "ESmain"
                         # "HSImain", "HTImain",
                         ][:],
            'bt_cons': bt_cons,
            "force_n": 200,     # 强制过滤数量阈值
            "limit_n": 15,      # 每个分组保留策略数
            "low_corr_n": 10,   # 每组最终保留策略数
        },
        "frequency": frequency,
        "is_plot_save": True,
        "base_dirs": [os.path.join(b_p, d) for d in os.listdir(b_p)],
        'output_dir': b_p,
    }
        run_main(config)
