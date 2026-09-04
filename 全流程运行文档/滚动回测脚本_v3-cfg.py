"""
30分钟全品种多目标优化脚本（config 版）

基于 优化回测_V3.py 核心库，对多个品种进行批量优化
支持自定义指标过滤和权重配置

与原脚本 滚动脚本-30min_v3.py 的区别：
- 所有函数全部保留并配合适配，仅剔除未使用的变量/导入（glob、orjson顶层导入、未用绘图pyplot）
- 所有配置收进单一 config 字典（参考 entry_pool1.py 的 filter_config 结构）
- 入口统一为 run_main(config)；当前仅实现 diy 路径（main_all_in_one 已移除，use_mode 非 'diy' 时回退并告警）
- 二次筛选（stg_filter_main）已整体移除：本脚本独立运行，仅做批量优化；
  二次筛选由 策略筛选_分组模式_cfg.py（no_ui 模式）独立执行
- 消除全局变量依赖：frequency/start/end/MK_DATA_PATHS/OBJECTIVES_CONFIG 等全部改由 config 传入
- MK_DATA_PATHS 剔除未用条目（crypto 4个 + ZRmain，均不在 code_ids），comex 品种按模板生成

作者: NICK
日期: 2026-06-13
"""
import sys
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)



# 从优化回测_V3.py导入核心库
from 优化回测_V330 import (
    run_optimization_batch,
    logger
)

logger.remove()
logger.add(sink=sys.stderr, level="INFO")


# ==================== 工具函数 ====================

def load_json(path):
    """读取JSON文件（保留工具函数：当前主流程未调用，需要时外部使用）"""
    import orjson
    from pathlib import Path

    return orjson.loads(Path(path).read_bytes())


def get_fliter(filter_path):
    """按窗口标签分组提取过滤信号（main_all_in_one 路径用）"""
    long_filter_list = {}
    short_filter_list = {}
    df = pd.read_csv(filter_path)
    con = df['direction'] == 'short'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        short_filter_list[k[0]] = v['策略名称'].apply(lambda v: v.split("&")[0]).to_list()
        con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_filter_list[k[0]] = v['策略名称'].apply(lambda v: v.split("&")[0]).to_list()

    return long_filter_list, short_filter_list, df['window_label'].unique()


def get_signal(signal_path):
    """按窗口标签分组提取入场信号（main_all_in_one 路径用）"""
    short_signal_list = {}
    long_signal_list = {}
    df = pd.read_csv(signal_path)
    con = df['direction'] == 'short'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        short_signal_list[k[0]] = v['策略名称'].apply(lambda v: v.split("&")[1]).to_list()

    con = df['direction'] == 'long'
    df0 = df[con]
    for k, v in df0.groupby(['window_label']):
        v = v.reset_index()
        long_signal_list[k[0]] = v['策略名称'].apply(lambda v: v.split("&")[1]).to_list()
    return long_signal_list, short_signal_list, df['window_label'].unique()


def build_objectives_config(save_raw_force_filter_config: dict) -> list:

    return {symbol0: [{"name": name, "direction": -1 * np.sign(val)} if "最大回撤" not in name else {"name": name, "direction": abs(np.sign(val))} for name, val in force_filter_config0.items() ]
            for symbol0, force_filter_config0 in save_raw_force_filter_config.items()}


def build_trailing_stg(trailing_stg_config: dict) -> list:
    """
    按配置生成移动止损信号列表（与原脚本 __main__ 的4段列表推导逐行一致）

    trailing_stg_config:
        tp_range          : 主周期范围 range(50,140,20)
        atr_mults         : ATR乘数 [2.5,3.0,3.5]
        trail_mult_jj_rng : trail_multiple_exit_1 的 jj 范围 range(25,55,5)
    """
    tp_range = trailing_stg_config['tp_range']
    atr_mults = trailing_stg_config['atr_mults']
    trail_mult_jj_rng = trailing_stg_config['trail_mult_jj_rng']

    trailing_stg = [f'trailing_stop^{ii}^{jj}' for ii in tp_range for jj in atr_mults]
    trailing_stg += [f'trail_multiple_exit_1^{ii}^3.50^{jj}^3.5^SMA' for ii in tp_range for jj in trail_mult_jj_rng]
    trailing_stg += [f'trailing_stop_profit^{ii}^{jj}^{kk}' for ii in tp_range for jj in atr_mults for kk in atr_mults]
    trailing_stg += [f'trailing_stop_profit_pro^{ii}^{jj}^{kk}' for ii in tp_range for jj in atr_mults for kk in atr_mults]

    return trailing_stg


# ==================== 主流程 ====================

def _run_one_ns_diy(config: dict, Ns):
    """单个 (n1,n2,n3) 组合的 diy 主流程（由 main_all_in_one_diy 循环调用；仅批量优化，二次筛选已独立）"""
    n1, n2, n3 = Ns
    code_ids = config["code_ids"]
    # 每个 Ns 用独立副本；mk_data_paths 由 run_main 预先生成注入
    BACKTEST_CONFIG = {**config["backtest_config"], "mk_data_paths": config["mk_data_paths"]}
    OPTIMIZATION_CONFIG = config["optimization_config"]
    trailing_stg = config["trailing_stg"]
    run_l_s = config.get("run_l_s", [True, True])
    cpu_n = config.get("cpu_n", 10)

    frequency = config["frequency"]
    mk_data_paths = config["mk_data_paths"]
    objectives_config = config.get('objectives_config')
    save_raw_force_filter_config = config.get('save_raw_force_filter_config')

    diy_cfg = config.get('diy')
    start = config.get('start')
    end = config.get('end')
    out_dir_base = config.get('out_dir_base')
    label_str = diy_cfg.get("label_str", "diy-指标+止损-v3")

    SAVE_DIR_PATH = os.path.join(out_dir_base, rf'滚动信号结果-{frequency}-{label_str}')
    os.makedirs(SAVE_DIR_PATH, exist_ok=True)
    roll_signal_path = diy_cfg["roll_signal_path"]


    STRATEGY_PARAMS_CONFIG_long = {}
    STRATEGY_PARAMS_CONFIG_short = {}

    winlabel0 = diy_cfg["winlabel0"]
    for symbol_id in code_ids:
        signal_path = fr'{roll_signal_path}\{frequency}\entries_results\20250701_20260812_V2\{symbol_id}_{frequency}_entries_全量滚动窗口筛选结果.csv'
        filter_path = fr'{roll_signal_path}\{frequency}\filters_results\20250701_20260812_V2\{symbol_id}_{frequency}_filters_全量滚动窗口筛选结果.csv'

        df = pd.read_csv(signal_path, usecols=['signal_id', 'direction'])
        long_signal_list = df[df['direction'] == 'long']['signal_id'].tolist()

        df = pd.read_csv(filter_path, usecols=['signal_id', 'direction'])
        long_filter_list = df[df['direction'] == 'long']['signal_id'].tolist()

        df = pd.read_csv(signal_path, usecols=['signal_id', 'direction'])
        short_signal_list = df[df['direction'] == 'short']['signal_id'].tolist()
        df = pd.read_csv(filter_path, usecols=['signal_id', 'direction'])
        short_filter_list = df[df['direction'] == 'short']['signal_id'].tolist()

        tp_lo, tp_hi, tp_step = diy_cfg["tp_range"]
        low_tp = [f'low_tp_shift^{ii}^20' for ii in range(tp_lo, tp_hi, tp_step)] + [f'low_tp^{ii}' for ii in range(tp_lo, tp_hi, tp_step)]
        high_tp = [f'high_tp_shift^{ii}^20' for ii in range(tp_lo, tp_hi, tp_step)] + [f'high_tp^{ii}' for ii in range(tp_lo, tp_hi, tp_step)]

        stg_cfg0 = [
            {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items': long_filter_list},
            {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': long_signal_list},
            {'name': 'ExitSignals', 'select_count': n3 - 1, 'combination': 'or', 'items': short_signal_list + low_tp},
            {'name': 'trail_ExitSignals', 'select_count': 1, 'combination': 'or', 'items': trailing_stg}
        ]
        STRATEGY_PARAMS_CONFIG_long = {symbol_id: stg_cfg0, **STRATEGY_PARAMS_CONFIG_long}
        stg_cfg0 = [
            {'name': 'EntryFilters', 'select_count': n1, 'combination': 'and', 'items': short_filter_list},
            {'name': 'EntrySignals', 'select_count': n2, 'combination': 'or', 'items': short_signal_list},
            {'name': 'ExitSignals', 'select_count': n3 - 1, 'combination': 'or', 'items': long_signal_list + high_tp},
            {'name': 'trail_ExitSignals', 'select_count': 1, 'combination': 'or', 'items': trailing_stg}
        ]
        STRATEGY_PARAMS_CONFIG_short = {symbol_id: stg_cfg0, **STRATEGY_PARAMS_CONFIG_short}

    output_dir_long = f"{SAVE_DIR_PATH}\\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-long-多stop"
    os.makedirs(output_dir_long, exist_ok=True)
    output_dir_short = fr"{SAVE_DIR_PATH}\roll-{n1}_s-{n2}_e-{n3}_jzmode-{BACKTEST_CONFIG.get('jz_mode')}-{winlabel0}-short-多stop"
    os.makedirs(output_dir_short, exist_ok=True)

    BACKTEST_CONFIG['direction_long'] = True
    if  run_l_s[0]:
        # 优化目标由强制过滤配置自动推导（与原脚本模块级推导逻辑一致）
        config["objectives_config"] = build_objectives_config(config["long_mtc_dict"])
        config["save_raw_force_filter_config"] = config["long_mtc_dict"]

        run_optimization_batch(code_ids=code_ids,
                                start=start,
                                end=end,
                                output_dir=output_dir_long,
                                market_data_paths=mk_data_paths,
                                strategy_config=STRATEGY_PARAMS_CONFIG_long,
                                objectives_config=config["objectives_config"],
                                save_raw_force_filter_config=config["save_raw_force_filter_config"],
                                backtest_config=BACKTEST_CONFIG,
                                population_size=OPTIMIZATION_CONFIG["population_size"],
                                n_generations=OPTIMIZATION_CONFIG["n_generations"],
                                num_processes=cpu_n,
                                )

    BACKTEST_CONFIG['direction_long'] = False
    if  run_l_s[1]:

        logger.warning("运行短腿策略方向=空头！")
        config["objectives_config"] = build_objectives_config(config["short_mtc_dict"])
        config["save_raw_force_filter_config"] = config["short_mtc_dict"]

        run_optimization_batch(code_ids=code_ids,
                               start=start,
                               end=end,
                               output_dir=output_dir_short,
                               market_data_paths=mk_data_paths,
                               strategy_config=STRATEGY_PARAMS_CONFIG_short,
                               objectives_config=config["objectives_config"],
                               save_raw_force_filter_config=config["save_raw_force_filter_config"],
                               backtest_config=BACKTEST_CONFIG,
                               population_size=OPTIMIZATION_CONFIG["population_size"],
                               n_generations=OPTIMIZATION_CONFIG["n_generations"],
                               num_processes=cpu_n,
                               )

    return output_dir_long, output_dir_short



def main_all_in_one_diy(config: dict):
    """
    路径二（diy，当前活跃）：从"入选策略_完整指标快照"CSV构建策略配置 -> 批量优化 + 二次筛选
    （适配：Ns/code_ids/BACKTEST_CONFIG/OPTIMIZATION_CONFIG/trailing_stg/run 开关/label_str
      原为独立参数，全部合并到 config 内读取；frequency/start/end/MK_DATA_PATHS 原为全局变量，
      改由 config 提供；winlabel0 与信号快照路径模板收进 config["diy"]）
    """
    # ns_list 循环并入本函数（原在 run_main 遍历后逐个传入）
    for Ns in config["ns_list"]:
        _run_one_ns_diy(config, Ns)


# ==================== 总入口 ====================

def run_main(config: dict):
    """
    总入口：生成行情路径与派生配置 -> 执行 diy 路径（ns_list 循环在 main_all_in_one_diy 内部）

    config 结构:
        use_mode      : 'diy'（默认，唯一实现路径；main_all_in_one 已随外部修改移除）
        frequency     : K线周期
        all_symbols   : comex 品种（生成 mk_data_paths 模板）
        code_ids      : 本次运行的品种
        start / end   : 优化回测起止时间
        backtest_config: 回测配置（direction_long 在流程内按 long/short 覆盖）
        optimization_config: NSGA-II 参数（population_size / n_generations）
        save_raw_force_filter_config: 强制过滤配置（objectives_config 由其自动推导）
        ns_list       : (n1,n2,n3) 组合列表，如 [(1,3,2),(2,3,2),(2,2,2)]
        run_l_s       : [是否跑long, 是否跑short]
        run_opt       : 是否跑批量优化
        trailing_stg_config: 移动止损生成参数（tp_range/atr_mults/trail_mult_jj_rng；trailing_stg 由此生成）
        diy           : diy 路径配置（winlabel0 / roll_signal_path / tp_range / label_str）
    """
    if config.get("use_mode", "diy") != "diy":
        logger.warning(f"use_mode={config.get('use_mode')}：all_in_one 路径已移除，按 diy 执行")

    # 按模板生成行情数据路径（剔除原脚本未用的 crypto 4个 + ZRmain）
    config["mk_data_paths"] = {
        s: rf"D:\贵金属_data\comex_{config['frequency']}\comex_{s}_{config['frequency']}.csv"
        for s in config["all_symbols"]
    }

    # 移动止损信号列表按参数生成
    config["trailing_stg"] = build_trailing_stg(config["trailing_stg_config"])

    main_all_in_one_diy(config)


if __name__ == "__main__":
    mtc_dict = pd.read_csv(rf"D:\贵金属_data\月度优化指标设置0.csv",encoding="gbk").to_dict(orient="records")
    long_mtc_dict ={}
    short_mtc_dict ={}
    for m in mtc_dict:
        long_mtc_dict.setdefault(m['symbol'],{})
        short_mtc_dict.setdefault(m['symbol'],{})
        for k,mm in m.items() :
            if k in ['total+总收益率%', 'total+最大回撤%', 'total+交易胜率%', 'total+盈亏比']:
                long_mtc_dict[m['symbol']][k] = mm
                short_mtc_dict[m['symbol']][k] = mm
            if '01+总收益率%' in k:
                if mm > 0:
                    long_mtc_dict[m['symbol']][k] = int(mm)+0.1
                if mm < 0:
                    short_mtc_dict[m['symbol']][k] = abs(int(mm))+0.1
            if '01+最大回撤%' in k:
                long_mtc_dict[m['symbol']][k] = mm
                short_mtc_dict[m['symbol']][k] = mm




    if 0:
        config = {
            # ==================== 基础配置 ====================
            "use_mode": "diy",          # 当前唯一实现路径（main_all_in_one 已移除）
            "frequency": "15min",       # K线周期

            # comex 品种（生成 mk_data_paths 行情路径模板）
            "all_symbols": ['GCmain', 'SImain', 'CLmain', 'HGmain',
                            'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                            'NQmain', 'ESmain', 'HSImain', 'HTImain'],
            # 本次运行的品种
            "code_ids": [
                        'GCmain', 'SImain',
                            'HGmain', 'CLmain',
                        'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                        "NQmain", "ESmain",
                            # "HSImain", "HTImain",
                        ][:],

            # 优化回测时间范围
            "start": datetime(2026, 1, 1),
            "end": datetime(2026, 8, 1),
            "cpu_n":20,
            # (n1=EntryFilters选数, n2=EntrySignals选数, n3=ExitSignals选数) 组合列表
            "ns_list": [(2, 3, 3),  (3, 3, 2), (2, 3, 2),(2, 2, 2)][:],
            "run_l_s": [True,True],   # [是否跑long, 是否跑short]

            # ==================== 回测配置 ====================
            "backtest_config": {
                "direction_long": True,       # 流程内按 long/short 覆盖
                "ignore_new_entry": True,     # 持仓时不更新出场条件
                "transaction_cost": 0.0005,   # 单边交易成本
                "rf": 0.00,                   # 无风险利率
                "jz_mode": "d",               # 净值模式
                "resample_rule": "1MS",       # 重采样规则
                "verbose": 1,
            },

            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 800,
                "n_generations": 210,
            },

            "long_mtc_dict":long_mtc_dict,
            "short_mtc_dict":short_mtc_dict,
            "save_raw_force_filter_config": {
                                                "total+总收益率%": 20,
                                                 'total+最大回撤%': -10,
                                                 'total+交易胜率%': 45,
                                                 'total+盈亏比': 1.5,
                                                 'total+交易次数': 10,
                                                 },

            # 移动止损信号生成参数（与原脚本4段列表推导一致）
            "trailing_stg_config": {
                "tp_range": range(10, 110, 10),          # 主周期
                "atr_mults": [2.5, 3.0, 3.5],            # ATR乘数
                "trail_mult_jj_rng": range(20, 55, 5),   # trail_multiple_exit_1 的 jj
            },

            # ==================== diy 路径配置（main_all_in_one_diy） ====================
            "diy": {
                "winlabel0": "2026-03-01_2026-07-30",     # 回测窗口标签（也用于输出目录名）
                "label_str": "指标+止损-all-V330-20260101增强-优化diy_02",  # 输出目录后缀（滚动信号结果-{frequency}-{label_str}）
                "roll_signal_path": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块',   # 信号快照CSV根目录
                "tp_range": (20, 81, 10),                 # low_tp/high_tp 生成范围 range(lo, hi, step)
            },
            "out_dir_base": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果',
        }
        run_main(config)

    if 0:
        config = {
            # ==================== 基础配置 ====================
            "use_mode": "diy",          # 当前唯一实现路径（main_all_in_one 已移除）
            "frequency": "30min",       # K线周期

            # comex 品种（生成 mk_data_paths 行情路径模板）
            "all_symbols": ['GCmain', 'SImain', 'CLmain', 'HGmain',
                            'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                            'NQmain', 'ESmain', 'HSImain', 'HTImain'],
            # 本次运行的品种
            "code_ids": [
                        'CLmain','GCmain', 'SImain', 'HGmain',
                        'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                        "NQmain", "ESmain",
                            #"HSImain", "HTImain",
                        ][:],

            # 优化回测时间范围
            "start": datetime(2025, 7, 1),
            "end": datetime(2026, 8, 1),
            "cpu_n": 20,
            # (n1=EntryFilters选数, n2=EntrySignals选数, n3=ExitSignals选数) 组合列表
            "ns_list": [ (2, 2, 2), (2, 3, 2), (2, 3, 3),(1, 3, 2), (1, 2, 2)][:],
            "run_l_s": [True, True],   # [是否跑long, 是否跑short]
            # ==================== 回测配置 ====================
            "backtest_config": {
                "direction_long": True,       # 流程内按 long/short 覆盖
                "ignore_new_entry": True,     # 持仓时不更新出场条件
                "transaction_cost": 0.0005,   # 单边交易成本
                "rf": 0.00,                   # 无风险利率
                "jz_mode": "d",               # 净值模式
                "resample_rule": "1MS",       # 重采样规则
                "verbose": 1,
            },

            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 800,
                "n_generations": 150,
            },

            "long_mtc_dict": long_mtc_dict,
            "short_mtc_dict": short_mtc_dict,
            "save_raw_force_filter_config": {
                "total+总收益率%": 20,
                'total+最大回撤%': -10,
                'total+交易胜率%': 45,
                'total+盈亏比': 1.5,
                'total+交易次数': 10,
            },

            # 移动止损信号生成参数（与原脚本4段列表推导一致）
            "trailing_stg_config": {
                "tp_range": range(50, 140, 20),          # 主周期
                "atr_mults": [2.5, 3.0, 3.5],            # ATR乘数
                "trail_mult_jj_rng": range(25, 55, 5),   # trail_multiple_exit_1 的 jj
            },

            # ==================== diy 路径配置（main_all_in_one_diy） ====================
            "diy": {
                "winlabel0": "2026-02-01_2026-07-30",     # 回测窗口标签（也用于输出目录名）
                "label_str": "指标+止损-all-V330-20250701增强-优化diy_02",  # 输出目录后缀（滚动信号结果-{frequency}-{label_str}）

                "roll_signal_path": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块',   # 信号快照CSV根目录
                "tp_range": (20, 81, 10),                 # low_tp/high_tp 生成范围 range(lo, hi, step)
            },
            "out_dir_base": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果',
        }
        run_main(config)

    if 0:
        config = {
            # ==================== 基础配置 ====================
            "use_mode": "diy",          # 当前唯一实现路径（main_all_in_one 已移除）
            "frequency": "60min",       # K线周期

            # comex 品种（生成 mk_data_paths 行情路径模板）
            "all_symbols": ['GCmain', 'SImain', 'CLmain', 'HGmain',
                            'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                            'NQmain', 'ESmain', 'HSImain', 'HTImain'],
            # 本次运行的品种
            "code_ids": [
                        'CLmain','GCmain', 'SImain', 'HGmain',
                        'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                        "NQmain", "ESmain",
                            #"HSImain", "HTImain",
                        ][:],

            # 优化回测时间范围
            "start": datetime(2025, 7, 1),
            "end": datetime(2026, 8, 1),
            "cpu_n": 20,
            # (n1=EntryFilters选数, n2=EntrySignals选数, n3=ExitSignals选数) 组合列表
            "ns_list": [ (2, 2, 2), (2, 3, 2), (2, 3, 3),(1, 3, 2), (1, 2, 2)][:],
            "run_l_s": [True, True],   # [是否跑long, 是否跑short]
            # ==================== 回测配置 ====================
            "backtest_config": {
                "direction_long": True,       # 流程内按 long/short 覆盖
                "ignore_new_entry": True,     # 持仓时不更新出场条件
                "transaction_cost": 0.0005,   # 单边交易成本
                "rf": 0.00,                   # 无风险利率
                "jz_mode": "d",               # 净值模式
                "resample_rule": "1MS",       # 重采样规则
                "verbose": 1,
            },

            # ==================== 优化配置 ====================
            "optimization_config": {
                "population_size": 800,
                "n_generations": 200,
            },

            "long_mtc_dict": long_mtc_dict,
            "short_mtc_dict": short_mtc_dict,
            "save_raw_force_filter_config": {
                "total+总收益率%": 20,
                'total+最大回撤%': -10,
                'total+交易胜率%': 45,
                'total+盈亏比': 1.5,
                'total+交易次数': 10,
            },

            # 移动止损信号生成参数（与原脚本4段列表推导一致）
            "trailing_stg_config": {
                "tp_range": range(50, 140, 20),          # 主周期
                "atr_mults": [2.5, 3.0, 3.5],            # ATR乘数
                "trail_mult_jj_rng": range(25, 55, 5),   # trail_multiple_exit_1 的 jj
            },

            # ==================== diy 路径配置（main_all_in_one_diy） ====================
            "diy": {
                "winlabel0": "2026-02-01_2026-07-30",     # 回测窗口标签（也用于输出目录名）
                "label_str": "指标+止损-all-V330-20250701增强-优化diy_02",  # 输出目录后缀（滚动信号结果-{frequency}-{label_str}）

                "roll_signal_path": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\筛选模块',   # 信号快照CSV根目录
                "tp_range": (20, 81, 10),                 # low_tp/high_tp 生成范围 range(lo, hi, step)
            },
            "out_dir_base": r'D:\nick01\stg_multi_factor_nick\全流程运行result_data\策略回测结果',
        }
        run_main(config)
