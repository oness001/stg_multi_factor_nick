"""
断点继续测试脚本

从已完成的优化检查点继续运行额外的代数
基于优化回测_V3.py的断点续传功能

作者: NICK
日期: 2026-08-16
"""

import sys
import os
import warnings
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# 强制设置matplotlib后端环境变量
os.environ['MPLBACKEND'] = 'Agg'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 从优化回测_V3.py导入断点续传功能
from 优化回测_V3 import (
    auto_resume_latest,
    resume_optimization_from_checkpoint,
    list_code_checkpoints,
    logger
)
from optimization_checkpoint import find_latest_checkpoint, list_available_checkpoints

# 配置日志
logger.remove()
logger.add(sink=sys.stderr, level="INFO")

# ==================== 配置部分 ====================

def load_reference_config():
    """
    从参考文件加载标准配置
    基于滚动脚本-30min_v3-new.py的配置
    """
    frequency = "30min"

    # 市场数据路径配置
    MK_DATA_PATHS = {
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
        "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
        "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
        "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
    }

    # 优化目标配置
    SAVE_RAW_FORCE_FILTER_CONFIG = {
        "total+总收益率%": 10,
        'total+交易胜率%': 45,
        'total+最大回撤%': -10,
        'total+最大回撤持续天数': -70,
        'total+盈亏比': 2,
        'total+交易次数': 5,
    }

    # 优化目标方向配置
    OBJECTIVES_CONFIG = [
        {"name": name, "direction": -1 * np.sign(val)} if "最大回撤" not in name
        else {"name": name, "direction": abs(np.sign(val))}
        for name, val in SAVE_RAW_FORCE_FILTER_CONFIG.items()
    ]

    # 追踪止损策略配置
    trailing_stg = [
        f'trailing_stop^{ii}^{jj}'
        for ii in range(50, 140, 20) for jj in [2.5, 3.0, 3.5]
    ]
    trailing_stg += [
        f'trail_multiple_exit_1^{ii}^3.50^{jj}^3.5^SMA'
        for ii in range(50, 140, 20) for jj in range(25, 55, 5)
    ]
    trailing_stg += [
        f'trailing_stop_profit^{ii}^{jj}^{kk}'
        for ii in range(50, 140, 20) for jj in [2.5, 3.0, 3.5] for kk in [2.5, 3.0, 3.5]
    ]

    return {
        'MK_DATA_PATHS': MK_DATA_PATHS,
        'SAVE_RAW_FORCE_FILTER_CONFIG': SAVE_RAW_FORCE_FILTER_CONFIG,
        'OBJECTIVES_CONFIG': OBJECTIVES_CONFIG,
        'trailing_stg': trailing_stg,
        'frequency': frequency
    }

def continue_single_code_optimization(
    code_id: str,
    checkpoint_dir: str,
    additional_n_gen: int,
    base_dir: str = None
):
    """
    单品种断点继续优化

    Args:
        code_id: 品种代码
        checkpoint_dir: 检查点目录路径
        additional_n_gen: 额外运行的代数
        base_dir: 基础目录（用于查找检查点）
    """
    logger.info(f"🚀 开始为 {code_id} 继续优化...")
    logger.info(f"📍 检查点目录: {checkpoint_dir}")
    logger.info(f"➕ 额外运行代数: {additional_n_gen}")

    try:
        # 列出可用检查点
        logger.info("📋 扫描可用检查点...")
        list_code_checkpoints(checkpoint_dir, code_id)

        # 查找最新检查点
        latest_checkpoint = find_latest_checkpoint(checkpoint_dir, code_id)

        if not latest_checkpoint:
            logger.error(f"❌ 未找到 {code_id} 的检查点文件")
            return None

        logger.info(f"✅ 找到最新检查点: {latest_checkpoint}")

        # 从检查点恢复优化
        base_dir = base_dir or checkpoint_dir
        res = resume_optimization_from_checkpoint(
            checkpoint_path=latest_checkpoint,
            additional_n_gen=additional_n_gen,
            code_id=code_id
        )

        logger.info(f"🎉 {code_id} 优化完成！")
        return res

    except Exception as e:
        logger.error(f"❌ {code_id} 继续优化失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def continue_batch_codes_optimization(
    code_ids: list,
    checkpoint_base_dir: str,
    additional_n_gen: int,
    pattern: str = "optimization_*"
):
    """
    批量品种断点继续优化

    Args:
        code_ids: 品种代码列表
        checkpoint_base_dir: 检查点基础目录
        additional_n_gen: 额外运行的代数
        pattern: 检查点目录匹配模式
    """
    logger.info(f"🚀 开始批量继续优化 {len(code_ids)} 个品种...")
    logger.info(f"➕ 额外运行代数: {additional_n_gen}")

    results = {}
    successful_count = 0
    failed_count = 0

    for code_id in code_ids:
        try:
            # 查找该品种的检查点目录
            matching_dirs = list(Path(checkpoint_base_dir).glob(pattern.replace("*", code_id)))

            if not matching_dirs:
                logger.warning(f"⚠️ 未找到 {code_id} 的检查点目录")
                failed_count += 1
                continue

            # 使用第一个匹配的目录
            checkpoint_dir = str(matching_dirs[0])

            # 检查是否存在checkpoints子目录
            checkpoints_subdir = os.path.join(checkpoint_dir, "checkpoints")
            if os.path.exists(checkpoints_subdir):
                checkpoint_dir = checkpoints_subdir

            logger.info(f"\n{'='*60}")
            logger.info(f"处理品种: {code_id}")
            logger.info(f"检查点目录: {checkpoint_dir}")

            # 继续单个品种优化
            res = continue_single_code_optimization(
                code_id=code_id,
                checkpoint_dir=checkpoint_dir,
                additional_n_gen=additional_n_gen
            )

            if res:
                results[code_id] = {
                    'status': 'success',
                    'final_gen': res.algorithm.n_gen if hasattr(res, 'algorithm') else 'unknown'
                }
                successful_count += 1
            else:
                results[code_id] = {'status': 'failed'}
                failed_count += 1

        except Exception as e:
            logger.error(f"❌ 处理 {code_id} 时出错: {e}")
            results[code_id] = {'status': 'error', 'error': str(e)}
            failed_count += 1

    # 输出总结
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 批量继续优化完成:")
    logger.info(f"   ✅ 成功: {successful_count}/{len(code_ids)}")
    logger.info(f"   ❌ 失败: {failed_count}/{len(code_ids)}")

    return results

def interactive_continue_optimization():
    """
    交互式断点继续优化
    引导用户选择检查点和继续优化参数
    """
    logger.info("🎯 交互式断点继续优化工具")
    logger.info("=" * 60)

    # 加载标准配置
    config = load_reference_config()
    mk_data_paths = config['MK_DATA_PATHS']

    print("\n📋 可用品种列表:")
    available_codes = list(mk_data_paths.keys())
    for i, code in enumerate(available_codes, 1):
        print(f"   {i}. {code}")

    # 选择品种
    code_choice = input("\n🔍 请输入品种编号或品种代码 (例如: 1 或 NQmain): ").strip()

    if code_choice.isdigit():
        code_id = available_codes[int(code_choice) - 1]
    else:
        code_id = code_choice

    logger.info(f"✅ 已选择品种: {code_id}")

    # 查找检查点目录
    base_search_dir = input("🔍 请输入搜索基础目录 (按回车使用当前目录，或直接粘贴检查点文件路径): ").strip()
    if not base_search_dir:
        base_search_dir = "."

    logger.info(f"🔍 正在搜索 {code_id} 的检查点目录...")

    # 查找所有可能的检查点目录
    possible_dirs = []

    # 如果用户直接输入了检查点文件路径，提取其目录
    if base_search_dir.endswith('.pkl') or base_search_dir.endswith('.pkl.gz'):
        checkpoint_file_path = Path(base_search_dir)
        if checkpoint_file_path.parent.name == 'checkpoints':
            possible_dirs.append(str(checkpoint_file_path.parent))
            logger.info(f"📁 检测到直接输入的检查点文件路径，使用其目录: {checkpoint_file_path.parent}")
    # 如果用户输入的是checkpoints目录
    elif base_search_dir.endswith('checkpoints') and os.path.exists(base_search_dir):
        possible_dirs.append(base_search_dir)
        logger.info(f"📁 检测到直接输入的checkpoints目录")
    # 否则进行目录搜索
    else:
        for root, dirs, files in os.walk(base_search_dir):
            if 'checkpoints' in dirs:
                checkpoints_dir = os.path.join(root, 'checkpoints')
                # 检查是否包含该品种的检查点文件
                checkpoint_files = [f for f in os.listdir(checkpoints_dir)
                                 if f.startswith(code_id) and (f.endswith('.pkl') or f.endswith('.pkl.gz'))]
                if checkpoint_files:
                    possible_dirs.append(checkpoints_dir)

    if not possible_dirs:
        logger.error(f"❌ 未找到 {code_id} 的检查点目录")
        logger.info("💡 提示：请确保检查点文件存在于指定目录下")
        logger.info("💡 或者直接粘贴检查点文件的完整路径")
        return

    # 如果只有一个目录，直接使用
    if len(possible_dirs) == 1:
        selected_dir = possible_dirs[0]
        logger.info(f"✅ 自动选择唯一检查点目录: {selected_dir}")
    else:
        print(f"\n📁 找到 {len(possible_dirs)} 个检查点目录:")
        for i, dir_path in enumerate(possible_dirs, 1):
            # 显示简短路径
            short_path = dir_path if len(dir_path) <= 80 else "..." + dir_path[-77:]
            print(f"   {i}. {short_path}")

        dir_choice = input(f"\n🔍 请选择检查点目录 (1-{len(possible_dirs)}): ").strip()

        if dir_choice.isdigit():
            selected_dir = possible_dirs[int(dir_choice) - 1]
        else:
            selected_dir = dir_choice

    logger.info(f"✅ 已选择目录: {selected_dir}")

    # 显示检查点信息
    logger.info("📋 检查点文件列表:")
    checkpoints = list_available_checkpoints(selected_dir, code_id)

    if not checkpoints:
        logger.error(f"❌ 未找到 {code_id} 的检查点文件")
        return

    for i, cp in enumerate(checkpoints, 1):
        final_flag = " 🏁 FINAL" if cp.get('is_final') else ""
        n_gen = cp.get('n_gen', 'Unknown')
        # 处理代数为None的情况
        if n_gen is None or n_gen == 'None':
            n_gen = "Unknown (可能是旧格式检查点)"
            logger.warning(f"⚠️ 检查点 {cp['filename']} 的代数信息缺失，可能无法正常续传")
        logger.info(f"   {i}. {cp['filename']}{final_flag}")
        logger.info(f"      代数: {n_gen}, 大小: {cp['size_mb']:.2f}MB")

    # 输入额外代数
    additional_n_gen = input("➕ 请输入额外运行的代数 (例如: 50): ").strip()
    try:
        additional_n_gen = int(additional_n_gen)
    except ValueError:
        logger.error("❌ 无效的代数输入")
        return

    logger.info(f"✅ 将额外运行 {additional_n_gen} 代")

    # 确认执行
    confirm = input(f"\n⚠️ 确认从 {selected_dir} 继续优化 {code_id} {additional_n_gen} 代? (y/n): ").strip().lower()

    if confirm == 'y':
        logger.info("🚀 开始继续优化...")
        res = continue_single_code_optimization(
            code_id=code_id,
            checkpoint_dir=selected_dir,
            additional_n_gen=additional_n_gen
        )

        if res:
            logger.info("🎉 继续优化完成！")
        else:
            logger.error("❌ 继续优化失败")
    else:
        logger.info("❌ 已取消操作")

def batch_continue_from_directory():
    """
    从指定目录批量继续优化所有品种
    """
    logger.info("🚀 批量断点继续优化工具")
    logger.info("=" * 60)

    # 加载标准配置
    config = load_reference_config()
    mk_data_paths = config['MK_DATA_PATHS']
    available_codes = list(mk_data_paths.keys())

    # 搜索目录
    search_dir = input("🔍 请输入检查点搜索基础目录: ").strip()
    if not search_dir:
        logger.error("❌ 必须提供搜索目录")
        return

    # 选择品种
    print(f"\n📋 可用品种:")
    for i, code in enumerate(available_codes, 1):
        print(f"   {i}. {code}")

    code_input = input("\n🔍 请输入要处理的品种编号 (用逗号分隔，或按回车处理全部): ").strip()

    if code_input:
        code_ids = []
        for item in code_input.split(','):
            item = item.strip()
            if item.isdigit():
                code_ids.append(available_codes[int(item) - 1])
            else:
                code_ids.append(item)
    else:
        code_ids = available_codes

    logger.info(f"✅ 将处理以下品种: {', '.join(code_ids)}")

    # 额外代数
    additional_n_gen = input("➕ 请输入额外运行的代数 (例如: 50): ").strip()
    try:
        additional_n_gen = int(additional_n_gen)
    except ValueError:
        logger.error("❌ 无效的代数输入")
        return

    # 确认执行
    confirm = input(f"\n⚠️ 确认批量继续优化 {len(code_ids)} 个品种，每个额外运行 {additional_n_gen} 代? (y/n): ").strip().lower()

    if confirm == 'y':
        logger.info("🚀 开始批量继续优化...")
        results = continue_batch_codes_optimization(
            code_ids=code_ids,
            checkpoint_base_dir=search_dir,
            additional_n_gen=additional_n_gen
        )

        # 显示结果
        logger.info("\n📊 处理结果:")
        for code_id, result in results.items():
            status = result['status']
            if status == 'success':
                logger.info(f"   ✅ {code_id}: 成功 (最终代数: {result.get('final_gen', 'unknown')})")
            else:
                logger.info(f"   ❌ {code_id}: {status}")
    else:
        logger.info("❌ 已取消操作")

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║            断点继续测试工具 v1.0                            ║
║        从已完成的优化检查点继续运行额外代数               ║
╚══════════════════════════════════════════════════════════════╝
    """)

    print("请选择运行模式:")
    print("1. 交互式单品种继续优化")
    print("2. 批量继续优化")
    print("3. 查看检查点信息")

    mode = input("\n🔍 请选择模式 (1/2/3): ").strip()

    if mode == "1":
        interactive_continue_optimization()
    elif mode == "2":
        batch_continue_from_directory()
    elif mode == "3":
        # 查看检查点信息模式
        search_dir = input("🔍 请输入检查点目录路径: ").strip()
        if os.path.exists(search_dir):
            code_id = input("🔍 请输入品种代码 (按回车查看全部): ").strip()
            if code_id:
                list_code_checkpoints(search_dir, code_id)
            else:
                checkpoints = list_available_checkpoints(search_dir)
                logger.info(f"📋 找到 {len(checkpoints)} 个检查点文件")
                for cp in checkpoints:
                    final_flag = " 🏁 FINAL" if cp.get('is_final') else ""
                    logger.info(f"   - {cp['filename']}{final_flag}")
                    logger.info(f"     代数: {cp['n_gen']}, 大小: {cp['size_mb']:.2f}MB")
        else:
            logger.error("❌ 目录不存在")
    else:
        logger.error("❌ 无效的模式选择")