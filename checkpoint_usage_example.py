"""
优化断点续传功能使用示例
演示如何使用断点续传功能来保存和恢复优化状态
"""

import sys
import os

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
from optimization_checkpoint import (
    CheckpointCallback,
    find_latest_checkpoint,
    list_available_checkpoints,
    load_checkpoint
)
# 假设您的优化类在优化回测_V3模块中
# from 优化回测_V3 import StrategyOptimizer


# ==================== 示例1：启用断点续传运行优化 ====================

def example_1_run_with_checkpoint():
    """
    示例1：运行优化时启用断点续传功能
    """
    print("=" * 80)
    print("示例1：启用断点续传运行优化")
    print("=" * 80)

    # 假设您有现有的优化代码，只需添加两个参数：
    # enable_checkpoint=True  # 启用断点续传
    # checkpoint_interval=5    # 每5代保存一次检查点

    '''
    # 您的优化调用代码示例：
    result = optimizer.run_strategy_optimization(
        code_id="rb2501",
        start=datetime(2024, 1, 1),
        end=datetime(2024, 12, 31),
        strategy_config=strategy_config,
        objectives_config=objectives_config,
        backtest_config=backtest_config,
        save_raw_force_filter_config={},
        market_data_paths=market_data_paths,
        output_dir="./optimization_results",
        population_size=100,
        n_generations=50,
        enable_checkpoint=True,       # ✅ 启用断点续传
        checkpoint_interval=5         # ✅ 每5代保存一次
    )
    '''

    print("✅ 优化过程中会自动保存检查点到 output_dir/checkpoints/ 目录")
    print("📁 检查点命名格式: {code_id}_gen{代数}_{时间戳}.pkl")
    print("🏁 最终检查点: {code_id}_FINAL_gen{最终代数}_{时间戳}.pkl")
    print()


# ==================== 示例2：列出可用的检查点 ====================

def example_2_list_checkpoints():
    """
    示例2：列出所有可用的检查点
    """
    print("=" * 80)
    print("示例2：列出可用的检查点")
    print("=" * 80)

    checkpoint_dir = "./optimization_results/checkpoints"
    code_id = "rb2501"

    # 列出所有检查点
    checkpoints = list_available_checkpoints(checkpoint_dir, code_id)

    if checkpoints:
        print(f"✅ 找到 {len(checkpoints)} 个检查点:")
        for i, cp in enumerate(checkpoints, 1):
            final_flag = " 🏁 FINAL" if cp.get('is_final') else ""
            print(f"{i}. {cp['filename']}{final_flag}")
            print(f"   代数: {cp['n_gen']}, 大小: {cp['size_mb']:.2f}MB")
            print(f"   修改时间: {cp['modified']}")
            print(f"   路径: {cp['path']}")
            print()
    else:
        print("❌ 没有找到检查点文件")
        print()


# ==================== 示例3：从检查点恢复优化 ====================

def example_3_resume_from_checkpoint():
    """
    示例3：从指定检查点恢复优化
    """
    print("=" * 80)
    print("示例3：从检查点恢复优化")
    print("=" * 80)

    checkpoint_path = "./optimization_results/checkpoints/rb2501_gen30_20240814_153045.pkl"
    additional_generations = 20  # 再运行20代

    print(f"📂 检查点路径: {checkpoint_path}")
    print(f"🎯 额外运行代数: {additional_generations}")
    print()

    '''
    # 使用优化器的恢复函数
    result = optimizer.resume_optimization_from_checkpoint(
        checkpoint_path=checkpoint_path,
        additional_n_gen=additional_generations,
        code_id="rb2501"
    )
    '''

    print("✅ 优化将从第30代继续运行到第50代")
    print("📊 返回的结果包含完整的优化历史（30代 + 20代）")
    print()


# ==================== 示例4：自动查找最新检查点并恢复 ====================

def example_4_auto_resume():
    """
    示例4：自动查找最新检查点并恢复
    """
    print("=" * 80)
    print("示例4：自动查找最新检查点并恢复")
    print("=" * 80)

    code_id = "rb2501"
    additional_generations = 20
    base_dir = "./optimization_results"

    print(f"🔍 品种代码: {code_id}")
    print(f"🎯 额外运行代数: {additional_generations}")
    print(f"📁 搜索基础目录: {base_dir}")
    print()

    '''
    # 自动查找并恢复（优先使用FINAL检查点）
    result = optimizer.auto_resume_latest(
        code_id=code_id,
        additional_n_gen=additional_generations,
        base_dir=base_dir
    )
    '''

    print("✅ 会自动查找最新的FINAL检查点，如果没有则使用最新的普通检查点")
    print("📊 然后从该检查点继续运行指定的额外代数")
    print()


# ==================== 示例5：检查点文件管理 ====================

def example_5_checkpoint_management():
    """
    示例5：检查点文件管理建议
    """
    print("=" * 80)
    print("示例5：检查点文件管理建议")
    print("=" * 80)

    print("📁 检查点文件管理建议:")
    print()
    print("1. 定期清理:")
    print("   - 系统会自动保留最近的3个检查点")
    print("   - 可以手动删除旧的检查点文件以节省空间")
    print()
    print("2. 存储位置:")
    print("   - 检查点保存在: {output_dir}/checkpoints/")
    print("   - 建议使用单独的磁盘/分区存放检查点")
    print()
    print("3. 文件大小:")
    print("   - 检查点大小取决于种群大小和问题复杂度")
    print("   - 典型大小: 10MB - 100MB+")
    print()
    print("4. 备份重要检查点:")
    print("   - FINAL检查点是最终结果，建议备份")
    print("   - 可以将重要的检查点复制到安全位置")
    print()
    print("5. 检查点完整性:")
    print("   - 系统会在保存时验证文件完整性")
    print("   - 如果检查点损坏，可以尝试使用较早的检查点")
    print()


# ==================== 实际使用场景 ====================

def practical_scenario():
    """
    实际使用场景示例
    """
    print("=" * 80)
    print("实际使用场景示例")
    print("=" * 80)

    print("🎯 场景1: 正常优化运行")
    print("-" * 80)
    print("优化50代，每5代保存一次检查点")
    print("意外中断在第35代，但有第30代的检查点")
    print()
    print("🔄 场景2: 从中断恢复")
    print("-" * 80)
    print("1. 找到第30代的检查点文件")
    print("2. 从该检查点恢复，再运行20代到第50代")
    print("3. 节省了前30代的计算时间！")
    print()
    print("🎯 场景3: 增量优化")
    print("-" * 80)
    print("1. 先运行30代快速查看结果")
    print("2. 分析结果，决定是否需要更多代数")
    print("3. 从第30代检查点继续运行到50代")
    print()
    print("📈 场景4: 参数调优")
    print("-" * 80)
    print("1. 尝试不同的参数组合")
    print("2. 保留最好的检查点")
    print("3. 从最好的检查点继续优化")
    print()


# ==================== 快速开始指南 ====================

def quick_start_guide():
    """
    快速开始指南
    """
    print("=" * 80)
    print("快速开始指南")
    print("=" * 80)

    print("🚀 步骤1: 启用断点续传（修改现有优化代码）")
    print("-" * 80)
    print("在您的优化调用中添加两个参数:")
    print("```python")
    print("result = optimizer.run_strategy_optimization(")
    print("    ... # 您的现有参数")
    print("    enable_checkpoint=True,      # 添加这一行")
    print("    checkpoint_interval=5        # 添加这一行")
    print(")")
    print("```")
    print()

    print("🔍 步骤2: 检查生成的检查点")
    print("-" * 80)
    print("运行此命令查看检查点:")
    print("```python")
    print("from optimization_checkpoint import list_available_checkpoints")
    print("checkpoints = list_available_checkpoints('./optimization_results/checkpoints', 'rb2501')")
    print("for cp in checkpoints:")
    print("    print(f\"{cp['filename']} - 代数: {cp['n_gen']}\")")
    print("```")
    print()

    print("🔄 步骤3: 从检查点恢复（如果优化中断）")
    print("-" * 80)
    print("```python")
    print("# 方法A: 指定检查点文件")
    print("result = optimizer.resume_optimization_from_checkpoint(")
    print("    checkpoint_path='./optimization_results/checkpoints/rb2501_gen30_*.pkl',")
    print("    additional_n_gen=20")
    print(")")
    print()
    print("# 方法B: 自动查找最新检查点")
    print("result = optimizer.auto_resume_latest(")
    print("    code_id='rb2501',")
    print("    additional_n_gen=20")
    print(")")
    print("```")
    print()


if __name__ == "__main__":
    print("🎯 优化断点续传功能使用示例")
    print("=" * 80)
    print()

    # 运行所有示例
    example_1_run_with_checkpoint()
    example_2_list_checkpoints()
    example_3_resume_from_checkpoint()
    example_4_auto_resume()
    example_5_checkpoint_management()
    practical_scenario()
    quick_start_guide()

    print("=" * 80)
    print("✅ 所有示例运行完成！")
    print("=" * 80)
    print()
    print("📚 更多信息:")
    print("   - 检查点文件格式: pickle序列化的Python对象")
    print("   - 包含内容: 算法状态、种群、问题定义等")
    print("   - 文件大小: 通常10MB-100MB+")
    print("   - 保存频率: 建议每1-10代保存一次")
    print()
    print("🔧 故障排除:")
    print("   - 如果检查点文件损坏，尝试使用较早的检查点")
    print("   - 确保有足够的磁盘空间保存检查点")
    print("   - 检查文件权限，确保可以读写检查点目录")
    print()
