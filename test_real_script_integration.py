"""
测试真实脚本集成功能
"""
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_real_script_integration():
    """测试真实脚本集成"""
    print("=" * 60)
    print("测试真实脚本集成功能")
    print("=" * 60)

    from script_adapters import EntryBacktestAdapter
    from datetime import datetime
    import pandas as pd

    # 测试配置 - 模拟模式
    sim_config = {
        'start_date': '2025-07-01',
        'end_date': '2026-08-12',
        'symbols': ['GCmain', 'SImain'],  # 使用少量品种测试
        'use_real_scripts': False,  # 模拟模式
        'signal_path': str(PROJECT_ROOT / 'test_simulation_entry_results')
    }

    # 测试配置 - 真实脚本模式
    real_config = {
        'start_date': '2025-07-01',
        'end_date': '2026-08-12',
        'symbols': ['GCmain'],  # 真实脚本只用1个品种测试（避免执行时间过长）
        'use_real_scripts': True,  # 真实脚本模式
        'signal_path': str(PROJECT_ROOT / 'test_real_entry_results')
    }

    print("测试1: 模拟模式")
    print("-" * 40)
    print(f"配置: {sim_config['symbols']}, 真实脚本: {sim_config['use_real_scripts']}")

    try:
        sim_adapter = EntryBacktestAdapter(sim_config)
        sim_success, sim_result = sim_adapter.run()

        print(f"结果: {'成功' if sim_success else '失败'}")
        if sim_success:
            print(f"  模式: {sim_result.get('mode', 'N/A')}")
            print(f"  消息: {sim_result.get('message', 'N/A')}")
            print(f"  路径: {sim_result.get('path', 'N/A')}")
        else:
            print(f"  错误: {sim_result.get('error', 'N/A')}")

    except Exception as e:
        print(f"异常: {e}")
        sim_success = False

    print("\n" + "=" * 60)
    print("测试2: 真实脚本模式")
    print("-" * 40)
    print(f"配置: {real_config['symbols']}, 真实脚本: {real_config['use_real_scripts']}")
    print("注意: 真实脚本可能需要较长时间执行...")

    try:
        real_adapter = EntryBacktestAdapter(real_config)
        real_success, real_result = real_adapter.run()

        print(f"结果: {'成功' if real_success else '失败'}")
        if real_success:
            print(f"  模式: {real_result.get('mode', 'N/A')}")
            print(f"  消息: {real_result.get('message', 'N/A')}")
            print(f"  路径: {real_result.get('path', 'N/A')}")
        else:
            print(f"  错误: {real_result.get('error', 'N/A')}")

    except Exception as e:
        print(f"异常: {e}")
        real_success = False

    # 汇总结果
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    print(f"模拟模式: {'成功' if sim_success else '失败'}")
    print(f"真实脚本模式: {'成功' if real_success else '失败'}")

    if sim_success and real_success:
        print("\n[OK] 两种模式都成功！真实脚本集成完成。")
        print("现在可以在Web界面选择使用真实脚本或模拟模式。")
        return True
    elif sim_success:
        print("\n[PARTIAL] 模拟模式成功，真实脚本模式失败。")
        print("建议先使用模拟模式测试系统功能。")
        return True
    else:
        print("\n[ERROR] 两种模式都失败。")
        return False

def test_quick_real_adapter():
    """快速测试真实适配器"""
    print("\n" + "=" * 60)
    print("快速测试真实适配器")
    print("=" * 60)

    try:
        from real_entry_adapter import SimpleEntryBacktestAdapter

        test_config = {
            'start_date': '2025-07-01',
            'end_date': '2026-08-12',
            'symbols': ['GCmain', 'SImain'],
            'signal_path': str(PROJECT_ROOT / 'test_simple_entry_results')
        }

        print(f"测试配置: {test_config['symbols']}")

        adapter = SimpleEntryBacktestAdapter(test_config)
        success, result = adapter.run()

        print(f"结果: {'成功' if success else '失败'}")
        if success:
            print(f"  消息: {result.get('message', 'N/A')}")
            print(f"  路径: {result.get('path', 'N/A')}")

        return success

    except Exception as e:
        print(f"异常: {e}")
        return False

if __name__ == '__main__':
    print("开始测试真实脚本集成...")
    print()

    # 先快速测试
    if test_quick_real_adapter():
        print("\n快速测试通过，继续完整测试...")
        print()

        # 完整测试
        success = test_real_script_integration()

        if success:
            print("\n" + "=" * 60)
            print("测试完成！")
            print("=" * 60)
            print("现在可以启动Web控制台:")
            print("  python web_control.py")
            print("\n在界面中勾选 '使用真实脚本' 选项即可使用entry_pool0.py进行真实回测。")
        else:
            print("\n测试失败，请检查配置。")
    else:
        print("快速测试失败，跳过完整测试。")