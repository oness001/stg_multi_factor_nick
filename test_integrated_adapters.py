"""
测试集成后的适配器功能
"""
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_adapters():
    """测试适配器集成"""
    print("=" * 50)
    print("测试集成适配器")
    print("=" * 50)

    # 测试配置
    test_config = {
        'start_date': '2025-01-01',
        'end_date': '2026-08-01',
        'symbols': ['GCmain', 'SImain'],
        'n1': 2, 'n2': 2, 'n3': 2,
        'population_size': 1000,
        'n_generations': 500,
    }

    # 测试路径
    test_paths = {
        'filter_path': PROJECT_ROOT / 'test_results' / 'filter_results',
        'signal_path': PROJECT_ROOT / 'test_results' / 'signal_results',
        'optimization_path': PROJECT_ROOT / 'test_results' / 'optimization_results',
        'final_path': PROJECT_ROOT / 'test_results' / 'final_strategies'
    }

    # 创建测试结果目录
    for path in test_paths.values():
        path.mkdir(exist_ok=True, parents=True)

    print(f"测试配置: {test_config}")
    print(f"测试结果路径: {test_paths['filter_path'].parent}")
    print("-" * 50)

    # 测试各个适配器
    from script_adapters import (
        FilterBacktestAdapter,
        EntryBacktestAdapter,
        StrategyOptimizationAdapter,
        StrategyScreeningAdapter
    )

    results = {}

    # 步骤1
    print("\n[步骤1] 测试过滤因子回测...")
    try:
        step1_config = test_config.copy()
        step1_config['filter_path'] = str(test_paths['filter_path'])
        adapter1 = FilterBacktestAdapter(step1_config)
        success1, result1 = adapter1.run()
        results['step1'] = (success1, result1)
        print(f"结果: {'[OK] 成功' if success1 else '[ERROR] 失败'}")
        if success1:
            print(f"  处理品种: {result1.get('symbols_processed', 0)}")
            print(f"  结果路径: {result1.get('path', 'N/A')}")
    except Exception as e:
        print(f"[ERROR] 异常: {e}")
        results['step1'] = (False, {'error': str(e)})

    # 步骤2
    print("\n[步骤2] 测试入场因子回测...")
    try:
        step2_config = test_config.copy()
        step2_config['signal_path'] = str(test_paths['signal_path'])
        adapter2 = EntryBacktestAdapter(step2_config)
        success2, result2 = adapter2.run()
        results['step2'] = (success2, result2)
        print(f"结果: {'[OK] 成功' if success2 else '[ERROR] 失败'}")
        if success2:
            print(f"  处理品种: {result2.get('symbols_processed', 0)}")
            print(f"  结果路径: {result2.get('path', 'N/A')}")
    except Exception as e:
        print(f"[ERROR] 异常: {e}")
        results['step2'] = (False, {'error': str(e)})

    # 步骤3
    print("\n[步骤3] 测试策略优化...")
    try:
        step3_config = test_config.copy()
        step3_config['filter_path'] = str(test_paths['filter_path'])
        step3_config['signal_path'] = str(test_paths['signal_path'])
        step3_config['optimization_path'] = str(test_paths['optimization_path'])
        adapter3 = StrategyOptimizationAdapter(step3_config)
        success3, result3 = adapter3.run()
        results['step3'] = (success3, result3)
        print(f"结果: {'[OK] 成功' if success3 else '[ERROR] 失败'}")
        if success3:
            print(f"  找到策略: {result3.get('strategies_found', 0)}")
            print(f"  结果路径: {result3.get('path', 'N/A')}")
    except Exception as e:
        print(f"[ERROR] 异常: {e}")
        results['step3'] = (False, {'error': str(e)})

    # 步骤4
    print("\n[步骤4] 测试策略筛选...")
    try:
        step4_config = test_config.copy()
        step4_config['optimization_path'] = str(test_paths['optimization_path'])
        step4_config['final_path'] = str(test_paths['final_path'])
        adapter4 = StrategyScreeningAdapter(step4_config)
        success4, result4 = adapter4.run()
        results['step4'] = (success4, result4)
        print(f"结果: {'[OK] 成功' if success4 else '[ERROR] 失败'}")
        if success4:
            print(f"  最终策略: {result4.get('final_strategies', 0)}")
            print(f"  结果路径: {result4.get('path', 'N/A')}")
    except Exception as e:
        print(f"[ERROR] 异常: {e}")
        results['step4'] = (False, {'error': str(e)})

    # 汇总结果
    print("\n" + "=" * 50)
    print("测试汇总")
    print("=" * 50)

    success_count = sum(1 for success, _ in results.values() if success)
    total_count = len(results)

    print(f"总体结果: {success_count}/{total_count} 步骤成功")

    for step_name, (success, result) in results.items():
        status = "[OK] 成功" if success else "[ERROR] 失败"
        message = result.get('message', 'N/A') if success else result.get('error', 'N/A')
        print(f"  {step_name}: {status} - {message}")

    print(f"\n结果文件保存在: {test_paths['filter_path'].parent}")

    return success_count == total_count

if __name__ == '__main__':
    success = test_adapters()

    if success:
        print("\n[OK] 所有适配器测试通过！Web控制台已完全集成。")
        print("现在可以启动Web控制台:")
        print("  python web_control.py")
    else:
        print("\n[ERROR] 部分适配器测试失败，请检查配置。")