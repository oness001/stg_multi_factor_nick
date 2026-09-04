"""
测试增强的日志输出和配置参数
"""
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_enhanced_logging_and_config():
    """测试增强的日志输出和配置参数"""
    print("=" * 70)
    print("测试增强的日志输出和配置参数")
    print("=" * 70)

    from script_adapters import (
        FilterBacktestAdapter,
        EntryBacktestAdapter,
        StrategyOptimizationAdapter,
        StrategyScreeningAdapter
    )

    # 完整的测试配置（包含所有新增参数）
    full_config = {
        # 时间配置
        'start_date': '2025-07-01',
        'end_date': '2026-08-12',
        'buffer_days': 20,

        # 品种配置
        'symbols': ['GCmain', 'SImain'],

        # 频率配置
        'frequency': '15min',

        # 策略参数
        'n1': 2,
        'n2': 2,
        'n3': 2,

        # 优化参数
        'population_size': 1000,
        'n_generations': 500,

        # 滚动窗口配置
        'window_mode': 'rolling',
        'roll_months': 4,
        'step_months': 1,

        # 其他配置
        'resample_rule': '1MS',
        'use_real_scripts': False,
    }

    # 测试结果路径
    test_paths = {
        'filter_path': PROJECT_ROOT / 'test_enhanced_results' / 'filter_results',
        'signal_path': PROJECT_ROOT / 'test_enhanced_results' / 'signal_results',
        'optimization_path': PROJECT_ROOT / 'test_enhanced_results' / 'optimization_results',
        'final_path': PROJECT_ROOT / 'test_enhanced_results' / 'final_strategies'
    }

    # 创建测试目录
    for path in test_paths.values():
        path.mkdir(exist_ok=True, parents=True)

    print(f"[测试配置] 时间范围: {full_config['start_date']} 到 {full_config['end_date']}")
    print(f"[测试配置] K线频率: {full_config['frequency']}")
    print(f"[测试配置] 品种: {', '.join(full_config['symbols'])}")
    print(f"[测试配置] 策略参数: N1={full_config['n1']}, N2={full_config['n2']}, N3={full_config['n3']}")
    print(f"[测试配置] 优化参数: 种群={full_config['population_size']}, 代数={full_config['n_generations']}")
    print(f"[测试配置] 窗口模式: {full_config['window_mode']}, 滚动月数={full_config['roll_months']}")
    print("-" * 70)

    results = {}

    # 测试步骤1
    print("\n>>> 测试步骤1：过滤因子回测")
    try:
        step1_config = full_config.copy()
        step1_config['filter_path'] = str(test_paths['filter_path'])

        adapter1 = FilterBacktestAdapter(step1_config)
        success1, result1 = adapter1.run()
        results['step1'] = (success1, result1)

        print(f"[步骤1结果] {'成功' if success1 else '失败'}")
        if success1:
            print(f"  处理品种: {result1.get('symbols_processed', 0)}")
            print(f"  生成记录: {result1.get('records_generated', 0)}")

    except Exception as e:
        print(f"[步骤1异常] {e}")
        results['step1'] = (False, {'error': str(e)})

    # 测试步骤2
    print("\n>>> 测试步骤2：入场因子回测")
    try:
        step2_config = full_config.copy()
        step2_config['signal_path'] = str(test_paths['signal_path'])

        adapter2 = EntryBacktestAdapter(step2_config)
        success2, result2 = adapter2.run()
        results['step2'] = (success2, result2)

        print(f"[步骤2结果] {'成功' if success2 else '失败'}")
        if success2:
            print(f"  执行模式: {result2.get('mode', 'N/A')}")
            print(f"  处理品种: {result2.get('symbols_processed', 0)}")

    except Exception as e:
        print(f"[步骤2异常] {e}")
        results['step2'] = (False, {'error': str(e)})

    # 测试步骤3
    print("\n>>> 测试步骤3：策略优化")
    try:
        step3_config = full_config.copy()
        step3_config['filter_path'] = str(test_paths['filter_path'])
        step3_config['signal_path'] = str(test_paths['signal_path'])
        step3_config['optimization_path'] = str(test_paths['optimization_path'])

        adapter3 = StrategyOptimizationAdapter(step3_config)
        success3, result3 = adapter3.run()
        results['step3'] = (success3, result3)

        print(f"[步骤3结果] {'成功' if success3 else '失败'}")
        if success3:
            print(f"  找到策略: {result3.get('strategies_found', 0)}")

    except Exception as e:
        print(f"[步骤3异常] {e}")
        results['step3'] = (False, {'error': str(e)})

    # 测试步骤4
    print("\n>>> 测试步骤4：策略筛选")
    try:
        step4_config = full_config.copy()
        step4_config['optimization_path'] = str(test_paths['optimization_path'])
        step4_config['final_path'] = str(test_paths['final_path'])

        adapter4 = StrategyScreeningAdapter(step4_config)
        success4, result4 = adapter4.run()
        results['step4'] = (success4, result4)

        print(f"[步骤4结果] {'成功' if success4 else '失败'}")
        if success4:
            print(f"  最终策略: {result4.get('final_strategies', 0)}")

    except Exception as e:
        print(f"[步骤4异常] {e}")
        results['step4'] = (False, {'error': str(e)})

    # 汇总结果
    print("\n" + "=" * 70)
    print("测试汇总")
    print("=" * 70)

    success_count = sum(1 for success, _ in results.values() if success)
    total_count = len(results)

    print(f"总体结果: {success_count}/{total_count} 步骤成功")

    for step_name, (success, result) in results.items():
        status = "[成功]" if success else "[失败]"
        message = result.get('message', 'N/A') if success else result.get('error', 'N/A')
        print(f"  {step_name}: {status} - {message}")

    print(f"\n结果文件保存在: {test_paths['filter_path'].parent}")

    # 检查生成的文件
    print("\n生成的文件:")
    for path_name, path_obj in test_paths.items():
        if path_obj.exists():
            files = list(path_obj.glob('*'))
            print(f"  {path_name}: {len(files)} 个文件")
            for file in files:
                print(f"    - {file.name}")
        else:
            print(f"  {path_name}: 目录不存在")

    return success_count == total_count

if __name__ == '__main__':
    success = test_enhanced_logging_and_config()

    if success:
        print("\n[成功] 所有增强功能测试通过！")
        print("[日志输出] [OK] 详细的执行日志已添加")
        print("[配置参数] [OK] 所有配置参数已完善")
        print("\n现在可以启动Web控制台:")
        print("  python web_control.py")
        print("\n新功能:")
        print("  - 详细的步骤执行日志")
        print("  - 完整的参数配置支持")
        print("  - K线频率选择")
        print("  - 滚动窗口配置")
        print("  - 缓冲天数设置")
    else:
        print("\n[失败] 部分功能测试失败，请检查配置。")