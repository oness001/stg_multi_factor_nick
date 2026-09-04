"""
测试Web控制台的基本功能
"""
import sys
import os
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_imports():
    """测试基本导入"""
    print("测试导入模块...")
    try:
        from flask import Flask
        print("[OK] Flask 导入成功")
        return True
    except ImportError as e:
        print(f"[错误] Flask 导入失败: {e}")
        return False

def test_web_control_import():
    """测试web_control模块导入"""
    print("测试web_control模块...")
    try:
        import web_control
        print("[OK] web_control 模块导入成功")
        print(f"项目路径: {web_control.PROJECT_ROOT}")
        print(f"可用品种数量: {len(web_control.AVAILABLE_SYMBOLS)}")
        return True
    except Exception as e:
        print(f"[错误] web_control 导入失败: {e}")
        return False

def test_templates():
    """测试模板文件"""
    print("测试模板文件...")
    template_path = PROJECT_ROOT / 'templates' / 'index.html'
    if template_path.exists():
        print(f"[OK] 模板文件存在: {template_path}")
        return True
    else:
        print(f"[错误] 模板文件不存在: {template_path}")
        return False

def test_results_directory():
    """测试结果目录"""
    print("测试结果目录...")
    results_dir = PROJECT_ROOT / 'results'
    if not results_dir.exists():
        results_dir.mkdir(exist_ok=True)
        print(f"[创建] 创建结果目录: {results_dir}")
    else:
        print(f"[OK] 结果目录存在: {results_dir}")
    return True

if __name__ == '__main__':
    print("=" * 50)
    print("Web控制台功能测试")
    print("=" * 50)

    tests = [
        test_imports,
        test_web_control_import,
        test_templates,
        test_results_directory
    ]

    results = []
    for test in tests:
        print("-" * 30)
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"[错误] 测试异常: {e}")
            results.append(False)

    print("=" * 50)
    print(f"测试结果: {sum(results)}/{len(results)} 通过")

    if all(results):
        print("[OK] 所有测试通过，Web控制台可以启动！")
        print("启动命令: python web_control.py")
    else:
        print("[错误] 部分测试失败，请检查配置")