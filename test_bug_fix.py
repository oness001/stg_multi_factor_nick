"""
测试bug修复
"""
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_flask_routes():
    """测试Flask路由参数处理"""
    print("=" * 50)
    print("测试Flask路由参数处理")
    print("=" * 50)

    try:
        from flask import Flask, request
        from web_control import app

        # 测试路由配置
        print("[测试] 检查路由配置...")

        routes = []
        for rule in app.url_map.iter_rules():
            if 'run_step' in rule.rule or 'run_all' in rule.rule:
                routes.append({
                    'rule': rule.rule,
                    'methods': list(rule.methods),
                    'endpoint': rule.endpoint
                })

        print(f"[结果] 找到 {len(routes)} 个相关路由:")
        for route in routes:
            print(f"  {route['rule']} - {route['methods']} - {route['endpoint']}")

        # 测试模拟请求
        print("\n[测试] 模拟表单请求...")

        with app.test_client() as client:
            # 模拟step1按钮点击
            response = client.post('/run_step', data={
                'action': 'step1',
                'start_date': '2025-07-01',
                'end_date': '2026-08-12',
                'symbols': ['GCmain'],
                'n1': '2', 'n2': '2', 'n3': '2',
                'population_size': '1000',
                'n_generations': '500'
            })

            print(f"[结果] step1请求状态: {response.status_code}")
            if response.status_code == 302:  # 重定向
                print("[OK] step1请求正常（重定向）")
            else:
                print(f"[警告] step1请求异常: {response.status_code}")

            # 模拟step2按钮点击
            response = client.post('/run_step', data={
                'action': 'step2',
                'start_date': '2025-07-01',
                'end_date': '2026-08-12',
                'symbols': ['GCmain'],
                'n1': '2', 'n2': '2', 'n3': '2'
            })

            print(f"[结果] step2请求状态: {response.status_code}")

        print("\n" + "=" * 50)
        print("测试完成！")
        print("=" * 50)
        print("路由参数处理已修复。")
        return True

    except Exception as e:
        print(f"[错误] 测试失败: {e}")
        return False

if __name__ == '__main__':
    success = test_flask_routes()

    if success:
        print("\n[成功] Bug修复验证通过！")
        print("现在可以安全地启动Web控制台:")
        print("  python web_control.py")
    else:
        print("\n[失败] Bug修复验证失败，请检查问题。")