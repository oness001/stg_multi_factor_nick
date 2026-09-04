"""
启动Web控制台的简单脚本
"""
import sys
import subprocess
from pathlib import Path

def start_web_control():
    """启动Web控制台"""
    project_root = Path(__file__).parent

    print("=" * 50)
    print("🚀 量化策略优化Web控制台")
    print("=" * 50)
    print(f"项目路径: {project_root}")
    print("正在启动服务器...")
    print("访问地址: http://localhost:5000")
    print("按 Ctrl+C 停止服务器")
    print("=" * 50)

    try:
        # 启动Flask应用
        subprocess.run([sys.executable, str(project_root / 'web_control.py')])
    except KeyboardInterrupt:
        print("\n服务器已停止")

if __name__ == '__main__':
    start_web_control()