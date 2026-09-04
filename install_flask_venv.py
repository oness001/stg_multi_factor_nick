"""
为虚拟环境安装Flask
"""
import subprocess
import sys
import os
from pathlib import Path

def find_venv_python():
    """查找虚拟环境的Python"""
    possible_paths = [
        Path("D:/nick01/.venv/Scripts/python.exe"),
        Path("../.venv/Scripts/python.exe"),
        Path(".venv/Scripts/python.exe")
    ]

    for path in possible_paths:
        if path.exists():
            return str(path)

    return None

def install_flask_in_venv():
    """在虚拟环境中安装Flask"""
    venv_python = find_venv_python()

    if not venv_python:
        print("未找到虚拟环境，将在当前环境安装")
        venv_python = sys.executable

    print(f"目标Python环境: {venv_python}")
    print("正在安装Flask...")
    print("-" * 40)

    try:
        # 使用虚拟环境的pip安装Flask
        result = subprocess.run(
            [venv_python, "-m", "pip", "install", "flask"],
            capture_output=True,
            text=True
        )

        print(result.stdout)

        if result.returncode == 0:
            print("-" * 40)
            print("Flask安装成功！")
            print(f"使用命令启动: {venv_python} web_control.py")
            return True
        else:
            print("-" * 40)
            print("安装失败:")
            print(result.stderr)
            return False

    except Exception as e:
        print(f"安装过程中出现错误: {e}")
        return False

if __name__ == '__main__':
    print("Flask虚拟环境安装工具")
    print("=" * 40)

    success = install_flask_in_venv()

    if success:
        print("=" * 40)
        print("安装完成！现在可以测试:")
        print("python test_web_control.py")
    else:
        print("=" * 40)
        print("安装失败，请手动安装:")
        print("1. 激活虚拟环境")
        print("2. 运行: pip install flask")