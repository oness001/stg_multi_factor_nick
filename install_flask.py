"""
在虚拟环境中安装Flask
"""
import subprocess
import sys
import os

def install_flask():
    """安装Flask到当前Python环境"""
    print("正在安装Flask...")

    try:
        # 使用当前Python环境的pip安装Flask
        subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
        print("Flask安装成功！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Flask安装失败: {e}")
        print("\n请手动安装Flask:")
        print("1. 打开命令提示符")
        print("2. 激活虚拟环境: D:\\nick01\\.venv\\Scripts\\activate")
        print("3. 安装Flask: pip install flask")
        return False

if __name__ == '__main__':
    print(f"当前Python环境: {sys.executable}")
    print(f"当前Python版本: {sys.version}")
    print("-" * 40)

    if install_flask():
        print("-" * 40)
        print("安装完成！现在可以启动Web控制台:")
        print("python web_control.py")
    else:
        print("-" * 40)
        print("请按照上述说明手动安装Flask")