"""
检查并安装依赖的脚本
"""
import subprocess
import sys

def check_and_install_flask():
    """检查并安装Flask"""
    try:
        import flask
        print("[OK] Flask 已安装")
        return True
    except ImportError:
        print("[正在安装] 正在安装 Flask...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
            print("[OK] Flask 安装成功")
            return True
        except subprocess.CalledProcessError:
            print("[错误] Flask 安装失败，请手动安装: pip install flask")
            return False

if __name__ == '__main__':
    print("检查Web控制台依赖...")
    print("-" * 40)

    if check_and_install_flask():
        print("-" * 40)
        print("所有依赖检查完成！")
        print("现在可以启动Web控制台:")
        print("   python web_control.py")
    else:
        print("-" * 40)
        print("依赖检查失败，请手动安装缺失的依赖")