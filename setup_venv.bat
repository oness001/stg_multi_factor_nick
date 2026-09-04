@echo off
echo ====================================
echo Flask虚拟环境安装脚本
echo ====================================
echo.

echo 检测到您正在使用虚拟环境: D:\nick01\.venv
echo.
echo 正在为虚拟环境安装Flask...
echo.

D:\nick01\.venv\Scripts\pip.exe install flask

echo.
echo ====================================
echo 安装完成！
echo ====================================
echo.
echo 现在可以启动Web控制台了:
echo D:\nick01\.venv\Scripts\python.exe D:\nick01\stg_multi_factor_nick\web_control.py
echo.
pause