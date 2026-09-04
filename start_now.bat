@echo off
echo ==================================================
echo    量化策略优化Web控制台 - 快速启动
echo ==================================================
echo.
echo [1] 检查系统状态...
python test_web_control.py
echo.
echo [2] 检查集成状态...
python test_integrated_adapters.py
echo.
echo [3] 启动Web控制台服务...
echo.
echo 服务地址: http://localhost:5000
echo 按 Ctrl+C 停止服务
echo ==================================================
echo.
python web_control.py

pause