@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

set "LOCAL_PORT=7496"
set "USER=administrator"
set "HOST=47.239.47.67"
set "REMOTE_HOST=127.0.0.1"
set "REMOTE_PORT=7496"
set "SSH=C:\Windows\System32\OpenSSH\ssh.exe"
set "KEY=%USERPROFILE%\.ssh\id_ed25519"

echo [%date% %time%] Checking port %LOCAL_PORT%...

:: 简单粗暴：先杀所有ssh，再检查端口
taskkill /IM ssh.exe /F >nul 2>&1
echo [%date% %time%] Killed all ssh processes.

:: 等待端口释放（ping 替代 timeout，兼容任何启动方式）
set COUNT=0
:WAIT_PORT
netstat -aon | find ":%LOCAL_PORT% " >nul 2>&1
if not errorlevel 1 (
    set /a COUNT+=1
    if !COUNT! lss 10 (
        ping -n 2 127.0.0.1 >nul
        goto WAIT_PORT
    )
    echo [%date% %time%] Port %LOCAL_PORT% still busy after 10s!
    pause
    exit /b 1
)

echo [%date% %time%] Port %LOCAL_PORT% is free, starting tunnel...

:RESTART_TUNNEL
echo [%date% %time%] Starting SSH tunnel...
"%SSH%" -i "%KEY%" ^
 -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -o BatchMode=yes ^
 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ^
 -N -L %LOCAL_PORT%:%REMOTE_HOST%:%REMOTE_PORT% %USER%@%HOST%

echo [%date% %time%] SSH tunnel exited. Restarting in 5 seconds...
ping -n 6 127.0.0.1 >nul
goto RESTART_TUNNEL
