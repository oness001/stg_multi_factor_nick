@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

set "LOCAL_PORT=7496"
set "USER=administrator"
set "HOST=47.239.47.67"
set "SSH_PORT=22"
set "REMOTE_HOST=127.0.0.1"
set "REMOTE_PORT=7496"
set "SSH_PATH=C:\Windows\System32\OpenSSH"
set "KEY=%USERPROFILE%\.ssh\id_ed25519"
set "PUBKEY=%KEY%.pub"

if not exist "%SSH_PATH%\ssh.exe" (
    echo [%date% %time%] ERROR: ssh.exe not found at %SSH_PATH%
    exit /b 1
)

rem ===== 1) 生成密钥 =====
if not exist "%KEY%" (
    echo [%date% %time%] SSH key not found, generating...
    if not exist "%USERPROFILE%\.ssh" mkdir "%USERPROFILE%\.ssh"
    "%SSH_PATH%\ssh-keygen.exe" -t ed25519 -f "%KEY%" -N ""
    if not exist "%KEY%" (
        echo [%date% %time%] ERROR: key generation failed!
        exit /b 1
    )
    echo [%date% %time%] Key generated.
)

rem ===== 2) 端口可达性检查 =====
echo [%date% %time%] Checking TCP %HOST%:%SSH_PORT% ...
powershell -NoProfile -Command "if (-not (Test-NetConnection -ComputerName '%HOST%' -Port %SSH_PORT% -InformationLevel Quiet -WarningAction SilentlyContinue)) { exit 1 }" >nul 2>&1
if errorlevel 1 (
    echo.
    echo ============================================================
    echo  ERROR: cannot reach %HOST%:%SSH_PORT%
    echo  Please check:
    echo    1. VPN / jump host is connected
    echo    2. server firewall allows your IP
    echo    3. local network does not block outbound 22
    echo  Manual test: ssh -p %SSH_PORT% %USER%@%HOST%
    echo ============================================================
    echo.
    pause
    exit /b 1
)
echo [%date% %time%] TCP reachable.

rem ===== 3) 测试密钥登录 =====
echo [%date% %time%] Testing key-based login...
"%SSH_PATH%\ssh.exe" -i "%KEY%" -p %SSH_PORT% ^
    -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 ^
    %USER%@%HOST% "echo OK" >nul 2>&1

if not errorlevel 1 goto KEY_OK

rem ===== 4) 交互输入密码安装公钥（密码由 ssh 提示，不在 bat 里 echo） =====
echo.
echo ============================================================
echo  Server has no public key yet. Please type the password
echo  when ssh prompts you below. (only once)
echo ============================================================
echo.

set "PUBKEY_CONTENT="
for /f "usebackq delims=" %%A in ("%PUBKEY%") do set "PUBKEY_CONTENT=%%A"

echo [%date% %time%] Installing public key (type password when prompted) ...
"%SSH_PATH%\ssh.exe" -p %SSH_PORT% -o StrictHostKeyChecking=no ^
    %USER%@%HOST% ^
    "mkdir -p ~/.ssh && echo '!PUBKEY_CONTENT!' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"

rem ===== 5) 再次测试密钥登录 =====
echo.
echo [%date% %time%] Re-testing key-based login...
"%SSH_PATH%\ssh.exe" -i "%KEY%" -p %SSH_PORT% ^
    -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10 ^
    %USER%@%HOST% "echo OK" >nul 2>&1

if errorlevel 1 (
    echo [%date% %time%] ERROR: key login still fails.
    echo   - wrong password?
    echo   - server PasswordAuthentication disabled?
    echo   - authorized_keys permission?
    pause
    exit /b 1
)

:KEY_OK
echo [%date% %time%] Key login OK.

rem ===== 6) 释放本地端口 =====
echo [%date% %time%] Checking port %LOCAL_PORT% ...
taskkill /IM ssh.exe /F >nul 2>&1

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
    exit /b 1
)
echo [%date% %time%] Port %LOCAL_PORT% is free.

rem ===== 7) 隧道循环 =====
set RETRY=0
:RESTART_TUNNEL
echo [%date% %time%] Starting SSH tunnel ...
"%SSH_PATH%\ssh.exe" -i "%KEY%" -p %SSH_PORT% ^
    -o BatchMode=yes -o StrictHostKeyChecking=no ^
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 ^
    -o ServerAliveCountMax=3 -o ConnectTimeout=10 ^
    -N -L %LOCAL_PORT%:%REMOTE_HOST%:%REMOTE_PORT% %USER%@%HOST%

set /a RETRY+=1
echo [%date% %time%] Tunnel exited (retry !RETRY!). Restart in 5s ...
ping -n 6 127.0.0.1 >nul
goto RESTART_TUNNEL