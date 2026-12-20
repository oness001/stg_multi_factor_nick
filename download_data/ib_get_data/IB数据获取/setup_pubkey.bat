@echo off
chcp 65001 >nul 2>&1
setlocal

set "SSH=C:\Windows\System32\OpenSSH\ssh.exe"
set "KEY=%USERPROFILE%\.ssh\id_ed25519"
set "RUSER=administrator"
set "HOST=47.239.47.67"
set "AK=C:\ProgramData\ssh\administrators_authorized_keys"

if not exist "%KEY%.pub" (
    echo [ERROR] %KEY%.pub not found!
    pause
    exit /b 1
)

echo ==================================================
echo  Installing public key to %RUSER%@%HOST%
echo  Password required ONE last time.
echo ==================================================

type "%KEY%.pub" | "%SSH%" -o StrictHostKeyChecking=accept-new %RUSER%@%HOST% "more >> %AK% & icacls %AK% /inheritance:r /grant SYSTEM:F /grant Administrators:F"

if errorlevel 1 (
    echo [ERROR] Public key install failed!
    pause
    exit /b 1
)

echo.
echo Verifying key-based login ...
"%SSH%" -o BatchMode=yes -o PasswordAuthentication=no %RUSER%@%HOST% "echo KEYLOGIN-OK"

if errorlevel 1 (
    echo [ERROR] Key login verification failed!
    pause
    exit /b 1
)

echo.
echo SUCCESS! Key-based login works. This window can be closed
echo and setup_pubkey.bat can be deleted.
pause
