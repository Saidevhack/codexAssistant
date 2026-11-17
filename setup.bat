@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
set SETUP_EXIT=%ERRORLEVEL%
if %SETUP_EXIT% neq 0 (
    echo.
    echo [ERROR] Setup exited with status code %SETUP_EXIT%
    if not defined ASSISTANT_NO_PAUSE (
        echo %CMDCMDLINE% | findstr /i /c:"/c \"\"" >nul
        if not errorlevel 1 pause
    )
    exit /b %SETUP_EXIT%
)

rem If double-clicked from Windows Explorer, pause so output remains visible
if not defined ASSISTANT_NO_PAUSE (
    echo %CMDCMDLINE% | findstr /i /c:"/c \"\"" >nul
    if not errorlevel 1 (
        echo.
        echo Press any key to continue . . .
        pause >nul
    )
)
endlocal
