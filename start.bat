@echo off
setlocal
if not defined CALLER_DIR set "CALLER_DIR=%CD%"
set "ASSISTANT_ROOT=%~dp0"
if "%ASSISTANT_ROOT:~-1%"=="\" set "ASSISTANT_ROOT=%ASSISTANT_ROOT:~0,-1%"
set "PYTHONPATH=%ASSISTANT_ROOT%;%PYTHONPATH%"

rem -----------------------------------------------------------------------------
rem Self-Healing Turnkey Check: Auto-bootstrap if environment is not initialized
rem -----------------------------------------------------------------------------
if not exist "%ASSISTANT_ROOT%\.venv\Scripts\python.exe" (
    echo [*] CodexAssistant environment not detected.
    echo [*] Running automated turnkey setup...
    call "%ASSISTANT_ROOT%\setup.bat"
    if errorlevel 1 (
        echo [ERROR] Automated setup failed. Please review the output above.
        pause
        exit /b 1
    )
)

if "%1"=="hub" goto :hub
if "%1"=="--hub" goto :hub
if "%1"=="kaggle" goto :hub
if "%1"=="mcp" goto :mcp
if "%1"=="--mcp" goto :mcp
if "%1"=="desktop" goto :desktop
if "%1"=="--desktop" goto :desktop
if "%1"=="app" goto :desktop

"%ASSISTANT_ROOT%\.venv\Scripts\python.exe" -m codex.runner "%CALLER_DIR%" %*
set RUNNER_EXIT=%ERRORLEVEL%
if %RUNNER_EXIT% neq 0 (
    echo %CMDCMDLINE% | findstr /i /c:"/c" >nul
    if not errorlevel 1 pause
)
goto :done

:hub
shift
cd /d "%ASSISTANT_ROOT%"
"%ASSISTANT_ROOT%\.venv\Scripts\python.exe" -m kaggle.cli %*
goto :done

:mcp
shift
cd /d "%ASSISTANT_ROOT%"
"%ASSISTANT_ROOT%\.venv\Scripts\python.exe" -m codex.mcp %1 %2 %3 %4 %5 %6 %7 %8 %9
goto :done

:desktop
shift
cd /d "%ASSISTANT_ROOT%"
"%ASSISTANT_ROOT%\.venv\Scripts\python.exe" -m codex.universal_proxy desktop %1 %2 %3 %4 %5 %6 %7 %8 %9
goto :done

:done
endlocal
