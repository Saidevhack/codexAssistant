# ==============================================================================
# CodexAssistant - Automated Environment, Package, Codex CLI & AppData Setup
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
# ==============================================================================

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Ensure npm global bin is in current process PATH
$NpmDir = Join-Path $env:APPDATA "npm"
if (-not (Test-Path $NpmDir)) {
    New-Item -ItemType Directory -Path $NpmDir -Force | Out-Null
}
if ($env:PATH -notlike "*$NpmDir*") {
    $env:PATH = "$NpmDir;$env:PATH"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "     CodexAssistant Turnkey Environment & AppData Setup     " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Check Root .env
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Host "[+] Initialized .env from .env.example" -ForegroundColor Green
    } else {
        Write-Host "[!] Warning: Neither .env nor .env.example found." -ForegroundColor Yellow
    }
} else {
    Write-Host "[*] Found existing .env file." -ForegroundColor DarkGray
}

# 2. Check Host Python
Write-Host "`n[*] Detecting Python installation..." -ForegroundColor Cyan
$PythonCmd = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $PythonCmd) {
    $PythonCmd = (Get-Command py -ErrorAction SilentlyContinue)
}
if (-not $PythonCmd) {
    Write-Host "[ERROR] Python was not found in your system PATH!" -ForegroundColor Red
    Write-Host "Please install Python 3.10+ from https://www.python.org/ and check 'Add to PATH'." -ForegroundColor Yellow
    exit 1
}
$PyVersion = python --version 2>&1
Write-Host "[+] Using Host Python: $PyVersion ($($PythonCmd.Source))" -ForegroundColor Green

# 3. Check Node.js, npm, Codex CLI & WhatsApp Daemon
Write-Host "`n[*] Detecting Node.js & npm..." -ForegroundColor Cyan
$NodeCmd = (Get-Command node -ErrorAction SilentlyContinue)
$NpmCmd = (Get-Command npm -ErrorAction SilentlyContinue)

if ($NpmCmd) {
    $NodeVer = (node --version 2>&1)
    Write-Host "[+] Node.js runtime: $NodeVer" -ForegroundColor Green

    # Check / Auto-Install Official Codex CLI
    $CodexCmd = (Get-Command codex -ErrorAction SilentlyContinue)
    if (-not $CodexCmd) {
        Write-Host "[*] Official Codex CLI not found. Installing globally via npm (@openai/codex)..." -ForegroundColor Cyan
        & cmd.exe /c npm install -g @openai/codex
        $CodexCmd = (Get-Command codex -ErrorAction SilentlyContinue)
    }

    if ($CodexCmd) {
        $CodexVer = (codex --version 2>&1)
        Write-Host "[+] Official Codex CLI is ready: $CodexVer" -ForegroundColor Green
    } else {
        Write-Host "[!] Warning: Codex CLI installation pending. Run: npm install -g @openai/codex" -ForegroundColor Yellow
    }

    # Auto-Install WhatsApp Daemon Dependencies if missing
    $WhatsAppPkg = Join-Path $ScriptDir "codex\mcp\whatsapp_daemon\package.json"
    $WhatsAppModules = Join-Path $ScriptDir "codex\mcp\whatsapp_daemon\node_modules"
    if ((Test-Path $WhatsAppPkg) -and (-not (Test-Path $WhatsAppModules))) {
        Write-Host "[*] Installing WhatsApp Daemon dependencies (Baileys)..." -ForegroundColor Cyan
        $WhatsAppDaemonDir = Join-Path $ScriptDir "codex\mcp\whatsapp_daemon"
        Push-Location $WhatsAppDaemonDir
        try {
            & cmd.exe /c npm install --no-fund --no-audit --quiet
            Write-Host "[+] WhatsApp Daemon dependencies installed." -ForegroundColor Green
        } catch {
            Write-Host "[!] Warning: Failed to auto-install WhatsApp daemon dependencies: $_" -ForegroundColor Yellow
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[*] WhatsApp Daemon dependencies ready." -ForegroundColor DarkGray
    }
} else {
    Write-Host "[!] Warning: Node.js / npm not found in system PATH." -ForegroundColor Yellow
    Write-Host "    Node.js (v18+) is recommended for Codex CLI and WhatsApp integration." -ForegroundColor Yellow
    Write-Host "    Download installer from: https://nodejs.org/" -ForegroundColor Yellow
}

# 4. Create Virtual Environment (.venv) if missing
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $ScriptDir ".venv\Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "`n[*] Creating isolated virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    if (-not (Test-Path $VenvPython)) {
        Write-Host "[ERROR] Failed to create .venv virtual environment." -ForegroundColor Red
        exit 1
    }
    Write-Host "[+] Virtual environment created successfully." -ForegroundColor Green
} else {
    Write-Host "[*] Existing virtual environment found (.venv)." -ForegroundColor DarkGray
}

# 5. Install / Update Requirements
if (Test-Path "requirements.txt") {
    Write-Host "`n[*] Installing / updating packages from requirements.txt..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip --quiet
    & $VenvPip install -r requirements.txt --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Package installation encountered an error." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[+] All Python dependencies installed successfully!" -ForegroundColor Green
} else {
    Write-Host "[!] Warning: requirements.txt not found!" -ForegroundColor Yellow
}

# 6. Initialize AppData Storage (%APPDATA%\Assistant) - ZERO Conflict with Official ~/.codex
Write-Host "`n[*] Initializing isolated AppData runtime storage..." -ForegroundColor Cyan
$AppDataRoot = Join-Path $env:APPDATA "Assistant"
$SessionsDir = Join-Path $AppDataRoot "sessions"
$SkillsDir = Join-Path $AppDataRoot "skills"
$CustomToolsDir = Join-Path $AppDataRoot "custom_tools"
$WhatsAppAuthDir = Join-Path $AppDataRoot "whatsapp_auth"
$ConfigDest = Join-Path $AppDataRoot "config.toml"
$ConfigSource = Join-Path $ScriptDir "codex\config\codex_profile.toml"
$InstructionsSource = Join-Path $ScriptDir "codex\config\instructions.md"
$InstructionsDest = Join-Path $AppDataRoot "instructions.md"

if (-not (Test-Path $AppDataRoot))     { New-Item -ItemType Directory -Path $AppDataRoot -Force | Out-Null }
if (-not (Test-Path $SessionsDir))     { New-Item -ItemType Directory -Path $SessionsDir -Force | Out-Null }
if (-not (Test-Path $SkillsDir))       { New-Item -ItemType Directory -Path $SkillsDir -Force | Out-Null }
if (-not (Test-Path $CustomToolsDir)) { New-Item -ItemType Directory -Path $CustomToolsDir -Force | Out-Null }
if (-not (Test-Path $WhatsAppAuthDir)) { New-Item -ItemType Directory -Path $WhatsAppAuthDir -Force | Out-Null }

if (Test-Path $ConfigSource) {
    if ((-not (Test-Path $ConfigDest)) -or ((Get-Item $ConfigDest).Length -eq 0)) {
        Copy-Item $ConfigSource $ConfigDest -Force
        Write-Host "[+] Initialized isolated config.toml in $AppDataRoot" -ForegroundColor Green
    } else {
        Write-Host "[*] Preserved existing isolated config.toml in $AppDataRoot" -ForegroundColor DarkGray
    }
    # Enforce 65,536 context limits in isolated profile
    try {
        $cfgContent = Get-Content $ConfigDest -Raw
        $updated = $false
        if ($cfgContent -match "model_context_window\s*=\s*\d+") {
            $cfgContent = $cfgContent -replace "model_context_window\s*=\s*\d+", "model_context_window = 65536"
            $updated = $true
        } else {
            $cfgContent = "model_context_window = 65536`r`n" + $cfgContent
            $updated = $true
        }
        if ($cfgContent -match "model_auto_compact_token_limit\s*=\s*\d+") {
            $cfgContent = $cfgContent -replace "model_auto_compact_token_limit\s*=\s*\d+", "model_auto_compact_token_limit = 57671"
            $updated = $true
        } else {
            $cfgContent = "model_auto_compact_token_limit = 57671`r`n" + $cfgContent
            $updated = $true
        }
        if ($updated) {
            Set-Content -Path $ConfigDest -Value $cfgContent -Force
            Write-Host "[+] Enforced 65,536 token context window in $ConfigDest" -ForegroundColor Green
        }
    } catch {
        Write-Host "[!] Warning: Could not update context window in config.toml: $_" -ForegroundColor Yellow
    }
}

if (Test-Path $InstructionsSource) {
    Copy-Item $InstructionsSource $InstructionsDest -Force
    Write-Host "[+] Synced authoritative instructions.md into $AppDataRoot" -ForegroundColor Green
    $CodexInstructions = Join-Path $env:USERPROFILE ".codex\instructions.md"
    if (Test-Path (Join-Path $env:USERPROFILE ".codex")) {
        Copy-Item $InstructionsSource $CodexInstructions -Force
        Write-Host "[+] Synced authoritative instructions.md into ~/.codex" -ForegroundColor Green
    }
}

# Sync environment skills from ~/.codex/skills if available
$CodexSkillsSource = Join-Path $env:USERPROFILE ".codex\skills"
if (Test-Path $CodexSkillsSource) {
    Get-ChildItem -Path $CodexSkillsSource -Directory | ForEach-Object {
        $dest = Join-Path $SkillsDir $_.Name
        if (-not (Test-Path $dest)) {
            Copy-Item $_.FullName -Destination $dest -Recurse -Force
            Write-Host "[+] Synced skill $($_.Name) into $SkillsDir" -ForegroundColor Green
        }
    }
}

# Sync plugin cache from ~/.codex/plugins if available
$CodexPluginsSource = Join-Path $env:USERPROFILE ".codex\plugins"
$PluginsDest = Join-Path $AppDataRoot "plugins"
if (Test-Path $CodexPluginsSource) {
    if (-not (Test-Path $PluginsDest)) { New-Item -ItemType Directory -Path $PluginsDest -Force | Out-Null }
    Copy-Item "$CodexPluginsSource\*" -Destination $PluginsDest -Recurse -Force
    Write-Host "[+] Synced environment plugins into $PluginsDest" -ForegroundColor Green
}


# Sync modular MCP servers (subagent, gmail, web_search, whatsapp, telegram) into config.toml
if (Test-Path $VenvPython) {
    & $VenvPython -m codex.mcp sync
    Write-Host "[+] Synced modular MCP servers into $ConfigDest" -ForegroundColor Green
}

Write-Host "[+] Zero-Conflict Isolation Active:" -ForegroundColor Green
Write-Host "    • Official Codex Home : $env:USERPROFILE\.codex (Untouched - run normal 'codex' anytime)" -ForegroundColor DarkGray
Write-Host "    • Assistant AppData   : $AppDataRoot (Dedicated GPU proxy profile)" -ForegroundColor DarkGray
Write-Host "    • Sessions Directory  : $SessionsDir" -ForegroundColor DarkGray
Write-Host "    • Custom Tools Path   : $CustomToolsDir" -ForegroundColor DarkGray
Write-Host "    • Skills Directory    : $SkillsDir" -ForegroundColor DarkGray

# 7. Register Global CLI Commands (%APPDATA%\npm) & User PATH
Write-Host "`n[*] Registering global CLI commands into npm PATH..." -ForegroundColor Cyan

$CmdLauncher = @"
@echo off
setlocal
set "CALLER_DIR=%CD%"
set "ASSISTANT_ROOT=$ScriptDir"

if not exist "%ASSISTANT_ROOT%\start.bat" (
    echo [ERROR] CodexAssistant project not found at: %ASSISTANT_ROOT%
    exit /b 1
)

call "%ASSISTANT_ROOT%\start.bat" %*
"@

$Ps1Launcher = @"
param(
    [Parameter(ValueFromRemainingArguments = `$true)]
    [string[]]`$ScriptArgs
)

`$AssistantRoot = "$ScriptDir"
`$Launcher = Join-Path `$AssistantRoot "start.ps1"
if (-not (Test-Path `$Launcher)) {
    `$Launcher = Join-Path `$AssistantRoot "start.bat"
}

if (-not (Test-Path `$Launcher)) {
    Write-Error "CodexAssistant launcher not found at: `$Launcher"
    exit 1
}

`$env:CALLER_DIR = (Get-Location).Path
if (`$Launcher.EndsWith(".ps1")) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "`$Launcher" @ScriptArgs
} else {
    & cmd.exe /c "`$Launcher" @ScriptArgs
}
"@

try {
    Set-Content -Path (Join-Path $NpmDir "codex-assistant.cmd") -Value $CmdLauncher -Encoding ASCII -Force
    Set-Content -Path (Join-Path $NpmDir "codex-assistant.ps1") -Value $Ps1Launcher -Encoding UTF8 -Force
    Set-Content -Path (Join-Path $NpmDir "assistant.cmd") -Value $CmdLauncher -Encoding ASCII -Force
    Set-Content -Path (Join-Path $NpmDir "assistant.ps1") -Value $Ps1Launcher -Encoding UTF8 -Force

    # Ensure %APPDATA%\npm is permanently in User PATH
    $UserPath = [Environment]::GetEnvironmentVariable("Path", [EnvironmentVariableTarget]::User)
    if ($UserPath -notlike "*$NpmDir*") {
        [Environment]::SetEnvironmentVariable("Path", "$NpmDir;$UserPath", [EnvironmentVariableTarget]::User)
        Write-Host "[+] Added $NpmDir to User PATH environment variable." -ForegroundColor Green
    }

    Write-Host "[+] Registered global CLI commands:" -ForegroundColor Green
    Write-Host "    • 'codex-assistant' (run anywhere)" -ForegroundColor DarkGray
    Write-Host "    • 'assistant'       (run anywhere)" -ForegroundColor DarkGray
} catch {
    Write-Host "[!] Warning: Could not write global CLI commands to $NpmDir - $_" -ForegroundColor Yellow
}

# 8. Verification Check
Write-Host "`n[*] Running system verification check..." -ForegroundColor Cyan
$VerifyScript = @'
try:
    from kaggle.config.auth_config import load_accounts, verify_account
    from kaggle.config.model_config import ModelCatalog
    from codex.config.storage import get_appdata_dir, get_sessions_dir, get_skills_dir

    active, accounts = load_accounts()
    act_name = active.display_name if active else 'None'
    print(f'  • Active Kaggle Account : {act_name}')
    print(f'  • Accounts in Pool      : {len(accounts)}')

    ok, msg = verify_account()
    status = 'SUCCESS' if ok else 'WARNING'
    print(f'  • Kaggle API Status     : [{status}] {msg}')

    models = ModelCatalog.list_models()
    print(f'  • Qwen Models Registered: {len(models)} profiles')

    from codex.mcp.registry import get_registry
    registry = get_registry()
    servers = [s.id for s in registry.list_servers() if s.enabled]
    servers_str = ', '.join(servers)
    print(f'  • Modular MCP Servers   : {servers_str}')

    appdata = get_appdata_dir()
    print(f'  • AppData Storage Path  : {appdata} (Exists: {appdata.exists()})')
except Exception as e:
    print(f'  • Verification Error    : {e}')
'@

& $VenvPython -c $VerifyScript

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "       Setup Complete! Ready to run CodexAssistant.         " -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host "How to use:" -ForegroundColor Cyan
Write-Host "  • In this folder: double-click start.bat" -ForegroundColor Yellow
Write-Host "  • From ANY terminal: type 'assistant' or 'codex-assistant'" -ForegroundColor Yellow
Write-Host "  • Kaggle Control Hub: type 'assistant hub' or 'start.bat hub'" -ForegroundColor Yellow
Write-Host "  • Official Codex CLI: type 'codex' (uses ~/.codex independently)" -ForegroundColor Yellow
