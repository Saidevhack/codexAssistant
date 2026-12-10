<#
.SYNOPSIS
    CodexAssistant Turnkey PowerShell Launcher
.DESCRIPTION
    Launches CodexAssistant in-process proxy + Codex CLI session,
    the Kaggle Control Hub, or MCP Server Manager with automatic self-healing.
.EXAMPLE
    .\start.ps1
    .\start.ps1 desktop
    .\start.ps1 hub
    .\start.ps1 mcp status
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Command,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CallerDir = (Get-Location).Path
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"

# 1. Self-Healing: Auto-bootstrap if environment is not initialized
if (-not (Test-Path $VenvPython)) {
    Write-Host "[*] CodexAssistant environment not detected." -ForegroundColor Cyan
    Write-Host "[*] Running automated turnkey setup..." -ForegroundColor Cyan
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ScriptDir "setup.ps1")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Automated setup failed. Please review output above."
        exit $LASTEXITCODE
    }
}

$env:PYTHONPATH = "$ScriptDir;$($env:PYTHONPATH)"
$env:CALLER_DIR = $CallerDir
$env:ASSISTANT_WORKSPACE = $CallerDir

# 2. Dispatch commands
if ($Command -in @("hub", "--hub", "kaggle")) {
    Set-Location $ScriptDir
    & $VenvPython -m kaggle.cli @RemainingArgs
} elseif ($Command -in @("mcp", "--mcp")) {
    Set-Location $ScriptDir
    & $VenvPython -m codex.mcp @RemainingArgs
} elseif ($Command -in @("desktop", "--desktop", "app")) {
    Set-Location $ScriptDir
    & $VenvPython -m codex.universal_proxy desktop @RemainingArgs
} else {
    $AllArgs = @()
    if ($Command) { $AllArgs += $Command }
    if ($RemainingArgs) { $AllArgs += $RemainingArgs }
    & $VenvPython -m codex.runner "$CallerDir" @AllArgs
}

exit $LASTEXITCODE
