import subprocess
import json

ps_cmd = 'Get-Process | Where-Object MainWindowTitle | Select-Object -Property @{N="app";E={$_.ProcessName}}, @{N="id";E={$_.Id}}, @{N="title";E={$_.MainWindowTitle}} | ConvertTo-Json -Compress'
cmd = ['powershell', '-NoProfile', '-Command', ps_cmd]
out = subprocess.check_output(cmd, text=True, encoding='utf-8').strip()
print('Raw output:\n', out)
if out:
    data = json.loads(out)
    if isinstance(data, dict):
        data = [data]
    print(f'Parsed {len(data)} windows:')
    for item in data[:5]:
        print(' ', item)
