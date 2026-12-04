import ctypes
import ctypes.wintypes
import json
import sys

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

input_desk = user32.OpenInputDesktop(0, False, 0x01FF)
if not input_desk:
    print(json.dumps([]))
    sys.exit(0)

WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
windows = []

def enum_proc(hwnd, lparam):
    if not user32.IsWindowVisible(hwnd):
        return True
    length = user32.GetWindowTextLengthW(hwnd)
    if length > 0:
        buff = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buff, length + 1)
        title = buff.value
        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        
        # Get process name
        h_proc = kernel32.OpenProcess(0x1000, False, pid)
        app_name = "Unknown"
        if h_proc:
            mod_buff = ctypes.create_unicode_buffer(260)
            size = ctypes.wintypes.DWORD(260)
            kernel32.QueryFullProcessImageNameW(h_proc, 0, mod_buff, ctypes.byref(size))
            kernel32.CloseHandle(h_proc)
            full_path = mod_buff.value
            if full_path:
                app_name = full_path.split("\\")[-1].replace(".exe", "")

        windows.append({
            "id": hwnd,
            "app": app_name,
            "title": title
        })
    return True

user32.EnumDesktopWindows(input_desk, WNDENUMPROC(enum_proc), 0)
user32.CloseDesktop(input_desk)

print(json.dumps(windows))
