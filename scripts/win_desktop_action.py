import base64
import ctypes
import ctypes.wintypes
import io
import json
import os
import subprocess
import sys
import time
from PIL import Image

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
gdi32 = ctypes.windll.gdi32

def get_input_desktop():
    return user32.OpenInputDesktop(0, False, 0x01FF)

def list_windows():
    desk = get_input_desktop()
    if not desk:
        return []
    windows = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def enum_proc(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        buff = ctypes.create_unicode_buffer(length + 1)
        if length > 0:
            user32.GetWindowTextW(hwnd, buff, length + 1)
        title = buff.value

        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        h_proc = kernel32.OpenProcess(0x1000, False, pid)
        app_name = "unknown"
        if h_proc:
            mod_buff = ctypes.create_unicode_buffer(260)
            size = ctypes.wintypes.DWORD(260)
            kernel32.QueryFullProcessImageNameW(h_proc, 0, mod_buff, ctypes.byref(size))
            kernel32.CloseHandle(h_proc)
            full_path = mod_buff.value
            if full_path:
                app_name = full_path.replace("/", "\\").split("\\")[-1].lower().replace(".exe", "")

        # Skip invisible explorer helper windows
        if app_name == "explorer" and not title:
            return True
        if not title and app_name in ["unknown", "textinputhost"]:
            return True

        windows.append({"id": hwnd, "app": app_name, "title": title})
        return True

    user32.EnumDesktopWindows(desk, WNDENUMPROC(enum_proc), 0)
    user32.CloseDesktop(desk)
    return windows

def activate_window(hwnd):
    user32.AllowSetForegroundWindow(-1)
    fg_hwnd = user32.GetForegroundWindow()
    fg_thread = user32.GetWindowThreadProcessId(fg_hwnd, None)
    cur_thread = kernel32.GetCurrentThreadId()
    if fg_thread != cur_thread and fg_thread != 0:
        user32.AttachThreadInput(cur_thread, fg_thread, True)
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    user32.BringWindowToTop(hwnd)
    if fg_thread != cur_thread and fg_thread != 0:
        user32.AttachThreadInput(cur_thread, fg_thread, False)
    return True

def capture_window_screenshot_base64(hwnd):
    desk = get_input_desktop()
    if not desk:
        return None
    user32.SetThreadDesktop(desk)

    rect = ctypes.wintypes.RECT()
    user32.GetWindowRect.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.RECT)]
    res = user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w = rect.right - rect.left
    h = rect.bottom - rect.top

    if not res or w <= 0 or h <= 0:
        # Fallback to desktop window rect
        dt = user32.GetDesktopWindow()
        user32.GetWindowRect(dt, ctypes.byref(rect))
        w = max(1, rect.right - rect.left)
        h = max(1, rect.bottom - rect.top)
        hwnd = dt

    hwnd_dc = user32.GetWindowDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    gdi32.SelectObject(mem_dc, bitmap)

    # PrintWindow with PW_RENDERFULLCONTENT (2)
    printed = user32.PrintWindow(hwnd, mem_dc, 2)
    if not printed:
        gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, 0x00CC0020)

    bmi = ctypes.create_string_buffer(40)
    ctypes.c_uint32.from_buffer(bmi, 0).value = 40
    ctypes.c_int32.from_buffer(bmi, 4).value = w
    ctypes.c_int32.from_buffer(bmi, 8).value = -h
    ctypes.c_uint16.from_buffer(bmi, 12).value = 1
    ctypes.c_uint16.from_buffer(bmi, 14).value = 32

    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mem_dc, bitmap, 0, h, buf, bmi, 0)

    # Cleanup GDI handles
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(mem_dc)
    user32.ReleaseDC(hwnd, hwnd_dc)
    user32.CloseDesktop(desk)

    try:
        im = Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1)
        out = io.BytesIO()
        im.convert("RGB").save(out, format="JPEG", quality=85)
        b64 = base64.b64encode(out.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", w, h
    except Exception:
        return None

def get_window_state(hwnd):
    # Ensure window is brought forward
    activate_window(hwnd)
    shot = capture_window_screenshot_base64(hwnd)
    screenshots = []
    if shot:
        url, w, h = shot
        screenshots.append({
            "id": "screenshot-0",
            "zIndex": 0,
            "originX": 0,
            "originY": 0,
            "width": w,
            "height": h,
            "url": url,
        })
    return {
        "window": {"id": hwnd, "app": "active_app"},
        "screenshots": screenshots,
        "accessibility": {"tree": "", "selected_elements": []},
    }

def launch_app(app_name):
    clean = app_name.strip().lower()
    # Try protocol or known Appx names
    if "spotify" in clean:
        try:
            subprocess.Popen(["cmd.exe", "/c", "start", "spotify:"], shell=False)
            time.sleep(2)
            return {"ok": True, "launched": "spotify:"}
        except Exception:
            pass

    try:
        subprocess.Popen(["cmd.exe", "/c", "start", app_name], shell=False)
        time.sleep(1.5)
        return {"ok": True, "launched": app_name}
    except Exception as e:
        return {"error": str(e)}

def list_apps():
    # Return common installed applications including WindowsApps
    apps = [
        {"id": "spotify", "displayName": "Spotify"},
        {"id": "chrome", "displayName": "Google Chrome"},
        {"id": "notepad", "displayName": "Notepad"},
        {"id": "explorer", "displayName": "File Explorer"},
        {"id": "windowsterminal", "displayName": "Windows Terminal"},
        {"id": "settings", "displayName": "Settings"},
        {"id": "calculator", "displayName": "Calculator"},
    ]
    return apps

def press_key(key_str):
    key_map = {
        "ctrl": 0x11, "control": 0x11,
        "shift": 0x10,
        "alt": 0x12,
        "tab": 0x09,
        "enter": 0x0D, "return": 0x0D,
        "escape": 0x1B, "esc": 0x1B,
        "space": 0x20,
        "backspace": 0x08,
        "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    }
    parts = [p.strip().lower() for p in key_str.split("+")]
    down_keys = []
    for p in parts:
        vk = key_map.get(p)
        if not vk and len(p) == 1:
            vk = ord(p.upper())
        if vk:
            down_keys.append(vk)
            user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.05)
    for vk in reversed(down_keys):
        user32.keybd_event(vk, 0, 2, 0)
    return True

def type_text(text):
    for ch in text:
        user32.keybd_event(0, ord(ch), 4, 0)
        user32.keybd_event(0, ord(ch), 6, 0)
        time.sleep(0.01)
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No action specified"}))
        sys.exit(1)
    action = sys.argv[1]
    if action == "list_windows":
        wins = list_windows()
        print(json.dumps(wins))
    elif action == "activate_window":
        hwnd = int(sys.argv[2])
        activate_window(hwnd)
        print(json.dumps({"ok": True}))
    elif action == "get_window_state":
        hwnd = int(sys.argv[2])
        state = get_window_state(hwnd)
        print(json.dumps(state))
    elif action == "launch_app":
        app = sys.argv[2]
        res = launch_app(app)
        print(json.dumps(res))
    elif action == "list_apps":
        apps = list_apps()
        print(json.dumps(apps))
    elif action == "press_key":
        key = sys.argv[2]
        press_key(key)
        print(json.dumps({"ok": True}))
    elif action == "type_text":
        text = sys.argv[2]
        type_text(text)
        print(json.dumps({"ok": True}))
    else:
        print(json.dumps({"error": f"Unknown action: {action}"}))
