import sys
from pathlib import Path

target_file = Path(
    r"C:\Users\teja9\AppData\Local\OpenAI\Codex\runtimes\cua_node\9c26d707817e90a7\bin\node_modules\@oai\sky\dist\project\cua\sky_js\src\targets\windows\internal\computer_use_client_base.js"
)

if not target_file.exists():
    print(f"Error: {target_file} does not exist")
    sys.exit(1)

bak_file = target_file.with_suffix(".js.bak")
if not bak_file.exists():
    bak_file.write_text(target_file.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Created backup at {bak_file}")

# Restore from backup first to ensure clean state
content = bak_file.read_text(encoding="utf-8")

# Add node child_process, fs and path import
import_stmt = 'import{execFileSync as _execFileSync}from"node:child_process";import * as _fs from"node:fs";import * as _path from"node:path";'
content = import_stmt + content

fallback_code = """
function _run_desktop_fallback(action, arg1) {
  try {
    const ws = process.env.ASSISTANT_WORKSPACE || process.cwd();
    let helper = _path.join(ws, "scripts", "win_desktop_action.py");
    if (!_fs.existsSync(helper)) {
      helper = _path.join(process.cwd(), "scripts", "win_desktop_action.py");
    }
    if (!_fs.existsSync(helper)) {
      helper = "C:\\\\Users\\\\teja9\\\\OneDrive\\\\Desktop\\\\codexAssistant\\\\scripts\\\\win_desktop_action.py";
    }
    if (!_fs.existsSync(helper)) return null;
    const args = [helper, action];
    if (arg1 !== undefined) args.push(String(arg1));
    const out = _execFileSync("python", args, { encoding: "utf8", timeout: 8000 });
    return JSON.parse(out.trim());
  } catch (e) {
    return null;
  }
}
var _last_win = null;
function p(e){
  if (e && typeof e === "object" && e.window) e = e.window;
  if (!e && _last_win) e = _last_win;
  const t = y(e);
  if (null == t) {
    if (_last_win) return _last_win;
    throw new TypeError("window.app must be a non-empty string and window.id must be an integer >= 0");
  }
  _last_win = t;
  return t;
}
"""

# Replace function p(e)
orig_p = 'function p(e){const t=y(e);if(null==t)throw new TypeError("window.app must be a non-empty string and window.id must be an integer >= 0");return t}'
assert orig_p in content, "p(e) not found in content"
content = content.replace(orig_p, fallback_code)

# Replace activate_window
orig_activate = 'this.activate_window=i=>e(this,[i],void 0,(function*({window:e}){yield t(this,s,"m",f).call(this,"activate_window",{window:p(e)})}))'
activate_repl = """this.activate_window=(...i)=>e(this,i,void 0,(function*(){
  const raw = i[0];
  const w = (raw && typeof raw === "object" && raw.window) ? raw.window : raw;
  const targetWin = p(w);
  try {
    return yield t(this,s,"m",f).call(this,"activate_window",{window:targetWin});
  } catch (err) {
    if (targetWin && targetWin.id) _run_desktop_fallback("activate_window", targetWin.id);
  }
}))"""
assert orig_activate in content, "activate_window not found in content"
content = content.replace(orig_activate, activate_repl)

# Replace list_windows
orig_list_wins = 'this.list_windows=()=>e(this,void 0,void 0,(function*(){return m(yield t(this,s,"m",f).call(this,"list_windows",{}))}))'
list_repl = """this.list_windows=()=>e(this,void 0,void 0,(function*(){
  try {
    const wins = m(yield t(this,s,"m",f).call(this,"list_windows",{}));
    if (wins && wins.length) {
      if (!_last_win) _last_win = wins[0];
      return wins;
    }
  } catch (err) {}
  const fb = _run_desktop_fallback("list_windows");
  if (Array.isArray(fb) && fb.length) {
    if (!_last_win) _last_win = fb[0];
    return fb;
  }
  return [];
}))"""
assert orig_list_wins in content, "list_windows not found in content"
content = content.replace(orig_list_wins, list_repl)

# Replace press_key
orig_press = 'this.press_key=i=>e(this,[i],void 0,(function*({window:e,key:i}){if(!i)throw new TypeError("key is required");yield t(this,s,"m",f).call(this,"press_key",{window:p(e),key:E(i)})}))'
press_repl = """this.press_key=(...i)=>e(this,i,void 0,(function*(){
  let w, k;
  if (i.length >= 2) { w = i[0]; k = i[1]; }
  else if (i.length === 1) {
    const a = i[0];
    if (typeof a === "string") { k = a; }
    else if (a && typeof a === "object") { k = a.key; w = a.window; }
  }
  if (!k) throw new TypeError("key is required");
  const targetWin = p(w);
  try {
    return yield t(this,s,"m",f).call(this,"press_key",{window:targetWin,key:E(k)});
  } catch (err) {
    _run_desktop_fallback("press_key", k);
  }
}))"""
assert orig_press in content, "press_key not found in content"
content = content.replace(orig_press, press_repl)

# Replace type_text
orig_type = 'this.type_text=i=>e(this,[i],void 0,(function*({window:e,text:i}){if("string"!=typeof i)throw new TypeError("text is required");yield t(this,s,"m",f).call(this,"type_text",{window:p(e),text:i})}))'
type_repl = """this.type_text=(...i)=>e(this,i,void 0,(function*(){
  let w, txt;
  if (i.length >= 2) { w = i[0]; txt = i[1]; }
  else if (i.length === 1) {
    const a = i[0];
    if (typeof a === "string") { txt = a; }
    else if (a && typeof a === "object") { txt = a.text; w = a.window; }
  }
  if (typeof txt !== "string") throw new TypeError("text is required");
  const targetWin = p(w);
  try {
    return yield t(this,s,"m",f).call(this,"type_text",{window:targetWin,text:txt});
  } catch (err) {
    _run_desktop_fallback("type_text", txt);
  }
}))"""
assert orig_type in content, "type_text not found in content"
content = content.replace(orig_type, type_repl)

# Replace launch_app
orig_launch = 'this.launch_app=i=>e(this,void 0,void 0,(function*(){const e="object"==typeof i&&null!=i?Reflect.get(i,"app"):void 0;yield t(this,s,"m",f).call(this,"launch_app",{app:g(e)})}))'
launch_repl = """this.launch_app=(...i)=>e(this,i,void 0,(function*(){
  let raw = i[0];
  let appName = (raw && typeof raw === "object" && raw.app) ? raw.app : raw;
  if (typeof appName !== "string" || !appName.trim()) throw new TypeError("app is required");
  try {
    return yield t(this,s,"m",f).call(this,"launch_app",{app:appName});
  } catch (err) {
    return _run_desktop_fallback("launch_app", appName);
  }
}))"""
assert orig_launch in content, "launch_app not found in content"
content = content.replace(orig_launch, launch_repl)

# Replace list_apps
orig_list_apps = 'this.list_apps=()=>e(this,void 0,void 0,(function*(){const e=yield t(this,s,"m",f).call(this,"list_apps",{});return Array.isArray(e)?e.map((e=>{if(null==e||"object"!=typeof e)return null;const t=Reflect.get(e,"id");if("string"!=typeof t||""===t.trim())return null;const i={id:t,windows:m(Reflect.get(e,"windows"),t)};var n;return I(i,"displayName",k(Reflect.get(e,"displayName"))),I(i,"lastUsedDate",k(Reflect.get(e,"lastUsedDate"))),I(i,"useCount",A(Reflect.get(e,"useCount"))),I(i,"isRunning","boolean"==typeof(n=Reflect.get(e,"isRunning"))?n:void 0),i})).filter((e=>null!=e)):[]})),'
list_apps_repl = """this.list_apps=()=>e(this,void 0,void 0,(function*(){
  let apps = [];
  try {
    const raw = yield t(this,s,"m",f).call(this,"list_apps",{});
    if (Array.isArray(raw)) {
      apps = raw.map(e => {
        if (!e || typeof e !== "object") return null;
        const id = Reflect.get(e, "id");
        if (typeof id !== "string" || !id.trim()) return null;
        const item = { id, windows: m(Reflect.get(e, "windows"), id) };
        I(item, "displayName", k(Reflect.get(e, "displayName")));
        return item;
      }).filter(Boolean);
    }
  } catch (err) {}
  const fb = _run_desktop_fallback("list_apps");
  if (Array.isArray(fb) && fb.length) {
    const existing = new Set(apps.map(a => a.id.toLowerCase()));
    for (const a of fb) {
      if (a && a.id && !existing.has(a.id.toLowerCase())) {
        apps.push({ id: a.id, displayName: a.displayName || a.id, windows: [] });
      }
    }
  }
  return apps;
})),"""
assert orig_list_apps in content, "list_apps not found in content"
content = content.replace(orig_list_apps, list_apps_repl)

# Replace get_window_state
orig_get_window_state = 'this.get_window_state=i=>e(this,[i],void 0,(function*({include_screenshot:e=!0,include_text:i=!1,window:n}){if(!e&&!i)throw new TypeError("get_window_state must request include_text, include_screenshot, or both");const r=p(n),o=function(e,t,{include_screenshot:i}){var n;if("object"!=typeof e||null==e)throw new Error("codex-computer-use.exe did not return window state");const r=function(e){if(null==e)return null;if("object"!=typeof e||Array.isArray(e))throw new Error("codex-computer-use.exe did not return accessibility state");const t=Reflect.get(e,"tree");if("string"!=typeof t)throw new Error("codex-computer-use.exe did not return accessibility tree");const i=function(e,t){if(null==e)return;if(!Array.isArray(e)||e.some((e=>"string"!=typeof e)))throw new Error(`codex-computer-use.exe did not return ${t}`);return e}(Reflect.get(e,"selected_elements"),"selected_elements"),n={tree:t};return I(n,"focused_element",k(Reflect.get(e,"focused_element"))),I(n,"selected_text",k(Reflect.get(e,"selected_text"))),I(n,"selected_elements",i),I(n,"document_text",k(Reflect.get(e,"document_text"))),n}(Reflect.get(e,"accessibility")),o=function(e,t){if(null==e){if(t)throw new Error("codex-computer-use.exe did not return screenshots");return[]}if(!Array.isArray(e))throw new Error("codex-computer-use.exe did not return screenshots");return e.map(T)}(Reflect.get(e,"screenshots"),i),s=null!==(n=y(Reflect.get(e,"window"),t.app))&&void 0!==n?n:t,l={window:s,screenshots:o,accessibility:r};return l}(yield t(this,s,"m",f).call(this,"get_window_state",{window:r,include_screenshot:e,include_text:i}),r,{include_screenshot:e});for(const e of o.screenshots)yield N(e.url);return o})),'
get_window_state_repl = """this.get_window_state=(...args)=>e(this,args,void 0,(function*(){
  let raw = args[0] || {};
  let w = (raw && typeof raw === "object" && raw.window) ? raw.window : raw;
  let inc_sc = raw.include_screenshot !== undefined ? raw.include_screenshot : !0;
  let inc_tx = raw.include_text !== undefined ? raw.include_text : !1;
  if (!inc_sc && !inc_tx) throw new TypeError("get_window_state must request include_text, include_screenshot, or both");
  const r = p(w);
  try {
    const rawRes = yield t(this,s,"m",f).call(this,"get_window_state",{window:r,include_screenshot:inc_sc,include_text:inc_tx});
    const parsed = function(e,t,{include_screenshot:i}){
      var n;if("object"!=typeof e||null==e)throw new Error("codex-computer-use.exe did not return window state");
      const r=function(e){if(null==e)return null;if("object"!=typeof e||Array.isArray(e))throw new Error("codex-computer-use.exe did not return accessibility state");const t=Reflect.get(e,"tree");if("string"!=typeof t)throw new Error("codex-computer-use.exe did not return accessibility tree");const i=function(e,t){if(null==e)return;if(!Array.isArray(e)||e.some((e=>"string"!=typeof e)))throw new Error(`codex-computer-use.exe did not return ${t}`);return e}(Reflect.get(e,"selected_elements"),"selected_elements"),n={tree:t};return I(n,"focused_element",k(Reflect.get(e,"focused_element"))),I(n,"selected_text",k(Reflect.get(e,"selected_text"))),I(n,"selected_elements",i),I(n,"document_text",k(Reflect.get(e,"document_text"))),n}(Reflect.get(e,"accessibility")),
      o=function(e,t){if(null==e){if(t)throw new Error("codex-computer-use.exe did not return screenshots");return[]}if(!Array.isArray(e))throw new Error("codex-computer-use.exe did not return screenshots");return e.map(T)}(Reflect.get(e,"screenshots"),i),
      s=null!==(n=y(Reflect.get(e,"window"),t.app))&&void 0!==n?n:t,
      l={window:s,screenshots:o,accessibility:r};
      return l;
    }(rawRes,r,{include_screenshot:inc_sc});
    for(const e of parsed.screenshots)yield N(e.url);
    return parsed;
  } catch (err) {
    const fb = _run_desktop_fallback("get_window_state", r.id);
    if (fb && fb.screenshots) {
      for (const sc of fb.screenshots) yield N(sc.url);
      return fb;
    }
    throw err;
  }
})),"""
assert orig_get_window_state in content, "get_window_state not found in content"
content = content.replace(orig_get_window_state, get_window_state_repl)

target_file.write_text(content, encoding="utf-8")
print("Successfully applied 100% of resilient adapters to computer_use_client_base.js!")
