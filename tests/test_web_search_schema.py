import json
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_DIR = REPO_ROOT / "codex" / "tools" / "schemas"

def test_core_schema_includes_web_search():
    core_path = SCHEMA_DIR / "codex_core_coding_tools_schema.json"
    data = json.loads(core_path.read_text(encoding="utf-8"))
    tools = data.get("tools", {})
    assert "web_search" in tools
    ws = tools["web_search"]
    assert ws["type"] == "function"
    assert ws["name"] == "web_search"
    assert "query" in ws["parameters"]["properties"]
    assert "query" in ws["parameters"]["required"]
    assert "declare const tools: { web_search" in ws["exec_declaration"]

def test_core_schema_includes_web_fetch():
    core_path = SCHEMA_DIR / "codex_core_coding_tools_schema.json"
    data = json.loads(core_path.read_text(encoding="utf-8"))
    tools = data.get("tools", {})
    assert "web_fetch" in tools
    wf = tools["web_fetch"]
    assert wf["type"] == "function"
    assert wf["name"] == "web_fetch"
    assert "url" in wf["parameters"]["properties"]
    assert "url" in wf["parameters"]["required"]
    assert "max_chars" in wf["parameters"]["properties"]
    assert "declare const tools: { web_fetch" in wf["exec_declaration"]

def test_complete_schema_includes_web_search_and_fetch():
    complete_path = SCHEMA_DIR / "codex_complete_supported_tools_schema.json"
    data = json.loads(complete_path.read_text(encoding="utf-8"))
    tools = data.get("tools", {})
    assert "web_search" in tools
    assert "web_fetch" in tools
    web_ns = data.get("namespaces", {}).get("web", {})
    assert "web_search" in web_ns.get("tools", [])
    assert "web_fetch" in web_ns.get("tools", [])

def test_discovery_loads_web_search_and_fetch_from_core_schema():
    from codex.tools.discovery import _load_core_tools_catalog, search_tools
    catalog = _load_core_tools_catalog()
    assert "web_search" in catalog
    assert catalog["web_search"]["name"] == "web_search"
    assert "web_fetch" in catalog
    assert catalog["web_fetch"]["name"] == "web_fetch"
    assert "clock__curr_time" in catalog
    assert "clock__sleep" in catalog
    assert "wait" in catalog

    res = search_tools("fetch")
    tool_names = [t.get("name") or t.get("function", {}).get("name") for t in res.get("tools", [])]
    assert "web_fetch" in tool_names

    res_wait = search_tools("wait")
    tool_names_wait = [t.get("name") or t.get("function", {}).get("name") for t in res_wait.get("tools", [])]
    assert "wait" in tool_names_wait

def test_schema_supports_multi_engine_parameter():
    core_path = SCHEMA_DIR / "codex_core_coding_tools_schema.json"
    data = json.loads(core_path.read_text(encoding="utf-8"))
    ws = data["tools"]["web_search"]
    props = ws["parameters"]["properties"]
    assert "query" in props
    assert "engine" in props
    assert "enum" in props["engine"]
    assert "duckduckgo" in props["engine"]["enum"]
    assert "google" in props["engine"]["enum"]
    assert "bing" in props["engine"]["enum"]
    assert "brave" in props["engine"]["enum"]
