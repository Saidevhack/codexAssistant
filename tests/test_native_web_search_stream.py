import json
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex.proxy.stream import emit_native_web_search_call

def test_emit_native_web_search_call_events():
    events = list(emit_native_web_search_call(
        query="python 3.12 release notes",
        call_id="call_ws_123",
        item_id="item_ws_123",
        output_index=0,
        results=[{"title": "Python 3.12", "url": "https://python.org", "snippet": "New features"}],
    ))
    parsed = []
    for ev in events:
        lines = ev.strip().split("\n")
        ev_name = lines[0].replace("event: ", "").strip()
        data = json.loads(lines[1].replace("data: ", "").strip())
        parsed.append((ev_name, data))
        
    assert len(parsed) == 2
    # Event 1: added (triggers WebSearchBegin in Codex CLI)
    assert parsed[0][0] == "response.output_item.added"
    assert parsed[0][1]["item"]["type"] == "web_search_call"
    assert parsed[0][1]["item"]["action"]["type"] == "search"
    assert parsed[0][1]["item"]["action"]["query"] == "python 3.12 release notes"
    assert parsed[0][1]["item"]["status"] == "in_progress"
    
    # Event 2: done (triggers WebSearchEnd in Codex CLI)
    assert parsed[1][0] == "response.output_item.done"
    assert parsed[1][1]["item"]["type"] == "web_search_call"
    assert parsed[1][1]["item"]["status"] == "completed"
    assert len(parsed[1][1]["item"]["results"]) == 1
    assert parsed[1][1]["item"]["results"][0]["title"] == "Python 3.12"
