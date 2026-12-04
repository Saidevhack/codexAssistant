import json
import re

with open("codex/tools/schemas/codex_core_coding_tools_schema.json", "r", encoding="utf-8") as f:
    d = json.load(f)

tools = d["tools"]

def match_query(q, tool_dict):
    q_words = [w for w in re.findall(r"\b[a-zA-Z0-9_-]+\b", q.lower()) if len(w) >= 2]
    results = []
    for name, t in tool_dict.items():
        doc = (name + " " + t.get("description", "") + " " + json.dumps(t.get("parameters", {}))).lower()
        score = sum(1 for w in q_words if w in doc)
        if score > 0 or not q_words:
            results.append((score, t))
    results.sort(key=lambda x: x[0], reverse=True)
    return [r[1] for r in results]

for q in ["run powershell command", "edit patch file", "clock time", "view image", "stdin"]:
    m = match_query(q, tools)
    names = [x["name"] for x in m]
    print(f"Query: '{q}' -> matched {len(m)}: {names}")
