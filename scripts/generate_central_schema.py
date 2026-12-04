import json
from pathlib import Path

raw_path = Path("codex/tools/schemas/codex_core_coding_tools.json")
with open(raw_path, "r", encoding="utf-8") as f:
    raw_tools = json.load(f)

central_schema = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "CodexCoreCodingToolsCatalog",
    "description": "Centralized, verified schema specification for the 6 native coding tools of OpenAI Codex CLI",
    "schema_version": "1.0.0",
    "engine": "codex-cli 0.170.0",
    "tools": raw_tools
}

out_path = Path("codex/tools/schemas/codex_centralized_schema.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(central_schema, f, indent=2, ensure_ascii=False)

print("Generated codex_centralized_schema.json successfully!")
