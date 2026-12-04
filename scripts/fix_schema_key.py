import json
from pathlib import Path

path = Path("codex/tools/schemas/codex_core_coding_tools_schema.json")
with open(path, "r", encoding="utf-8") as f:
    d = json.load(f)

# Ensure "$schema" is properly formatted
catalog = {}
catalog["$schema"] = "http://json-schema.org/draft-07/schema#"
for k, v in d.items():
    if k not in ("", "$schema"):
        catalog[k] = v

with open(path, "w", encoding="utf-8") as f:
    json.dump(catalog, f, indent=2)

print("Saved cleanly with $schema key.")
