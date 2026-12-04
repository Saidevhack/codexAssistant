import json
from pathlib import Path

complete_path = Path("codex/tools/schemas/codex_complete_supported_tools_schema.json")
with open(complete_path, "r", encoding="utf-8") as f:
    complete = json.load(f)

# Keep exec_command, apply_patch, write_stdin, view_image, and clock__curr_time.
# Removed: exec and wait
target_tools = [
    "exec_command",
    "apply_patch",
    "write_stdin",
    "view_image",
    "clock__curr_time",
]

core_extracted = {}
for k in target_tools:
    if k in complete["tools"]:
        core_extracted[k] = json.loads(json.dumps(complete["tools"][k]))

core_catalog = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "CodexCoreCodingToolsCatalog",
    "description": "Verified, lossless schema specification for core coding and editing tools (exec_command, apply_patch, write_stdin, view_image) and UTC clock tool of OpenAI Codex CLI",
    "schema_version": "1.2.0",
    "engine": "codex-cli 0.170.0",
    "tools": core_extracted,
}

out_path = Path("codex/tools/schemas/codex_core_coding_tools_schema.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(core_catalog, f, indent=2)

print(f"Successfully updated {out_path} with {len(core_extracted)} tools.")
for k, v in core_extracted.items():
    print(f"  - {k} ({v.get('type')})")
