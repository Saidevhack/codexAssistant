"""
Compile all Codex supported tools into one comprehensive centralized schema JSON file.
"""
import zstandard as zstd
import glob
import os
import json
import io
from pathlib import Path

def main():
    repo_root = Path(r"c:\Users\teja9\OneDrive\Desktop\codexAssistant")
    schema_dir = repo_root / "codex" / "tools" / "schemas"
    
    # 1. Base from codex_centralized_schema.json
    base_file = schema_dir / "codex_centralized_schema.json"
    with open(base_file, "r", encoding="utf-8") as f:
        master = json.load(f)
    
    tools_dict = dict(master.get("tools", {}))

    # 2. Load declarations
    exec_file = schema_dir / "exec_declarations_catalog.json"
    declarations_map = {}
    if exec_file.exists():
        with open(exec_file, "r", encoding="utf-8") as f:
            exec_cat = json.load(f)
            declarations_map = exec_cat.get("tools", {})

    def add_or_merge(tool_def):
        if not isinstance(tool_def, dict):
            return
        name = tool_def.get("name")
        if not name:
            return
        
        t_type = tool_def.get("type")
        if t_type == "namespace":
            ns_name = name
            for sub in tool_def.get("tools", []):
                sub_name = sub.get("name")
                full_name = f"{ns_name}__{sub_name}"
                sub_copy = dict(sub)
                sub_copy["name"] = full_name
                sub_copy["namespace"] = ns_name
                add_or_merge(sub_copy)
                if sub_name not in tools_dict:
                    add_or_merge(sub)
            return

        if name not in tools_dict:
            tools_dict[name] = dict(tool_def)
        else:
            curr = tools_dict[name]
            for k, v in tool_def.items():
                if k not in curr or not curr[k]:
                    curr[k] = v

    # 3. Scan all Codex rollout session files
    session_files = glob.glob(os.path.expanduser("~/.codex/sessions/**/*.jsonl.zst"), recursive=True)
    print(f"Scanning {len(session_files)} Codex session logs...")

    for f in session_files:
        try:
            with open(f, "rb") as fh:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fh) as reader:
                    for line in io.TextIOWrapper(reader, encoding="utf-8"):
                        if "tools" in line:
                            try:
                                record = json.loads(line)
                                p = record.get("payload", {})
                                if isinstance(p, dict):
                                    for item in p.get("tools", []):
                                        add_or_merge(item)
                                for item in record.get("tools", []):
                                    add_or_merge(item)
                            except Exception:
                                pass
        except Exception:
            pass

    # 4. Attach declarations
    for name, decl in declarations_map.items():
        if name in tools_dict:
            tools_dict[name]["exec_declaration"] = decl
        else:
            tools_dict[name] = {
                "type": "custom",
                "name": name,
                "exec_declaration": decl
            }

    catalog = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "CodexCompleteSupportedToolsCatalog",
        "description": "Comprehensive unified schema specification covering all 128+ native coding, collaboration, MCP, namespace, and runtime tools supported by the OpenAI Codex CLI engine.",
        "schema_version": "2.0.0",
        "engine": "codex-cli 0.170.0",
        "total_tools_count": len(tools_dict),
        "tools": dict(sorted(tools_dict.items()))
    }

    out_file = schema_dir / "codex_complete_supported_tools_schema.json"
    with open(out_file, "w", encoding="utf-8") as out:
        json.dump(catalog, out, indent=2)

    print(f"Done! Created {out_file} with {len(tools_dict)} tools.")

if __name__ == "__main__":
    main()

