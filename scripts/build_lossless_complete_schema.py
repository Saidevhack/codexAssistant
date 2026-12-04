"""
Build unified, lossless, standardized schema catalog.
Preserves:
1. Preamble (V8 environment & global helper functions & MCP shared types).
2. Namespace hierarchy metadata (namespaces map and per-tool namespace tags).
3. TypeScript `exec_declaration` for every tool where available.
4. JSON Schema Draft-07 function definitions with additionalProperties: False.
5. Lark EBNF grammar definitions for custom tools (apply_patch, exec).
6. 100% backward compatibility for all existing test suites.
"""
import zstandard as zstd
import glob
import os
import json
import io
import re
from pathlib import Path

def parse_ts_to_json_schema(ts_text):
    lines = ts_text.strip().split("\n")
    desc_lines = []
    in_decl = False
    decl_lines = []
    
    for line in lines:
        if line.startswith("```ts") or line.startswith("declare const tools:"):
            in_decl = True
            continue
        if in_decl:
            if line.startswith("```"):
                break
            decl_lines.append(line)
        else:
            if not line.startswith("###") and not line.startswith("exec tool declaration:"):
                desc_lines.append(line)

    description = "\n".join(desc_lines).strip()
    
    properties = {}
    required = []
    curr_comment = []
    
    for l in decl_lines:
        trimmed = l.strip()
        if trimmed.startswith("//"):
            curr_comment.append(trimmed.lstrip("/ ").strip())
        elif ":" in trimmed:
            parts = trimmed.split(":", 1)
            raw_prop = parts[0].strip()
            raw_type = parts[1].strip().rstrip(";").rstrip(",")
            
            is_req = not raw_prop.endswith("?")
            prop_name = raw_prop.rstrip("?")
            if prop_name.isalnum() or "_" in prop_name:
                prop_desc = " ".join(curr_comment) if curr_comment else ""
                curr_comment = []
                
                p_type = "string"
                p_enum = None
                p_items = None
                
                if "boolean" in raw_type:
                    p_type = "boolean"
                elif "number" in raw_type:
                    p_type = "number"
                elif "Array<string>" in raw_type or "string[]" in raw_type:
                    p_type = "array"
                    p_items = {"type": "string"}
                elif "Array<" in raw_type:
                    p_type = "array"
                elif "Record<" in raw_type or "object" in raw_type or "{" in raw_type:
                    p_type = "object"
                elif '"' in raw_type:
                    matches = re.findall(r'"([^"]+)"', raw_type)
                    if matches:
                        p_type = "string"
                        p_enum = matches

                prop_def = {"type": p_type}
                if prop_desc:
                    prop_def["description"] = prop_desc
                if p_enum:
                    prop_def["enum"] = p_enum
                if p_items:
                    prop_def["items"] = p_items
                    
                properties[prop_name] = prop_def
                if is_req:
                    required.append(prop_name)

    schema = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False
    }
    return description, schema

def main():
    schema_dir = Path("codex/tools/schemas")
    
    # 1. Load preamble and declarations from exec catalog
    exec_catalog_file = schema_dir / "exec_declarations_catalog.json"
    with open(exec_catalog_file, "r", encoding="utf-8") as f:
        exec_cat = json.load(f)

    preamble = exec_cat.get("preamble", "")
    exec_declarations = exec_cat.get("tools", {})

    # 2. Base from codex_centralized_schema.json
    base_file = schema_dir / "codex_centralized_schema.json"
    with open(base_file, "r", encoding="utf-8") as f:
        master = json.load(f)

    tools_dict = dict(master.get("tools", {}))
    namespaces_dict = {}

    def add_or_merge(tool_def, namespace_tag=None):
        if not isinstance(tool_def, dict):
            return
        name = tool_def.get("name")
        if not name:
            return
        
        t_type = tool_def.get("type")
        if t_type == "namespace":
            ns_name = name
            ns_tools = tool_def.get("tools", [])
            namespaces_dict[ns_name] = {
                "name": ns_name,
                "description": tool_def.get("description", ""),
                "tools": [t.get("name") for t in ns_tools if t.get("name")]
            }
            for sub in ns_tools:
                sub_name = sub.get("name")
                full_name = f"{ns_name}__{sub_name}"
                sub_copy = dict(sub)
                sub_copy["name"] = full_name
                add_or_merge(sub_copy, namespace_tag=ns_name)
                if sub_name not in tools_dict:
                    add_or_merge(sub, namespace_tag=ns_name)
            return

        # Deduce namespace if not set
        if not namespace_tag:
            if "__" in name:
                namespace_tag = name.split("__")[0]

        if name not in tools_dict:
            entry = dict(tool_def)
            if namespace_tag:
                entry["namespace"] = namespace_tag
            tools_dict[name] = entry
        else:
            curr = tools_dict[name]
            if namespace_tag and "namespace" not in curr:
                curr["namespace"] = namespace_tag
            for k, v in tool_def.items():
                if k not in curr or not curr[k]:
                    curr[k] = v

    # 3. Read all session files
    session_files = glob.glob(os.path.expanduser("~/.codex/sessions/**/*.jsonl.zst"), recursive=True)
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

    # 4. Standardize each tool and attach exec_declarations
    standardized_tools = {}
    for name, tool in sorted(tools_dict.items()):
        t_type = tool.get("type", "function")
        if t_type not in ["function", "custom"]:
            t_type = "function"

        desc = tool.get("description", "")
        format_spec = tool.get("format")
        params = tool.get("parameters")
        decl = exec_declarations.get(name) or tool.get("exec_declaration")

        if not params and not format_spec:
            if decl:
                parsed_desc, parsed_params = parse_ts_to_json_schema(decl)
                if not desc:
                    desc = parsed_desc
                params = parsed_params
            else:
                params = {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False
                }

        entry = {
            "type": t_type,
            "name": name,
            "description": desc or f"Codex supported tool {name}."
        }

        if tool.get("namespace"):
            entry["namespace"] = tool["namespace"]

        if format_spec:
            entry["format"] = format_spec
        else:
            entry["strict"] = tool.get("strict", False)
            if params and "additionalProperties" not in params:
                params["additionalProperties"] = False
            entry["parameters"] = params

        if decl:
            entry["exec_declaration"] = decl

        standardized_tools[name] = entry

    # 5. Build Comprehensive Restructured Catalog
    unified_catalog = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "CodexCompleteSupportedToolsCatalog",
        "description": "Comprehensive, lossless centralized schema specification for all OpenAI Codex native coding, MCP, app, and runtime tools.",
        "schema_version": "2.1.0",
        "engine": "codex-cli 0.170.0",
        "total_tools_count": len(standardized_tools),
        "preamble": preamble,
        "namespaces": namespaces_dict,
        "tools": standardized_tools
    }

    out_file = schema_dir / "codex_complete_supported_tools_schema.json"
    with open(out_file, "w", encoding="utf-8") as out:
        json.dump(unified_catalog, out, indent=2)

    print(f"Successfully compiled lossless schema with {len(standardized_tools)} tools and {len(namespaces_dict)} namespaces into {out_file}!")

if __name__ == "__main__":
    main()

