"""
Standardize codex_complete_supported_tools_schema.json to match the exact
format and structure of codex_centralized_schema.json end-to-end.
"""
import json
import re
from pathlib import Path

def parse_ts_to_json_schema(ts_text):
    """
    Extracts description and parameters from a TypeScript exec declaration block.
    """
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
    
    # Simple parser for properties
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
                
                # deduce type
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

def standardize():
    target_file = Path("codex/tools/schemas/codex_complete_supported_tools_schema.json")
    with open(target_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    tools = data.get("tools", {})
    standardized_tools = {}

    for name, tool in sorted(tools.items()):
        # Determine tool format
        t_type = tool.get("type", "function")
        if t_type not in ["function", "custom"]:
            t_type = "function"

        desc = tool.get("description", "")
        
        # Check if custom format exists (e.g. lark grammar for apply_patch or exec)
        format_spec = tool.get("format")
        params = tool.get("parameters")

        # If parameters missing, derive from exec_declaration
        if not params and not format_spec:
            decl = tool.get("exec_declaration", "")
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

        # Build standardized tool entry matching codex_centralized_schema.json exactly
        entry = {
            "type": t_type,
            "name": name,
            "description": desc or f"Codex supported tool {name}."
        }

        if format_spec:
            entry["format"] = format_spec
        else:
            entry["strict"] = tool.get("strict", False)
            entry["parameters"] = params or {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }

        standardized_tools[name] = entry

    # Ensure root schema follows codex_centralized_schema.json format exactly
    catalog = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "CodexCompleteSupportedToolsCatalog",
        "description": "Centralized, verified schema specification for the complete catalog of native, app, and MCP tools supported by OpenAI Codex CLI",
        "schema_version": "2.0.0",
        "engine": "codex-cli 0.170.0",
        "tools": standardized_tools
    }

    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    print(f"Successfully standardized {len(standardized_tools)} tools in {target_file}!")

if __name__ == "__main__":
    standardize()

