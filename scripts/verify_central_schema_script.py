import json
from pathlib import Path
import jsonschema
import lark
from lark.load_grammar import load_grammar

def run_verification():
    schema_path = Path("codex/tools/schemas/codex_centralized_schema.json")
    assert schema_path.exists(), "Centralized schema file missing!"

    with open(schema_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    print("=== STEP 1: Top-Level Contract Verification ===")
    assert doc["$schema"] == "http://json-schema.org/draft-07/schema#"
    assert doc["schema_version"] == "1.0.0"
    assert doc["engine"] == "codex-cli 0.170.0"
    tools = doc["tools"]
    expected_tools = {"exec_command", "apply_patch", "write_stdin", "view_image", "exec", "wait"}
    assert set(tools.keys()) == expected_tools, f"Tool mismatch: {set(tools.keys())}"
    print("Metadata verified. Exact 6 tools present:", sorted(list(tools.keys())))

    print("\n=== STEP 2: JSON Schema Draft-07 Validation ===")
    function_tools = ["exec_command", "write_stdin", "view_image", "wait"]
    for name in function_tools:
        tool = tools[name]
        assert tool["type"] == "function"
        params = tool["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert len(params["required"]) >= 1
        jsonschema.Draft7Validator.check_schema(params)
        print(f"PASS: {name} (required: {params['required']}, properties count: {len(params['properties'])})")

    print("\n=== STEP 3: Lark Grammar Syntax Verification ===")
    custom_tools = ["apply_patch", "exec"]
    for name in custom_tools:
        tool = tools[name]
        assert tool["type"] == "custom"
        fmt = tool["format"]
        assert fmt["type"] == "grammar"
        assert fmt["syntax"] == "lark"
        grammar_def = fmt["definition"]
        assert len(grammar_def) > 0
        loaded = load_grammar(grammar_def, f"{name}.lark", import_paths=[], global_keep_all_tokens=False)
        assert loaded is not None
        print(f"PASS: {name} Lark grammar syntax verified successfully")

    print("\n=== STEP 4: Live Input Execution Verification ===")
    v_cmd = jsonschema.Draft7Validator(tools["exec_command"]["parameters"])
    assert v_cmd.is_valid({"cmd": "pytest"})
    assert not v_cmd.is_valid({})
    assert not v_cmd.is_valid({"cmd": "pytest", "invalid_extra": True})

    v_stdin = jsonschema.Draft7Validator(tools["write_stdin"]["parameters"])
    assert v_stdin.is_valid({"session_id": 123, "chars": "test"})
    assert not v_stdin.is_valid({"chars": "test"})

    v_img = jsonschema.Draft7Validator(tools["view_image"]["parameters"])
    assert v_img.is_valid({"path": "test.png", "detail": "high"})
    assert not v_img.is_valid({"path": "test.png", "detail": "super_high"})

    v_wait = jsonschema.Draft7Validator(tools["wait"]["parameters"])
    assert v_wait.is_valid({"cell_id": "c_1", "terminate": False})
    assert not v_wait.is_valid({"terminate": False})

    p_exec = lark.Lark(tools["exec"]["format"]["definition"], start="start")
    tree = p_exec.parse('// @exec: {"yield_time_ms": 1000}\nconsole.log(1);')
    assert tree is not None
    print("PASS: All runtime input test cases validated successfully.")

    print("\n>>> ALL 4 VERIFICATION PHASES PASSED WITH ZERO ERRORS <<<")

if __name__ == "__main__":
    run_verification()
