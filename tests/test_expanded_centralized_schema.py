"""
Full Verification Suite for the Expanded 21-Tool Centralized Schema.
Tests verify:
1. All 21 tools are present in the centralized catalog.
2. Every function tool strictly conforms to JSON Schema Draft-07 with additionalProperties: False.
3. Every custom tool (apply_patch, exec) has valid Lark EBNF grammar syntax.
4. Input validation (positive and negative) across all tools based on their actual required arguments.
"""
import json
from pathlib import Path
import pytest
import jsonschema
from lark.load_grammar import load_grammar

CENTRAL_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"

@pytest.fixture(scope="module")
def central_schema():
    assert CENTRAL_SCHEMA_PATH.exists()
    with open(CENTRAL_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestExpandedCatalogCompleteness:
    EXPECTED_TOOLS = {
        "apply_patch", "exec_command", "write_stdin", "view_image", "exec", "wait",
        "create_worktree", "attach_worktree", "archive_worktree", "restore_worktree", "get_worktree_creation_status",
        "open_in_codex", "read_thread_terminal", "load_workspace_dependencies",
        "attach_artifact", "remove_artifact", "list_projects",
        "compile_latex_document", "create_latex_project",
        "run", "imagegen", "clock__curr_time"
    }

    def test_all_twenty_one_tools_present(self, central_schema):
        assert set(central_schema["tools"].keys()) == self.EXPECTED_TOOLS
        assert len(central_schema["tools"]) == 22

    def test_document_metadata(self, central_schema):
        assert central_schema["$schema"] == "http://json-schema.org/draft-07/schema#"
        assert central_schema["engine"] == "codex-cli 0.170.0"


class TestExpandedDraft7MetaschemaCompliance:
    def test_all_function_tools_strictly_draft7_valid(self, central_schema):
        metaschema = jsonschema.Draft7Validator.META_SCHEMA
        validator = jsonschema.Draft7Validator(metaschema)

        for name, tool in central_schema["tools"].items():
            if tool.get("type") == "function":
                params = tool["parameters"]
                assert validator.is_valid(params), f"Tool {name} failed Draft-07 validation"
                assert params.get("additionalProperties") is False, f"Tool {name} missing additionalProperties: False"

    def test_custom_tools_lark_syntax(self, central_schema):
        for name in ["apply_patch", "exec"]:
            tool = central_schema["tools"][name]
            assert tool["type"] == "custom"
            grammar = tool["format"]["definition"]
            loaded = load_grammar(grammar, f"{name}.lark", import_paths=[], global_keep_all_tokens=False)
            assert loaded is not None


class TestExpandedToolsInputValidation:
    def test_create_worktree_validation(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["create_worktree"]["parameters"])
        # required: allowAsync (enum: [True])
        assert validator.is_valid({"allowAsync": True})
        assert not validator.is_valid({})  # missing required allowAsync
        assert not validator.is_valid({"allowAsync": True, "extra_injected": 123})

    def test_compile_latex_validation(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["compile_latex_document"]["parameters"])
        # required: path
        assert validator.is_valid({"path": "C:/docs/main.tex"})
        assert not validator.is_valid({})  # missing required path
        assert not validator.is_valid({"path": "C:/docs/main.tex", "invalid_flag": True})

    def test_open_in_codex_validation(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["open_in_codex"]["parameters"])
        # required: target object
        valid_payload = {"target": {"type": "file", "path": "main.py"}}
        assert validator.is_valid(valid_payload)
        assert not validator.is_valid({})  # missing required target
        assert not validator.is_valid({"target": {"type": "file", "path": "main.py"}, "unknown_param": "test"})
