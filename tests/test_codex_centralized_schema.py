"""
Unit and Schema Integrity Tests for Codex Centralized Coding Tools.
Tests verify:
1. Exact parity against codex_core_coding_tools.json extracted from Codex CLI.
2. Complete adherence to JSON Schema Draft-07 for function-style tools.
3. Grammar definition integrity for custom Lark-based tools.
4. Input validation (positive and negative cases) for each tool.
"""
import json
from pathlib import Path
import pytest
import jsonschema

CENTRAL_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"
RAW_CORE_TOOLS_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_core_coding_tools.json"

@pytest.fixture(scope="module")
def central_schema():
    assert CENTRAL_SCHEMA_PATH.exists(), f"Schema file not found at {CENTRAL_SCHEMA_PATH}"
    with open(CENTRAL_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.fixture(scope="module")
def raw_core_tools():
    assert RAW_CORE_TOOLS_PATH.exists(), f"Raw tools file not found at {RAW_CORE_TOOLS_PATH}"
    with open(RAW_CORE_TOOLS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestCentralizedSchemaStructure:
    def test_top_level_metadata(self, central_schema):
        """Verify top-level metadata and contract fields."""
        assert "schema_version" in central_schema
        assert "engine" in central_schema
        assert "tools" in central_schema
        assert central_schema["engine"] == "codex-cli 0.170.0"
        assert len(central_schema["tools"]) >= 6

    def test_all_six_tools_present(self, central_schema):
        """Ensure the core 6 coding tools are always present."""
        expected_core_tools = {"exec_command", "apply_patch", "write_stdin", "view_image", "exec", "wait"}
        assert expected_core_tools.issubset(set(central_schema["tools"].keys()))


class TestParityWithCodexRawTools:
    @pytest.mark.parametrize("tool_name", ["exec_command", "write_stdin", "view_image", "wait"])
    def test_function_tools_parameter_parity(self, central_schema, raw_core_tools, tool_name):
        """Ensure all function tool parameters, types, and required fields match raw Codex."""
        central_tool = central_schema["tools"][tool_name]
        raw_tool = raw_core_tools[tool_name]

        assert central_tool["type"] == raw_tool["type"] == "function"
        
        # Verify required arguments match exactly
        assert central_tool["parameters"]["required"] == raw_tool["parameters"]["required"]
        
        # Verify all property names match
        assert set(central_tool["parameters"]["properties"].keys()) == set(raw_tool["parameters"]["properties"].keys())
        
        # Verify individual property types match
        for prop, spec in raw_tool["parameters"]["properties"].items():
            assert central_tool["parameters"]["properties"][prop]["type"] == spec["type"]

    @pytest.mark.parametrize("tool_name", ["apply_patch", "exec"])
    def test_custom_grammar_tools_parity(self, central_schema, raw_core_tools, tool_name):
        """Ensure custom grammar tools retain exact Lark definition from raw Codex."""
        central_tool = central_schema["tools"][tool_name]
        raw_tool = raw_core_tools[tool_name]

        assert central_tool["type"] == raw_tool["type"] == "custom"
        assert central_tool["format"]["syntax"] == raw_tool["format"]["syntax"] == "lark"
        assert central_tool["format"]["definition"] == raw_tool["format"]["definition"]


class TestJsonSchemaValidation:
    @pytest.mark.parametrize("tool_name", ["exec_command", "write_stdin", "view_image", "wait"])
    def test_valid_draft7_schema(self, central_schema, tool_name):
        """Check that function tools are 100% compliant JSON Schema Draft-7."""
        params = central_schema["tools"][tool_name]["parameters"]
        jsonschema.Draft7Validator.check_schema(params)

    def test_exec_command_validation(self, central_schema):
        """Positive and negative validation for exec_command."""
        validator = jsonschema.Draft7Validator(central_schema["tools"]["exec_command"]["parameters"])

        # Valid minimal call
        valid_input = {"cmd": "pytest"}
        assert validator.is_valid(valid_input)

        # Valid complete call
        valid_full = {
            "cmd": "pytest",
            "workdir": "C:/repo",
            "shell": "powershell",
            "tty": True,
            "max_output_tokens": 5000,
            "yield_time_ms": 30000,
        }
        assert validator.is_valid(valid_full)

        # Missing required 'cmd' -> must fail
        assert not validator.is_valid({})
        # Wrong type for 'cmd' -> must fail
        assert not validator.is_valid({"cmd": 12345})
        # Disallowed additional property -> must fail
        assert not validator.is_valid({"cmd": "ls", "unknown_field": True})

    def test_write_stdin_validation(self, central_schema):
        """Positive and negative validation for write_stdin."""
        validator = jsonschema.Draft7Validator(central_schema["tools"]["write_stdin"]["parameters"])

        # Valid call
        assert validator.is_valid({"session_id": 1, "chars": "y\n"})
        # Missing required 'session_id' -> must fail
        assert not validator.is_valid({"chars": "y\n"})
        # Invalid type for session_id -> must fail
        assert not validator.is_valid({"session_id": "not-a-number"})

    def test_view_image_validation(self, central_schema):
        """Positive and negative validation for view_image."""
        validator = jsonschema.Draft7Validator(central_schema["tools"]["view_image"]["parameters"])

        # Valid call
        assert validator.is_valid({"path": "output.png", "detail": "high"})
        # Missing required 'path' -> must fail
        assert not validator.is_valid({"detail": "high"})
        # Disallowed additional property
        assert not validator.is_valid({"path": "output.png", "extra": 1})

    def test_wait_validation(self, central_schema):
        """Positive and negative validation for wait."""
        validator = jsonschema.Draft7Validator(central_schema["tools"]["wait"]["parameters"])

        # Valid call
        assert validator.is_valid({"cell_id": "cell_123", "yield_time_ms": 5000})
        # Missing required 'cell_id' -> must fail
        assert not validator.is_valid({})
        # Wrong type for cell_id
        assert not validator.is_valid({"cell_id": 999})
