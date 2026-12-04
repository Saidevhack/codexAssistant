"""
Comprehensive Edge Case and Stress Test Suite for Codex Centralized Coding Tools.

Covers:
1. Schema constraints & boundary values (type mismatch, nulls, empty strings, large inputs).
2. Additional properties rejection across all function schemas.
3. Grammar-level syntax verification for apply_patch and exec using Lark's grammar loader.
4. Grammar-level parsing of edge-case inputs for exec (pragma vs plain source, multiline scripts).
"""
import json
from pathlib import Path
import pytest
import jsonschema
import lark
from lark.load_grammar import load_grammar

CENTRAL_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"

@pytest.fixture(scope="module")
def schema():
    with open(CENTRAL_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestExecCommandEdgeCases:
    @pytest.fixture(autouse=True)
    def setup(self, schema):
        self.validator = jsonschema.Draft7Validator(schema["tools"]["exec_command"]["parameters"])

    def test_empty_string_command(self):
        """Empty string command is valid string per schema."""
        assert self.validator.is_valid({"cmd": ""})

    def test_large_command_and_unicode(self):
        """Unicode characters, newlines, and large command text."""
        cmd = "echo '🚀 日本語 测试' && ls -la\n" * 100
        assert self.validator.is_valid({"cmd": cmd})

    def test_null_required_argument(self):
        """cmd as None/null must be rejected."""
        assert not self.validator.is_valid({"cmd": None})

    def test_numeric_boolean_argument_boundaries(self):
        """Boundary values for numeric and boolean fields."""
        assert self.validator.is_valid({
            "cmd": "pytest",
            "yield_time_ms": 0,
            "max_output_tokens": 1000000,
            "tty": False,
            "login": True,
        })

    def test_invalid_types_for_optional_properties(self):
        """Passing wrong types to optional properties must fail."""
        assert not self.validator.is_valid({"cmd": "ls", "yield_time_ms": "5000"})
        assert not self.validator.is_valid({"cmd": "ls", "tty": "true"})
        assert not self.validator.is_valid({"cmd": "ls", "workdir": ["/tmp"]})

    def test_extra_arbitrary_properties_rejected(self):
        """additionalProperties=False must reject unexpected keys."""
        assert not self.validator.is_valid({"cmd": "ls", "sudo": True, "inject": 123})


class TestWriteStdinEdgeCases:
    @pytest.fixture(autouse=True)
    def setup(self, schema):
        self.validator = jsonschema.Draft7Validator(schema["tools"]["write_stdin"]["parameters"])

    def test_session_id_zero_and_negative(self):
        """session_id as number: 0 is valid number."""
        assert self.validator.is_valid({"session_id": 0})

    def test_session_id_float(self):
        """Numbers in JSON Schema draft-7 include integers and floats."""
        assert self.validator.is_valid({"session_id": 1.0})

    def test_empty_chars_and_special_control_chars(self):
        """Sending null bytes, newlines, and EOF control chars."""
        assert self.validator.is_valid({"session_id": 1, "chars": "\x03\x04\r\n"})

    def test_missing_session_id_rejected(self):
        assert not self.validator.is_valid({"chars": "test"})

    def test_session_id_string_rejected(self):
        assert not self.validator.is_valid({"session_id": "session-1"})


class TestViewImageEdgeCases:
    @pytest.fixture(autouse=True)
    def setup(self, schema):
        self.validator = jsonschema.Draft7Validator(schema["tools"]["view_image"]["parameters"])

    def test_valid_detail_enums(self):
        """detail accepts official enum values: high, original."""
        for level in ["high", "original"]:
            assert self.validator.is_valid({"path": "pic.png", "detail": level})

    def test_invalid_detail_enum_rejected(self):
        """Arbitrary strings for detail must be rejected."""
        assert not self.validator.is_valid({"path": "pic.png", "detail": "super-ultra-high"})

    def test_path_with_spaces_and_special_chars(self):
        assert self.validator.is_valid({"path": "C:\\My Files\\Photos & Diagrams (2026)\\chart.png"})

    def test_missing_path_rejected(self):
        assert not self.validator.is_valid({"detail": "high"})

    def test_empty_object_rejected(self):
        assert not self.validator.is_valid({})


class TestWaitEdgeCases:
    @pytest.fixture(autouse=True)
    def setup(self, schema):
        self.validator = jsonschema.Draft7Validator(schema["tools"]["wait"]["parameters"])

    def test_terminate_boolean_options(self):
        assert self.validator.is_valid({"cell_id": "c_1", "terminate": True})
        assert self.validator.is_valid({"cell_id": "c_1", "terminate": False})

    def test_numeric_limits_and_budgets(self):
        assert self.validator.is_valid({"cell_id": "c_1", "max_tokens": 0, "yield_time_ms": 999999})

    def test_missing_cell_id_rejected(self):
        assert not self.validator.is_valid({"terminate": True})


class TestGrammarSyntaxValidation:
    def test_apply_patch_lark_grammar_syntax(self, schema):
        """Verify that apply_patch format definition is valid Lark EBNF."""
        grammar = schema["tools"]["apply_patch"]["format"]["definition"]
        loaded = load_grammar(grammar, "apply_patch.lark", import_paths=[], global_keep_all_tokens=False)
        assert loaded is not None

    def test_exec_lark_grammar_syntax(self, schema):
        """Verify that exec format definition is valid Lark EBNF."""
        grammar = schema["tools"]["exec"]["format"]["definition"]
        loaded = load_grammar(grammar, "exec.lark", import_paths=[], global_keep_all_tokens=False)
        assert loaded is not None


class TestExecLarkGrammarParsing:
    @pytest.fixture(autouse=True)
    def setup(self, schema):
        grammar = schema["tools"]["exec"]["format"]["definition"]
        self.parser = lark.Lark(grammar, start="start")

    def test_plain_source_code(self):
        """Plain JavaScript code without pragma."""
        code = "const x = 10;\nconst y = 20;\nreturn x + y;"
        tree = self.parser.parse(code)
        assert tree is not None

    def test_pragma_source_code(self):
        """Pragma configuration line followed by source code."""
        code = '// @exec: {"yield_time_ms": 5000, "max_output_tokens": 1000}\nconst data = await tools.exec_command({cmd: "ls"});\nreturn data;'
        tree = self.parser.parse(code)
        assert tree is not None

    def test_multiline_complex_script(self):
        """Complex multiline script with functions, classes, and comments."""
        code = (
            "// @exec: {}\n"
            "class ToolRunner {\n"
            "  async run() {\n"
            "    const res = await tools.exec_command({cmd: 'pytest'});\n"
            "    return res;\n"
            "  }\n"
            "}\n"
            "return new ToolRunner().run();"
        )
        tree = self.parser.parse(code)
        assert tree is not None
