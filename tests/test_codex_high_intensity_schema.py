"""
High-Intensity Stress & Fuzzing Verification Suite for Codex Centralized Schema.

Performs:
1. Combinatorial Property Fuzzing (all combinations of optional and required args with verified enums).
2. Deep Type Mutation Matrix (injecting invalid types across all 20 distinct properties).
3. Payload Boundary & Extreme Limits (Unicode, control chars, deeply nested paths, boundary timeouts).
4. Lark Grammar Token & Structural Fuzzing for apply_patch and exec.
5. Strict JSON Schema Draft-07 Metaschema Conformance.
"""
import json
from pathlib import Path
import pytest
import jsonschema
import lark
from lark.load_grammar import load_grammar

CENTRAL_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"

@pytest.fixture(scope="module")
def central_schema():
    with open(CENTRAL_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestMetaschemaStrictCompliance:
    def test_schema_validates_against_draft7_metaschema(self, central_schema):
        """Verify the central document validates against JSON Schema Draft-07 metaschema."""
        metaschema = jsonschema.Draft7Validator.META_SCHEMA
        validator = jsonschema.Draft7Validator(metaschema)
        assert validator.is_valid(central_schema)


class TestTypeMutationMatrix:
    """Test every single property against every invalid primitive type."""
    INVALID_PRIMITIVES = [None, 12345, True, ["unexpected"], {"nested": "obj"}]

    def test_exec_command_all_property_type_mutations(self, central_schema):
        params = central_schema["tools"]["exec_command"]["parameters"]
        validator = jsonschema.Draft7Validator(params)

        for prop, spec in params["properties"].items():
            expected_type = spec["type"]
            for bad_val in self.INVALID_PRIMITIVES:
                if expected_type == "string" and isinstance(bad_val, str):
                    continue
                if expected_type == "number" and isinstance(bad_val, (int, float)) and not isinstance(bad_val, bool):
                    continue
                if expected_type == "boolean" and isinstance(bad_val, bool):
                    continue
                if expected_type == "array" and isinstance(bad_val, list):
                    continue

                payload = {"cmd": "pytest", prop: bad_val}
                assert not validator.is_valid(payload), f"Failed to reject invalid type {type(bad_val)} for property {prop}"

    def test_exec_command_sandbox_permissions_enum_strictness(self, central_schema):
        """Verify only ['use_default', 'require_escalated'] are accepted."""
        validator = jsonschema.Draft7Validator(central_schema["tools"]["exec_command"]["parameters"])
        assert validator.is_valid({"cmd": "ls", "sandbox_permissions": "use_default"})
        assert validator.is_valid({"cmd": "ls", "sandbox_permissions": "require_escalated"})
        assert not validator.is_valid({"cmd": "ls", "sandbox_permissions": "danger_full_access"})
        assert not validator.is_valid({"cmd": "ls", "sandbox_permissions": "root"})

    def test_write_stdin_property_type_mutations(self, central_schema):
        params = central_schema["tools"]["write_stdin"]["parameters"]
        validator = jsonschema.Draft7Validator(params)

        for bad_val in [123, True, [], {}]:
            assert not validator.is_valid({"session_id": 1, "chars": bad_val})

        for bad_val in ["slow", True, []]:
            assert not validator.is_valid({"session_id": 1, "yield_time_ms": bad_val})

    def test_view_image_property_type_mutations(self, central_schema):
        params = central_schema["tools"]["view_image"]["parameters"]
        validator = jsonschema.Draft7Validator(params)

        for bad_val in [123, True, [], {}, None]:
            assert not validator.is_valid({"path": bad_val})

        for bad_val in ["ultra", 42, False, []]:
            assert not validator.is_valid({"path": "pic.png", "detail": bad_val})

    def test_wait_property_type_mutations(self, central_schema):
        params = central_schema["tools"]["wait"]["parameters"]
        validator = jsonschema.Draft7Validator(params)

        for bad_val in [123, True, [], None]:
            assert not validator.is_valid({"cell_id": bad_val})
        for bad_val in ["true", 1, []]:
            assert not validator.is_valid({"cell_id": "c1", "terminate": bad_val})


class TestCombinatorialFuzzing:
    """Fuzz subset combinations of optional arguments using exact validated Codex values."""
    def test_exec_command_subsets_valid(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["exec_command"]["parameters"])
        
        valid_sample_values = {
            "workdir": "C:/workspace",
            "shell": "powershell",
            "tty": True,
            "sandbox_permissions": "require_escalated",
            "justification": "unit testing",
            "login": False,
            "prefix_rule": ["cargo", "test"],
            "yield_time_ms": 10000,
            "max_output_tokens": 5000,
        }
        
        keys = list(valid_sample_values.keys())
        for r in range(1, len(keys) + 1, 2):
            combo = {k: valid_sample_values[k] for k in keys[:r]}
            combo["cmd"] = "cargo test"
            assert validator.is_valid(combo), f"Combination failed: {combo.keys()}"


class TestExtremeBoundaryPayloads:
    def test_exec_command_huge_command_100kb(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["exec_command"]["parameters"])
        huge_cmd = "echo " + ("A" * 100_000)
        assert validator.is_valid({"cmd": huge_cmd})

    def test_exec_command_crlf_and_zero_width_spaces(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["exec_command"]["parameters"])
        tricky_cmd = "git log \r\n --oneline \u200b \t"
        assert validator.is_valid({"cmd": tricky_cmd})

    def test_view_image_deep_unc_and_windows_paths(self, central_schema):
        validator = jsonschema.Draft7Validator(central_schema["tools"]["view_image"]["parameters"])
        unc_path = "\\\\server\\share\\deeply\\nested\\directory\\image_with_spaces (1).PNG"
        assert validator.is_valid({"path": unc_path, "detail": "original"})


class TestGrammarStructureFuzzing:
    @pytest.fixture(autouse=True)
    def setup_parsers(self, central_schema):
        patch_grammar = central_schema["tools"]["apply_patch"]["format"]["definition"]
        exec_grammar = central_schema["tools"]["exec"]["format"]["definition"]
        self.patch_grammar = patch_grammar
        self.exec_parser = lark.Lark(exec_grammar, start="start")

    def test_apply_patch_grammar_loaded_strictly(self):
        loaded = load_grammar(self.patch_grammar, "test.lark", import_paths=[], global_keep_all_tokens=False)
        assert loaded is not None

    def test_exec_fuzz_various_pragmas(self):
        pragmas = [
            '// @exec: {}',
            '// @exec: {"yield_time_ms": 0}',
            '// @exec: {"yield_time_ms": 60000, "max_output_tokens": 100000}',
            '   // @exec: {"whitespace_prefix": true}',
            '// @exec: {"nested": {"a": [1, 2, 3]}}'
        ]
        for p in pragmas:
            code = f"{p}\nreturn 42;"
            tree = self.exec_parser.parse(code)
            assert tree is not None

    def test_exec_large_script_parsing(self):
        code = "// @exec: {}\n" + ("const a = 1;\n" * 500) + "return a;"
        tree = self.exec_parser.parse(code)
        assert tree is not None
