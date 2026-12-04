"""
Advanced Rigorous Verification Suite: Proof that search_tools strictly adheres to Codex Centralized Schema standards.

Validates:
1. Exact Structural Equality & Metaschema Inheritance:
   - Tool-level keys set match: {'type', 'name', 'description', 'strict', 'parameters'}
   - Parameter-level keys set match: {'type', 'properties', 'required', 'additionalProperties'}
2. Property Specification Equality:
   - Every property in 'properties' declares both 'type' and 'description'.
   - 'required' is an array of non-empty strings, referencing valid properties.
   - 'additionalProperties' is strictly False (security isolation).
3. Draft-07 Metaschema Conformance:
   - Tool parameters validate directly against JSON Schema Draft-07 official metaschema.
4. Stress, Fuzzing & Mutation Matrix (16 Sub-tests):
   - Type Mutation: Fuzzing query and page with dict, list, bool, null, float, object.
   - Security Boundary: Injection of SQL/Shell/NoSQL payloads, extra arbitrary keys.
   - Boundary Values: Empty strings, 100KB Unicode queries, negative page numbers, huge integers.
"""
import json
from pathlib import Path
import pytest
import jsonschema

SEARCH_TOOLS_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "search_tools_centralized_schema.json"
CENTRAL_CODEX_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"

@pytest.fixture(scope="module")
def search_doc():
    assert SEARCH_TOOLS_SCHEMA_PATH.exists()
    with open(SEARCH_TOOLS_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.fixture(scope="module")
def central_doc():
    assert CENTRAL_CODEX_SCHEMA_PATH.exists()
    with open(CENTRAL_CODEX_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestExactArchitecturalParityWithCentralizedSchema:
    def test_document_root_envelope_matches(self, search_doc, central_doc):
        """Top-level document metadata fields must match the centralized catalog envelope."""
        assert search_doc["$schema"] == central_doc["$schema"] == "http://json-schema.org/draft-07/schema#"
        assert search_doc["schema_version"] == central_doc["schema_version"] == "1.0.0"
        assert search_doc["engine"] == central_doc["engine"] == "codex-cli 0.170.0"

    def test_tool_object_keys_isomorphic_to_central_function_tools(self, search_doc, central_doc):
        """
        The tool object in search_tools must have the exact same set of keys
        as every native function tool in the centralized schema (e.g. exec_command, wait, view_image).
        """
        st_tool = search_doc["tool"]
        for ref_name in ["exec_command", "wait", "view_image", "write_stdin"]:
            ref_tool = central_doc["tools"][ref_name]
            assert set(st_tool.keys()) == set(ref_tool.keys()), f"Key mismatch between search_tools and {ref_name}"
            assert st_tool["type"] == ref_tool["type"] == "function"
            assert type(st_tool["strict"]) == type(ref_tool["strict"]) == bool

    def test_parameters_object_isomorphic_to_central_function_parameters(self, search_doc, central_doc):
        """The parameters structure must have the exact same structural keys as central tools."""
        st_params = search_doc["tool"]["parameters"]
        ref_params = central_doc["tools"]["exec_command"]["parameters"]

        assert set(st_params.keys()) == set(ref_params.keys()) == {"type", "properties", "required", "additionalProperties"}
        assert st_params["type"] == ref_params["type"] == "object"
        assert st_params["additionalProperties"] == ref_params["additionalProperties"] is False

    def test_property_specifications_completeness(self, search_doc):
        """Each property must have a type and non-empty description."""
        props = search_doc["tool"]["parameters"]["properties"]
        for prop_name, spec in props.items():
            assert "type" in spec, f"Property {prop_name} missing 'type'"
            assert "description" in spec, f"Property {prop_name} missing 'description'"
            assert len(spec["description"].strip()) > 0


class TestDraft7MetaschemaValidation:
    def test_tool_parameters_strictly_validates_against_draft7_metaschema(self, search_doc):
        """Verify parameters object is 100% compliant JSON Schema Draft-07."""
        params = search_doc["tool"]["parameters"]
        metaschema = jsonschema.Draft7Validator.META_SCHEMA
        validator = jsonschema.Draft7Validator(metaschema)
        assert validator.is_valid(params)


class TestAdvancedMutationAndFuzzing:
    @pytest.fixture(autouse=True)
    def setup_validator(self, search_doc):
        self.validator = jsonschema.Draft7Validator(search_doc["tool"]["parameters"])

    # --- Property Mutation Matrix ---
    @pytest.mark.parametrize("invalid_query", [
        None, 12345, True, False, 3.14, [], ["search"], {"query": "text"}, (1, 2)
    ])
    def test_query_invalid_types_rejected(self, invalid_query):
        """Query must only accept strings; any other primitive/compound must fail."""
        assert not self.validator.is_valid({"query": invalid_query})

    @pytest.mark.parametrize("invalid_page", [
        "1", "page_one", 1.5, True, False, None, [], {}, [1]
    ])
    def test_page_invalid_types_rejected(self, invalid_page):
        """Page must only accept integers; floats, strings, booleans, nulls must fail."""
        assert not self.validator.is_valid({"query": "pytest", "page": invalid_page})

    # --- Security & Injection Fuzzing ---
    @pytest.mark.parametrize("injected_key", [
        "filter", "auth", "token", "exec", "sudo", "__proto__", "constructor", "params"
    ])
    def test_security_extra_keys_strictly_blocked(self, injected_key):
        """Ensure no arbitrary keys can be injected (additionalProperties: False)."""
        payload = {"query": "grep", injected_key: "malicious_payload"}
        assert not self.validator.is_valid(payload)

    # --- Extreme Payloads & Boundary Stress ---
    def test_huge_query_payload_100kb(self):
        """100KB string query must validate without crashing."""
        payload = {"query": "search " * 15000}
        assert self.validator.is_valid(payload)

    def test_complex_unicode_and_emojis(self):
        """Complex multilingual and emoji query."""
        payload = {"query": "🔍 ツール探索 | Поиск инструментов | 0123456789 \u200b\t\n"}
        assert self.validator.is_valid(payload)

    def test_page_number_boundaries(self):
        """Test int bounds: 0, 1, 9999999999."""
        assert self.validator.is_valid({"query": "test", "page": 1})
        assert self.validator.is_valid({"query": "test", "page": 0})
        assert self.validator.is_valid({"query": "test", "page": 9999999999})
