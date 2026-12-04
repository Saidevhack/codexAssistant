"""
Unit, Contract, and Edge-Case Test Suite for Converted SEARCH_TOOLS Centralized Schema.

Verifies:
1. Structural Parity: Top-level keys ('type', 'name', 'description', 'parameters', 'strict') match Codex function tools.
2. Draft-07 Metaschema Conformance: Validates against JSON Schema Draft-07.
3. Security Constraints: Strict 'additionalProperties: False' enforcement.
4. Functional Edge Cases:
   - Valid minimal call (query only).
   - Valid full call (query + page).
   - Invalid calls (missing query, non-string query, non-integer page, extra arbitrary parameters).
   - Boundary tests (empty string query, unicode query, large query, page=0, page negative).
"""
import json
from pathlib import Path
import pytest
import jsonschema

CONVERTED_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "search_tools_centralized_schema.json"
CENTRAL_CODEX_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "codex" / "tools" / "schemas" / "codex_centralized_schema.json"

@pytest.fixture(scope="module")
def search_tools_schema():
    assert CONVERTED_SCHEMA_PATH.exists(), f"File missing at {CONVERTED_SCHEMA_PATH}"
    with open(CONVERTED_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.fixture(scope="module")
def codex_central_schema():
    with open(CENTRAL_CODEX_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestSearchToolsStructuralContract:
    def test_top_level_contract_fields(self, search_tools_schema):
        """Must have document contract metadata."""
        assert search_tools_schema["$schema"] == "http://json-schema.org/draft-07/schema#"
        assert "schema_version" in search_tools_schema
        assert search_tools_schema["engine"] == "codex-cli 0.170.0"
        assert "tool" in search_tools_schema

    def test_tool_definition_keys_match_centralized_pattern(self, search_tools_schema, codex_central_schema):
        """Tool object keys must exactly match the centralized schema pattern (e.g. exec_command)."""
        tool = search_tools_schema["tool"]
        reference_func_tool = codex_central_schema["tools"]["exec_command"]

        expected_keys = {"type", "name", "description", "strict", "parameters"}
        assert set(tool.keys()) == expected_keys
        assert tool["type"] == "function"
        assert tool["name"] == "search_tools"
        assert isinstance(tool["strict"], bool)

    def test_parameters_has_strict_security_bounds(self, search_tools_schema):
        """parameters must declare additionalProperties: false and type: object."""
        params = search_tools_schema["tool"]["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert params["required"] == ["query"]
        assert "query" in params["properties"]
        assert "page" in params["properties"]


class TestSearchToolsDraft7Validation:
    def test_validates_against_draft7_metaschema(self, search_tools_schema):
        params = search_tools_schema["tool"]["parameters"]
        jsonschema.Draft7Validator.check_schema(params)


class TestSearchToolsInputValidationAndEdgeCases:
    @pytest.fixture(autouse=True)
    def setup(self, search_tools_schema):
        self.validator = jsonschema.Draft7Validator(search_tools_schema["tool"]["parameters"])

    def test_valid_minimal_call(self):
        """Minimal invocation with required query only."""
        assert self.validator.is_valid({"query": "run pytest"})

    def test_valid_full_call(self):
        """Full invocation with query and page."""
        assert self.validator.is_valid({"query": "edit python file", "page": 2})

    def test_missing_required_query_rejected(self):
        """Calling without query must fail."""
        assert not self.validator.is_valid({})
        assert not self.validator.is_valid({"page": 1})

    def test_null_query_rejected(self):
        """null query must fail."""
        assert not self.validator.is_valid({"query": None})

    def test_query_wrong_type_rejected(self):
        """Numeric, boolean, or array query must fail."""
        assert not self.validator.is_valid({"query": 12345})
        assert not self.validator.is_valid({"query": True})
        assert not self.validator.is_valid({"query": ["git", "status"]})

    def test_page_wrong_type_rejected(self):
        """String, boolean, or float page must fail."""
        assert not self.validator.is_valid({"query": "test", "page": "1"})
        assert not self.validator.is_valid({"query": "test", "page": True})
        assert not self.validator.is_valid({"query": "test", "page": 1.5})

    def test_extra_arbitrary_properties_strictly_rejected(self):
        """additionalProperties=False must reject unknown injected keys."""
        assert not self.validator.is_valid({"query": "test", "unknown_key": "injected"})
        assert not self.validator.is_valid({"query": "test", "filter": "git"})

    def test_empty_string_and_unicode_boundary(self):
        """Empty query or unicode queries are valid strings."""
        assert self.validator.is_valid({"query": ""})
        assert self.validator.is_valid({"query": "🔍 検索テスト - Unicode and Emojis"})

    def test_large_query_payload_boundary(self):
        """Large text query (10KB) remains valid string."""
        assert self.validator.is_valid({"query": "find tool " * 1000})

    def test_boundary_page_numbers(self):
        """Integer boundary values."""
        assert self.validator.is_valid({"query": "test", "page": 0})
        assert self.validator.is_valid({"query": "test", "page": -1})
        assert self.validator.is_valid({"query": "test", "page": 999999})
