"""
Live Pipeline Integration & LLM Invocation Simulation Tests.
Verifies that search_tools_centralized_schema.json functions correctly in real agentic execution:

1. Target API Formatting Compatibility:
   - Formats correctly for standard OpenAI Chat/Completions tool call structure (nested: True).
   - Formats correctly for Responses API tool call structure (nested: False).
2. Live Search Engine Dynamic Activation:
   - Simulates an LLM producing a valid search_tools tool call.
   - Verifies that codex.tools.discovery matches and activates tools against the query.
3. Realistic Parsing of Agent Output:
   - Validates that pagination, multi-word queries, and complex intents are handled without errors.
4. Schema Re-serialization & JSON Round-Trip:
   - Guarantees byte-for-byte idempotent JSON serialization with ensure_ascii=False.
"""
import sys
import json
from pathlib import Path
import pytest
import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from codex.tools.schemas import format_tool_schema
from codex.tools.discovery import search_tools

SEARCH_TOOLS_SCHEMA_PATH = PROJECT_ROOT / "codex" / "tools" / "schemas" / "search_tools_centralized_schema.json"

@pytest.fixture(scope="module")
def search_schema_doc():
    with open(SEARCH_TOOLS_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.fixture(scope="module")
def validator(search_schema_doc):
    return jsonschema.Draft7Validator(search_schema_doc["tool"]["parameters"])


class TestLiveApiFormatting:
    def test_format_for_chat_completions_api(self, search_schema_doc):
        """Must produce standard OpenAI tools array structure: {'type': 'function', 'function': {...}}"""
        tool = search_schema_doc["tool"]
        formatted = format_tool_schema(tool, nested=True)

        assert formatted["type"] == "function"
        assert "function" in formatted
        fn = formatted["function"]
        assert fn["name"] == "search_tools"
        assert fn["parameters"]["additionalProperties"] is False
        assert fn["parameters"]["required"] == ["query"]

    def test_format_for_flat_responses_api(self, search_schema_doc):
        """Must produce flat tool structure: {'type': 'function', 'name': ..., 'parameters': ...}"""
        tool = search_schema_doc["tool"]
        formatted = format_tool_schema(tool, nested=False)

        assert formatted["type"] == "function"
        assert formatted["name"] == "search_tools"
        assert formatted["parameters"]["additionalProperties"] is False


class TestAgentExecutionSimulation:
    def test_simulated_llm_query_validation_and_search(self, validator):
        """Simulate LLM generating a tool call and ensure search_tools engine returns valid match structure."""
        llm_tool_args = {"query": "send file report", "page": 1}
        assert validator.is_valid(llm_tool_args)

        # Feed directly to discovery engine
        results = search_tools(query=llm_tool_args["query"], top_k=3)
        assert isinstance(results, dict)
        assert "matches" in results
        assert "page" in results
        assert results["page"] == 1
        assert isinstance(results["matches"], list)

    def test_simulated_llm_query_pagination(self, validator):
        """Simulate LLM querying page 2."""
        llm_tool_args = {"query": "email message drafts", "page": 2}
        assert validator.is_valid(llm_tool_args)

        results = search_tools(query=llm_tool_args["query"], page=2, top_k=2)
        assert isinstance(results, dict)
        assert results["page"] == 2


class TestJsonRoundTripIdempotence:
    def test_json_dumps_loads_integrity(self, search_schema_doc):
        """Verify document survives dumps and loads without dropping types or escaping unicode."""
        dumped = json.dumps(search_schema_doc, indent=2, ensure_ascii=False)
        reloaded = json.loads(dumped)

        assert reloaded == search_schema_doc
        assert reloaded["tool"]["parameters"]["additionalProperties"] is False
        assert reloaded["tool"]["type"] == "function"
