import json
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex.proxy.handler import (
    extract_assistant_reasoning_and_content,
    sanitize_upstream_request,
)
from codex.proxy.stream import (
    GATEWAY_REASONING_CACHE,
    iter_sse_blocks,
    transform_responses_stream,
)


def test_extract_assistant_reasoning_from_markdown_divider():
    text = (
        "> 💭 Thinking:\n"
        "> The user wants to know current news.\n"
        "> Let's search using the web_search tool.\n"
        "\n---\n\n"
        "Here are today's top stories in India."
    )
    reasoning, content = extract_assistant_reasoning_and_content(text)
    assert reasoning is not None
    assert "The user wants to know current news." in reasoning
    assert "Let's search using the web_search tool." in reasoning
    assert ">" not in reasoning  # blockquote markers stripped
    assert content == "Here are today's top stories in India."


def test_extract_assistant_reasoning_from_tool_banner():
    text = (
        "> 💭 Thinking:\n"
        "> Let's check the time first.\n"
        "\n⚙️ **Calling tool:** `clock__curr_time`...\n"
    )
    reasoning, content = extract_assistant_reasoning_and_content(text)
    assert reasoning is not None
    assert "Let's check the time first." in reasoning
    assert ">" not in reasoning
    assert content == ""


def test_extract_assistant_reasoning_from_pure_blockquotes():
    text = (
        "> 💭 Thinking:\n"
        "> Step 1: analyze requirement\n"
        "> Step 2: plan implementation"
    )
    reasoning, content = extract_assistant_reasoning_and_content(text)
    assert reasoning is not None
    assert "Step 1: analyze requirement" in reasoning
    assert "Step 2: plan implementation" in reasoning
    assert content == ""


def test_sanitize_upstream_request_attaches_reasoning_content_responses_api():
    req = {
        "model": "gpt-5.5",
        "input": [
            {"role": "user", "content": "What is the time?"},
            {
                "role": "assistant",
                "content": (
                    "> 💭 Thinking:\n"
                    "> Check clock.\n"
                    "---\n"
                    "It is 5 PM."
                ),
            },
        ],
    }

    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_high|>",
        guidance="",
        thinking_on=True,
        effort="high",
        active_model="qwen36-35b",
    )
    sanitized = json.loads(sanitized_bytes.decode("utf-8"))
    items = sanitized.get("input", [])
    assistant_items = [it for it in items if it.get("role") == "assistant"]
    assert len(assistant_items) == 1
    asst = assistant_items[0]
    assert asst.get("reasoning_content") == "Check clock."
    assert asst.get("content") == "It is 5 PM."


def test_sanitize_upstream_request_attaches_reasoning_content_chat_completions():
    req = {
        "model": "gpt-5.5",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": (
                    "> 💭 Thinking:\n"
                    "> Greet user warmly.\n"
                    "---\n"
                    "Hello! How can I help?"
                ),
            },
        ],
    }

    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/chat/completions",
        think_tag="<|think_high|>",
        guidance="",
        thinking_on=True,
        effort="high",
        active_model="qwen36-35b",
    )
    sanitized = json.loads(sanitized_bytes.decode("utf-8"))
    messages = sanitized.get("messages", [])
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    asst = assistant_msgs[0]
    assert asst.get("reasoning_content") == "Greet user warmly."
    assert asst.get("content") == "Hello! How can I help?"


def test_sanitize_upstream_request_preserves_pure_thinking_content_list_responses_api():
    """
    When Codex CLI sends assistant content as a list of parts containing only thinking,
    the assistant item must NOT be dropped from clean_input.
    Its reasoning_content must be rehydrated so Slot 0's KV cache is 100% preserved.
    """
    msg_id = "msg_think_9999"
    raw_reasoning = "Step 1: Discover coding tools.\nStep 2: Synthesize findings."
    GATEWAY_REASONING_CACHE[msg_id] = raw_reasoning

    req = {
        "model": "gpt-5.5",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hey what tools as u have for codong"}]},
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": (
                            "> 💭 **Thinking:**\n"
                            "> Step 1: Discover coding tools.\n"
                            "> Step 2: Synthesize findings."
                        ),
                    }
                ],
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "name": "call_tool",
                "arguments": json.dumps({"tool_name": "search_tools", "arguments": {"query": "coding"}}),
            },
        ],
    }

    sanitized_bytes = sanitize_upstream_request(
        req_json=req,
        path="/v1/responses",
        think_tag="<|think_high|>",
        guidance="",
        thinking_on=True,
        effort="high",
        active_model="qwen36-35b",
    )
    sanitized = json.loads(sanitized_bytes.decode("utf-8"))
    items = sanitized.get("input", [])
    assistant_items = [it for it in items if it.get("role") == "assistant"]
    assert len(assistant_items) == 1, f"Expected assistant item to be preserved, got items: {items}"
    asst = assistant_items[0]
    # Byte-for-byte exact reasoning from cache
    assert asst.get("reasoning_content") == raw_reasoning
    assert asst.get("type") == "message"

