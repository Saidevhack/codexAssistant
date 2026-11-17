"""
Stream Receiver for Server-Sent Events (SSE) and Tool Call Accumulation.
Handles raw chunk streaming, reasoning token segregation, fragmented JSON reassembly,
and client connection aborts.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


class StreamReceiver:
    """
    Decodes SSE events and accumulates delta fragments into complete assistant responses
    or structured tool calls.
    """

    def __init__(self, on_token: Optional[Callable[[str], None]] = None):
        self.on_token = on_token
        self.raw_buffer: str = ""
        self.reasoning_buffer: List[str] = []
        self.content_buffer: List[str] = []
        self.tool_calls_accumulator: Dict[int, Dict[str, Any]] = {}
        self.finish_reason: Optional[str] = None

    def feed_sse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Process a single SSE text line (e.g. 'data: {...}').
        Returns the parsed event dict or None if line is keep-alive or malformed.
        """
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            return None

        if stripped == "data: [DONE]":
            return {"type": "done"}

        if stripped.startswith("data:"):
            payload_str = stripped[5:].strip()
            try:
                data = json.loads(payload_str)
                self._process_chunk_data(data)
                return {"type": "chunk", "data": data}
            except json.JSONDecodeError:
                return None

        return None

    def _process_chunk_data(self, data: Dict[str, Any]) -> None:
        """Extract content, reasoning, and tool call deltas."""
        choices = data.get("choices", [])
        if not choices:
            return

        choice = choices[0]
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        delta = choice.get("delta", {})

        # 1. Reasoning content (<think> blocks or native reasoning_content)
        reasoning = delta.get("reasoning_content")
        if reasoning:
            self.reasoning_buffer.append(reasoning)

        # 2. Visible content
        content = delta.get("content")
        if content:
            self.content_buffer.append(content)
            if self.on_token:
                self.on_token(content)

        # 3. Tool call fragments
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                idx = tc.get("index", 0)
                if idx not in self.tool_calls_accumulator:
                    self.tool_calls_accumulator[idx] = {
                        "id": tc.get("id", f"call_{idx}"),
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": "",
                            "arguments": "",
                        },
                    }

                func_delta = tc.get("function", {})
                if "name" in func_delta and func_delta["name"]:
                    self.tool_calls_accumulator[idx]["function"]["name"] = func_delta["name"]
                if "arguments" in func_delta:
                    self.tool_calls_accumulator[idx]["function"]["arguments"] += func_delta["arguments"]

    def get_accumulated_tool_calls(self) -> List[Dict[str, Any]]:
        """
        Return all accumulated tool calls with parsed arguments if valid.
        """
        completed_calls: List[Dict[str, Any]] = []
        for idx in sorted(self.tool_calls_accumulator.keys()):
            tc = self.tool_calls_accumulator[idx]
            raw_args = tc["function"]["arguments"]
            parsed_args = None
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = None

            completed_calls.append({
                "id": tc["id"],
                "type": tc["type"],
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": raw_args,
                    "parsed_arguments": parsed_args,
                },
            })
        return completed_calls

    def get_full_content(self) -> str:
        """Return full text content accumulated across the stream."""
        return "".join(self.content_buffer)

    def get_full_reasoning(self) -> str:
        """Return full reasoning tokens accumulated across the stream."""
        return "".join(self.reasoning_buffer)
