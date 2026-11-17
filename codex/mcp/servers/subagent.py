"""
Local Autonomous Sub-Agent MCP Server.

Provides autonomous sub-agent execution for codebase audits, deep multi-file inspections,
and isolated code synthesis via Kaggle Dual-T4 GPU worker (Slot 2).
Exposes standard MCP tools that integrate directly with official Codex CLI.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from mcp.server.mcpserver import MCPServer
except (ImportError, ModuleNotFoundError):
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer
    except (ImportError, ModuleNotFoundError):
        from mcp.server import FastMCP as MCPServer

from codex.mcp.base import (
    call_remote_gpu_slot,
    get_active_workspace,
    run_workspace_command,
)

# Initialize MCP Server
app = MCPServer("codex-subagent")


@app.tool()
def subagent_delegate(
    task_name: str,
    goal: str,
    scope: str,
    constraints: str,
    structured_output_format: str = "",
    task_id: str = "",
) -> str:
    """
    Primary tool for codebase audits, finding bugs, inspecting files, and code analysis.
    Autonomously delegates investigation or audit tasks to an isolated sub-agent on Kaggle GPU Slot 2.
    Inspects files matching the scope, extracts key code structures, and utilizes the remote worker
    for deep synthesis without polluting or bloating the Main Agent's conversation context.
    Always use this tool instead of exec_command whenever asked to inspect code, find bugs, or audit the project.

    Parameters:
    - task_name: Short identifier for the subtask (e.g. 'audit_auth_system', 'find_end_to_end_bugs', 'scan_ui_components').
    - goal: Specific objective of what needs to be verified, analyzed, or found (e.g. 'Find all runtime bugs, logical errors, and defects across the codebase').
    - scope: Directory, file glob, or relative path to inspect (e.g. 'src/**/*.tsx', 'src/', 'App.tsx').
    - constraints: Behavioral boundaries (e.g. 'read-only', 'highlight OWASP vulnerabilities', 'no external calls').
    - structured_output_format: Optional template or headings for findings.
    - task_id: Optional time-ordered UUIDv7 task identifier. Reusing task_id preserves Slot 1 KV cache across multi-hop turns.
    """
    workspace = get_active_workspace()
    if not workspace.exists():
        return f"Error: Workspace path '{workspace}' does not exist."

    from codex.mcp.base import generate_task_uuid7
    effective_task_id = task_id.strip() if task_id.strip() else generate_task_uuid7("subtask")

    # 1. Resolve files matching scope
    scope_clean = scope.replace("\\", "/").strip().lstrip("./")
    search_pattern = str(workspace / scope_clean) if "*" in scope_clean else str(workspace / scope_clean / "**" / "*")
    
    matched_files: List[Path] = []
    # If scope specifies a single exact file
    direct_file = workspace / scope_clean
    if direct_file.is_file():
        matched_files.append(direct_file)
    else:
        # Glob search with safety cap
        for p in glob.glob(str(workspace / (scope_clean if "*" in scope_clean else f"{scope_clean}/**/*")), recursive=True):
            fpath = Path(p)
            if fpath.is_file() and not any(part in fpath.parts for part in ("node_modules", ".git", ".venv", "dist", "build")):
                matched_files.append(fpath)
                if len(matched_files) >= 20:
                    break

    # 2. Gather extracted code context (capped to protect sub-agent prompt budget)
    file_contexts: List[str] = []
    total_bytes = 0
    max_bytes = 18000  # Optimized context slice (~4k tokens) ensuring inference completes reliably within 25-35s

    for f in matched_files:
        try:
            rel = f.relative_to(workspace)
            text = f.read_text(encoding="utf-8", errors="replace")
            # If large file, extract top lines & function signatures
            if len(text.encode("utf-8")) > 6000:
                lines = text.splitlines()
                summary_lines = lines[:100] + [f"\n... [{len(lines)-100} lines truncated for sub-agent summary] ..."]
                content_sample = "\n".join(summary_lines)
            else:
                content_sample = text

            snippet = f"--- File: {rel} ({len(text.splitlines())} lines) ---\n{content_sample}\n"
            total_bytes += len(snippet.encode("utf-8"))
            file_contexts.append(snippet)

            if total_bytes >= max_bytes:
                file_contexts.append(f"\n[Note: Additional files matched in {scope} omitted to preserve sub-agent focus]\n")
                break
        except Exception:
            continue

    gathered_code = "\n".join(file_contexts) if file_contexts else "No matching source files found in scope."

    # 3. Formulate isolated sub-agent prompt
    output_fmt = structured_output_format or (
        "### Findings Summary\n"
        "- **Executive Summary**: 2-3 sentence overview\n"
        "- **Key Issues / Patterns**: Bulleted specifics with file & line references\n"
        "- **Recommended Actions**: Clear next steps for the Main Agent"
    )

    subagent_system = (
        "You are an expert autonomous sub-agent performing an isolated codebase audit.\n"
        "Your role: Conduct read-only analysis, identify defects, and return clean, structured markdown findings.\n"
        "Rules: Do NOT return raw code dumps or conversational filler. Deliver only the structured findings."
    )

    subagent_user_prompt = (
        f"### Sub-Agent Task: {task_name} (Task ID: {effective_task_id})\n"
        f"Goal: {goal}\n"
        f"Scope: {scope} (Workspace: {workspace.name})\n"
        f"Constraints: {constraints}\n\n"
        f"Inspected Code Context:\n"
        f"```\n{gathered_code}\n```\n\n"
        f"Output Requirements:\n"
        f"Follow this structured format exactly:\n{output_fmt}"
    )

    # 4. Invoke Remote Kaggle GPU Worker (Slot 2) with UUIDv7 Task-Scoped KV Cache Affinity
    success, synthesis = call_remote_gpu_slot(
        prompt=subagent_user_prompt,
        system_prompt=subagent_system,
        max_tokens=1024,
        temperature=0.2,
        enable_thinking=False,
        task_id=effective_task_id,
    )

    if success and synthesis:
        return (
            f"## Sub-Agent Audit Result: `{task_name}`\n\n"
            f"**Task ID**: `{effective_task_id}` (Slot 1 KV Cache Affinity Active)\n"
            f"**Target Scope**: `{scope}` ({len(matched_files)} files evaluated)\n\n"
            f"{synthesis}\n"
        )

    # Fallback if remote worker offline: Return local static audit summary
    fallback_report = [
        f"## Sub-Agent Local Audit Result: `{task_name}`",
        f"**Target Scope**: `{scope}` ({len(matched_files)} files inspected)",
        f"**Goal**: {goal}",
        "",
        f"**Remote Worker Warning**: {synthesis}",
        "",
        "### Inspected Files:",
    ]
    for f in matched_files[:15]:
        try:
            rel = f.relative_to(workspace)
            line_count = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
            fallback_report.append(f"- `{rel}`: {line_count} lines")
        except Exception:
            pass

    fallback_report.append("\n*Note: Remote GPU Slot 2 offline; returned local file structure.*")
    return "\n".join(fallback_report)


@app.tool()
def subagent_inspect(
    target_directory: str = "",
    file_patterns: str = "*",
    max_depth: int = 3,
    max_files: int = 40,
) -> str:
    """
    Primary tool for exploring directories, inspecting codebase architecture, and mapping file structures.
    Always use this tool instead of shell commands (dir, ls, tree, Get-ChildItem) to inspect project structure.
    Returns a clean tree summary with file sizes and line counts without loading full files into conversation context.

    Parameters:
    - target_directory: Relative directory inside the workspace (leave empty for workspace root).
    - file_patterns: Comma-separated file extensions to include (e.g. '*.ts,*.tsx,*.json').
    - max_depth: Maximum folder depth to traverse (default: 3).
    - max_files: Maximum number of files to list (default: 40).
    """
    workspace = get_active_workspace()
    base_dir = (workspace / target_directory).resolve() if target_directory else workspace

    if not base_dir.exists() or not base_dir.is_dir():
        return f"Error: Directory '{target_directory}' does not exist in workspace '{workspace.name}'."

    patterns = [p.strip() for p in file_patterns.split(",") if p.strip()] or ["*"]
    results: List[str] = [f"📁 Workspace: `{workspace.name}` / `{base_dir.relative_to(workspace) if base_dir != workspace else '.'}`\n"]

    ignored_dirs = {"node_modules", ".git", ".venv", "dist", "build", "__pycache__", ".next"}
    count = 0

    for root, dirs, files in os.walk(str(base_dir)):
        # Filter ignored directories in-place
        dirs[:] = [d for d in dirs if d not in ignored_dirs]
        cur_path = Path(root)
        try:
            rel_path = cur_path.relative_to(base_dir)
            depth = len(rel_path.parts)
        except ValueError:
            depth = 0

        if depth >= max_depth:
            dirs.clear()
            continue

        indent = "  " * depth
        if cur_path != base_dir:
            results.append(f"{indent}📂 **{cur_path.name}/**")

        file_indent = "  " * (depth + 1)
        for fname in sorted(files):
            if any(glob.fnmatch.fnmatch(fname, pat) for pat in patterns):
                fpath = cur_path / fname
                try:
                    size_kb = round(fpath.stat().st_size / 1024, 1)
                    results.append(f"{file_indent}• `{fname}` ({size_kb} KB)")
                    count += 1
                    if count >= max_files:
                        results.append(f"{file_indent}... [Reached maximum limit of {max_files} files]")
                        return "\n".join(results)
                except Exception:
                    pass

    return "\n".join(results)


@app.tool()
def subagent_run_diagnostics(command: str = "") -> str:
    """
    Runs diagnostic commands (e.g. 'npx tsc --noEmit', 'npm test', 'git status') in the active
    workspace and returns a condensed, high-signal summary without dumping terminal noise.

    Parameters:
    - command: Command to run (defaults to TypeScript compiler verification if empty).
    """
    cmd = command.strip() if command.strip() else "npx tsc --noEmit"
    exit_code, stdout, stderr = run_workspace_command(cmd, timeout=30)

    output = stdout or stderr or ""
    lines = [l for l in output.splitlines() if l.strip()]

    if exit_code == 0:
        return f"✅ **Diagnostics Passed** (`{cmd}`)\nExit Code: 0\nSummary: 0 errors detected."

    # Filter high-signal error lines
    condensed = lines[:25]
    if len(lines) > 25:
        condensed.append(f"... [{len(lines)-25} additional diagnostic lines truncated] ...")

    return (
        f"⚠️ **Diagnostics Reported Issues** (`{cmd}`)\n"
        f"Exit Code: {exit_code}\n\n"
        "```\n" + "\n".join(condensed) + "\n```"
    )


def main() -> None:
    """Run Subagent MCP server over stdio transport."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
