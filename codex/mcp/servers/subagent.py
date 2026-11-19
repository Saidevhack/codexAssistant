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
    constraints: str = "read-only",
    structured_output_format: str = "",
    task_id: str = "",
    line_range: str = "",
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
    - line_range: Optional line interval (e.g. '1-500', '501-1000') for sequential slicing of large files (>400 lines) to prevent context and KV cache bloat.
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

    # 2. Gather extracted code context with size-aware line slicing
    file_contexts: List[str] = []
    total_bytes = 0
    max_bytes = 32000  # Context slice (~7k tokens) for rich codebase audits
    MAX_LINES_PER_FILE = 500  # Guardrail against monolithic files blowing out KV cache

    # Parse optional line_range (e.g. "1-400", "401-800")
    start_line, end_line = None, None
    if line_range and "-" in line_range:
        parts = line_range.split("-", 1)
        try:
            start_line = max(1, int(parts[0].strip()))
            end_line = int(parts[1].strip())
        except ValueError:
            start_line, end_line = None, None

    for f in matched_files:
        try:
            rel = f.relative_to(workspace)
            raw_lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            total_file_lines = len(raw_lines)

            if start_line is not None and end_line is not None:
                s_idx = start_line - 1
                e_idx = min(total_file_lines, end_line)
                sliced_lines = raw_lines[s_idx:e_idx]
                line_info = f"lines {start_line}-{e_idx} of {total_file_lines}"
            elif total_file_lines > MAX_LINES_PER_FILE:
                sliced_lines = raw_lines[:MAX_LINES_PER_FILE]
                next_start = MAX_LINES_PER_FILE + 1
                next_end = min(total_file_lines, MAX_LINES_PER_FILE * 2)
                line_info = f"lines 1-{MAX_LINES_PER_FILE} of {total_file_lines} (Auto-capped; inspect next chunk via line_range='{next_start}-{next_end}')"
            else:
                sliced_lines = raw_lines
                line_info = f"{total_file_lines} lines"

            text_chunk = "\n".join(sliced_lines)
            snippet = f"--- File: {rel} ({line_info}) ---\n{text_chunk}\n"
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
    sub_temp = float(os.environ.get("MODEL_TEMPERATURE", 0.6))
    success, synthesis = call_remote_gpu_slot(
        prompt=subagent_user_prompt,
        system_prompt=subagent_system,
        max_tokens=4096,
        temperature=sub_temp,
        enable_thinking=False,
        task_id=effective_task_id,
        timeout=180.0,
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
def subagent_web_research(
    task_name: str,
    goal: str,
    search_queries: Optional[List[str]] = None,
    fetch_urls: Optional[List[str]] = None,
    topic: str = "general",
    structured_output_format: str = "",
    task_id: str = "",
) -> str:
    """
    Autonomous web research and reading sub-agent running on isolated Kaggle GPU Slot 1.
    Performs multi-engine web searches (`web_search`) and reads/parses full online documentation,
    articles, papers, or web pages (`web_fetch`) for ANY topic (programming docs, libraries, tutorials,
    troubleshooting, technical specs, or latest news). Synthesizes end-to-end findings with verified
    source links, protecting the Main Agent's context from bloat.

    Parameters:
    - task_name: Short identifier (e.g. 'fastapi_auth_guide', 'react_19_features', 'india_tech_news').
    - goal: The specific research objective or question to answer thoroughly.
    - search_queries: Optional list of 1-3 targeted search queries to discover relevant sources and links.
    - fetch_urls: Optional list of 1-3 direct URLs or documentation links to fetch and read in full.
    - topic: 'general' (default for docs, coding tutorials, API specs, deep web reading) or 'news' (for breaking news and headlines).
    - structured_output_format: Optional template or headings for findings.
    - task_id: Optional UUIDv7 task identifier to maintain Slot 1 KV cache across steps.
    """
    from codex.mcp.base import generate_task_uuid7
    from codex.mcp.servers.web_search import web_search, web_fetch

    effective_task_id = task_id.strip() if task_id.strip() else generate_task_uuid7("web_subtask")

    gathered_context_blocks: List[str] = []

    # 1. Execute live web searches if search_queries are provided
    queries: List[str] = []
    if search_queries:
        if isinstance(search_queries, list):
            queries = [q.strip() for q in search_queries if q.strip()]
        elif isinstance(search_queries, str) and search_queries.strip():
            queries = [search_queries.strip()]

    # If neither queries nor fetch_urls provided, use goal as default search query
    if not queries and not fetch_urls:
        queries = [goal.strip()]

    discovered_urls: List[str] = []
    for q in queries[:3]:
        raw_out = web_search(query=q, topic=topic, max_results=5)
        if raw_out and "no direct articles found" not in raw_out.lower():
            gathered_context_blocks.append(f"--- Search Results for '{q}' ---\n{raw_out}\n")
            # Extract links for potential deep fetch if requested
            for line in raw_out.splitlines():
                if line.strip().startswith("Source: http"):
                    discovered_urls.append(line.split("Source: ", 1)[1].strip())

    # 2. Deep surgical reading with web_fetch if direct URLs are specified
    urls_to_fetch: List[str] = []
    if fetch_urls:
        if isinstance(fetch_urls, list):
            urls_to_fetch = [u.strip() for u in fetch_urls if u.strip()]
        elif isinstance(fetch_urls, str) and fetch_urls.strip():
            urls_to_fetch = [fetch_urls.strip()]

    for u in urls_to_fetch[:3]:
        fetched_text = web_fetch(url=u, partition=1)
        if fetched_text and not fetched_text.startswith("Error:"):
            gathered_context_blocks.append(f"--- Full Webpage Content from '{u}' ---\n{fetched_text}\n")

    gathered_web_context = "\n".join(gathered_context_blocks) if gathered_context_blocks else "No web results or pages retrieved."

    # 3. Formulate isolated sub-agent synthesis prompt
    output_fmt = structured_output_format or (
        "### Findings Summary\n"
        "- **Key Takeaways / Analysis**: Comprehensive, accurate explanation\n"
        "- **Code / Architecture Snippets** (if applicable)\n"
        "- **Verified Sources & Official Links**: Direct URLs used for the findings\n"
    )

    subagent_system = (
        "You are an expert autonomous web research and reading sub-agent.\n"
        "Your role: Analyze web searches and parsed webpage/documentation contents, extract accurate technical details, verify source URLs, and return clean, structured markdown.\n"
        "Rules: Deliver only the structured findings without conversational filler. Never fabricate links or information not present in the retrieved web context."
    )

    subagent_user_prompt = (
        f"### Research Task: {task_name} (Task ID: {effective_task_id})\n"
        f"Goal: {goal}\n"
        f"Topic Domain: {topic}\n\n"
        f"Retrieved Web & Page Context:\n"
        f"```\n{gathered_web_context}\n```\n\n"
        f"Output Requirements:\n"
        f"Follow this structured format exactly:\n{output_fmt}"
    )

    # 4. Invoke Remote Kaggle GPU Worker (Slot 1) with task-scoped KV Cache
    sub_temp = float(os.environ.get("MODEL_TEMPERATURE", 0.6))
    success, synthesis = call_remote_gpu_slot(
        prompt=subagent_user_prompt,
        system_prompt=subagent_system,
        max_tokens=4096,
        temperature=sub_temp,
        enable_thinking=False,
        task_id=effective_task_id,
        timeout=180.0,
    )

    if success and synthesis:
        return (
            f"## Web Research Sub-Agent Result: `{task_name}`\n\n"
            f"**Task ID**: `{effective_task_id}` (Slot 1 KV Cache Affinity Active)\n"
            f"**Topic**: `{topic}` | **Searches**: {len(queries)} | **Pages Read**: {len(urls_to_fetch)}\n\n"
            f"{synthesis}\n"
        )

    # Fallback if synthesis failed: return retrieved raw context directly
    return f"## Web Research Results (Raw):\n\n{gathered_web_context}"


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

    return (
        f"⚠️ **Diagnostics Reported Issues** (`{cmd}`)\n"
        f"Exit Code: {exit_code}\n\n"
        "```\n" + "\n".join(lines) + "\n```"
    )


def resolve_skill_or_plugin_path(name: str) -> Optional[Path]:
    """
    Search and resolve a skill or plugin directory across all standard Codex locations:
    1. %APPDATA%/Assistant/skills (including .system)
    2. ~/.codex/skills (including .system)
    3. %APPDATA%/Assistant/plugins
    4. ~/.codex/plugins (cache, bundled, primary runtime)
    5. %APPDATA%/Assistant/.tmp/plugins/plugins
    6. Active workspace skills
    """
    try:
        from codex.config.storage import get_appdata_dir, get_skills_dir, get_plugins_dir
        appdata_dir = get_appdata_dir()
        skills_dir = get_skills_dir()
        plugins_dir = get_plugins_dir()
    except Exception:
        appdata_dir = Path(os.environ.get("APPDATA", "")) / "Assistant"
        skills_dir = appdata_dir / "skills"
        plugins_dir = appdata_dir / "plugins"

    user_home = Path.home()
    workspace = get_active_workspace()

    search_dirs = [
        skills_dir,
        skills_dir / ".system",
        user_home / ".codex" / "skills",
        user_home / ".codex" / "skills" / ".system",
        plugins_dir,
        plugins_dir / "cache" / "openai-bundled",
        plugins_dir / "cache" / "openai-primary-runtime",
        user_home / ".codex" / "plugins" / "cache" / "openai-bundled",
        user_home / ".codex" / "plugins" / "cache" / "openai-primary-runtime",
        appdata_dir / ".tmp" / "plugins" / "plugins",
        workspace / ".codex" / "skills",
        workspace / "skills",
    ]

    name_clean = name.lower().strip().replace(" ", "-").replace("_", "-")

    # 1. Exact match
    for base in search_dirs:
        if not base.exists():
            continue
        target = base / name_clean
        if target.is_dir():
            return target

    # 2. Substring match
    for base in search_dirs:
        if not base.exists():
            continue
        try:
            for child in base.iterdir():
                if child.is_dir():
                    cname = child.name.lower()
                    if name_clean == cname or name_clean in cname or cname in name_clean:
                        return child
        except Exception:
            continue

    return None


def extract_skill_or_plugin_context(folder: Path, max_bytes: int = 24000) -> str:
    """
    Extract documentation, manifest, and execution scripts from a skill/plugin directory.
    """
    chunks: List[str] = []
    total_bytes = 0

    # 1. Prioritize SKILL.md
    for skill_file in folder.rglob("SKILL.md"):
        try:
            rel = skill_file.relative_to(folder)
            text = skill_file.read_text(encoding="utf-8", errors="replace")
            chunk = f"--- Skill Specification: {rel} ---\n{text}\n"
            total_bytes += len(chunk.encode("utf-8"))
            chunks.append(chunk)
            if total_bytes >= max_bytes:
                return "\n".join(chunks)
        except Exception:
            continue

    # 2. Manifests & READMEs (plugin.json, package.json, README.md)
    for fname in ("plugin.json", "README.md", "package.json"):
        for mfile in folder.rglob(fname):
            try:
                rel = mfile.relative_to(folder)
                text = mfile.read_text(encoding="utf-8", errors="replace")[:3000]
                chunk = f"--- Manifest: {rel} ---\n{text}\n"
                total_bytes += len(chunk.encode("utf-8"))
                chunks.append(chunk)
                if total_bytes >= max_bytes:
                    return "\n".join(chunks)
            except Exception:
                continue

    # 3. Scripts & entrypoints (.py, .js, .mjs, .ps1, .sh)
    for ext in ("*.py", "*.mjs", "*.js", "*.ps1", "*.sh"):
        for sfile in folder.rglob(ext):
            if any(part in sfile.parts for part in ("node_modules", ".git", ".venv", "dist", "build")):
                continue
            try:
                rel = sfile.relative_to(folder)
                text = sfile.read_text(encoding="utf-8", errors="replace")[:2000]
                chunk = f"--- Script Entrypoint: {rel} ---\n{text}\n"
                total_bytes += len(chunk.encode("utf-8"))
                chunks.append(chunk)
                if total_bytes >= max_bytes:
                    return "\n".join(chunks)
            except Exception:
                continue

    return "\n".join(chunks) if chunks else "No documentation or script files found in skill folder."


@app.tool()
def subagent_consult_skill(
    skill_or_plugin: str,
    goal: str,
    target_inputs: str = "",
    task_id: str = "",
) -> str:
    """
    Autonomous sub-agent tool to inspect, read, and synthesize any skill or plugin
    (e.g. 'control-chrome', 'control-in-app-browser', 'pdf', 'spreadsheets', 'documents',
    'presentations', 'imagegen', 'review-agent', 'codex-security').
    Runs in an isolated environment on Kaggle GPU Slot 2 so the Main Agent's conversation context
    and KV cache are NEVER polluted with voluminous skill documentation or plugin boilerplate.
    Returns the exact, practical, drop-in execution recipe, CLI command, or script to accomplish the goal.

    Parameters:
    - skill_or_plugin: Name or keyword of the skill or plugin to read (e.g. 'pdf', 'chrome', 'spreadsheets', 'browser').
    - goal: The specific practical task, question, or goal to achieve (e.g. 'Extract tables from report.pdf to CSV', 'Automate filling a form in Chrome').
    - target_inputs: Optional target file paths, URLs, or parameters (e.g. 'C:/Users/teja9/Downloads/invoice.pdf').
    - task_id: Optional task identifier for KV cache continuity on Kaggle Slot 2.
    """
    from codex.mcp.base import generate_task_uuid7
    effective_task_id = task_id.strip() if task_id.strip() else generate_task_uuid7("skill_consult")

    folder = resolve_skill_or_plugin_path(skill_or_plugin)
    if not folder or not folder.exists():
        available = []
        try:
            from codex.config.storage import get_skills_dir, get_plugins_dir
            s_dir = get_skills_dir()
            if s_dir.exists():
                for s in s_dir.iterdir():
                    if s.is_dir() and s.name != ".system":
                        available.append(f"skill:{s.name}")
                sys_skills = s_dir / ".system"
                if sys_skills.exists():
                    for s in sys_skills.iterdir():
                        if s.is_dir():
                            available.append(f"skill:.system/{s.name}")
            p_dir = get_plugins_dir()
            if p_dir.exists():
                for p in p_dir.glob("*/*"):
                    if p.is_dir():
                        available.append(f"plugin:{p.name}")
        except Exception:
            pass
        avail_str = ", ".join(sorted(set(available))[:25])
        return (
            f"❌ Skill or plugin '{skill_or_plugin}' could not be located on disk.\n"
            f"Available discovered capabilities: {avail_str or 'None'}\n"
            f"Please verify the name or drop the skill folder into %APPDATA%/Assistant/skills."
        )

    # 1. Extract skill context
    docs_context = extract_skill_or_plugin_context(folder)

    # 2. Formulate isolated sub-agent prompt
    subagent_system = (
        "You are an expert autonomous tool, skill, and plugin research sub-agent running in an isolated environment on Kaggle GPU Slot 2.\n"
        "Your objective: Read the provided skill or plugin specification, documentation, interfaces, and scripts, "
        "and synthesize the EXACT PRACTICAL, EXECUTABLE recipe to accomplish the user's specific goal.\n"
        "Rules:\n"
        "- DO NOT dump raw documentation, endless theory, or conversational filler.\n"
        "- Deliver concrete, ready-to-execute instructions for the Main Agent.\n"
        "- Provide exact CLI commands (for exec_command) or drop-in code snippets with all necessary parameters.\n"
        "- Specify exact inputs, flags, output paths, and how the Main Agent verifies the result."
    )

    subagent_user_prompt = (
        f"### Skill / Plugin Consultation Task: `{skill_or_plugin}` (Task ID: {effective_task_id})\n"
        f"**Target Goal**: {goal}\n"
        + (f"**Target Inputs**: {target_inputs}\n" if target_inputs else "")
        + f"**Resolved Location**: `{folder}`\n\n"
        f"### Skill / Plugin Documentation & Interface Specs:\n"
        f"```\n{docs_context}\n```\n\n"
        "### Required Structured Output Format:\n"
        "1. **Executive Practical Summary**: 1-2 sentences on how to achieve the goal using this skill/plugin.\n"
        "2. **Direct Practical Command / Script**: Exact drop-in command or script to execute (using exec_command or terminal).\n"
        "3. **Parameter & Input Specifications**: Meaning of flags and where output files are created.\n"
        "4. **Verification Step**: How to verify that the task succeeded."
    )

    # 3. Invoke Remote Kaggle GPU Worker (Slot 2)
    sub_temp = float(os.environ.get("MODEL_TEMPERATURE", 0.6))
    success, synthesis = call_remote_gpu_slot(
        prompt=subagent_user_prompt,
        system_prompt=subagent_system,
        max_tokens=4096,
        temperature=sub_temp,
        enable_thinking=False,
        task_id=effective_task_id,
        timeout=180.0,
    )

    if success and synthesis:
        return (
            f"## Skill & Plugin Sub-Agent Result: `{skill_or_plugin}`\n\n"
            f"**Resolved Path**: `{folder}`\n"
            f"**Task ID**: `{effective_task_id}` (Slot 2 KV Cache Active)\n"
            f"**Goal**: {goal}\n\n"
            f"{synthesis}\n"
        )

    # Resilient fallback if GPU worker is offline/unreachable: return structured docs slice
    return (
        f"## Skill & Plugin Consultation: `{skill_or_plugin}` (Local Mode)\n\n"
        f"**Resolved Path**: `{folder}`\n"
        f"**Goal**: {goal}\n\n"
        f"### Available Instructions & Interfaces:\n"
        f"```\n{docs_context[:3000]}\n```\n"
    )


@app.tool()
def subagent_read_skill(
    skill_or_plugin: str,
    goal: str,
    target_inputs: str = "",
    task_id: str = "",
) -> str:
    """
    Alias for subagent_consult_skill.
    Autonomously inspects, reads, and synthesizes any skill or plugin on Kaggle GPU Slot 2,
    returning the practical execution instructions directly to the Main Agent.
    """
    return subagent_consult_skill(
        skill_or_plugin=skill_or_plugin,
        goal=goal,
        target_inputs=target_inputs,
        task_id=task_id,
    )



def main() -> None:
    """Run Subagent MCP server over stdio transport."""
    app.run(transport="stdio")


if __name__ == "__main__":
    main()
