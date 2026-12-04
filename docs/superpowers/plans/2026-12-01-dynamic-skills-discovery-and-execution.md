# Dynamic Skills Discovery & Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable zero-Token-0-bloat dynamic discovery, full `SKILL.md` reading, and supporting resource/script resolution (`scripts/`, `references/`, `assets/`) for all Codex CLI skills installed in `%APPDATA%\Assistant\skills` (including `.system/`) and workspace `.agents/skills` / `.codex/skills`.

**Architecture:** Keep `<skills_instructions>` stripped from Token 0 in `codex/proxy/handler.py` so the static KV-cache prefix stays lean. Add a dedicated `codex/tools/skills.py` module that scans configured skill roots dynamically, parses YAML frontmatter (`name`, `description`), ranks matches by query/skill-name, and reads `SKILL.md` + relative `scripts/`/`references/`/`assets/` paths on demand. Expose `skill_search` and `skill_read` through `codex_core_coding_tools_schema.json` and `codex/tools/discovery.py` (`is_internal_proxy_tool` + `execute_tool`), and add a concise 2-line skill trigger rule to `codex/config/instructions.md`.

**Tech Stack:** Python 3.12 (`pathlib`, `re`, `json`), PyYAML (`yaml.safe_load` with lightweight key-value fallback), pytest.

## Global Constraints

- **Zero Token-0 bloat:** Do NOT inject `<skills_instructions>` (`~8.2KB`) into Token 0 `instructions` or `input[]`.
- **No hardcoded skill lists:** Discover skills dynamically from filesystem roots (`get_skills_dir()`, `get_skills_dir() / ".system"`, `<workspace>/.agents/skills`, `<workspace>/.codex/skills`).
- **Progressive disclosure:** `skill_search` returns only lightweight metadata (`name`, `description`, `skill_dir`, `skill_md_path`); `skill_read` returns full `SKILL.md` body + resolved `scripts`/`references`/`assets` paths only when a skill is selected.
- **TDD & Verification:** Follow RED -> GREEN -> REFACTOR for every task and verify against both unit tests and live `%APPDATA%\Assistant\skills`.

## Review Focus

- Skills with multi-line YAML frontmatter or quoted descriptions (or missing frontmatter) must parse cleanly without crashing.
- `$SkillName` lookups (e.g., `$Presentations` or `presentations`) and case-insensitive partial queries (e.g., `"powerpoint slide"`, `"pdf"`) must match the right skill.
- `skill_read` must reject path traversal (`..`) outside discovered skill directories and still work when given either a skill name (`"skill-creator"`) or an exact `SKILL.md` path.
- Supporting files under `scripts/`, `references/`, `assets/` (and nested files like `routing/` in `presentations`) must be listed with absolute paths so `exec_command` can run scripts directly.
- `is_internal_proxy_tool("skill_search")` and `is_internal_proxy_tool("skill_read")` must return `True` so `handler.py` executes them server-side cleanly when Codex CLI returns `unsupported call`.

---

### Task 1: Dynamic Skill Scanner & Reader (`codex/tools/skills.py`)

**Files:**
- Create: `codex/tools/skills.py`
- Test: `tests/test_dynamic_skills.py`

**Interfaces:**
- Produces:
  - `get_skill_roots(workspace: Optional[Path] = None) -> List[Path]`
  - `discover_skills(workspace: Optional[Path] = None) -> List[Dict[str, Any]]`
  - `search_skills(query: str, limit: int = 5, workspace: Optional[Path] = None) -> Dict[str, Any]`
  - `read_skill(skill: str, workspace: Optional[Path] = None) -> Dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_dynamic_skills.py`**

Cover:
1. Frontmatter parsing (`name`, `description`, body) and fallback when frontmatter is absent.
2. `discover_skills` scanning `r0` (`skills/`), `r1` (`skills/.system/`), and workspace `.agents/skills` with workspace precedence.
3. `search_skills` matching `$SkillName`, exact name, and description keywords (ranked highest first).
4. `read_skill` returning full `SKILL.md` text plus resolved `scripts`, `references`, `assets`, and other relative files.

- [ ] **Step 2: Run tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_skills.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'codex.tools.skills'`).

- [ ] **Step 3: Implement `codex/tools/skills.py`**

Implement clean, modular helpers using `get_skills_dir()` from `codex.config.storage`, YAML frontmatter extraction, token/phrase relevance scoring, and safe path resolution.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_skills.py -v`
Expected: PASS.

---

### Task 2: Register `skill_search` & `skill_read` in Tool Gateway (`codex/tools/discovery.py` + Schema)

**Files:**
- Modify: `codex/tools/schemas/codex_core_coding_tools_schema.json`
- Modify: `codex/tools/discovery.py:47-63, 380-415`
- Test: `tests/test_dynamic_skills.py`

**Interfaces:**
- Consumes: `search_skills`, `read_skill` from `codex.tools.skills`
- Produces: `skill_search` and `skill_read` schemas in `codex_core_coding_tools_schema.json`, proxy classification in `is_internal_proxy_tool()`, and dispatch in `execute_tool()`

- [ ] **Step 1: Write failing tests**

Verify:
1. `search_tools("skill")` returns `skill_search` and `skill_read`.
2. `is_internal_proxy_tool("skill_search") is True` and `is_internal_proxy_tool("skill_read") is True`.
3. `execute_tool("skill_search", {"query": "powerpoint"})` and `execute_tool("skill_read", {"skill": "..."})` return valid JSON payloads.

- [ ] **Step 2: Run tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_skills.py -v`
Expected: FAIL.

- [ ] **Step 3: Add schemas & wire dispatch**

Add `skill_search` and `skill_read` to `codex_core_coding_tools_schema.json` and wire both in `codex/tools/discovery.py`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_skills.py -v`
Expected: PASS.

---

### Task 3: Add Concise Dynamic Skill Trigger Rule to `codex/config/instructions.md` & Verify Live

**Files:**
- Modify: `codex/config/instructions.md`
- Sync: `%APPDATA%\Assistant\instructions.md`
- Test: `tests/test_dynamic_skills.py`

- [ ] **Step 1: Add test pinning skill rule in `load_authoritative_instructions()`**
- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Add 2-line Dynamic Skills rule under Section 4 of `codex/config/instructions.md`**

Rule: When the user names `$SkillName` or a task matches a specialized domain (e.g., PDF, PPTX, Excel, browser automation, image generation, skill creation), discover via `search_tools("skill")`, run `skill_search` → `skill_read` to read `SKILL.md` completely, and execute its `scripts/` via `exec_command` (reading `references/` only as needed).

- [ ] **Step 4: Sync AppData (`init_storage` + `codex.probe`), run full pytest suite, and live-smoke-test `skill_search` / `skill_read` against `%APPDATA%\Assistant\skills`**
