import json
from pathlib import Path
import pytest


@pytest.fixture
def temp_skills_env(tmp_path, monkeypatch):
    appdata_skills = tmp_path / "appdata_skills"
    system_skills = appdata_skills / ".system"
    ws_dir = tmp_path / "workspace"
    ws_skills = ws_dir / ".agents" / "skills"

    # 1. User skill in r0 (Presentations)
    pres_dir = appdata_skills / "presentations"
    (pres_dir / "references").mkdir(parents=True)
    (pres_dir / "scripts").mkdir(parents=True)
    (pres_dir / "SKILL.md").write_text(
        "---\n"
        "name: Presentations\n"
        "description: Read, create or edit PowerPoint PPTX or Google Slides decks.\n"
        "---\n\n"
        "# Presentations\nRead references/template.md and run scripts/build_deck.py.\n",
        encoding="utf-8",
    )
    (pres_dir / "references" / "template.md").write_text("# Template", encoding="utf-8")
    (pres_dir / "scripts" / "build_deck.py").write_text("print('deck')", encoding="utf-8")

    # 2. System skill in r1 (skill-creator)
    sc_dir = system_skills / "skill-creator"
    sc_dir.mkdir(parents=True)
    (sc_dir / "SKILL.md").write_text(
        "---\n"
        "name: skill-creator\n"
        "description: Create or update a Codex skill.\n"
        "---\n\n"
        "# Skill Creator\nFollow core principles.\n",
        encoding="utf-8",
    )

    # 3. Workspace skill overriding or adding a project skill
    ws_pdf = ws_skills / "pdf-audit"
    ws_pdf.mkdir(parents=True)
    (ws_pdf / "SKILL.md").write_text(
        "---\n"
        "name: pdf-audit\n"
        "description: Inspect and extract tables from PDF documents.\n"
        "---\n\n"
        "# PDF Audit\nUse pdfplumber.\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ASSISTANT_APPDATA_DIR", str(tmp_path))
    # Point get_skills_dir() to tmp_path/appdata_skills via monkeypatch
    import codex.config.storage as storage_mod
    monkeypatch.setattr(storage_mod, "get_skills_dir", lambda: appdata_skills)
    return {"appdata": appdata_skills, "workspace": ws_dir}


def test_discover_and_search_skills(temp_skills_env):
    from codex.tools.skills import discover_skills, search_skills

    ws = temp_skills_env["workspace"]
    all_skills = discover_skills(workspace=ws)
    names = [s["name"] for s in all_skills]
    assert "Presentations" in names
    assert "skill-creator" in names
    assert "pdf-audit" in names

    # Search by $SkillName
    res_dollar = search_skills("$Presentations", workspace=ws)
    assert res_dollar["skills"][0]["name"] == "Presentations"
    assert "SKILL.md" in res_dollar["skills"][0]["skill_md_path"]

    # Search by capability keyword
    res_kw = search_skills("powerpoint pptx slides", workspace=ws)
    assert res_kw["skills"][0]["name"] == "Presentations"


def test_read_skill_returns_body_and_resources_and_blocks_traversal(temp_skills_env):
    from codex.tools.skills import read_skill

    ws = temp_skills_env["workspace"]
    res = read_skill("Presentations", workspace=ws)
    assert res["found"] is True
    assert res["name"] == "Presentations"
    assert "# Presentations" in res["content"]
    assert any("build_deck.py" in p for p in res["scripts"])
    assert any("template.md" in p for p in res["references"])

    # Path traversal must be rejected safely
    bad = read_skill("../../etc/passwd", workspace=ws)
    assert bad["found"] is False


def test_discovery_exposes_and_executes_skill_tools(temp_skills_env):
    from codex.tools.discovery import search_tools, execute_tool, is_internal_proxy_tool

    found = search_tools("skill")
    names = [t.get("name") for t in found["tools"]]
    assert "skill_search" in names
    assert "skill_read" in names

    assert is_internal_proxy_tool("skill_search") is True
    assert is_internal_proxy_tool("skill_read") is True

    sr = json.loads(execute_tool("skill_search", {"query": "powerpoint"}))
    assert sr["skills"][0]["name"] == "Presentations"

    rr = json.loads(execute_tool("skill_read", {"skill": "Presentations"}))
    assert rr["found"] is True
    assert "# Presentations" in rr["content"]


def test_instructions_mention_dynamic_skills_and_exec_command():
    from codex.config.storage import load_authoritative_instructions

    instr = load_authoritative_instructions()
    assert "skill_search" in instr
    assert "skill_read" in instr
    assert "exec_command" in instr


def test_read_skill_supports_subfiles_grep_slicing_and_missing_file_hints(temp_skills_env):
    from codex.tools.skills import read_skill
    from codex.tools.discovery import execute_tool

    ws = temp_skills_env["workspace"]

    # 1. Read specific sub-file inside skill bundle
    sub = read_skill("Presentations", workspace=ws, file="references/template.md")
    assert sub["found"] is True
    assert sub["file"] == "references/template.md"
    assert "Template" in sub["content"]

    # 2. Grep across skill bundle
    grepped = read_skill("Presentations", workspace=ws, query="template")
    assert grepped["found"] is True
    assert grepped["mode"] == "grep"
    assert grepped["total_matches"] >= 1

    # 3. Missing sub-file fails fast with available_files & closest_matches
    missing = read_skill("Presentations", workspace=ws, file="references/templat.md")
    assert missing["found"] is False
    assert "available_files" in missing
    assert "closest_matches" in missing
    assert any("template.md" in m for m in missing["closest_matches"])

    # 4. Path traversal inside file= is rejected
    escaped = read_skill("Presentations", workspace=ws, file="../../outside.txt")
    assert escaped["found"] is False

    # 5. Large SKILL.md returns outline + truncated first 80 lines, and start_line/end_line slices cleanly
    big_dir = temp_skills_env["appdata"] / "big-skill"
    big_dir.mkdir(parents=True, exist_ok=True)
    big_lines = ["---", "name: big-skill", "description: Large multi-section skill", "---", "# Overview"]
    big_lines += [f"Line {i}" for i in range(1, 260)]
    big_lines += ["## Deep Section", "Target detail here"]
    (big_dir / "SKILL.md").write_text("\n".join(big_lines), encoding="utf-8")

    big_head = read_skill("big-skill", workspace=ws)
    assert big_head["found"] is True
    assert big_head["truncated"] is True
    assert big_head["next_start_line"] == 81
    assert any(h["heading"] == "## Deep Section" for h in big_head["outline"])

    sliced = json.loads(execute_tool("skill_read", {"skill": "big-skill", "start_line": 260, "end_line": 270}))
    assert sliced["found"] is True
    assert "Target detail here" in sliced["content"]


def test_read_skill_grep_prioritizes_skill_md_and_avoids_bloat(tmp_path, monkeypatch):
    from codex.tools.skills import read_skill
    from codex.tools.discovery import execute_tool
    import codex.config.storage as storage_mod

    appdata_skills = tmp_path / "appdata_skills"
    skill_dir = appdata_skills / "browser-demo"
    (skill_dir / "docs").mkdir(parents=True)
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: browser-demo\ndescription: Browser demo\n---\n\n# Usage\nRun node scripts/client.mjs navigate <url>\n",
        encoding="utf-8",
    )
    (skill_dir / "docs" / "api.json").write_text('{"method": "navigate"}\n', encoding="utf-8")
    (skill_dir / "scripts" / "client.mjs").write_text("// navigate helper\n", encoding="utf-8")

    monkeypatch.setenv("ASSISTANT_APPDATA_DIR", str(tmp_path))
    monkeypatch.setattr(storage_mod, "get_skills_dir", lambda: appdata_skills)

    grepped = read_skill("browser-demo", workspace=tmp_path, query="navigate")
    assert grepped["matches"][0]["file"] == "SKILL.md"

    wire_json = json.loads(execute_tool("skill_read", {"skill": "browser-demo", "query": "navigate"}))
    assert "matches" not in wire_json
    assert "scripts" not in wire_json
    assert "[SKILL.md:" in wire_json["content"]


