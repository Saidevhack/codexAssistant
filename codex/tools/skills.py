"""
Dynamic Skill Discovery & Execution Support for Codex CLI SKILL.md Bundles.

Discovers skills on-demand from %APPDATA%/Assistant/skills (including .system/)
and workspace .agents/skills or .codex/skills without bloating Token 0.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import codex.config.storage as _storage


def get_skill_roots(workspace: Optional[Path] = None) -> List[Path]:
    """Return ordered skill roots: workspace-local first, then AppData r0 and .system r1."""
    ws = Path(workspace) if workspace else Path(os.environ.get("ASSISTANT_WORKSPACE") or os.getcwd())
    appdata_skills = _storage.get_skills_dir()
    candidates = [
        ws / ".agents" / "skills",
        ws / ".codex" / "skills",
        appdata_skills,
        appdata_skills / ".system",
    ]
    roots: List[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _parse_skill_frontmatter(text: str, fallback_name: str) -> Tuple[str, str]:
    """Extract (name, description) from YAML frontmatter with safe fallback."""
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---", text, re.DOTALL)
    if not match:
        return fallback_name, ""

    fm_text = match.group(1)
    parsed: Dict[str, Any] = {}
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(fm_text)
        if isinstance(data, dict):
            parsed = data
    except Exception:
        for line in fm_text.splitlines():
            if ":" in line and not line.startswith((" ", "\t")):
                k, v = line.split(":", 1)
                parsed[k.strip()] = v.strip().strip("\"'")

    name = str(parsed.get("name") or fallback_name).strip()
    desc = str(parsed.get("description") or "").strip()
    return name, desc


def discover_skills(workspace: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan all skill roots and return lightweight metadata for each SKILL.md."""
    skills: List[Dict[str, Any]] = []
    seen_names: set[str] = set()

    for root in get_skill_roots(workspace=workspace):
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                continue
            try:
                head_text = skill_md.read_text(encoding="utf-8", errors="replace")[:4096]
            except OSError:
                continue
            name, desc = _parse_skill_frontmatter(head_text, entry.name)
            norm_key = name.lower()
            if norm_key in seen_names:
                continue
            seen_names.add(norm_key)
            skills.append({
                "name": name,
                "folder": entry.name,
                "description": desc,
                "skill_dir": str(entry.resolve()),
                "skill_md_path": str(skill_md.resolve()),
            })
    return skills


def search_skills(
    query: str,
    limit: int = 5,
    workspace: Optional[Path] = None,
) -> Dict[str, Any]:
    """Search installed SKILL.md bundles by name, $SkillName, or capability keywords."""
    raw_query = (query or "").strip()
    clean_query = raw_query.lstrip("$").strip()
    all_skills = discover_skills(workspace=workspace)

    if not clean_query:
        matched = all_skills[:limit]
        return {"query": raw_query, "total_matches": len(all_skills), "skills": matched}

    q_lower = clean_query.lower()
    q_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_-]+", clean_query) if len(t) >= 2]
    scored: List[Tuple[float, Dict[str, Any]]] = []

    for skill in all_skills:
        s_name = skill["name"].lower()
        s_folder = skill["folder"].lower()
        s_desc = skill["description"].lower()
        name_tokens = set(re.findall(r"[a-zA-Z0-9_-]+", f"{s_name} {s_folder}"))
        desc_tokens = set(re.findall(r"[a-zA-Z0-9_-]+", s_desc))

        score = 0.0
        if q_lower in (s_name, s_folder):
            score += 100.0
        elif q_lower in s_name or q_lower in s_folder:
            score += 40.0
        score += sum(10.0 for tok in q_tokens if tok in name_tokens)
        score += sum(2.0 for tok in q_tokens if tok in desc_tokens)

        if score > 0.0:
            scored.append((score, skill))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored[:limit]]
    return {
        "query": raw_query,
        "total_matches": len(scored),
        "skills": results,
    }


def _collect_skill_resources(skill_dir: Path) -> Dict[str, List[str]]:
    """Collect absolute paths of scripts, references, assets, and other files in a skill bundle."""
    scripts: List[str] = []
    references: List[str] = []
    assets: List[str] = []
    other_files: List[str] = []

    skip_dirs = {"node_modules", ".git", ".venv", "__pycache__"}
    for path in sorted(skill_dir.rglob("*")):
        if not path.is_file() or path.name == "SKILL.md":
            continue
        rel_parts = path.relative_to(skill_dir).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        top = rel_parts[0].lower() if rel_parts else ""
        full_str = str(path.resolve())
        if top == "scripts":
            scripts.append(full_str)
        elif top == "references":
            references.append(full_str)
        elif top == "assets":
            assets.append(full_str)
        else:
            other_files.append(full_str)

    return {
        "scripts": scripts,
        "references": references,
        "assets": assets,
        "other_files": other_files,
    }


def _extract_outline(lines: List[str]) -> List[Dict[str, Any]]:
    """Extract markdown headings with 1-indexed line numbers."""
    outline: List[Dict[str, Any]] = []
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            outline.append({"line": idx, "heading": stripped})
    return outline


def _slice_lines(lines: List[str], start_line: Optional[int], end_line: Optional[int], max_lines: int = 250) -> tuple[str, int, int, bool]:
    """Slice 1-indexed lines cleanly, bounding very large reads."""
    total = len(lines)
    start = max(1, int(start_line)) if start_line is not None else 1
    if end_line is not None:
        end = min(total, max(start, int(end_line)))
    else:
        end = min(total, start + max_lines - 1)
    sliced = "\n".join(lines[start - 1 : end])
    return sliced, start, end, end < total


def _is_text_file(path: Path, max_bytes: int = 250_000) -> bool:
    """Return True if path is a bounded, non-binary text file."""
    try:
        if path.stat().st_size > max_bytes:
            return False
        with path.open("rb") as f:
            return b"\x00" not in f.read(4096)
    except OSError:
        return False


def _grep_skill_bundle(skill_dir: Path, query: str, target_file: Optional[Path] = None, max_matches: int = 25) -> List[Dict[str, Any]]:
    """Search SKILL.md and all non-binary text files in a skill bundle for query matches."""
    files_to_scan: List[Path] = []
    if target_file is not None and target_file.is_file():
        files_to_scan = [target_file]
    else:
        for p in sorted(skill_dir.rglob("*")):
            if p.is_file() and "node_modules" not in p.parts and ".git" not in p.parts and _is_text_file(p):
                files_to_scan.append(p)
        def _grep_priority(path: Path) -> Tuple[int, str]:
            rel_low = str(path.relative_to(skill_dir)).replace("\\", "/").lower()
            if rel_low == "skill.md":
                return (0, rel_low)
            if path.suffix.lower() in (".md", ".txt", ".rst"):
                return (1, rel_low)
            if path.suffix.lower() == ".json":
                return (3, rel_low)
            return (2, rel_low)
        files_to_scan.sort(key=_grep_priority)

    q_clean = query.strip()
    tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_-]+", q_clean) if len(t) >= 2]
    try:
        rx = re.compile(q_clean, re.IGNORECASE)
    except re.error:
        rx = None

    matches: List[Dict[str, Any]] = []
    for fpath in files_to_scan:
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        rel = str(fpath.relative_to(skill_dir)).replace("\\", "/")
        last_hit = -10
        for idx, line in enumerate(lines, 1):
            hit = bool(rx.search(line)) if rx else (q_clean.lower() in line.lower())
            if not hit and len(tokens) > 1:
                low = line.lower()
                hit = all(tok in low for tok in tokens)
            if hit and idx - last_hit > 2:
                last_hit = idx
                lo = max(1, idx - 2)
                hi = min(len(lines), idx + 2)
                snippet = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(lo, hi + 1))
                matches.append({"file": rel, "line": idx, "snippet": snippet})
                if len(matches) >= max_matches:
                    return matches
    return matches


def read_skill(
    skill: str,
    workspace: Optional[Path] = None,
    file: Optional[str] = None,
    query: Optional[str] = None,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Read SKILL.md (or a sub-file inside the skill bundle), optionally sliced by
    start_line/end_line or filtered by query. Fails fast with available_files on missing files.
    """
    target = (skill or "").strip().lstrip("$")
    if not target:
        return {"found": False, "error": "Skill name or path is required."}

    all_skills = discover_skills(workspace=workspace)
    matched: Optional[Dict[str, Any]] = None

    target_lower = target.lower()
    for s in all_skills:
        if target_lower in (s["name"].lower(), s["folder"].lower()):
            matched = s
            break

    if matched is None:
        try:
            candidate = Path(target).resolve()
            for s in all_skills:
                s_dir = Path(s["skill_dir"]).resolve()
                if candidate == Path(s["skill_md_path"]).resolve() or s_dir in candidate.parents:
                    matched = s
                    break
        except OSError:
            matched = None

    if matched is None:
        return {
            "found": False,
            "error": f"Skill '{skill}' not found in configured skill roots.",
        }

    skill_dir = Path(matched["skill_dir"]).resolve()
    skill_md = Path(matched["skill_md_path"]).resolve()
    resources = _collect_skill_resources(skill_dir)

    target_path = skill_md
    rel_file = "SKILL.md"
    if file and str(file).strip():
        req_file = str(file).strip().lstrip("/\\")
        try:
            resolved_sub = (skill_dir / req_file).resolve()
        except OSError:
            return {"found": False, "error": f"Invalid file path '{file}'."}
        if resolved_sub != skill_dir and skill_dir not in resolved_sub.parents:
            return {"found": False, "error": f"File path '{file}' escapes skill directory."}
        if not resolved_sub.is_file():
            import difflib
            all_rel = [
                str(Path(p).relative_to(skill_dir)).replace("\\", "/")
                for bucket in resources.values()
                for p in bucket
            ]
            closest = difflib.get_close_matches(req_file, all_rel, n=5, cutoff=0.3)
            return {
                "found": False,
                "name": matched["name"],
                "error": f"File '{file}' not found in skill '{matched['name']}'.",
                "closest_matches": closest,
                "available_files": resources,
            }
        target_path = resolved_sub
        rel_file = str(target_path.relative_to(skill_dir)).replace("\\", "/")

    is_targeted_read = bool((query and str(query).strip()) or start_line is not None or end_line is not None)
    base_meta = {
        "found": True,
        "name": matched["name"],
        "description": matched["description"],
        "skill_dir": matched["skill_dir"],
        "skill_md_path": matched["skill_md_path"],
        "file": rel_file,
        **({} if is_targeted_read else resources),
    }

    if query and str(query).strip():
        matches = _grep_skill_bundle(
            skill_dir,
            str(query).strip(),
            target_file=target_path if (file and str(file).strip()) else None,
        )
        summary = "\n\n".join(f"[{m['file']}:{m['line']}]\n{m['snippet']}" for m in matches)
        return {
            **base_meta,
            "mode": "grep",
            "query": str(query).strip(),
            "total_matches": len(matches),
            "matches": matches,
            "content": summary or f"No matches for '{query}' in skill '{matched['name']}'.",
        }

    raw_text = target_path.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_lines = len(lines)

    is_large = total_lines > 120 or len(raw_text) > 4000
    if start_line is not None or end_line is not None or is_large:
        max_chunk = 80 if (start_line is None and end_line is None and is_large) else 250
        content, s_ln, e_ln, truncated = _slice_lines(lines, start_line, end_line, max_lines=max_chunk)
        result = {
            **base_meta,
            "content": content,
            "start_line": s_ln,
            "end_line": e_ln,
            "total_lines": total_lines,
            "truncated": truncated,
        }
        if start_line is None and end_line is None and is_large:
            result["outline"] = _extract_outline(lines)
        if truncated:
            result["next_start_line"] = e_ln + 1
            result["hint"] = "Truncated to keep context compact. Use skill_read(..., query='...') or start_line/end_line to read specific sections."
        return result

    return {
        **base_meta,
        "content": raw_text,
        "total_lines": total_lines,
        "truncated": False,
    }
