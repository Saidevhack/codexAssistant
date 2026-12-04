"""
CodexAssistant Patch Engine.

Applies file changes encoded in the official Codex Patch Grammar.
Grammar:
  *** Begin Patch
  *** Add File: <path>
  +<added line>
  *** Update File: <path>
  [*** Move to: <new_path>]
  @@
   <context line>
  -<removed line>
  +<added line>
  *** Delete File: <path>
  *** End Patch
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple


def apply_codex_patch(patch_str: str, base_dir: str = ".") -> Tuple[bool, str]:
    """
    Applies a patch in official Codex patch grammar to the filesystem.
    Supports Add File, Delete File, and Update File (with move and @@ hunks).
    """
    if not patch_str or not isinstance(patch_str, str):
        return False, "Error: Empty or non-string patch payload"

    lines = patch_str.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    if not lines:
        return False, "Error: Empty patch"

    try:
        start_idx = next(i for i, line in enumerate(lines) if line.strip() == "*** Begin Patch")
    except StopIteration:
        return False, "Error: Missing '*** Begin Patch' header"

    try:
        end_idx = next(i for i in range(len(lines) - 1, -1, -1) if lines[i].strip() == "*** End Patch")
    except StopIteration:
        return False, "Error: Missing '*** End Patch' footer"

    if start_idx >= end_idx:
        return False, "Error: Malformed patch boundaries"

    patch_lines = lines[start_idx + 1:end_idx]
    modified_files = []

    i = 0
    while i < len(patch_lines):
        line = patch_lines[i]
        if not line.strip():
            i += 1
            continue

        if line.startswith("*** Add File: "):
            rel_path = line[len("*** Add File: "):].strip()
            file_path = Path(base_dir) / rel_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            content_lines = []
            i += 1
            while i < len(patch_lines) and not patch_lines[i].startswith("*** "):
                cline = patch_lines[i]
                if cline.startswith("+"):
                    content_lines.append(cline[1:])
                else:
                    content_lines.append(cline)
                i += 1
            file_path.write_text("\n".join(content_lines) + ("\n" if content_lines else ""), encoding="utf-8")
            modified_files.append(rel_path)
            continue

        elif line.startswith("*** Delete File: "):
            rel_path = line[len("*** Delete File: "):].strip()
            file_path = Path(base_dir) / rel_path
            if file_path.exists():
                file_path.unlink()
            modified_files.append(rel_path)
            i += 1
            continue

        elif line.startswith("*** Update File: "):
            rel_path = line[len("*** Update File: "):].strip()
            file_path = Path(base_dir) / rel_path
            if not file_path.exists():
                return False, f"Error: File to update not found: {rel_path}"

            dest_path = file_path
            i += 1
            if i < len(patch_lines) and patch_lines[i].startswith("*** Move to: "):
                dest_rel = patch_lines[i][len("*** Move to: "):].strip()
                dest_path = Path(base_dir) / dest_rel
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                i += 1

            original_text = file_path.read_text(encoding="utf-8")
            orig_lines = original_text.splitlines()

            # Process @@ hunks
            hunks = []
            current_hunk = []
            while i < len(patch_lines) and not patch_lines[i].startswith("*** "):
                hline = patch_lines[i]
                if hline.startswith("@@"):
                    if current_hunk:
                        hunks.append(current_hunk)
                        current_hunk = []
                else:
                    current_hunk.append(hline)
                i += 1
            if current_hunk:
                hunks.append(current_hunk)

            # Apply each hunk to orig_lines
            for hunk in hunks:
                expected_lines = []
                replacement_lines = []
                for hline in hunk:
                    if hline.startswith("-"):
                        expected_lines.append(hline[1:])
                    elif hline.startswith("+"):
                        replacement_lines.append(hline[1:])
                    elif hline.startswith(" "):
                        expected_lines.append(hline[1:])
                        replacement_lines.append(hline[1:])
                    else:
                        expected_lines.append(hline)
                        replacement_lines.append(hline)

                # Locate expected_lines sequence in orig_lines
                match_idx = -1
                for j in range(len(orig_lines) - len(expected_lines) + 1):
                    if orig_lines[j:j + len(expected_lines)] == expected_lines:
                        match_idx = j
                        break

                if match_idx != -1:
                    orig_lines = orig_lines[:match_idx] + replacement_lines + orig_lines[match_idx + len(expected_lines):]
                else:
                    # Single-line replacement fallback
                    if len(expected_lines) == 1 and expected_lines[0] in orig_lines:
                        idx = orig_lines.index(expected_lines[0])
                        orig_lines = orig_lines[:idx] + replacement_lines + orig_lines[idx + 1:]
                    else:
                        return False, f"Error: Hunk could not be applied to {rel_path}: expected lines not found"

            if dest_path != file_path and file_path.exists():
                file_path.unlink()
            dest_path.write_text("\n".join(orig_lines) + ("\n" if orig_lines else ""), encoding="utf-8")
            modified_files.append(rel_path if dest_path == file_path else f"{rel_path} -> {dest_path.name}")
            continue

        else:
            i += 1

    return True, f"Success. Modified the following files: {', '.join(modified_files)}"
