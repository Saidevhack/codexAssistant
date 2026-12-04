"""
Generate the Expanded Centralized Schema Catalog.
Standardizes and validates all remaining tools discovered in the Codex engine:
- Git & Worktrees: create_worktree, attach_worktree, archive_worktree, restore_worktree, get_worktree_creation_status
- Dev Environment & Panes: open_in_codex, read_thread_terminal, load_workspace_dependencies
- Documents & Publishing: compile_latex_document, create_latex_project
- Web & Visual: web__run, imagegen
- Core Coding (Existing): exec_command, apply_patch, write_stdin, view_image, exec, wait
- Discovery Gateway: search_tools
"""
import zstandard as zstd
import glob, os, json, io
from pathlib import Path

files = glob.glob(os.path.expanduser('~/.codex/sessions/**/*.jsonl.zst'), recursive=True)

# 1. Load existing core centralized schema
central_path = Path('codex/tools/schemas/codex_centralized_schema.json')
with open(central_path, 'r', encoding='utf-8') as f:
    central_doc = json.load(f)

existing_tools = central_doc['tools']

# 2. Extract remaining tools from official Codex session rollouts
raw_tools_found = {}
for f in sorted(files, key=os.path.getmtime, reverse=True)[:20]:
    try:
        with open(f, 'rb') as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding='utf-8'):
                    record = json.loads(line)
                    payload = record.get('payload', {})
                    if isinstance(payload, dict):
                        for t in payload.get('tools', []):
                            if t.get('type') == 'namespace':
                                for sub in t.get('tools', []):
                                    name = sub.get('name')
                                    if name and name not in raw_tools_found:
                                        raw_tools_found[name] = sub
                            else:
                                name = t.get('name')
                                if name and name not in raw_tools_found:
                                    raw_tools_found[name] = t
    except Exception:
        pass

# Target tools to incorporate into the centralized catalog
TARGET_ADDITIONS = [
    'create_worktree',
    'attach_worktree',
    'archive_worktree',
    'restore_worktree',
    'get_worktree_creation_status',
    'open_in_codex',
    'read_thread_terminal',
    'load_workspace_dependencies',
    'compile_latex_document',
    'create_latex_project',
    'attach_artifact',
    'remove_artifact',
    'list_projects',
    'run',
    'imagegen'
]

# Standardize each target tool to match the centralized Draft-07 format
for name in TARGET_ADDITIONS:
    if name in raw_tools_found:
        raw_t = raw_tools_found[name]
        # Clean and standardize
        t_type = raw_t.get('type', 'function')
        t_desc = raw_t.get('description', '')
        t_params = raw_t.get('parameters', {'type': 'object', 'properties': {}})
        if isinstance(t_params, dict):
            t_params['additionalProperties'] = False
        
        standardized = {
            'type': t_type,
            'name': name,
            'description': t_desc,
            'strict': False,
            'parameters': t_params
        }
        existing_tools[name] = standardized
        print(f'Incorporated into centralized schema: {name}')

# Save updated centralized catalog
central_doc['tools'] = existing_tools
with open(central_path, 'w', encoding='utf-8') as f:
    json.dump(central_doc, f, indent=2, ensure_ascii=False)

print(f'\nTotal tools in updated centralized schema: {len(existing_tools)}')
