"""Shared strict normalizer for Responses and Chat tool definitions."""
from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

class ModelAdapterError(ValueError):
    pass

def validate_tool_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ModelAdapterError('TOOL_NAME_EMPTY')
    name = name.strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', name):
        raise ModelAdapterError(f'INVALID_TOOL_NAME: {name!r}')
    return name

def _canonical(tool_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(tool_spec, dict):
        return None
    fn = tool_spec.get('function')
    if isinstance(fn, dict) and isinstance(fn.get('function'), dict):
        fn = fn['function']
    if not isinstance(fn, dict):
        fn = tool_spec
    raw_name = fn.get('name') or tool_spec.get('name') or tool_spec.get('canonical_name')
    if not raw_name:
        return None
    name = validate_tool_name(raw_name)
    params = fn.get('parameters')
    if params is None:
        params = fn.get('input_schema')
    if params is None:
        params = tool_spec.get('parameters')
    if params is None:
        params = tool_spec.get('input_schema')
    if params is None:
        params = {'type':'object','properties':{}}
    if not isinstance(params, dict) or params.get('type') != 'object':
        raise ModelAdapterError(f'INVALID_TOOL_SCHEMA: {name}')
    if 'properties' in params and not isinstance(params['properties'], dict):
        raise ModelAdapterError(f'INVALID_TOOL_SCHEMA: {name} properties')
    if 'required' in params and not isinstance(params['required'], list):
        raise ModelAdapterError(f'INVALID_TOOL_SCHEMA: {name} required')
    return {'name': name, 'description': str(fn.get('description') or tool_spec.get('description') or ''), 'parameters':params}

def normalize_to_openai_tool(tool_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fn = _canonical(tool_spec)
    return {'type':'function','function':fn} if fn is not None else None

def normalize_to_responses_tool(tool_spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fn = _canonical(tool_spec)
    return {'type':'function', **fn} if fn is not None else None

def _build(specs: List[Dict[str, Any]], normalizer, preserve_order: bool):
    result = []
    seen: Set[str] = set()
    for spec in specs:
        tool = normalizer(spec)
        if tool is None:
            continue
        name = tool.get('name') or tool['function']['name']
        if name in seen:
            raise ModelAdapterError(f'TOOL_NAME_COLLISION: {name}')
        seen.add(name)
        result.append(tool)
    if not preserve_order:
        result.sort(key=lambda x: x.get('name') or x['function']['name'])
    return result

def build_universal_tool_definitions(tool_specs: List[Dict[str, Any]], preserve_order: bool=False) -> List[Dict[str, Any]]:
    return _build(tool_specs, normalize_to_openai_tool, preserve_order)

build_openai_tool_definitions = build_universal_tool_definitions

def build_responses_tool_definitions(tool_specs: List[Dict[str, Any]], preserve_order: bool=False) -> List[Dict[str, Any]]:
    return _build(tool_specs, normalize_to_responses_tool, preserve_order)

def parse_model_tool_call(tool_call_delta: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    func = tool_call_delta.get('function') or {}
    if not isinstance(func, dict):
        raise ModelAdapterError('Tool call function must be an object')
    name = func.get('name')
    raw_args = func.get('arguments', '')
    if raw_args is None or raw_args == '':
        return name, {}, ''
    if isinstance(raw_args, dict):
        return name, raw_args, json.dumps(raw_args)
    if not isinstance(raw_args, str):
        raise ModelAdapterError('Tool arguments must be a JSON object or string')
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return name, None, raw_args  # may be an in-progress streaming fragment
    if not isinstance(parsed, dict):
        raise ModelAdapterError('Tool arguments JSON must decode to an object')
    return name, parsed, raw_args

def format_tool_result_message(tool_call_id: str, name: str, output: Any) -> Dict[str, Any]:
    if not isinstance(output, str):
        try:
            output = json.dumps(output)
        except (TypeError, ValueError):
            output = str(output)
    return {'role':'tool','tool_call_id':tool_call_id,'name':name,'content':output}
