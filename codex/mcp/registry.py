"""
Central MCP Registry & Server Orchestrator.

Manages registration, lifecycle, and Codex CLI integration for all modular MCP servers.
Enables plug-and-play addition of future MCP servers (Gmail, WhatsApp, Telegram, etc.)
without modifying core proxy or CLI code.
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from codex.config.storage import get_appdata_dir, get_config_path


@dataclass
class MCPServerDescriptor:
    id: str
    name: str
    description: str
    module_path: str
    enabled: bool = True
    capabilities: List[str] = field(default_factory=list)


# Central Registry of modular MCP servers
AVAILABLE_SERVERS: Dict[str, MCPServerDescriptor] = {
    "subagent": MCPServerDescriptor(
        id="subagent",
        name="Local Autonomous Sub-Agent",
        description="Autonomous read-only codebase explorer, AST/file auditor, and Kaggle Slot 2 GPU synthesizer.",
        module_path="codex.mcp.servers.subagent",
        enabled=True,
        capabilities=["subagent_delegate", "subagent_inspect", "subagent_run_diagnostics"],
    ),
    "gmail": MCPServerDescriptor(
        id="gmail",
        name="Gmail Integration MCP",
        description="Search messages, read emails surgically, download attachments to disk, and draft emails without context bloat.",
        module_path="codex.mcp.servers.gmail",
        enabled=True,
        capabilities=[
            "gmail_search_messages",
            "gmail_read_message",
            "gmail_get_attachment",
            "gmail_create_draft",
            "gmail_send_message",
            "gmail_list_drafts",
        ],
    ),
    "web_search": MCPServerDescriptor(
        id="web_search",
        name="Web Search & Fetch MCP",
        description="Multi-engine web search with brand-collapse guard and surgical webpage reader with anti-bloat chunking.",
        module_path="codex.mcp.servers.web_search",
        enabled=True,
        capabilities=["web_search", "web_fetch"],
    ),
    "whatsapp": MCPServerDescriptor(
        id="whatsapp",
        name="WhatsApp Notification & Chat MCP",
        description="Check status, list chats, read message history, search contacts, and send WhatsApp messages.",
        module_path="codex.mcp.servers.whatsapp",
        enabled=True,
        capabilities=[
            "whatsapp_get_status",
            "whatsapp_list_chats",
            "whatsapp_get_chat_history",
            "whatsapp_search_contacts",
            "whatsapp_send_message",
        ],
    ),
    "telegram": MCPServerDescriptor(
        id="telegram",
        name="Telegram Bot & Alert MCP",
        description="Telegram bot integration: check status, send messages and files, poll updates, and search persistent message history.",
        module_path="codex.mcp.servers.telegram",
        enabled=True,
        capabilities=[
            "telegram_get_status",
            "telegram_get_updates",
            "telegram_send_message",
            "telegram_send_file",
            "telegram_search_history",
        ],
    ),
}


class MCPRegistry:
    """Central registry manager for all modular MCP servers."""

    def __init__(self, servers: Optional[Dict[str, MCPServerDescriptor]] = None) -> None:
        self._servers = servers or AVAILABLE_SERVERS

    def list_servers(self) -> List[MCPServerDescriptor]:
        return list(self._servers.values())

    def get_server(self, server_id: str) -> Optional[MCPServerDescriptor]:
        return self._servers.get(server_id)

    def is_enabled(self, server_id: str) -> bool:
        srv = self.get_server(server_id)
        return bool(srv and srv.enabled)

    def get_launch_command(self, server_id: str) -> Tuple[str, List[str]]:
        """Return the executable path and arguments to run the given MCP server over stdio."""
        srv = self.get_server(server_id)
        if not srv:
            raise ValueError(f"Unknown MCP server: {server_id}")

        venv_python = Path(__file__).resolve().parent.parent.parent / ".venv" / "Scripts" / "python.exe"
        py_exe = str(venv_python) if venv_python.exists() else sys.executable
        return py_exe, ["-m", srv.module_path]

    def sync_to_config_toml(self, config_path: Optional[Path] = None) -> None:
        """
        Ensures all enabled MCP servers are declared in config.toml
        under [mcp_servers.<name>].
        """
        cfg = config_path or get_config_path()
        if not cfg.exists():
            return

        text = cfg.read_text(encoding="utf-8")
        updated = False

        for server_id, desc in self._servers.items():
            if not desc.enabled:
                continue

            section_header = f"[mcp_servers.{server_id}]"
            py_exe, args = self.get_launch_command(server_id)
            # Escape backslashes for TOML
            escaped_py = py_exe.replace("\\", "\\\\")
            args_json = ", ".join(f'"{a}"' for a in args)

            if section_header not in text:
                mcp_block = f"\n\n{section_header}\ncommand = \"{escaped_py}\"\nargs = [{args_json}]\n"
                text += mcp_block
                updated = True
            else:
                # Update command if path changed (e.g. moved workspace or fresh clone)
                pattern = rf'(\[{re.escape(f"mcp_servers.{server_id}")}\][^\[]*?\bcommand\s*=\s*)"[^"]*"'
                new_text = re.sub(pattern, rf'\g<1>"{escaped_py}"', text, flags=re.DOTALL)
                if new_text != text:
                    text = new_text
                    updated = True

        if updated:
            cfg.write_text(text, encoding="utf-8")

    def run_server(self, server_id: str) -> None:
        """Dynamically import and run the specified MCP server."""
        srv = self.get_server(server_id)
        if not srv:
            print(f"[!] Error: Unknown MCP server '{server_id}'", file=sys.stderr)
            sys.exit(1)

        try:
            mod = importlib.import_module(srv.module_path)
            if hasattr(mod, "main"):
                mod.main()
            elif hasattr(mod, "app") and hasattr(mod.app, "run"):
                mod.app.run(transport="stdio")
            else:
                print(f"[!] Error: Server module '{srv.module_path}' has no main() or app.run()", file=sys.stderr)
                sys.exit(1)
        except Exception as e:
            print(f"[!] Exception launching MCP server '{server_id}': {e}", file=sys.stderr)
            sys.exit(1)


_GLOBAL_REGISTRY = MCPRegistry()


def get_registry() -> MCPRegistry:
    return _GLOBAL_REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(prog="codex.mcp", description="CodexAssistant Central MCP Orchestrator")
    subparsers = parser.add_subparsers(dest="action")

    # list
    subparsers.add_parser("list", help="List all registered MCP servers")

    # run <server_id>
    run_parser = subparsers.add_parser("run", help="Run an MCP server over stdio")
    run_parser.add_argument("server_id", choices=list(AVAILABLE_SERVERS.keys()), help="ID of the MCP server to run")

    # sync
    subparsers.add_parser("sync", help="Sync enabled MCP servers into config.toml")

    args = parser.parse_args()
    reg = get_registry()

    if args.action == "list":
        print("Registered MCP Servers:")
        for s in reg.list_servers():
            status = "ENABLED" if s.enabled else "DISABLED"
            print(f"  • {s.id:12} [{status:8}] : {s.name} ({s.description})")
    elif args.action == "run":
        reg.run_server(args.server_id)
    elif args.action == "sync":
        reg.sync_to_config_toml()
        print("[+] Synced enabled MCP servers to config.toml.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
