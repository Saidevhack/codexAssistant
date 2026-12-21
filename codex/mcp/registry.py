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
from typing import Any, Dict, List, Optional, Tuple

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

    def _project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    def _env_block(self, server_id: str) -> str:
        """TOML subtable so the venv python can import the assistant packages.

        The Codex app spawns MCP servers with an arbitrary CWD and no
        PYTHONPATH, so every generated section carries an explicit env block.
        """
        root = str(self._project_root())
        return f"\n[mcp_servers.{server_id}.env]\nPYTHONPATH = '{root}'\n"

    def _ensure_env_block(self, text: str, server_id: str) -> Tuple[str, bool]:
        """Idempotently ensure [mcp_servers.<id>.env] with a current PYTHONPATH exists."""
        env_header = f"[mcp_servers.{server_id}.env]"
        root = str(self._project_root())
        if env_header in text:
            pattern = rf"(\[{re.escape(env_header)}\][^\[]*?PYTHONPATH\s*=\s*)(?:\"[^\"]*\"|\'[^\']*\')"
            new_text = re.sub(pattern, lambda m: f"{m.group(1)}'{root}'", text, flags=re.DOTALL)
            return new_text, new_text != text
        # Section exists but no env block: insert it right after the main section.
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.strip() == f"[mcp_servers.{server_id}]":
                break
        else:
            return text, False
        j = i + 1
        while j < len(lines) and not lines[j].lstrip().startswith("["):
            j += 1
        lines[j:j] = [f"\n[mcp_servers.{server_id}.env]\n", f"PYTHONPATH = '{root}'\n"]
        return "".join(lines), True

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
                mcp_block = f"\n\n{section_header}\ncommand = '{py_exe}'\nargs = [{args_json}]\n" + self._env_block(server_id)
                text += mcp_block
                updated = True
            else:
                pattern = rf'(\[{re.escape(f"mcp_servers.{server_id}")}\][^\[]*?\bcommand\s*=\s*)(?:"[^"]*"|\'[^\']*\')'
                new_text = re.sub(pattern, lambda m: f"{m.group(1)}'{py_exe}'", text, flags=re.DOTALL)
                if new_text != text:
                    text = new_text
                    updated = True
                text, env_updated = self._ensure_env_block(text, server_id)
                if env_updated:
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
    sync_parser = subparsers.add_parser("sync", help="Sync enabled MCP servers into config.toml")
    sync_parser.add_argument("--target", default=None, help="Explicit config.toml path (default: resolved via CODEX_HOME/AppData)")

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
        target = Path(args.target).expanduser().resolve() if getattr(args, "target", None) else None
        reg.sync_to_config_toml(target)
        print(f"[+] Synced enabled MCP servers to {target or get_config_path()}.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
