"""Helpers for GitHub CLI command guidance."""

from __future__ import annotations

import os


def gh_command_prefix() -> str:
    """Return the sandbox-appropriate GitHub CLI command prefix."""
    if os.getenv("SANDBOX_TYPE", "langsmith").strip().lower() == "langsmith":
        return "GH_TOKEN=dummy gh"
    return "gh"


def gh_command(args: str) -> str:
    """Return a sandbox-appropriate GitHub CLI command example."""
    args = args.strip()
    if not args:
        return gh_command_prefix()
    return f"{gh_command_prefix()} {args}"
