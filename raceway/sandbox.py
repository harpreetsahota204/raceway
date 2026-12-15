"""Per-lane isolation: a macOS sandbox profile and a scrubbed environment.

Each lane's ``claude`` process (and every shell, build and server it starts)
runs under ``sandbox-exec`` with a profile written by ``write_profile``. Inside
it a model can read and write only its own lane workspace; it cannot read the
harness repository, the other lane's workspace, earlier runs, or other Claude
Code sessions' transcripts.

``raceway.race`` writes one profile per lane and wraps the ``claude`` command
with ``wrap``; ``clean_env`` drops API keys and the parent session's variables
from the lane's environment, since Nexus routing lives in ``~/.claude/settings.json``.

Entry points: ``write_profile``, ``wrap``, ``clean_env``, ``check``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

SANDBOX_EXEC: str = "/usr/bin/sandbox-exec"
CLAUDE_PROJECTS: Path = Path.home() / ".claude" / "projects"

# Environment variables passed through to each ``claude`` process. Everything
# else (API keys, tokens, the parent Claude Code session's variables) is dropped.
ENV_ALLOWLIST: tuple[str, ...] = (
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "__CF_USER_TEXT_ENCODING",
)


def project_slug(path: Path) -> str:
    """Returns the folder name Claude Code uses under ``~/.claude/projects`` for a cwd.

    Claude Code replaces every character other than a letter or digit with ``-``.

    Args:
        path: the working directory a session runs in.

    Returns:
        The project folder name.
    """
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def _lit(path: Path) -> str:
    """Quotes a path as an SBPL string literal (same escaping rules as JSON)."""
    return json.dumps(str(path))


def profile(workspace: Path, repo_root: Path, toolkit: Path | None = None) -> str:
    """Builds the SBPL profile for one lane.

    In SBPL the last matching rule wins, so the broad deny comes before the
    narrower allows that carve the lane's own paths back out of it.

    Args:
        workspace: the lane's private workspace.
        repo_root: the harness repository, which holds every lane and its logs.
        toolkit: the lane's harness-controlled config folder (its ``--settings``
            file), read-only: ``claude`` must read it, the model must not edit it.

    Returns:
        The profile text.
    """
    workspace = workspace.resolve()
    repo_root = repo_root.resolve()
    own_project = CLAUDE_PROJECTS / project_slug(workspace)
    deny = "(deny file-read-data file-write*"
    rules = [
        "(version 1)",
        "(allow default)",
        # The whole harness repo, including runs/ with every lane's workspace.
        f"{deny} (subpath {_lit(repo_root)}))",
        # Other Claude Code sessions' transcripts; the lane's own is re-allowed.
        f"{deny} (subpath {_lit(CLAUDE_PROJECTS)}))",
        f"(allow file-read-data file-write* (subpath {_lit(workspace)}))",
        f"(allow file-read-data file-write* (subpath {_lit(own_project)}))",
        # Project-level Claude Code config would load on the model's next
        # turn (hooks, agents, MCP servers); the harness sets those itself.
        f"(deny file-write* (subpath {_lit(workspace / '.claude')}))",
        f"(deny file-write* (literal {_lit(workspace / '.mcp.json')}))",
    ]
    if toolkit is not None:
        # The --settings file lives here, inside the denied repo; claude reads
        # it (and must be able to), but nothing should write it from inside.
        rules.append(f"(allow file-read-data (subpath {_lit(toolkit.resolve())}))")
    rules.append("")
    return "\n".join(rules)


def write_profile(
    path: Path, workspace: Path, repo_root: Path, toolkit: Path | None = None
) -> Path:
    """Writes a lane's profile to ``path`` (outside its workspace) and returns it.

    Args:
        path: where to write the profile.
        workspace: the lane's private workspace.
        repo_root: the harness repository.
        toolkit: the lane's read-only config folder; see ``profile``.

    Returns:
        ``path``.
    """
    path.write_text(profile(workspace, repo_root, toolkit))
    return path


def wrap(cmd: list[str], profile_path: Path) -> list[str]:
    """Prefixes argv so it runs under the given sandbox profile.

    Args:
        cmd: the command to run.
        profile_path: the SBPL profile.

    Returns:
        The sandboxed argv.
    """
    return [SANDBOX_EXEC, "-f", str(profile_path), *cmd]


def clean_env(extra: dict[str, str]) -> dict[str, str]:
    """Returns the environment for a lane's ``claude``: the allowlist plus ``extra``.

    Args:
        extra: variables the harness sets on purpose, e.g. the subagent model.

    Returns:
        A new environment dict.
    """
    env = {key: value for key, value in os.environ.items() if key in ENV_ALLOWLIST}
    return env | extra


def check() -> str | None:
    """Returns an error message if ``sandbox-exec`` can't enforce a profile here."""
    if not Path(SANDBOX_EXEC).exists():
        return f"{SANDBOX_EXEC} not found (macOS only)"
    probe = subprocess.run(
        [SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return None if probe.returncode == 0 else f"sandbox-exec failed: {probe.stderr.strip()}"
