"""Per-lane isolation: a sandbox profile and a scrubbed environment.

Each lane's ``claude`` process (and every shell, build and server it starts)
runs under the platform's sandbox: ``sandbox-exec`` on macOS (an SBPL profile)
or ``bwrap`` / bubblewrap on Linux (a JSON spec turned into bind-mount flags).
Either way the harness repository, the other lanes' workspaces, earlier runs
and other Claude Code sessions' transcripts are blocked, while the lane's own
workspace stays writable.

``raceway.race`` writes one profile per lane and wraps the ``claude`` command
with ``wrap``; ``clean_env`` drops API keys and the parent session's variables
from the lane's environment, since Nexus routing lives in ``~/.claude/settings.json``.

Entry points: ``write_profile``, ``wrap``, ``clean_env``, ``check``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

SANDBOX_EXEC: str = "/usr/bin/sandbox-exec"
BWRAP: str = "bwrap"
# Patched by tests to exercise the Linux backend on a non-Linux host.
PLATFORM: str = sys.platform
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


class _LinuxSpec(TypedDict):
    """The JSON spec the Linux backend writes and ``wrap`` reads back.

    Attributes:
        workspace: resolved lane workspace path.
        repo_root: resolved harness repo path, masked with a tmpfs.
        claude_projects: Claude Code's projects folder, masked with a tmpfs.
        own_project: this lane's folder under ``claude_projects``, bound back.
        toolkit: resolved read-only config folder, or ``None``.
    """

    workspace: str
    repo_root: str
    claude_projects: str
    own_project: str
    toolkit: str | None


def _linux_spec(workspace: Path, repo_root: Path, toolkit: Path | None) -> _LinuxSpec:
    """Builds the JSON spec the Linux backend turns into ``bwrap`` flags.

    Args:
        workspace: the lane's private workspace.
        repo_root: the harness repository, which holds every lane and its logs.
        toolkit: the lane's read-only config folder, or ``None``.

    Returns:
        The spec mapping written to disk by ``write_profile``.
    """
    workspace = workspace.resolve()
    return {
        "workspace": str(workspace),
        "repo_root": str(repo_root.resolve()),
        "claude_projects": str(CLAUDE_PROJECTS),
        "own_project": str(CLAUDE_PROJECTS / project_slug(workspace)),
        "toolkit": str(toolkit.resolve()) if toolkit is not None else None,
    }


def _linux_argv(spec: _LinuxSpec, cmd: list[str]) -> list[str]:
    """Builds the ``bwrap`` argv that confines ``cmd`` to one lane.

    The filesystem is bound read-write (the equivalent of the macOS profile's
    ``(allow default)``), then the harness repo and all Claude Code session
    transcripts are masked with empty tmpfs mounts, and the lane's own
    workspace, session folder and toolkit are bound back over them.

    Args:
        spec: the mapping written by ``write_profile`` on Linux.
        cmd: the command to run inside the sandbox.

    Returns:
        The sandboxed argv.
    """
    workspace = spec["workspace"]
    repo_root = spec["repo_root"]
    toolkit = spec.get("toolkit")
    argv = [
        BWRAP,
        "--die-with-parent",
        # Broad access first; later mounts are layered on top and carve the lane out.
        "--bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        # Hide the harness repo (other lanes, earlier runs) and re-expose this lane.
        "--tmpfs",
        repo_root,
        "--bind",
        workspace,
        workspace,
        # Hide other sessions' transcripts; re-expose only this lane's project folder.
        "--tmpfs",
        spec["claude_projects"],
        "--bind",
        spec["own_project"],
        spec["own_project"],
    ]
    if toolkit is not None:
        # The --settings file: claude reads it, the model can't write it.
        argv += ["--ro-bind", toolkit, toolkit]
        # Project-level config (hooks, agents, MCP servers) stays read-only.
        argv += ["--ro-bind", toolkit, f"{workspace}/.claude"]
    # A lane can't add its own MCP servers.
    argv += ["--ro-bind", "/dev/null", f"{workspace}/.mcp.json"]
    return [*argv, *cmd]


def write_profile(
    path: Path, workspace: Path, repo_root: Path, toolkit: Path | None = None
) -> Path:
    """Writes a lane's sandbox profile to ``path`` (outside its workspace).

    On macOS this is an SBPL profile; on Linux a JSON spec for ``wrap``.

    Args:
        path: where to write the profile.
        workspace: the lane's private workspace.
        repo_root: the harness repository, which holds every lane and its logs.
        toolkit: the lane's read-only config folder.

    Returns:
        ``path``.
    """
    if PLATFORM.startswith("linux"):
        path.write_text(json.dumps(_linux_spec(workspace, repo_root, toolkit), indent=2) + "\n")
    else:
        path.write_text(profile(workspace, repo_root, toolkit))
    return path


def wrap(cmd: list[str], profile_path: Path) -> list[str]:
    """Prefixes argv so it runs under the given sandbox profile.

    Args:
        cmd: the command to run.
        profile_path: the SBPL profile (macOS) or JSON spec (Linux) written by
            ``write_profile``.

    Returns:
        The sandboxed argv.
    """
    text = profile_path.read_text()
    if text.lstrip().startswith("{"):
        return _linux_argv(json.loads(text), cmd)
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
    """Returns an error message if this host can't enforce a lane sandbox."""
    if PLATFORM.startswith("linux"):
        if shutil.which(BWRAP) is None:
            return f"{BWRAP} not found (install bubblewrap, e.g. `apt install bubblewrap`)"
        try:
            probe = subprocess.run(
                [BWRAP, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "/bin/true"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"bwrap failed: {error}"
        return None if probe.returncode == 0 else f"bwrap failed: {probe.stderr.strip()}"
    if not Path(SANDBOX_EXEC).exists():
        return f"{SANDBOX_EXEC} not found"
    probe = subprocess.run(
        [SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return None if probe.returncode == 0 else f"sandbox-exec failed: {probe.stderr.strip()}"
