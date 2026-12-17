"""Functional tests for the lane sandbox: what a lane can and cannot read.

The macOS profile tests run real ``sandbox-exec`` probes and skip on other
hosts; the Linux ``bwrap`` argv is checked structurally, since it can't run
without bubblewrap and user namespaces.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from raceway import sandbox

# The two probes below run real sandbox-exec; the Linux backend has argv tests only.
macos_only = pytest.mark.skipif(not sys.platform.startswith("darwin"), reason="macOS sandbox-exec")


def _run_under(profile_path: Path, target: Path) -> subprocess.CompletedProcess[str]:
    """Tries to read one file from inside a sandboxed process.

    Args:
        profile_path: the SBPL profile.
        target: the file to read.

    Returns:
        The probe's completed process.
    """
    return subprocess.run(
        [sandbox.SANDBOX_EXEC, "-f", str(profile_path), "/bin/cat", str(target)],
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.fixture
def isolated(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Builds a workspace, a toolkit and the profile that separates them.

    The "repo root" is a sibling folder with a secret in it, so the test never
    depends on this repo's layout.

    Returns:
        ``(profile_path, toolkit_file, repo_secret)``
    """
    repo = tmp_path / "repo"
    workspace = repo / "runs" / "r" / "lanes" / "a" / "workspace"
    toolkit = repo / "runs" / "r" / "lanes" / "a" / "toolkit"
    workspace.mkdir(parents=True)
    toolkit.mkdir(parents=True)
    secret = repo / "pyproject.toml"
    secret.write_text("secret = true")
    settings = toolkit / "claude-settings.json"
    settings.write_text("{}")
    (workspace / "brief.txt").write_text("the workspace")
    profile_path = sandbox.write_profile(tmp_path / "sandbox.sb", workspace, repo, toolkit)
    return profile_path, settings, secret


@macos_only
def test_lane_reads_its_own_workspace_and_toolkit(isolated: tuple[Path, Path, Path]) -> None:
    """The workspace and the toolkit's settings file are readable."""
    profile_path, settings, _ = isolated
    assert _run_under(profile_path, settings).returncode == 0
    workspace_file = settings.parents[1] / "workspace" / "brief.txt"
    assert _run_under(profile_path, workspace_file).returncode == 0


@macos_only
def test_lane_cannot_read_the_repo(isolated: tuple[Path, Path, Path]) -> None:
    """The harness repo outside the lane is denied, sandbox config included."""
    profile_path, _, secret = isolated
    probe = _run_under(profile_path, secret)
    assert probe.returncode != 0
    assert "Operation not permitted" in probe.stderr


def test_linux_profile_builds_bwrap_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On Linux the profile is a JSON spec that wraps the command in bwrap."""
    monkeypatch.setattr(sandbox, "PLATFORM", "linux")
    repo = tmp_path / "repo"
    workspace = repo / "runs" / "r" / "lanes" / "a" / "workspace"
    toolkit = repo / "runs" / "r" / "lanes" / "a" / "toolkit"
    workspace.mkdir(parents=True)
    toolkit.mkdir(parents=True)
    profile_path = sandbox.write_profile(tmp_path / "sandbox.json", workspace, repo, toolkit)

    argv = sandbox.wrap(["claude", "-p", "hi"], profile_path)

    assert argv[0] == sandbox.BWRAP
    assert argv[-3:] == ["claude", "-p", "hi"]
    assert "--die-with-parent" in argv
    # The repo is masked, then the lane workspace is bound back over it.
    repo_tmpfs = argv.index(str(repo.resolve()))
    assert argv[repo_tmpfs - 1] == "--tmpfs"
    assert argv[repo_tmpfs + 1] == "--bind"
    assert argv[repo_tmpfs + 2 : repo_tmpfs + 4] == [str(workspace.resolve())] * 2
    # Other sessions' transcripts are masked, this lane's project folder re-exposed.
    projects = argv.index(str(sandbox.CLAUDE_PROJECTS))
    assert argv[projects - 1] == "--tmpfs"
    own = argv.index(str(sandbox.CLAUDE_PROJECTS / sandbox.project_slug(workspace.resolve())))
    assert argv[own - 1] == "--bind"
    # The toolkit is read-only, and project-level MCP config can't be added.
    assert "--ro-bind" in argv
    assert argv[-1] == "hi"
    assert str(workspace.resolve() / ".mcp.json") in argv


def test_macos_profile_is_sbpl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On macOS the profile stays an SBPL text wrapped with sandbox-exec."""
    monkeypatch.setattr(sandbox, "PLATFORM", "darwin")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    profile_path = sandbox.write_profile(tmp_path / "sandbox.sb", workspace, tmp_path, None)
    assert profile_path.read_text().startswith("(version 1)")
    wrapped = sandbox.wrap(["true"], profile_path)
    assert wrapped[:3] == [sandbox.SANDBOX_EXEC, "-f", str(profile_path)]
