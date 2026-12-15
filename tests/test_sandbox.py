"""Functional tests for the lane sandbox: what a lane can and cannot read.

These run real ``sandbox-exec`` probes, so they're macOS-only — which the
engine is anyway (``raceway.race`` refuses to start without it).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from raceway import sandbox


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


def test_lane_reads_its_own_workspace_and_toolkit(isolated: tuple[Path, Path, Path]) -> None:
    """The workspace and the toolkit's settings file are readable."""
    profile_path, settings, _ = isolated
    assert _run_under(profile_path, settings).returncode == 0
    workspace_file = settings.parents[1] / "workspace" / "brief.txt"
    assert _run_under(profile_path, workspace_file).returncode == 0


def test_lane_cannot_read_the_repo(isolated: tuple[Path, Path, Path]) -> None:
    """The harness repo outside the lane is denied, sandbox config included."""
    profile_path, _, secret = isolated
    probe = _run_under(profile_path, secret)
    assert probe.returncode != 0
    assert "Operation not permitted" in probe.stderr
