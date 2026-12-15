"""The bundled shorts pack, end to end: seed a workspace and pass its own gate.

This is the repo's own smoke test: if the example episode or the gate drifts
out of sync with the brief, this fails. It runs ``uv sync`` in a temporary
workspace (a few seconds, cached) and never calls a model.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from raceway import race
from raceway.task import load_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shorts_gate_passes_on_a_valid_episode(tmp_path: Path) -> None:
    """The example episode, as a lane's answer, passes both gate commands."""
    workspace = tmp_path / "ws"
    pack = load_task(REPO_ROOT / "tasks" / "shorts")
    config = race.RaceConfig(idea="the clockmaker's race", task=pack, models=("a", "b"))
    race.seed_workspace(config, workspace)
    shutil.copytree(workspace / "episodes" / "example", workspace / "episodes" / "race")
    (workspace / "episodes" / "race" / "script.md").write_text("The clockmaker's race.\n")
    (workspace / "episodes" / "race" / "sources.md").write_text("Invented for the example.\n")

    result = race.gate(workspace, pack)
    assert result.passed, result.detail


def test_shorts_gate_fails_without_the_episode(tmp_path: Path) -> None:
    """An empty workspace fails every gate command with readable output."""
    pack = load_task(REPO_ROOT / "tasks" / "shorts")
    config = race.RaceConfig(idea="x", task=pack, models=("a", "b"))
    workspace = tmp_path / "ws"
    race.seed_workspace(config, workspace)

    result = race.gate(workspace, pack)
    assert not result.passed
    assert "missing or empty" in result.detail
