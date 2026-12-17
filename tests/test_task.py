"""Tests for task packs: loading, validation and brief rendering.

The bundled ``shorts`` pack is loaded as a real pack, so the repo's own example
can't silently rot; everything else uses packs written into ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from raceway.task import Artifact, TaskError, available_tasks, load_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_pack(tmp_path: Path, spec: dict) -> Path:
    """Writes a minimal task pack into ``tmp_path``.

    Args:
        tmp_path: where to write it.
        spec: the task.yaml mapping; missing keys get working defaults.

    Returns:
        The pack's root folder.
    """
    spec = {
        "name": "demo",
        "description": "a demo pack",
        "brief": "brief.md",
        "world": "world",
        "gate": [{"name": "always", "run": "true"}],
        "artifacts": ["out/answer.md"],
        **spec,
    }
    root = tmp_path / "pack"
    root.mkdir()
    (root / "task.yaml").write_text(yaml.safe_dump(spec))
    (root / "brief.md").write_text("Idea: $idea on $task with $budget")
    (root / "world").mkdir()
    return root


def test_loads_the_bundled_shorts_pack() -> None:
    """The repo's own example pack is valid and structurally complete."""
    pack = load_task(REPO_ROOT / "tasks" / "shorts")
    assert pack.name == "shorts"
    assert pack.world.is_dir()
    assert [command.name for command in pack.gate] == ["episode"]
    assert "episodes/race/plan.yaml" in [artifact.path for artifact in pack.artifacts]


def test_brief_renders_placeholders(tmp_path: Path) -> None:
    """The engine's three placeholders are filled; the pack's text is kept."""
    pack = load_task(_write_pack(tmp_path, {}))
    text = pack.render_brief("A clockmaker's race", 1.5, {})
    assert "A clockmaker's race" in text
    assert "$1.50" in text
    assert "demo" in text
    assert "$idea" not in text


def test_vars_flow_into_the_brief_and_override_per_run(tmp_path: Path) -> None:
    """Declared vars render from pack defaults, and a run's override wins."""
    root = _write_pack(tmp_path, {"vars": {"seconds": "30", "words": "81"}})
    (root / "brief.md").write_text("$seconds seconds, about $words words")
    pack = load_task(root)
    assert pack.render_brief("i", 1.0, {}) == "30 seconds, about 81 words"
    assert pack.render_brief("i", 1.0, {"seconds": "100"}) == "100 seconds, about 81 words"


def test_brief_rejects_unknown_placeholders(tmp_path: Path) -> None:
    """A template with a stray $ fails with a fix in the message."""
    root = _write_pack(tmp_path, {})
    (root / "brief.md").write_text("Hello $words")
    pack = load_task(root)
    with pytest.raises(TaskError, match="only use \\$idea"):
        pack.render_brief("idea", 1.0, {})


def test_missing_brief_is_a_task_error(tmp_path: Path) -> None:
    """A pack whose brief file is absent fails to load, naming the file."""
    root = _write_pack(tmp_path, {})
    (root / "brief.md").unlink()
    with pytest.raises(TaskError, match="brief"):
        load_task(root)


def test_gate_is_required(tmp_path: Path) -> None:
    """A pack with no gate commands can't judge lanes, so it fails to load."""
    with pytest.raises(TaskError, match="gate"):
        load_task(_write_pack(tmp_path, {"gate": []}))


def test_available_tasks_skips_broken_packs(tmp_path: Path) -> None:
    """One broken pack doesn't hide the rest from the doctor."""
    tasks = tmp_path / "tasks"
    good = tasks / "good"
    good.mkdir(parents=True)
    spec = {"gate": [{"name": "g", "run": "true"}], "artifacts": ["a.md"]}
    (good / "task.yaml").write_text(yaml.safe_dump(spec))
    (good / "brief.md").write_text("$idea")
    (good / "world").mkdir()
    broken = tasks / "broken"
    broken.mkdir()
    (broken / "task.yaml").write_text("gate: []")
    names = [pack.name for pack in available_tasks(tasks)]
    assert names == ["good"]


def test_artifacts_take_strings_or_mappings_and_resolve_kinds(tmp_path: Path) -> None:
    """Plain paths render by extension; `{path, as}` overrides the kind."""
    root = _write_pack(
        tmp_path,
        {
            "artifacts": [
                "out/film.mp4",
                "out/answer.md",
                {"path": "out/cover.bin", "as": "image"},
                {"path": "out/data.txt", "as": "link"},
            ]
        },
    )
    pack = load_task(root)
    assert pack.artifacts == (
        Artifact("out/film.mp4", "auto"),
        Artifact("out/answer.md", "auto"),
        Artifact("out/cover.bin", "image"),
        Artifact("out/data.txt", "link"),
    )
    assert [artifact.kind for artifact in pack.artifacts] == ["video", "text", "image", "link"]


def test_unknown_artifact_kind_is_a_task_error(tmp_path: Path) -> None:
    """A typo in `as:` fails to load with the allowed kinds named."""
    root = _write_pack(tmp_path, {"artifacts": [{"path": "out/a.md", "as": "pdf"}]})
    with pytest.raises(TaskError, match="unknown `as: pdf`"):
        load_task(root)
