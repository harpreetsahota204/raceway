"""Tests for the race engine: brief, gate, the lane loop and the report.

The lane loop is exercised with a fake ``claude`` script and a fake Nexus
reader, so nothing here calls a model or spends money.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from raceway import meter, race
from raceway.task import Artifact, GateCommand, TaskPack

# A valid pack with a real brief on disk; tests override fields with replace().
PACK_ROOT = Path(__file__).resolve().parent / "packs" / "demo"
PACK = TaskPack(
    name="demo",
    root=PACK_ROOT,
    description="a demo pack",
    brief=PACK_ROOT / "brief.md",
    world=PACK_ROOT / "world",
    setup=(),
    gate=(GateCommand(name="always", run="true"),),
    artifacts=(Artifact("out/answer.md"),),
)


def pack_with(**overrides: object) -> TaskPack:
    """Returns the demo pack with some fields replaced.

    Args:
        overrides: TaskPack fields to swap, e.g. ``gate=``.

    Returns:
        The modified pack.
    """
    return dataclasses.replace(PACK, **overrides)


def config_with(tmp_path: Path, **overrides: object) -> race.RaceConfig:
    """Returns a run config rooted in ``tmp_path``.

    Args:
        tmp_path: where the run's folders go.
        overrides: RaceConfig fields to swap.

    Returns:
        The config.
    """
    defaults: dict[str, object] = {
        "idea": "A clockmaker's race against the sunset",
        "task": PACK,
        "models": ("model-a", "model-b"),
        "run_id": "r",
        "runs_root": tmp_path,
    }
    return race.RaceConfig(**{**defaults, **overrides})  # type: ignore[arg-type]


def test_contender_names_are_filesystem_safe() -> None:
    """Bracketed model aliases become usable folder names."""
    config = config_with(Path("/tmp"), models=("a/b", "c[1m]"))
    assert [contender.name for contender in config.contenders] == ["a-b", "c-1m"]


def test_brief_fills_every_placeholder(tmp_path: Path) -> None:
    """The brief carries the idea, budget and task name, and nothing unfilled."""
    pack = pack_with(
        root=tmp_path, brief=tmp_path / "brief.md"
    )
    (tmp_path / "brief.md").write_text("$idea on $task with $budget")
    text = race.brief(config_with(tmp_path, task=pack))
    assert "A clockmaker's race against the sunset" in text
    assert "on demo with $2.00" in text
    assert "$idea" not in text


def test_gate_runs_the_pack_commands(tmp_path: Path) -> None:
    """Every declared command runs in the workspace; one failure fails the gate."""
    pack = pack_with(
        gate=(
            GateCommand(name="passing", run="true"),
            GateCommand(name="failing", run="echo detail >&2; exit 1"),
        )
    )
    result = race.gate(tmp_path, pack)
    assert not result.passed
    assert "ok   `passing` passed" in result.detail
    assert "`failing` failed" in result.detail and "detail" in result.detail


def test_gate_reports_a_missing_binary(tmp_path: Path) -> None:
    """A command the shell can't run is a failed check, not a harness crash."""
    pack = pack_with(gate=(GateCommand(name="gone", run="definitely-not-a-command"),))
    result = race.gate(tmp_path, pack)
    assert not result.passed
    assert "`gone` failed" in result.detail


def test_gate_exposes_task_vars_as_environment(tmp_path: Path) -> None:
    """A run's var overrides reach the gate commands as RACEWAY_VAR_*."""
    pack = pack_with(
        vars=(("seconds", "30"),),
        gate=(GateCommand(name="var", run='test "$RACEWAY_VAR_SECONDS" = "100"'),),
    )
    assert race.gate(tmp_path, pack, {"seconds": "100"}).passed
    assert not race.gate(tmp_path, pack, {}).passed  # the pack default is 30


def test_run_lane_stops_when_the_gate_passes(tmp_path: Path) -> None:
    """One turn that satisfies the gate ends the lane and writes its records."""
    config = config_with(tmp_path)
    contender = config.contenders[0]
    # run_lane assumes a seeded workspace; seeding is tested separately.
    (config.race_dir / "lanes" / contender.name / "workspace").mkdir(parents=True)
    fake = _fake_claude(tmp_path, "mkdir -p out\nprintf 'an answer' > out/answer.md\n")

    result = race.run_lane(
        config,
        contender,
        claude_bin=str(fake),
        gate_fn=lambda _: race.GateResult(True, "ok"),
        meter_reader=lambda _: meter.Reading(0.0, frozenset({contender.model}), 0),
        sandbox_profile=None,
        meter_poll_s=0.05,
    )

    assert result.stop_reason == "gate_passed"
    assert result.turns == 1
    assert result.cost_usd == 0.0
    lane_dir = config.race_dir / "lanes" / contender.name
    workspace = lane_dir / "workspace"
    assert (workspace / "out" / "answer.md").read_text() == "an answer"
    assert (lane_dir / "logs" / "turn-001.jsonl").exists()
    assert json.loads((lane_dir / "result.json").read_text())["stop_reason"] == "gate_passed"


def test_run_lane_feeds_a_failed_gate_back(tmp_path: Path) -> None:
    """A failed gate gets another turn, and the model receives the gate's report."""
    config = config_with(tmp_path, max_turns=2)
    contender = config.contenders[0]
    (config.race_dir / "lanes" / contender.name / "workspace").mkdir(parents=True)
    prompt_file = tmp_path / "prompt.txt"
    # argv is: fake-claude -p <prompt> ...; record the prompt of every turn.
    body = f'printf "%s" "$2" >> {prompt_file}\nprintf "\\n---\\n" >> {prompt_file}\n'
    fake = _fake_claude(tmp_path, body)
    calls = {"n": 0}

    def second_time_passes(_: Path) -> race.GateResult:
        """Fails the first turn, passes the second."""
        calls["n"] += 1
        return race.GateResult(calls["n"] > 1, "FAIL the answer is too short")

    result = race.run_lane(
        config,
        contender,
        claude_bin=str(fake),
        gate_fn=second_time_passes,
        meter_reader=lambda _: meter.Reading(0.0, frozenset({contender.model}), 0),
        sandbox_profile=None,
        meter_poll_s=0.05,
    )

    assert result.stop_reason == "gate_passed"
    assert result.turns == 2
    prompts = prompt_file.read_text()
    assert "did not pass yet" in prompts
    assert "FAIL the answer is too short" in prompts


def test_run_lane_stops_when_the_budget_is_spent(tmp_path: Path) -> None:
    """The watchdog kills a running turn as soon as Nexus reports the cap spent."""
    config = config_with(tmp_path, budget_usd=1.0)
    contender = config.contenders[0]
    (config.race_dir / "lanes" / contender.name / "workspace").mkdir(parents=True)
    fake = _fake_claude(tmp_path, "sleep 30\n")

    result = race.run_lane(
        config,
        contender,
        claude_bin=str(fake),
        gate_fn=lambda _: race.GateResult(True, "ok"),
        meter_reader=lambda _: meter.Reading(1.0, frozenset({contender.model}), 0),
        sandbox_profile=None,
        meter_poll_s=0.05,
    )

    assert result.stop_reason == "budget"
    assert result.cost_usd == 1.0


def test_compare_html_escapes_content(tmp_path: Path) -> None:
    """The report escapes the idea and model names instead of rendering HTML."""
    config = config_with(tmp_path, idea="<script>alert(1)</script>")
    result = race.LaneResult(
        lane="a",
        model="model<1>",
        stop_reason="gate_passed",
        turns=1,
        cost_usd=0.5,
        wall_seconds=10.0,
        gate_passed=True,
        gate_detail="ok",
        session_id="session",
        models_seen=["model<1>"],
    )
    document = race.compare_html(config, [result])
    assert "<script>alert(1)</script>" not in document
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document
    assert "model&lt;1&gt;" in document


def test_seed_copies_the_world_and_runs_setup(tmp_path: Path) -> None:
    """The world lands in the workspace, the brief is written, setup runs once."""
    world = tmp_path / "world-src"
    (world / "data").mkdir(parents=True)
    (world / "data" / "facts.txt").write_text("facts")
    (world / "__pycache__").mkdir()
    (world / "__pycache__" / "junk.pyc").write_bytes(b"x")
    pack = pack_with(world=world, setup=("printf done > setup.log", "true"))
    config = config_with(tmp_path, task=pack)
    workspace = tmp_path / "ws"

    race.seed_workspace(config, workspace)

    assert (workspace / "data" / "facts.txt").read_text() == "facts"
    assert (workspace / race.BRIEF_COPY).is_file()
    assert (workspace / "setup.log").read_text() == "done"
    assert not (workspace / "__pycache__").exists()


def test_seed_fails_loudly_on_a_bad_setup_command(tmp_path: Path) -> None:
    """A failing setup command aborts seeding with its output, before any spend."""
    pack = pack_with(setup=("exit 3",))
    config = config_with(tmp_path, task=pack)
    try:
        race.seed_workspace(config, tmp_path / "ws")
    except RuntimeError as error:
        assert "exit 3" in str(error)
    else:
        raise AssertionError("seed_workspace should have raised")


def _fake_claude(tmp_path: Path, body: str) -> Path:
    """Writes an executable shell script that stands in for Claude Code.

    Args:
        tmp_path: where to write the script.
        body: shell commands the fake runs.

    Returns:
        The executable path.
    """
    path = tmp_path / "fake-claude"
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path
