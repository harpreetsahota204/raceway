"""The race engine: two or more models attempt the same task, side by side.

``raceway run`` calls ``run``. For every model it seeds a private copy of the
task pack's world, then drives one headless ``claude -p`` session through Nexus
with only the model ID differing between lanes. After each turn the harness
runs the task pack's gate commands, feeds any failure back to the model, and
stops the lane when the gate passes, the budget is spent, or the wall clock
runs out.

A watchdog polls ``nexus claude usage`` during every turn (``raceway.meter``)
and kills the process group when a lane reaches its budget or stalls. Each lane
writes a timestamped stream-json transcript, a gate log and a ``result.json``;
``run`` finishes with ``summary.json`` and a static ``compare.html``.

What the lanes are asked to do, and what "passing" means, live entirely in the
task pack (``raceway.task``); this module is task-agnostic. Entry points:
``run`` (CLI), ``run_lane`` (one model), ``gate`` (the automatic check),
``compare_html`` (the report).
"""

from __future__ import annotations

import contextlib
import html
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, TextIO

from raceway import meter, sandbox
from raceway.task import Artifact, TaskPack

# Defaults chosen to keep a first race cheap and short.
DEFAULT_BUDGET_USD: float = 2.0
DEFAULT_MAX_TURNS: int = 3
DEFAULT_WALL_CAP_S: float = 30 * 60.0

# Same tools on both sides. No Agent: a subagent could silently run another
# model, and the engine doesn't need one.
TOOLS: tuple[str, ...] = (
    "Bash",
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "WebSearch",
    "WebFetch",
)

# Symmetric reasoning effort and compaction point, so the model is the only
# variable that differs between lanes.
EFFORT_LEVEL: str = "high"
AUTO_COMPACT_WINDOW: str = "1000000"

# An empty MCP config plus --strict-mcp-config removes the user's connectors
# (Notion, Gmail, ...) from race sessions.
EMPTY_MCP: str = '{"mcpServers":{}}'

# How often the watchdog polls Nexus, and how often it checks for an abort.
METER_POLL_S: float = 15.0
WATCH_TICK_S: float = 1.0
# A turn that prints nothing and spends nothing for this long is killed.
STALL_TIMEOUT_S: float = 600.0
# The meter is the only thing enforcing the budget, so it fails closed: if Nexus
# gives no reading for this long, the turn is killed rather than spending blind.
METER_BLIND_LIMIT_S: float = 180.0

# Turn endings that stop the lane outright.
_HARD_STOPS: frozenset[str] = frozenset(
    {"budget", "aborted", "stalled", "error", "wall_cap", "meter_down"}
)

# Where the rendered brief lands in each workspace, for the model to re-read.
BRIEF_COPY: str = "BRIEF.md"

# Set by ``run`` on SIGINT/SIGTERM; every running lane is killed within WATCH_TICK_S.
ABORT: threading.Event = threading.Event()

StopReason = Literal[
    "gate_passed",
    "max_turns",
    "budget",
    "aborted",
    "stalled",
    "error",
    "wall_cap",
    "meter_down",
]


@dataclass(frozen=True)
class Contender:
    """One lane of the race.

    Attributes:
        name: short label used in paths and the comparison page.
        model: value passed to Claude Code's ``--model``, e.g. ``kimi-latest[1m]``.
    """

    name: str
    model: str


@dataclass(frozen=True)
class RaceConfig:
    """Settings for one race, built by ``raceway run``.

    Attributes:
        idea: the idea both lanes receive verbatim in the brief.
        task: the task pack defining the work and the gate.
        models: the model IDs that race.
        budget_usd: hard spend cap per lane, at list price per Nexus.
        max_turns: builder turns per lane, including the first.
        run_id: folder name under ``runs/``.
        serial: run lanes one after another instead of in parallel.
        wall_cap_s: wall-clock cap per lane.
        task_vars: per-run values for the task pack's vars.
        repo_root: the raceway repository.
        runs_root: where run folders are written.
    """

    idea: str
    task: TaskPack
    models: tuple[str, ...]
    budget_usd: float = DEFAULT_BUDGET_USD
    max_turns: int = DEFAULT_MAX_TURNS
    run_id: str = ""
    serial: bool = False
    wall_cap_s: float = DEFAULT_WALL_CAP_S
    task_vars: dict[str, str] = field(default_factory=dict)
    repo_root: Path = Path(__file__).resolve().parents[1]
    runs_root: Path = Path(__file__).resolve().parents[1] / "runs"

    @property
    def race_dir(self) -> Path:
        """Returns the root folder for this race's outputs."""
        return self.runs_root / self.run_id

    @property
    def contenders(self) -> tuple[Contender, ...]:
        """Returns one contender per model, with a filesystem-safe lane name."""
        return tuple(Contender(lane_name(model), model) for model in self.models)


@dataclass(frozen=True)
class GateResult:
    """What the harness's automatic checks found after a turn.

    Attributes:
        passed: True only when every gate command exited 0.
        detail: human-readable report, fed back to the model on failure.
        checks: one ``(ok, message)`` pair per gate command.
    """

    passed: bool
    detail: str
    checks: list[tuple[bool, str]] = field(default_factory=list)


@dataclass(frozen=True)
class LaneResult:
    """Final outcome of one lane, written to its ``result.json``.

    Attributes:
        lane: contender name.
        model: model ID.
        stop_reason: why the lane stopped.
        turns: builder turns run.
        cost_usd: spend per Nexus at the end.
        wall_seconds: elapsed wall time.
        gate_passed: whether the last gate passed.
        gate_detail: the last gate's report.
        session_id: the Claude Code session UUID Nexus meters.
        models_seen: every model Nexus logged for the lane.
    """

    lane: str
    model: str
    stop_reason: StopReason
    turns: int
    cost_usd: float
    wall_seconds: float
    gate_passed: bool
    gate_detail: str
    session_id: str
    models_seen: list[str]


@dataclass
class _Spend:
    """Latest Nexus reading for one lane, shared by its turns.

    Attributes:
        cost_usd: total spend, USD.
        models: every model seen so far.
        last_activity: monotonic time of the last output or new spend.
        last_reading: monotonic time of the last successful Nexus reading.
    """

    cost_usd: float = 0.0
    models: set[str] = field(default_factory=set)
    last_activity: float = 0.0
    last_reading: float = 0.0


def lane_name(model: str) -> str:
    """Turns a model ID into a filesystem-safe lane name.

    Args:
        model: e.g. ``kimi-latest[1m]``.

    Returns:
        A name with only letters, digits, dots, dashes and underscores.
    """
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in model)
    return safe.strip("-") or "lane"


def seed_workspace(config: RaceConfig, workspace: Path) -> None:
    """Copies the task pack's world into a lane workspace and runs its setup.

    The world is copied verbatim except for disposable folders (builds, caches,
    virtual environments); then the pack's setup commands run once, before any
    model spend, so every lane starts identical.

    Args:
        config: the race settings.
        workspace: the lane's private workspace.

    Raises:
        RuntimeError: a setup command failed.
    """
    task = config.task
    shutil.copytree(
        task.world,
        workspace,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "build", ".venv"),
        dirs_exist_ok=True,
    )
    workspace.joinpath(BRIEF_COPY).write_text(brief(config))

    for command in task.setup:
        proc = subprocess.run(command, shell=True, cwd=workspace, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"setup command failed in {workspace}: {command}\n"
                f"{(proc.stdout + proc.stderr).strip()}"
            )


def brief(config: RaceConfig) -> str:
    """Renders the locked brief both lanes receive on their first turn.

    Args:
        config: the race settings.

    Returns:
        The brief text, with the idea, budget, task name and vars filled in.
    """
    return config.task.render_brief(config.idea, config.budget_usd, config.task_vars)


def gate(workspace: Path, task: TaskPack, overrides: dict[str, str] | None = None) -> GateResult:
    """Runs the task pack's gate commands in a lane workspace.

    The checks are whatever the task pack declares; the harness only runs them
    and collects exit codes. Gate commands run harness-side, outside the lane's
    sandbox, with ``$RACEWAY_TASK`` pointing at the pack.

    Args:
        workspace: the lane's workspace.
        task: the task pack.
        overrides: per-run var values, exposed to gate commands as
            ``$RACEWAY_VAR_<NAME>`` (defaults come from the pack).

    Returns:
        The gate report.
    """
    checks: list[tuple[bool, str]] = []
    # A set VIRTUAL_ENV would make `uv run` warn about a foreign environment on
    # every command; the workspace's own venv is what the commands should use.
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env["RACEWAY_TASK"] = str(task.root)
    for name, value in (dict(task.vars) | (overrides or {})).items():
        env[f"RACEWAY_VAR_{name.upper()}"] = value
    for command in task.gate:
        try:
            proc = subprocess.run(
                command.run,
                shell=True,
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            ok = proc.returncode == 0
            output = (proc.stdout + proc.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            ok, output = False, f"{type(error).__name__}: {error}"
        message = f"`{command.name}` passed" if ok else f"`{command.name}` failed:\n{_tail(output)}"
        checks.append((ok, message))

    passed = all(ok for ok, _ in checks)
    detail = "\n".join(f"{'ok  ' if ok else 'FAIL'} {message}" for ok, message in checks)
    return GateResult(passed, detail, checks)


def _tail(text: str, limit: int = 1500) -> str:
    """Returns the last ``limit`` characters of a command's output.

    Args:
        text: combined command output.
        limit: maximum characters to keep.

    Returns:
        The tail, with an ellipsis when the output was longer.
    """
    return text if len(text) <= limit else "…" + text[-limit:]


def write_settings(path: Path, model: str) -> None:
    """Writes the lane's ``--settings`` file: model pins, effort and compaction.

    Every tier alias and the subagent slot resolve to the lane's own model, so
    Claude Code's background work can't silently use another model.

    Args:
        path: where to write the JSON settings file.
        model: the lane's model ID.
    """
    tiers = ("OPUS", "SONNET", "HAIKU", "FABLE")
    pins = {f"ANTHROPIC_DEFAULT_{tier}_MODEL": model for tier in tiers}
    env = pins | {
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_SUBAGENT_MODEL_FORCE": "1",
        "CLAUDE_CODE_EFFORT_LEVEL": EFFORT_LEVEL,
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": AUTO_COMPACT_WINDOW,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"env": env}, indent=2) + "\n")


def claude_command(
    contender: Contender,
    prompt: str,
    session_id: str,
    resume: bool,
    settings_path: Path,
    claude_bin: str = "claude",
) -> list[str]:
    """Builds the Claude Code argv for one lane turn.

    Both lanes get identical flags; only the model ID differs.

    Args:
        contender: the lane.
        prompt: the brief or the gate feedback.
        session_id: the lane's fixed session UUID.
        resume: continue the session instead of starting it.
        settings_path: the lane's ``--settings`` file.
        claude_bin: the Claude Code executable.

    Returns:
        argv for subprocess, before the sandbox wrapper.
    """
    session_args = ["--resume", session_id] if resume else ["--session-id", session_id]
    return [
        claude_bin,
        "-p",
        prompt,
        "--model",
        contender.model,
        *session_args,
        # Unattended run: tools are pre-approved instead of prompting. The
        # sandbox, not the permission mode, is what confines Bash.
        "--permission-mode",
        "acceptEdits",
        "--tools",
        ",".join(TOOLS),
        "--allowed-tools",
        ",".join(TOOLS),
        "--settings",
        str(settings_path),
        # Isolation from the user's own Claude Code setup.
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--mcp-config",
        EMPTY_MCP,
        # stream-json needs --verbose in print mode; it gives the transcript
        # every message and tool call as it happens.
        "--output-format",
        "stream-json",
        "--verbose",
    ]


@dataclass
class _Lane:
    """Everything one lane's turns share: paths, model, budget clock and meter.

    Created by ``run_lane`` and read by ``_run_turn``, ``_run_session``,
    ``_watch`` and ``_poll_meter``.

    Attributes:
        config: the race settings.
        contender: the lane's model and name.
        workspace: the lane's private workspace.
        logs: the lane's log folder.
        settings_path: the lane's ``--settings`` file.
        claude_bin: the Claude Code executable.
        session_id: the lane's fixed session UUID.
        spend: the lane's spend record.
        meter_reader: how to read Nexus usage.
        sandbox_profile: SBPL profile, or ``None`` to skip sandboxing.
        meter_poll_s: how often the watchdog reads Nexus.
        wall_cap: wall-clock cap in seconds.
        started: monotonic start of the lane.
    """

    config: RaceConfig
    contender: Contender
    workspace: Path
    logs: Path
    settings_path: Path
    claude_bin: str
    session_id: str
    spend: _Spend
    meter_reader: Callable[[str], meter.Reading | None]
    sandbox_profile: Path | None
    meter_poll_s: float
    wall_cap: float
    started: float


def run_lane(
    config: RaceConfig,
    contender: Contender,
    *,
    claude_bin: str = "claude",
    gate_fn: Callable[[Path], GateResult] | None = None,
    meter_reader: Callable[[str], meter.Reading | None] | None = None,
    sandbox_profile: Path | None = None,
    meter_poll_s: float = METER_POLL_S,
    wall_cap_s: float | None = None,
) -> LaneResult:
    """Drives one model through its turns until the gate passes or a limit stops it.

    Args:
        config: the race settings.
        contender: the lane's model and name.
        claude_bin: the Claude Code executable.
        gate_fn: the automatic check run after each turn; default runs the
            task pack's gate commands.
        meter_reader: how to read Nexus usage; injectable for tests.
        sandbox_profile: SBPL profile to run ``claude`` under; ``None`` skips it.
        meter_poll_s: how often the watchdog reads Nexus.
        wall_cap_s: overrides ``config.wall_cap_s`` (tests use a short cap).

    Returns:
        The lane's final result, also written to ``result.json``.
    """
    lane_dir = config.race_dir / "lanes" / contender.name
    logs = lane_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    settings_path = lane_dir / "toolkit" / "claude-settings.json"
    write_settings(settings_path, contender.model)

    now = time.monotonic()
    lane = _Lane(
        config=config,
        contender=contender,
        workspace=lane_dir / "workspace",
        logs=logs,
        settings_path=settings_path,
        claude_bin=claude_bin,
        session_id=str(uuid.uuid4()),
        spend=_Spend(last_activity=now, last_reading=now),
        meter_reader=meter_reader or meter.read_session,
        sandbox_profile=sandbox_profile,
        meter_poll_s=meter_poll_s,
        wall_cap=config.wall_cap_s if wall_cap_s is None else wall_cap_s,
        started=now,
    )
    check = gate_fn or (lambda workspace: gate(workspace, config.task, config.task_vars))
    gate_result = GateResult(False, "not checked yet")
    stop_reason: StopReason = "max_turns"
    turns = 0

    try:
        for turn in range(1, config.max_turns + 1):
            if ABORT.is_set():
                stop_reason = "aborted"
                break
            if lane.spend.cost_usd >= config.budget_usd:
                stop_reason = "budget"
                break
            if time.monotonic() - lane.started >= lane.wall_cap:
                stop_reason = "wall_cap"
                break

            turns = turn
            prompt = (
                brief(config)
                if turn == 1
                else _feedback(gate_result, turn, lane.spend.cost_usd, config.budget_usd)
            )
            end = _run_turn(lane, prompt, turn)
            if end in _HARD_STOPS:
                stop_reason = end  # type: ignore[assignment]  # every hard stop is a StopReason
                break

            # The same checks a human would run, run for free after every turn.
            gate_result = check(lane.workspace)
            _append_jsonl(
                logs / "gates.jsonl",
                {
                    "turn": turn,
                    "passed": gate_result.passed,
                    "detail": gate_result.detail,
                    "cost_usd": round(lane.spend.cost_usd, 6),
                    "elapsed_s": round(time.monotonic() - lane.started, 1),
                },
            )
            if gate_result.passed:
                stop_reason = "gate_passed"
                break
    except Exception:
        _append_jsonl(
            logs / "events.jsonl",
            {"event": "harness_error", "trace": traceback.format_exc()},
        )
        stop_reason = "error"

    result = LaneResult(
        lane=contender.name,
        model=contender.model,
        stop_reason=stop_reason,
        turns=turns,
        cost_usd=round(lane.spend.cost_usd, 6),
        wall_seconds=round(time.monotonic() - lane.started, 1),
        gate_passed=gate_result.passed,
        gate_detail=gate_result.detail,
        session_id=lane.session_id,
        models_seen=sorted(lane.spend.models),
    )
    (lane_dir / "result.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result


def _feedback(gate_result: GateResult, turn: int, spent: float, budget: float) -> str:
    """Builds the next turn's prompt from a failed gate report.

    Args:
        gate_result: the failed check.
        turn: the turn that just ended.
        spent: spend so far, USD.
        budget: the lane's budget, USD.

    Returns:
        The feedback prompt.
    """
    return (
        f"The harness checked your work after turn {turn} and it did not pass yet:\n\n"
        f"{gate_result.detail}\n\n"
        "Fix every failure, run the validation commands again yourself, and stop only when "
        f"they pass. You have spent ${spent:.2f} of ${budget:.2f}."
    )


def _run_turn(lane: _Lane, prompt: str, turn: int) -> str:
    """Runs one builder turn: the lane's session, resumed after turn 1.

    Args:
        lane: the lane's shared context.
        prompt: the brief (turn 1) or the gate feedback.
        turn: 1-based turn number.

    Returns:
        How the turn ended.
    """
    cmd = claude_command(
        lane.contender,
        prompt,
        lane.session_id,
        turn > 1,
        lane.settings_path,
        lane.claude_bin,
    )
    return _run_session(lane, cmd, lane.logs / f"turn-{turn:03d}.jsonl")


def _run_session(lane: _Lane, cmd: list[str], log_path: Path) -> str:
    """Runs one sandboxed ``claude -p`` process under the watchdog.

    Args:
        lane: the lane's shared context.
        cmd: the Claude Code argv.
        log_path: where to write the timestamped transcript.

    Returns:
        ``completed``, or the stop that killed the session.
    """
    env = sandbox.clean_env(
        {
            "CLAUDE_CODE_SUBAGENT_MODEL": lane.contender.model,
            "CLAUDE_CODE_SUBAGENT_MODEL_FORCE": "1",
        }
    )
    argv = sandbox.wrap(cmd, lane.sandbox_profile) if lane.sandbox_profile else cmd
    ending: str | None = None
    with log_path.open("w") as log:
        # start_new_session puts claude and every shell it spawns in one process
        # group, so a kill takes down the whole tree.
        proc = subprocess.Popen(
            argv,
            cwd=lane.workspace,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        # A reader thread drains the pipe while the watchdog runs; without it a
        # full pipe buffer would stall claude.
        pump = threading.Thread(
            target=_pump, args=(proc.stdout, log, lane.started, lane.spend), daemon=True
        )
        try:
            pump.start()
            ending = _watch(lane, proc)
        finally:
            # Runs on a normal exit, a watchdog stop and a harness crash alike.
            _kill_tree(proc)
            if pump.ident is not None:
                pump.join(timeout=10)

    # The last requests land after the final mid-session poll; take one more
    # reading so the budget reflects them.
    if ending is None:
        _poll_meter(lane)
        if lane.spend.cost_usd >= lane.config.budget_usd:
            return "budget"
        return "completed" if proc.returncode == 0 else "error"
    return ending


def _watch(lane: _Lane, proc: subprocess.Popen[str]) -> str | None:
    """Waits for claude to exit, enforcing abort, budget, wall cap and stall limits.

    Args:
        lane: the lane's shared context.
        proc: the running claude process.

    Returns:
        How the watchdog ended the session early, or ``None`` if claude exited itself.
    """
    next_poll = time.monotonic() + lane.meter_poll_s
    while True:
        try:
            proc.wait(timeout=WATCH_TICK_S)
            return None
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if ABORT.is_set():
            return "aborted"
        if now - lane.started > lane.wall_cap:
            return "wall_cap"
        if now < next_poll:
            continue
        next_poll = now + lane.meter_poll_s
        if _poll_meter(lane):
            return "budget"
        if now - lane.spend.last_reading > METER_BLIND_LIMIT_S:
            return "meter_down"
        if now - lane.spend.last_activity > STALL_TIMEOUT_S:
            return "stalled"


def _poll_meter(lane: _Lane) -> bool:
    """Reads Nexus once, updates the lane's spend, and reports whether the budget is spent.

    Args:
        lane: the lane's shared context, whose spend record is updated in place.

    Returns:
        True when total spend has reached the budget.
    """
    reading = lane.meter_reader(lane.session_id)
    if reading is None:
        return False
    lane.spend.last_reading = time.monotonic()
    # New spend means the model is working even if it printed nothing.
    if reading.cost_usd > lane.spend.cost_usd:
        lane.spend.last_activity = time.monotonic()
    lane.spend.cost_usd = reading.cost_usd
    lane.spend.models |= reading.models
    return lane.spend.cost_usd >= lane.config.budget_usd


def _pump(stream: IO[str], log: TextIO, started: float, spend: _Spend) -> None:
    """Copies claude's output into the transcript, stamping each line with lane time.

    Each row is ``{"t": seconds, "event": <stream-json object>}``, or
    ``{"t": seconds, "raw": text}`` for non-JSON lines (stderr).

    Args:
        stream: claude's combined stdout/stderr pipe.
        log: open transcript file.
        started: monotonic start of the lane.
        spend: the lane's spend record, whose activity clock this updates.
    """
    try:
        for line in stream:
            spend.last_activity = time.monotonic()
            text = line.rstrip("\n")
            row: dict[str, Any]
            try:
                row = {"t": round(time.monotonic() - started, 2), "event": json.loads(text)}
            except json.JSONDecodeError:
                row = {"t": round(time.monotonic() - started, 2), "raw": text}
            log.write(json.dumps(row) + "\n")
            # Flush per line so the transcript can be tailed while the race runs.
            log.flush()
    except ValueError:
        # The log was closed under us; the rest of the output isn't ours.
        return


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Stops a claude process and every process in its group.

    Args:
        proc: the process to stop; already-exited processes are left alone.
    """
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Appends one JSON row to a log file.

    Args:
        path: the log file; created if missing.
        row: JSON-ready content.
    """
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def compare_html(config: RaceConfig, results: list[LaneResult]) -> str:
    """Builds the static side-by-side comparison page.

    Args:
        config: the race settings.
        results: one result per lane.

    Returns:
        A complete HTML document.
    """
    rows = "".join(
        "<tr>"
        f"<th>{html.escape(result.model)}</th>"
        f"<td>{html.escape(result.stop_reason)}</td>"
        f"<td>{result.turns}</td>"
        f"<td>${result.cost_usd:.2f}</td>"
        f"<td>{result.wall_seconds:.0f}s</td>"
        f"<td>{'PASS' if result.gate_passed else 'FAIL'}</td>"
        "</tr>"
        for result in results
    )
    lanes = "".join(_lane_html(config, result) for result in results)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Race: {html.escape(config.idea)}</title>
<style>
  body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 2rem; color: #1d1d1f; }}
  h1 {{ font-size: 1.4rem; margin-bottom: .2rem; }}
  .meta {{ color: #666; margin-top: 0; }}
  table {{ border-collapse: collapse; margin: 1.5rem 0; }}
  th, td {{ border: 1px solid #ddd; padding: .35rem .7rem; text-align: left; }}
  th {{ background: #f5f5f5; }}
  .lanes {{ display: grid; gap: 1.5rem;
            grid-template-columns: repeat({max(1, len(results))}, minmax(0, 1fr)); }}
  .lane {{ min-width: 0; }}
  pre {{ background: #f7f7f9; border: 1px solid #e3e3e8; padding: .8rem; overflow: auto;
         white-space: pre-wrap; word-break: break-word; max-height: 34rem; }}
  .gate-pass {{ color: #146c2e; }} .gate-fail {{ color: #a12121; }}
  .note {{ color: #666; font-size: .85rem; }}
</style>
</head>
<body>
<h1>{html.escape(config.idea)}</h1>
<p class="meta">task: {html.escape(config.task.name)} &middot; ${config.budget_usd:.2f} per lane
&middot; {config.max_turns} max turns &middot; {len(results)} lanes</p>
<table>
<tr><th>model</th><th>stop</th><th>turns</th><th>spend</th><th>wall</th><th>gate</th></tr>
{rows}
</table>
<div class="lanes">
{lanes}
</div>
<p class="note">Transcripts and gate logs live next to each lane under <code>lanes/</code>.
Generated by <code>raceway</code>.</p>
</body>
</html>
"""


def _lane_html(config: RaceConfig, result: LaneResult) -> str:
    """Builds one lane column: gate report and the task pack's artifacts.

    Args:
        config: the race settings.
        result: the lane's result.

    Returns:
        HTML for the lane section.
    """
    workspace = config.race_dir / "lanes" / result.lane / "workspace"
    gate_class = "gate-pass" if result.gate_passed else "gate-fail"
    artifacts = "".join(
        _artifact_html(workspace, result.lane, artifact) for artifact in config.task.artifacts
    )
    logs = f"lanes/{result.lane}/logs/"
    return (
        '<section class="lane">'
        f"<h2>{html.escape(result.model)}</h2>"
        f'<p class="{gate_class}"><strong>{"PASS" if result.gate_passed else "FAIL"}</strong> '
        f"after {result.turns} turn(s) &middot; ${result.cost_usd:.2f} &middot; "
        f'{result.wall_seconds:.0f}s</p>'
        f'<p><a href="{html.escape(logs)}">transcripts and gate log</a></p>'
        f"<pre>{html.escape(result.gate_detail)}</pre>"
        f"{artifacts}"
        "</section>"
    )


def _artifact_html(workspace: Path, lane: str, artifact: Artifact) -> str:
    """Renders one artifact for the comparison page according to its kind.

    The kind comes from the pack's ``artifacts`` entry (``as: video|image|
    audio|text|link``) or, for a plain path, from the file extension.

    Args:
        workspace: the lane's workspace folder.
        lane: the lane's folder name under ``lanes/``.
        artifact: the workspace-relative file and how to show it.

    Returns:
        HTML for the artifact heading and its content (or ``(missing)``).
    """
    name = artifact.path
    path = workspace / name
    heading = f"<h3>{html.escape(name)}</h3>"
    kind = artifact.kind
    if kind == "text":
        return f"{heading}<pre>{html.escape(_read_text(path))}</pre>"
    if not path.is_file():
        return f"{heading}<p>(missing)</p>"
    src = html.escape(f"lanes/{lane}/workspace/{name}")
    if kind == "video":
        return (
            f'{heading}<video controls playsinline preload="metadata" src="{src}" '
            'style="max-width:100%;max-height:70vh"></video>'
        )
    if kind == "image":
        return f'{heading}<img src="{src}" alt="{html.escape(name)}" style="max-width:100%">'
    if kind == "audio":
        return f'{heading}<audio controls preload="metadata" src="{src}"></audio>'
    # kind == "link": hand over the file itself, for formats the page can't show.
    return f'{heading}<a href="{src}">open file</a>'


def _read_text(path: Path) -> str:
    """Reads a text artifact, substituting a placeholder when it is missing.

    Args:
        path: the artifact file.

    Returns:
        The file's text, or ``(missing)``.
    """
    try:
        return path.read_text()
    except OSError:
        return "(missing)"


def preflight() -> None:
    """Checks the binaries and Nexus routing a race needs, before seeding anything.

    Raises:
        RuntimeError: with a fix in the message when a prerequisite is missing.
    """
    missing = [name for name in ("claude", "nexus", "uv") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"missing from PATH: {', '.join(missing)}")

    try:
        proc = subprocess.run(
            ["nexus", "claude", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        status = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read `nexus claude status --json`: {error}") from error
    if not isinstance(status, dict):
        raise RuntimeError("`nexus claude status --json` returned an unexpected shape")
    if status.get("provider") != "fireworks" or not status.get("hasAuthToken"):
        raise RuntimeError("Nexus is not routing Claude Code to Fireworks; run `nexus claude on`")

    problem = sandbox.check()
    if problem:
        raise RuntimeError(f"cannot isolate lanes: {problem}")


def run(config: RaceConfig) -> list[LaneResult]:
    """Runs a whole race: seeds every lane, runs them, and writes the report.

    Args:
        config: the race settings.

    Returns:
        One result per lane, also written to ``summary.json``.

    Raises:
        RuntimeError: a prerequisite is missing, or a workspace can't be seeded.
    """
    preflight()
    names = [contender.name for contender in config.contenders]
    if len(set(names)) != len(names):
        raise RuntimeError(f"two models share a lane folder name: {names}")

    race_dir = config.race_dir
    race_dir.mkdir(parents=True, exist_ok=False)
    (race_dir / "run.json").write_text(
        json.dumps(
            {
                "idea": config.idea,
                "task": config.task.name,
                "models": list(config.models),
                "budget_usd": config.budget_usd,
                "max_turns": config.max_turns,
                "task_vars": config.task_vars,
                "started": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        )
        + "\n"
    )

    # Seed and sandbox every lane before any clock starts, so install time is
    # not charged to a model.
    for contender in config.contenders:
        lane_dir = race_dir / "lanes" / contender.name
        workspace = lane_dir / "workspace"
        seed_workspace(config, workspace)
        sandbox.write_profile(
            lane_dir / "sandbox.sb", workspace, config.repo_root, lane_dir / "toolkit"
        )

    # Abort cleanly instead of dying with claude processes still running: they
    # run in their own sessions, so a signal to the harness never reaches them.
    ABORT.clear()
    previous = {sig: signal.signal(sig, _abort) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if config.serial:
            results = [
                run_lane(
                    config,
                    contender,
                    sandbox_profile=race_dir / "lanes" / contender.name / "sandbox.sb",
                )
                for contender in config.contenders
            ]
        else:
            # One thread per lane: each spends nearly all its time waiting on its
            # claude subprocess, so threads give true parallelism here.
            with ThreadPoolExecutor(max_workers=len(config.contenders)) as pool:
                results = list(
                    pool.map(
                        lambda contender: run_lane(
                            config,
                            contender,
                            sandbox_profile=race_dir / "lanes" / contender.name / "sandbox.sb",
                        ),
                        config.contenders,
                    )
                )
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    (race_dir / "summary.json").write_text(
        json.dumps([asdict(result) for result in results], indent=2) + "\n"
    )
    (race_dir / "compare.html").write_text(compare_html(config, results))
    return results


def _abort(signum: int, _frame: object) -> None:
    """Signal handler: asks every lane to stop.

    Args:
        signum: the signal number.
        _frame: the interrupted frame (unused).
    """
    print(f"signal {signum}: aborting race, stopping running turns", flush=True)
    ABORT.set()
