"""The ``raceway`` command: how a person (or an agent) drives races.

Commands:

- ``raceway doctor [--task NAME]``: checks prerequisites and the task pack,
  printing ok or a fix per line. Run this first; it never spends.
- ``raceway run "<idea>" --models a,b [--task shorts]``: the race itself.
  Real spend; ``--yes`` is required when budget x lanes exceeds $2.
- ``raceway compare RUN``: rebuilds a run's ``compare.html`` from its
  ``summary.json``, after edits or for an old run.

An idea is one sentence. A task pack (``raceway.task``) defines what lanes are
asked to build and what "passing" means; models are any IDs callable through
Nexus. Every run lands in ``runs/<run-id>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from raceway import race
from raceway.task import TaskError, available_tasks, load_task

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = REPO_ROOT / "tasks"
RUNS_ROOT = REPO_ROOT / "runs"

# Races above this total need --yes, so an agent (or a typo) can't start real
# spend by accident.
CONFIRM_ABOVE_USD: float = 2.0


def resolve_task(name: str):
    """Finds a task pack by name under ``tasks/`` or by path.

    Args:
        name: a pack folder name (``shorts``) or a filesystem path.

    Returns:
        The loaded task pack.

    Raises:
        SystemExit: the task can't be found or is invalid.
    """
    candidate = Path(name)
    root = candidate if candidate.is_dir() else TASKS_ROOT / name
    try:
        return load_task(root)
    except TaskError as error:
        known = ", ".join(pack.name for pack in available_tasks(TASKS_ROOT)) or "none"
        sys.exit(f"task {name!r}: {error}\navailable tasks: {known}")


def cmd_doctor(args: argparse.Namespace) -> None:
    """Checks prerequisites and the task pack; prints ok or a fix per line."""
    problems: list[str] = []
    try:
        race.preflight()
        print("ok   binaries: claude, nexus, uv")
        print("ok   nexus claude routes to Fireworks")
        print("ok   sandbox-exec can isolate lanes")
    except RuntimeError as error:
        problems += [f"fix: {line.strip()}" for line in str(error).split("; ")]

    try:
        task = resolve_task(args.task)
        print(f"ok   task '{task.name}': {task.description or '(no description)'}")
    except SystemExit as error:
        problems.append(f"fix: {error}")

    if problems:
        print("\n".join(problems))
        raise SystemExit(1)
    print("\nready. try: raceway run \"<idea>\" --task "
          f"{args.task} --models <a>,<b> --budget 1 --yes")


def _parse_vars(pairs: list[str], task) -> dict[str, str]:
    """Turns ``--var name=value`` flags into a dict, rejecting unknown names.

    Args:
        pairs: raw ``name=value`` strings from the command line.
        task: the task pack whose declared vars are being overridden.

    Returns:
        The override mapping.

    Raises:
        SystemExit: a pair is malformed or names an undeclared var.
    """
    declared = {name for name, _ in task.vars}
    overrides: dict[str, str] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name.strip():
            sys.exit(f"--var expects name=value, got {pair!r}")
        if name.strip() not in declared:
            sys.exit(
                f"task {task.name!r} declares no var {name.strip()!r} "
                f"(declared: {', '.join(sorted(declared)) or 'none'})"
            )
        overrides[name.strip()] = value
    return overrides


def cmd_run(args: argparse.Namespace) -> None:
    """Runs the race and prints each lane's outcome and the report path."""
    models = tuple(model.strip() for model in args.models.split(",") if model.strip())
    if len(models) < 2:
        sys.exit("--models needs at least two comma-separated model ids")

    task = resolve_task(args.task)
    idea = Path(args.idea_file).read_text().strip() if args.idea_file else args.idea
    if not idea:
        sys.exit("the idea is empty")

    total = args.budget * len(models)
    if total > CONFIRM_ABOVE_USD and not args.yes:
        sys.exit(f"{len(models)} lanes at ${args.budget:.2f} = ${total:.2f}; re-run with --yes")

    config = race.RaceConfig(
        idea=idea,
        task=task,
        models=models,
        budget_usd=args.budget,
        max_turns=args.max_turns,
        run_id=args.run_id or datetime.now().strftime("race-%Y%m%d-%H%M%S"),
        serial=args.serial,
        wall_cap_s=args.wall_cap,
        task_vars=_parse_vars(args.var or [], task),
        repo_root=REPO_ROOT,
        runs_root=RUNS_ROOT,
    )
    try:
        results = race.run(config)
    except FileExistsError:
        sys.exit(f"run folder already exists: {config.race_dir}")
    except (RuntimeError, OSError) as error:
        sys.exit(f"race stopped: {error}")

    for result in results:
        print(
            f"{result.lane:<20} {result.model:<28} {result.stop_reason:<11} "
            f"${result.cost_usd:.2f}  {result.turns} turn(s)"
        )
    print(f"run: {config.race_dir}")
    print(f"compare: {config.race_dir / 'compare.html'}")


def cmd_compare(args: argparse.Namespace) -> None:
    """Rebuilds a run's compare.html from its summary.json and run.json."""
    run_dir = Path(args.run_dir)
    try:
        record = json.loads((run_dir / "run.json").read_text())
        rows = json.loads((run_dir / "summary.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        sys.exit(f"{run_dir}: cannot read the run's records ({error})")

    config = race.RaceConfig(
        idea=str(record["idea"]),
        task=resolve_task(str(record["task"])),
        models=tuple(record["models"]),
        budget_usd=float(record["budget_usd"]),
        max_turns=int(record["max_turns"]),
        run_id=run_dir.name,
        task_vars=dict(record.get("task_vars") or {}),
        runs_root=run_dir.parent,
    )
    results = [race.LaneResult(**row) for row in rows]
    page = run_dir / "compare.html"
    page.write_text(race.compare_html(config, results))
    print(f"compare: {page}")


def build_parser() -> argparse.ArgumentParser:
    """Returns the argument parser for every ``raceway`` subcommand."""
    parser = argparse.ArgumentParser(prog="raceway", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True, dest="command")

    doctor = commands.add_parser("doctor", help="check prerequisites and the task pack")
    doctor.add_argument("--task", default="shorts", help="task pack name (default: shorts)")
    doctor.set_defaults(handler=cmd_doctor)

    run_cmd = commands.add_parser("run", help="race models on one idea")
    run_cmd.add_argument(
        "idea", nargs="?", help="the idea, verbatim (or give it with --idea-file)"
    )
    run_cmd.add_argument(
        "--idea-file", help="read the idea from a file, for long briefs and directions"
    )
    run_cmd.add_argument(
        "--models",
        required=True,
        help="comma-separated model ids, e.g. kimi-latest[1m],glm-latest[1m]",
    )
    run_cmd.add_argument(
        "--task", default="shorts", help="task pack name or path (default: shorts)"
    )
    run_cmd.add_argument(
        "--budget", type=float, default=race.DEFAULT_BUDGET_USD, help="USD cap per lane"
    )
    run_cmd.add_argument(
        "--max-turns", type=int, default=race.DEFAULT_MAX_TURNS, help="turns per lane"
    )
    run_cmd.add_argument("--run-id", help="output folder name under runs/ (default: timestamp)")
    run_cmd.add_argument(
        "--var",
        action="append",
        metavar="NAME=VALUE",
        help="override a task var, e.g. --var seconds=100 (repeatable)",
    )
    run_cmd.add_argument("--serial", action="store_true", help="run lanes one at a time")
    run_cmd.add_argument(
        "--wall-cap", type=float, default=race.DEFAULT_WALL_CAP_S, help="wall-clock cap per lane"
    )
    run_cmd.add_argument(
        "--yes", action="store_true", help="confirm a race whose total budget exceeds $2"
    )
    run_cmd.set_defaults(handler=cmd_run)

    compare = commands.add_parser("compare", help="rebuild a run's comparison page")
    compare.add_argument("run_dir", type=Path, help="the run's folder under runs/")
    compare.set_defaults(handler=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Runs the ``raceway`` command line.

    Args:
        argv: arguments without the program name; defaults to ``sys.argv[1:]``.
    """
    args = build_parser().parse_args(argv)
    args.handler(args)
