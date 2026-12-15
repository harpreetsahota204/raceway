"""The ``studio`` command: how the agent and you drive the pipeline.

Commands:

- ``studio check EPISODE``: validates ``plan.yaml`` against its series, no voice needed.
- ``studio clock EPISODE``: times the plan against the measured voice and
  writes ``build/clock.json``.
- ``studio spend EPISODE``: prints the episode's spend per stage from its ledger.

Model racing moved to the ``raceway`` repo (``../raceway``); this CLI is the
pipeline one episode at a time.

An episode is a folder under ``episodes/`` holding ``plan.yaml``; its series
lives under ``series/``. Paid outputs (a cloned-voice render, a character
sheet) go through the gateway to the repo-wide ``cache/``; generated files go
to ``<episode>/build/``. The renderer itself is code and spends nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from studio.clock import build_clock
from studio.episode import Episode, EpisodeError, load_episode
from studio.ledger import Ledger
from studio.words import load_words

# The package is installed in editable mode from the repo, so its parent is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_ROOT = REPO_ROOT / "series"

# Default transcript location written by the voice stage (milestone 3).
DEFAULT_WORDS = Path("build/voice/words.json")


def _load_or_exit(root: Path) -> Episode:
    """Loads an episode and its series, exiting with a readable message on any problem.

    Args:
        root: the episode folder.

    Returns:
        The validated episode.
    """
    if not (root / "plan.yaml").exists():
        sys.exit(f"no plan.yaml in {root}")
    try:
        return load_episode(root, SERIES_ROOT)
    except ValidationError as error:
        # Pydantic's message names the field path, e.g. takes.0.shots.1.pins.
        sys.exit(f"{root}: plan or series is invalid:\n{error}")
    except yaml.YAMLError as error:
        sys.exit(f"{root}: plan or series is not valid YAML:\n{error}")
    except EpisodeError as error:
        sys.exit(f"{root}: {error}")


def cmd_check(args: argparse.Namespace) -> None:
    """Validates the plan against its series and prints its shape."""
    plan = _load_or_exit(args.episode).plan
    shots = plan.shots()
    pins = sum(len(shot.pins) for shot in shots)
    budget = f"${plan.budget_usd:.2f}"
    print(f"ok: {len(plan.takes)} takes, {len(shots)} shots, {pins} pins, budget {budget}")


def cmd_clock(args: argparse.Namespace) -> None:
    """Builds ``build/clock.json`` from the plan and the voice transcript."""
    plan = _load_or_exit(args.episode).plan
    words_path = args.words or args.episode / DEFAULT_WORDS
    if not words_path.exists():
        sys.exit(f"no voice transcript at {words_path}; record or synthesize the voice first")

    try:
        clock = build_clock(plan, load_words(words_path))
    except ValueError as error:
        # Covers ClockError (plan and voice disagree) and malformed transcript JSON.
        sys.exit(f"clock failed: {error}")

    out = args.episode / "build" / "clock.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clock.to_json(), indent=2))

    seconds = clock.duration_frames / clock.fps
    print(
        f"wrote {out}: {seconds:.2f} s, {clock.duration_frames} frames, "
        f"{clock.match_ratio:.0%} of words heard verbatim"
    )
    for warning in clock.warnings:
        print(f"warning: {warning}")


def cmd_spend(args: argparse.Namespace) -> None:
    """Prints spend per stage and the total against the plan's budget."""
    plan = _load_or_exit(args.episode).plan
    ledger = Ledger(args.episode / "ledger.jsonl")
    for stage, total in sorted(ledger.spend_by_stage().items()):
        print(f"{stage:<12} ${total:.2f}")
    print(f"{'total':<12} ${ledger.spent_usd():.2f} of ${plan.budget_usd:.2f}")


def build_parser() -> argparse.ArgumentParser:
    """Returns the argument parser for every ``studio`` subcommand."""
    parser = argparse.ArgumentParser(prog="studio", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True, dest="command")

    check = commands.add_parser("check", help="validate an episode's plan.yaml")
    check.add_argument("episode", type=Path)
    check.set_defaults(handler=cmd_check)

    clock = commands.add_parser("clock", help="time the plan against the voice")
    clock.add_argument("episode", type=Path)
    clock.add_argument("--words", type=Path, help=f"transcript (default: EPISODE/{DEFAULT_WORDS})")
    clock.set_defaults(handler=cmd_clock)

    spend = commands.add_parser("spend", help="show spend per stage")
    spend.add_argument("episode", type=Path)
    spend.set_defaults(handler=cmd_spend)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Runs the ``studio`` command line.

    Args:
        argv: arguments without the program name; defaults to ``sys.argv[1:]``.
    """
    args = build_parser().parse_args(argv)
    args.handler(args)
