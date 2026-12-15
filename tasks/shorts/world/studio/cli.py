"""The ``studio`` command: how the agent and you drive the pipeline.

Commands:

- ``studio check EPISODE``: validates ``plan.yaml`` against its series, no voice needed.
- ``studio clock EPISODE``: times the plan against the measured voice and
  writes ``build/clock.json``.
- ``studio sheets EPISODE [--cast ID ...] [--candidates N] [--spend]``: drafts
  candidate character sheets for cast without an approved one; you approve.
- ``studio keyframes EPISODE [--spend]``: builds and checks every keyframe
  prompt, prices the stage, and only with ``--spend`` generates images and the
  storyboard.
- ``studio spend EPISODE``: prints the episode's spend per stage from its ledger.

An episode is a folder under ``episodes/`` holding ``plan.yaml``; its series
lives under ``series/``. Paid outputs go to the repo-wide ``cache/``; generated
files go to ``<episode>/build/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import ValidationError

from studio.cache import Cache
from studio.clock import build_clock
from studio.episode import Episode, EpisodeError, load_episode
from studio.gateway import BudgetExceeded
from studio.keyframes import run_keyframes
from studio.ledger import Ledger
from studio.prompts import Issue
from studio.providers.base import Provider, ProviderError
from studio.providers.huggingface import HuggingFaceProvider
from studio.providers.mock import MockProvider
from studio.sheets import DEFAULT_CANDIDATES, run_sheets
from studio.words import load_words

# The package is installed in editable mode from the repo, so its parent is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_ROOT = REPO_ROOT / "series"
CACHE_ROOT = REPO_ROOT / "cache"

# Default transcript location written by the voice stage (milestone 3).
DEFAULT_WORDS = Path("build/voice/words.json")

# Provider names a series may choose in ``models``. ``hf-fal-ai`` routes through
# Hugging Face Inference Providers to fal.ai, billed to your HF account.
PROVIDERS: dict[str, Callable[[], Provider]] = {
    "mock": MockProvider,
    "hf-fal-ai": lambda: HuggingFaceProvider("fal-ai"),
}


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


def resolve_provider_name(episode: Episode, override: str | None) -> str:
    """Returns which image provider a stage should use for ``episode``.

    Precedence, most specific first: the ``--provider`` flag, the episode's
    ``provider:`` in ``plan.yaml``, then the series' ``models.image.provider``.
    The episode level exists so a test episode can pin itself to ``mock`` and a
    stray ``--spend`` can't reach a paid backend.

    Args:
        episode: the loaded episode.
        override: the ``--provider`` flag, or ``None`` if not given.

    Returns:
        A provider name, not yet checked against ``PROVIDERS``.
    """
    return override or episode.plan.provider or episode.series.models.image.provider


def _provider_or_exit(name: str) -> Provider:
    """Returns a provider instance by name, exiting if the name is unknown."""
    if name not in PROVIDERS:
        sys.exit(f"unknown provider {name!r}; available: {', '.join(sorted(PROVIDERS))}")
    return PROVIDERS[name]()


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


def _print_issues(issues: list[tuple[str, Issue]]) -> None:
    """Prints prompt issues, each once with the items it affects.

    The same issue usually repeats (a missing sheet hits every frame the
    character is in), so grouping keeps the output readable.
    """
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for item, issue in issues:
        grouped.setdefault((issue.level, issue.where, issue.message), []).append(item)
    for (level, where, message), items in grouped.items():
        print(f"{level}: {where}: {message} [{', '.join(items)}]")


def cmd_keyframes(args: argparse.Namespace) -> None:
    """Runs the keyframe stage and prints prompt issues, cost and outputs."""
    episode = _load_or_exit(args.episode)
    provider_name = resolve_provider_name(episode, args.provider)
    provider = _provider_or_exit(provider_name)
    ledger = Ledger(episode.root / "ledger.jsonl")

    try:
        report = run_keyframes(episode, provider, Cache(CACHE_ROOT), ledger, spend=args.spend)
    except (BudgetExceeded, ProviderError) as error:
        sys.exit(f"keyframes stopped: {error}")

    _print_issues(report.issues)
    print(f"prompts: {episode.build / 'keyframes' / 'prompts'}")
    if report.has_errors:
        sys.exit("keyframes stopped: fix the errors above; nothing was sent")

    for row in report.rows:
        print(f"{row.id:<8} {row.status:<10} ${row.estimate_usd:.2f}")
    remaining = episode.plan.budget_usd - ledger.spent_usd()
    print(
        f"{provider_name}  uncached cost ${report.to_spend_usd:.2f}, budget left ${remaining:.2f}"
    )
    if report.storyboard:
        print(f"storyboard: {report.storyboard}")
    elif not args.spend:
        print("dry run: nothing was sent. Re-run with --spend to generate.")


def cmd_sheets(args: argparse.Namespace) -> None:
    """Runs the character sheet stage and prints prompts, cost and candidates."""
    episode = _load_or_exit(args.episode)
    provider_name = resolve_provider_name(episode, args.provider)
    provider = _provider_or_exit(provider_name)
    ledger = Ledger(episode.root / "ledger.jsonl")

    try:
        report = run_sheets(
            episode,
            provider,
            Cache(CACHE_ROOT),
            ledger,
            cast_ids=args.cast,
            candidates=args.candidates,
            spend=args.spend,
            model=args.model,
        )
    except (BudgetExceeded, ProviderError, ValueError) as error:
        # ValueError covers EpisodeError (unknown --cast) and a bad --candidates.
        sys.exit(f"sheets stopped: {error}")

    if not report.cast_ids:
        print("every character in this episode has an approved sheet; use --cast to redraw one")
        return
    _print_issues(report.issues)
    for cast_id in report.cast_ids:
        print(f"prompt: {episode.build / 'sheets' / cast_id / 'prompt.txt'}")
    if report.has_errors:
        sys.exit("sheets stopped: fix the errors above; nothing was sent")

    for row in report.rows:
        label = f"{row.cast_id} #{row.seed}"
        print(f"{label:<14} {row.status:<10} ${row.estimate_usd:.2f}")
    remaining = episode.plan.budget_usd - ledger.spent_usd()
    print(
        f"{provider_name}  uncached cost ${report.to_spend_usd:.2f}, budget left ${remaining:.2f}"
    )
    if report.grid:
        print(f"candidates: {report.grid}")
        print(
            "approve: check one against the character's checklist, copy it next to the file "
            "that declares the character, and set its sheet: path"
        )
    elif not args.spend:
        print("dry run: nothing was sent. Re-run with --spend to generate.")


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

    sheets = commands.add_parser("sheets", help="draft candidate character sheets")
    sheets.add_argument("episode", type=Path)
    sheets.add_argument(
        "--cast", nargs="+", help="cast ids to draw (default: cast with no approved sheet)"
    )
    sheets.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help=f"seeds per character (default {DEFAULT_CANDIDATES})",
    )
    sheets.add_argument(
        "--model", help="try another priced model instead of the series' (to compare)"
    )
    sheets.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        help="use this provider instead of the episode's or series' (e.g. mock)",
    )
    sheets.add_argument("--spend", action="store_true", help="make real model calls")
    sheets.set_defaults(handler=cmd_sheets)

    keyframes = commands.add_parser("keyframes", help="build keyframe prompts and images")
    keyframes.add_argument("episode", type=Path)
    keyframes.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        help="use this provider instead of the episode's or series' (e.g. mock)",
    )
    keyframes.add_argument("--spend", action="store_true", help="make real model calls")
    keyframes.set_defaults(handler=cmd_keyframes)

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
