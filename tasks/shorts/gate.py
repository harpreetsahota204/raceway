"""The shorts task pack's gate: what the harness checks after every lane turn.

Two subcommands, wired up in ``task.yaml``; both run in the lane workspace and
must exit 0 for the lane to pass:

- ``gate.py check`` — the episode exists, parses, names the demo series and the
  mock provider, fits the word band, and loads against its series.
- ``gate.py keyframes`` — the studio pipeline assembles and checks every
  keyframe prompt (dry run on the mock provider; nothing is spent).

Everything here could be done by a human with ``uv run studio ...``; the gate
just runs it every turn and reports failures back to the model. The word band
is enforced here rather than in the plan schema because it judges the story's
length, not the plan's structure.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The gate runs with cwd = lane workspace, but sys.path[0] is this file's folder
# (the task pack); the lane's `studio` package lives in the workspace.
sys.path.insert(0, str(Path.cwd()))

import yaml  # noqa: E402
from studio.episode import load_episode  # noqa: E402
from studio.keyframes import run_keyframes  # noqa: E402
from studio.providers.mock import MockProvider  # noqa: E402
from studio.words import tokenize  # noqa: E402

EPISODE = Path("episodes/race")
SERIES_ROOT = Path("series")
SERIES = "demo"
PROVIDER = "mock"

# The brief promises this many seconds at 2.7 words per second, ±15%. The
# engine passes the task pack's vars as RACEWAY_VAR_*; `seconds` is the one
# var this pack declares.
SECONDS = float(os.environ.get("RACEWAY_VAR_SECONDS", "30"))
WORDS_PER_SECOND = 2.7
TOLERANCE = 0.15


def fail(message: str) -> None:
    """Prints a failure line and exits nonzero, so the gate stops the lane.

    Args:
        message: what failed and, where possible, what to do about it.
    """
    print(f"FAIL {message}")
    raise SystemExit(1)


def check() -> None:
    """Checks the episode's files, plan fields, narration length and schema."""
    problems: list[str] = []
    for name in ("script.md", "sources.md", "plan.yaml"):
        path = EPISODE / name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"{path} is missing or empty")

    plan: dict | None = None
    if (EPISODE / "plan.yaml").is_file():
        try:
            plan = yaml.safe_load((EPISODE / "plan.yaml").read_text())
            if not isinstance(plan, dict):
                raise ValueError("not a mapping")
        except (yaml.YAMLError, ValueError) as error:
            problems.append(f"{EPISODE / 'plan.yaml'} does not parse: {error}")

    if plan is not None:
        if plan.get("series") != SERIES:
            problems.append(f"series must be {SERIES!r}, got {plan.get('series')!r}")
        if plan.get("provider") != PROVIDER:
            problems.append(f"provider must be {PROVIDER!r}, got {plan.get('provider')!r}")
        problems += _length_problems(plan)

    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        raise SystemExit(1)

    try:
        load_episode(EPISODE, SERIES_ROOT)
    except Exception as error:  # EpisodeError or a schema error, which names fields
        fail(f"the plan does not load against its series: {str(error)[:1500]}")
    print("ok: episode exists, names the demo series and mock provider, and fits the word band")


def _length_problems(plan: dict) -> list[str]:
    """Collects narration-length problems from the plan's shots.

    Args:
        plan: the parsed plan mapping.

    Returns:
        One message per problem; empty when the length is inside the band.
    """
    takes = plan.get("takes")
    if not isinstance(takes, list):
        return ["takes: expected a list"]
    words: list[str] = []
    for take in takes:
        shots = take.get("shots") if isinstance(take, dict) else None
        if not isinstance(shots, list):
            return ["every take needs a list of shots"]
        for shot in shots:
            text = shot.get("words") if isinstance(shot, dict) else None
            if not isinstance(text, str) or not text.strip():
                return ["every shot needs a non-empty `words` string (its exact narration)"]
            words += tokenize(text)

    target = SECONDS * WORDS_PER_SECOND
    low, high = target * (1 - TOLERANCE), target * (1 + TOLERANCE)
    if not low <= len(words) <= high:
        return [
            f"narration is {len(words)} words; a {SECONDS:.0f}-second short needs "
            f"{low:.0f}-{high:.0f} ({WORDS_PER_SECOND} words/second)"
        ]
    return []


def keyframes() -> None:
    """Assembles and checks every keyframe prompt on the mock provider (dry run)."""
    try:
        episode = load_episode(EPISODE, SERIES_ROOT)
    except Exception as error:  # EpisodeError or a schema error, which names fields
        fail(f"cannot load the episode: {str(error)[:1500]}")

    # Same backends the studio CLI would use. A dry run writes no outputs and
    # appends no ledger entries, so these paths are never created.
    from studio.cache import Cache
    from studio.ledger import Ledger

    report = run_keyframes(
        episode, MockProvider(), Cache(Path("cache")), Ledger(EPISODE / "ledger.jsonl"), spend=False
    )
    errors = [f"{item}: {issue.message}" for item, issue in report.issues if issue.level == "error"]
    if errors or report.has_errors:
        for error in errors or ["the keyframe stage reported errors (see its output above)"]:
            print(f"FAIL {error}")
        raise SystemExit(1)
    print(f"ok: {len(report.rows)} keyframe prompts assembled and checked (mock, dry run)")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check":
        check()
    elif command == "keyframes":
        keyframes()
    else:
        print("usage: gate.py check | gate.py keyframes")
        raise SystemExit(2)
