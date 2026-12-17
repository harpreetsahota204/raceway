"""The shorts task pack's gate: what the harness checks after every lane turn.

One subcommand, wired up in ``task.yaml``; it runs in the lane workspace and
must exit 0 for the lane to pass:

- ``gate.py check`` — the episode exists, parses, names the demo series, fits
  the word band, loads against its series (schema, sets, cast, sheets), carries
  scene code, and its rendered ``episode.mp4`` passes ``studio qa`` against a
  clock that still matches the plan and the voice transcript.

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
from studio.clock import build_clock, load_clock  # noqa: E402
from studio.episode import load_episode  # noqa: E402
from studio.qa import qa_video  # noqa: E402
from studio.words import load_words, tokenize  # noqa: E402

EPISODE = Path("episodes/race")
SERIES_ROOT = Path("series")
SERIES = "demo"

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
    """Checks the episode files, plan, narration length, schema and finished film."""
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
        problems += _length_problems(plan)

    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        raise SystemExit(1)

    try:
        episode = load_episode(EPISODE, SERIES_ROOT)
    except Exception as error:  # EpisodeError or a schema error, which names fields
        fail(f"the plan does not load against its series: {str(error)[:1500]}")

    _check_film(episode)
    print(
        f"ok: episode exists, names the demo series, fits the {SECONDS:.0f}-second word band, "
        "and the film passes studio qa"
    )


def _check_film(episode: object) -> None:
    """Checks the scene code, the clock and the rendered film's QA report.

    Args:
        episode: the loaded episode (``studio.episode.Episode``).
    """
    scenes = EPISODE / "scenes"
    words_path = EPISODE / "build" / "voice" / "words.json"
    clock_path = EPISODE / "build" / "clock.json"
    video = EPISODE / "episode.mp4"

    problems: list[str] = []
    if not scenes.is_dir() or not any(path.is_file() for path in scenes.iterdir()):
        problems.append(
            "episodes/race/scenes/ has no scene code (write code in any language that draws "
            "180x320 frames from build/clock.json into build/frames/*.png or build/logical.mp4)"
        )
    if not words_path.is_file():
        problems.append(
            "missing build/voice/words.json — run `uv run studio voice episodes/race --mock`"
        )
    if not clock_path.is_file():
        problems.append("missing build/clock.json — run `uv run studio clock episodes/race`")
    if not video.is_file() or video.stat().st_size == 0:
        problems.append(
            "missing episodes/race/episode.mp4 — run your scene code, then `uv run studio render "
            "episodes/race` and `uv run studio finish episodes/race`"
        )
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        raise SystemExit(1)

    try:
        heard = load_words(words_path)
        expected = build_clock(episode.plan, heard)
        clock = load_clock(clock_path)
    except Exception as error:
        fail(f"clock: {error}")
    if (clock.fps, tuple(clock.size), clock.duration_frames) != (
        expected.fps,
        tuple(expected.size),
        expected.duration_frames,
    ):
        fail(
            f"build/clock.json is stale ({clock.duration_frames} frames, plan+voice give "
            f"{expected.duration_frames}) — re-run studio clock, then render and finish again"
        )

    report = qa_video(
        video,
        fps=clock.fps,
        size=episode.plan.size,
        duration_frames=clock.duration_frames,
    )
    if not report.passed:
        details: list[str] = []
        fmt, motion, audio = report.format, report.motion, report.audio
        if not fmt.passed:
            details.append(
                f"format {fmt.width}x{fmt.height} {fmt.fps:.2f} fps {fmt.duration:.2f} s "
                f"audio={fmt.has_audio} (want {episode.plan.size[0]}x{episode.plan.size[1]}, "
                f"{clock.fps} fps, {clock.duration_frames} frames)"
            )
        if not motion.passed:
            details.append(
                f"motion frozen={len(motion.frozen)} flashes={len(motion.flashes)} "
                f"frame0_ok={motion.frame0_ok}"
            )
        if audio is not None and not audio.passed:
            details.append(f"audio lufs={audio.lufs} true_peak={audio.true_peak}")
        fail("the film failed studio qa: " + "; ".join(details))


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


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check":
        check()
    else:
        print("usage: gate.py check")
        raise SystemExit(2)
