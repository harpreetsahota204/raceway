"""The ``studio`` command: how the agent and you drive the pipeline.

Commands:

- ``studio check EPISODE``: validates ``plan.yaml`` against its series, no voice needed.
- ``studio voice EPISODE --mock``: writes the voice WAV and word transcript
  to ``build/voice/`` (the real local TTS provider replaces ``--mock`` in
  milestone 4).
- ``studio clock EPISODE``: times the plan against the measured voice and
  writes ``build/clock.json``.
- ``studio render EPISODE``: validates the episode's logical frames
  (``build/frames/*.png`` or ``build/logical.mp4``), upscales nearest to the
  output size and encodes ``build/picture.mp4``.
- ``studio finish EPISODE``: burns captions and muxes the sound mix into
  ``<episode>/episode.mp4``.
- ``studio qa EPISODE``: runs the format/motion/audio checks on the finished
  film and writes ``build/qa.json``.
- ``studio spend EPISODE``: prints the episode's spend per stage from its ledger.

Model racing moved to the ``raceway`` repo (``../raceway``); this CLI is the
pipeline one episode at a time.

An episode is a folder under ``episodes/`` holding ``plan.yaml`` (plus its own
scene code, in any language, that draws logical-resolution frames); its series
lives under ``series/``. Paid outputs (the cloned voice) go through the gateway
to the repo-wide ``cache/``; generated files go to ``<episode>/build/``. The
renderer itself is code and spends nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from studio.cache import Cache
from studio.clock import Clock, build_clock, load_clock
from studio.episode import Episode, EpisodeError, load_episode
from studio.finish import FinishError, finish
from studio.ledger import Ledger
from studio.providers.base import ProviderError
from studio.providers.qwen_tts import QwenTTSProvider
from studio.qa import qa_video
from studio.render import RenderError, render
from studio.voice import mock_voice, real_voice
from studio.words import load_words

# The package is installed in editable mode from the repo, so its parent is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SERIES_ROOT = REPO_ROOT / "series"

# Default transcript location written by the voice stage (milestone 4).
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


def _load_clock_or_exit(episode: Episode) -> Clock:
    """Loads ``build/clock.json`` for an episode, exiting with a readable message.

    Args:
        episode: the validated episode.

    Returns:
        The timed film.
    """
    path = episode.build / "clock.json"
    if not path.exists():
        sys.exit(f"no clock at {path}; run studio clock first")
    try:
        return load_clock(path)
    except ValueError as error:
        sys.exit(str(error))


def cmd_voice(args: argparse.Namespace) -> None:
    """Writes the voice WAV and word transcript to ``build/voice/``."""
    episode = _load_or_exit(args.episode)
    voice_dir = episode.build / "voice"
    if args.mock:
        try:
            result = mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
        except ValueError as error:
            sys.exit(f"voice failed: {error}")
        print(
            f"wrote {result.voice_path} (mock): {result.words} words, "
            f"{result.duration_seconds:.2f} s"
        )
        return
    try:
        real = real_voice(
            episode.plan,
            Cache(REPO_ROOT / "cache"),
            Ledger(episode.root / "ledger.jsonl"),
            QwenTTSProvider(),
            spend=args.spend,
            words_path=voice_dir / "words.json",
            voice_path=voice_dir / "voice.wav",
            asr_model=args.asr_model,
        )
    except (ValueError, ProviderError, ImportError) as error:
        sys.exit(f"voice failed: {error}")
    if real.dry_run:
        print(
            f"dry run: {real.shots} voice clips would be synthesized with "
            f"{', '.join(real.speakers)} (local model, $0); pass --spend to synthesize"
        )
        return
    print(
        f"wrote {real.voice_path}: {real.shots} shots, voices {', '.join(real.speakers)}, "
        f"{real.duration_seconds:.2f} s; transcript {real.words_path}"
    )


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


def cmd_render(args: argparse.Namespace) -> None:
    """Encodes the episode's logical frames into ``build/picture.mp4``."""
    episode = _load_or_exit(args.episode)
    clock = _load_clock_or_exit(episode)
    try:
        result = render(episode, clock)
    except RenderError as error:
        sys.exit(f"render failed: {error}")
    print(
        f"wrote {result.path}: {result.frames} frames, logical {result.logical[0]}x"
        f"{result.logical[1]} -> {result.size[0]}x{result.size[1]} (x{result.scale}), "
        f"{result.fps} fps"
    )


def cmd_finish(args: argparse.Namespace) -> None:
    """Burns captions and muxes the sound mix into ``<episode>/episode.mp4``."""
    episode = _load_or_exit(args.episode)
    clock = _load_clock_or_exit(episode)
    words_path = args.words or episode.root / DEFAULT_WORDS
    if not words_path.exists():
        sys.exit(f"no voice transcript at {words_path}; run studio voice first")
    try:
        heard = load_words(words_path)
        result = finish(episode, clock, heard, episode.build / "voice" / "voice.wav")
    except (FinishError, ValueError) as error:
        sys.exit(f"finish failed: {error}")
    print(
        f"wrote {result.path}: {result.captions} captions, "
        f"mix {result.mix.mix_path} ({result.mix.duration_seconds:.2f} s)"
    )


def cmd_qa(args: argparse.Namespace) -> None:
    """Runs format, motion and audio checks on the finished film."""
    episode = _load_or_exit(args.episode)
    clock = _load_clock_or_exit(episode)
    video = args.video or episode.root / "episode.mp4"
    if not video.exists():
        sys.exit(f"no film at {video}; run studio finish first")
    try:
        report = qa_video(
            video,
            fps=clock.fps,
            size=episode.plan.size,
            duration_frames=clock.duration_frames,
        )
    except (ValueError, RuntimeError) as error:
        sys.exit(f"qa failed: {error}")
    out = episode.build / "qa.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_json(), indent=2))

    fmt, motion, audio = report.format, report.motion, report.audio
    print(
        f"format: {fmt.width}x{fmt.height} {fmt.fps:.2f} fps {fmt.duration:.2f} s "
        f"audio={'yes' if fmt.has_audio else 'no'} -> {'pass' if fmt.passed else 'FAIL'}"
    )
    print(
        f"motion: {motion.frames} frames, median step {motion.median_step:.2f}, "
        f"{len(motion.frozen)} frozen, {len(motion.flashes)} flashes, "
        f"{len(motion.cuts)} cuts -> {'pass' if motion.passed else 'FAIL'}"
    )
    if audio is not None:
        lufs = "n/a" if audio.lufs is None else f"{audio.lufs:.1f}"
        peak = "n/a" if audio.true_peak is None else f"{audio.true_peak:.1f}"
        print(
            f"audio: {lufs} LUFS, true peak {peak} dBTP -> "
            f"{'pass' if audio.passed else 'FAIL'}"
        )
    print(f"wrote {out}: {'pass' if report.passed else 'FAIL'}")
    if not report.passed:
        sys.exit(1)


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

    voice = commands.add_parser("voice", help="synthesize the voice WAV and word transcript")
    voice.add_argument("episode", type=Path)
    voice.add_argument(
        "--mock", action="store_true", help="use the deterministic stand-in voice"
    )
    voice.add_argument(
        "--spend",
        action="store_true",
        help="call the local voice model (costs $0; default dry run)",
    )
    voice.add_argument(
        "--asr-model",
        default="small",
        help="faster-whisper model for word timings (default: small)",
    )
    voice.set_defaults(handler=cmd_voice)

    clock = commands.add_parser("clock", help="time the plan against the voice")
    clock.add_argument("episode", type=Path)
    clock.add_argument("--words", type=Path, help=f"transcript (default: EPISODE/{DEFAULT_WORDS})")
    clock.set_defaults(handler=cmd_clock)

    render_cmd = commands.add_parser("render", help="upscale logical frames into picture.mp4")
    render_cmd.add_argument("episode", type=Path)
    render_cmd.set_defaults(handler=cmd_render)

    finish_cmd = commands.add_parser("finish", help="burn captions and mux sound into episode.mp4")
    finish_cmd.add_argument("episode", type=Path)
    finish_cmd.add_argument(
        "--words", type=Path, help=f"transcript (default: EPISODE/{DEFAULT_WORDS})"
    )
    finish_cmd.set_defaults(handler=cmd_finish)

    qa_cmd = commands.add_parser("qa", help="check the finished film and write build/qa.json")
    qa_cmd.add_argument("episode", type=Path)
    qa_cmd.add_argument("--video", type=Path, help="film to check (default: EPISODE/episode.mp4)")
    qa_cmd.set_defaults(handler=cmd_qa)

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
