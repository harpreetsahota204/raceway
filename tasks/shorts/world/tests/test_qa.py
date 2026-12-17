"""Tests QA measurements: motion, freezes, cuts, audio, cues, and format."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from studio.clock import build_clock
from studio.plan import Plan
from studio.providers.base import JSONValue
from studio.qa import (
    FrameStats,
    VideoInfo,
    analyse_motion,
    check_format,
    compare_cuts,
    motion_graph,
    probe,
    qa_video,
    rms_envelope,
    verify_sound,
)
from studio.sound import SAMPLE_RATE, write_wav
from studio.words import TimedToken

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)


def _stats(
    changes: list[float],
    *,
    skip: list[float] | None = None,
    mean: float = 100.0,
    std: float | list[float] = 40.0,
    seam: float = 0.0,
) -> FrameStats:
    """Builds synthetic frame stats with constant or per-frame brightness and contrast."""
    count = len(changes)
    skips = skip if skip is not None else [math.nan] * count
    stds = np.full(count, std, dtype=float) if isinstance(std, float) else np.array(std)
    return FrameStats(
        count=count,
        mean=np.full(count, mean, dtype=float),
        std=stds,
        change=np.array(changes, dtype=float),
        skip=np.array(skips, dtype=float),
        seam=seam,
    )


def test_motion_graph_averages_each_second() -> None:
    """The graph is one mean-change number per one-second window."""
    changes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert motion_graph(changes, fps=2) == [1.5, 3.5, 5.0]


def test_freeze_is_detected_and_flagged() -> None:
    """Half a second of identical frames is reported as a freeze and fails."""
    changes = [0.0] + [0.0] * 15 + [5.0] * 14  # 16 still frame changes at 30 fps
    report = analyse_motion(_stats(changes), fps=30.0)
    assert len(report.frozen) == 1
    assert report.frozen[0].seconds == pytest.approx(0.53)
    assert report.freezes_ok is False
    assert report.passed is False


def test_short_hold_is_not_a_freeze() -> None:
    """A sub-0.5 s hold is allowed."""
    changes = [0.0] + [0.0] * 8 + [5.0] * 10
    report = analyse_motion(_stats(changes), fps=30.0)
    assert report.frozen == []
    assert report.freezes_ok is True


def test_single_frame_flash_is_detected() -> None:
    """A frame that differs from both neighbours which match is a flash."""
    changes = [0.0] + [0.1] * 10 + [10.0, 10.0] + [0.1] * 10
    skip = [math.nan] * len(changes)
    skip[11] = 0.1  # frames 10 and 12 look alike
    report = analyse_motion(_stats(changes, skip=skip), fps=10.0)
    assert report.flashes == [1.1]
    assert report.flashes_ok is False
    assert report.passed is False


def test_cut_and_pop_are_distinguished() -> None:
    """A large persistent jump is a cut; a smaller isolated spike is a pop."""
    changes = [0.2] * 40
    changes[10] = 3.0  # pop: > 3x both neighbours, below the cut floor of 6
    changes[20] = 20.0  # cut: stays high, not a flash
    report = analyse_motion(_stats(changes), fps=10.0)
    assert report.cuts == [2.0]
    assert report.pops == [1.0]


def test_flat_frames_are_reported_but_do_not_fail() -> None:
    """Near-uniform frames after frame 0 are flagged as a warning-level list."""
    stds = [40.0, 2.0, 2.0, 2.0] + [40.0] * 6
    report = analyse_motion(_stats([1.0] * 10, std=stds), fps=10.0)
    assert len(report.flat) == 1
    assert report.flat[0].start_seconds == 0.1
    assert report.flat[0].end_seconds == 0.4
    assert report.passed is True


def test_black_frame_zero_fails() -> None:
    """A black or flat first frame fails: thumbnails show it."""
    report = analyse_motion(_stats([1.0] * 10, mean=0.0, std=0.0), fps=10.0)
    assert report.frame0_ok is False
    assert report.passed is False


def test_loop_seam_checks_step_and_speed() -> None:
    """A seam comparable to a normal frame step passes; a jump fails."""
    smooth = analyse_motion(_stats([0.0] + [1.0] * 20, seam=1.2), fps=10.0, loop=True)
    assert smooth.loop is not None and smooth.loop.ok is True
    assert smooth.passed is True

    jumpy = analyse_motion(_stats([0.0] + [1.0] * 20, seam=5.0), fps=10.0, loop=True)
    assert jumpy.loop is not None and jumpy.loop.ok is False
    assert jumpy.passed is False


def test_compare_cuts_measures_frame_error_and_missing() -> None:
    """Matched cuts report their offset in frames; far or absent cuts are missing."""
    matched = compare_cuts([1.0, 2.0], [1.0, 2.03], fps=30.0)
    assert matched is not None
    assert matched.max_err_frames == pytest.approx(0.9)
    assert matched.missing == [] and matched.unplanned == []
    assert matched.passed is True

    missing = compare_cuts([1.0], [1.0, 3.0], fps=30.0)
    assert missing is not None and missing.missing == [3.0]
    assert missing.passed is False

    unplanned = compare_cuts([1.0, 4.0], [1.0], fps=30.0)
    assert unplanned is not None and unplanned.unplanned == [4.0]
    assert unplanned.passed is True
    assert compare_cuts([1.0], [], fps=30.0) is None


def test_check_format_passes_matching_lock_and_flags_mismatches() -> None:
    """Resolution, frame rate, duration and audio stream are each checked."""
    info = VideoInfo(1080, 1920, 30.0, 10.0, True)
    report = check_format(info, fps=30, size=(1080, 1920), duration_frames=300)
    assert report.passed is True
    assert report.size_ok and report.fps_ok and report.audio_ok
    assert report.duration_ok is True

    wrong = check_format(
        VideoInfo(720, 1280, 25.0, 8.0, False),
        fps=30,
        size=(1080, 1920),
        duration_frames=300,
    )
    assert not wrong.size_ok and not wrong.fps_ok
    assert wrong.duration_ok is False and not wrong.audio_ok
    assert wrong.passed is False
    assert check_format(info, fps=30, size=(1080, 1920)).duration_ok is None


def test_rms_envelope_measures_constant_signal() -> None:
    """A constant 0.5 signal has an RMS envelope of 0.5 everywhere."""
    envelope = rms_envelope(np.full(4800 + 100, 0.5), window=4800)
    assert len(envelope) == 101
    assert np.allclose(envelope, 0.5)
    assert rms_envelope(np.zeros(100), window=4800).size == 0


def test_verify_sound_checks_cue_peak_and_silence(
    tmp_path: Path, plan_data: dict[str, JSONValue], transcript: list[TimedToken]
) -> None:
    """A click on the cue frame passes; moving it or loudening a silence fails."""
    plan = Plan.model_validate(plan_data)
    clock = build_clock(plan, transcript)
    length = round(clock.duration_frames / clock.fps * SAMPLE_RATE)
    cue_sample = round(75 / clock.fps * SAMPLE_RATE)

    aligned = np.zeros(length, dtype=np.float32)
    aligned[cue_sample] = 0.8
    path = tmp_path / "nonvoice.wav"
    write_wav(path, aligned)
    report = verify_sound(path, clock, silences=[(0.0, 1.0)])
    assert report.passed is True
    assert report.cues[0].offset_frames == 0.0
    assert report.silences[0].ok is True

    late = np.zeros(length, dtype=np.float32)
    late[cue_sample + round(1.5 * SAMPLE_RATE / clock.fps)] = 0.8
    write_wav(path, late)
    report = verify_sound(path, clock)
    assert report.cues[0].ok is False
    assert abs(report.cues[0].offset_frames) > 1.0
    assert report.passed is False

    noisy = np.zeros(length, dtype=np.float32)
    noisy[round(0.4 * SAMPLE_RATE) : round(0.6 * SAMPLE_RATE)] = 0.8
    write_wav(path, noisy)
    report = verify_sound(path, clock, silences=[(0.0, 1.0)])
    assert report.silences[0].ok is False
    assert report.passed is False


@needs_ffmpeg
def test_probe_and_audio_analysis_on_generated_video(tmp_path: Path) -> None:
    """ffprobe and ebur128 read a generated clip's format and loudness numbers."""
    video = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x90:rate=10:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )

    info = probe(video)
    assert (info.width, info.height) == (160, 90)
    assert info.fps == pytest.approx(10.0)
    assert info.duration == pytest.approx(2.0, abs=0.1)
    assert info.has_audio is True

    report = qa_video(video, fps=10, size=(160, 90), duration_frames=20)
    assert report.format.passed is True
    assert report.motion.frames == 20
    assert report.motion.freezes_ok is True
    assert report.audio is not None
    assert report.audio.lufs is not None and report.audio.true_peak is not None
    assert report.audio.loudest_at is not None
    assert report.passed == (
        report.format.passed
        and report.motion.passed
        and report.audio.passed
    )


@needs_ffmpeg
def test_frozen_video_is_detected_end_to_end(tmp_path: Path) -> None:
    """A still image encoded as video reports one long freeze and fails QA."""
    video = tmp_path / "still.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x808080:size=160x90:rate=10:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    info = probe(video)
    assert info.has_audio is False
    report = qa_video(video, fps=10, size=(160, 90))
    assert report.motion.frames == 10
    assert len(report.motion.frozen) == 1
    assert report.motion.frozen[0].seconds == pytest.approx(1.0, abs=0.11)
    assert report.motion.passed is False
    assert report.audio is None
    assert report.format.audio_ok is False
    assert report.passed is False
