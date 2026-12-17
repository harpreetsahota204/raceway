"""Measured QA for the rendered film: motion, audio, cues, and format.

Ported from three archive tools, unified into functions that return structured
pass/fail numbers instead of printing: 001's ``verify_sound.py`` (cue peaks
and silences on the non-voice stem), the harness's ``qa_motion.py`` (motion
graph, freezes, loop seam), and ``qa_video.py`` (stream format, flashes, pops,
cuts, loudness, silence depth). The film's review sheets and text-box checks
were left out: they depended on the old timeline schema and are review aids,
not pass/fail measurements.

Entry points:
- ``qa_video``: the full report for one rendered file (format + motion +
  optional cut alignment + audio).
- ``analyse_motion`` / ``motion_graph``: picture-only measurements on
  ``FrameStats`` read from the video.
- ``analyse_audio``: loudness (-14 LUFS), true peak, loudest moment, silences.
- ``verify_sound``: cue alignment within one frame and planned-silence depth on
  a ``mix_sound`` non-voice stem.
- ``check_format`` / ``probe``: resolution, frame rate, duration, audio stream.

Needs ``ffmpeg`` and ``ffprobe`` on PATH (same requirement as the sound stage).
Called by the QA stage and the ``studio`` CLI; reads the output of
``studio.sound.mix_sound``.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from studio.clock import Clock
from studio.sound import SAMPLE_RATE, read_wav

# Analysis frames are tiny greyscale copies; plenty for frame diffs and contrast.
ANALYSIS_WIDTH: int = 192
# A frame pair whose mean absolute change (0-255 scale) is below this is "still".
FREEZE_EPS: float = 0.25
# Seconds of stillness before a freeze is reported (a sub-second hold is intended).
FREEZE_MIN_SECONDS: float = 0.5
# Loudness target and limits from the delivery spec and 001's QA.
TARGET_LUFS: float = -14.0
LUFS_TOLERANCE: float = 1.0
MAX_TRUE_PEAK_DBTP: float = -1.0
# A silence is at least this far below the film's p90 level AND below this absolute
# level, so a quiet music bed under a loud film does not count as silence.
SILENCE_REL_DB: float = 15.0
SILENCE_ABS_DBFS: float = -30.0
MIN_SILENCE_SECONDS: float = 0.4
# The sound stage places every cue peak on its clock frame; QA allows one frame.
CUE_TOLERANCE_FRAMES: float = 1.0
# Verification looks this many frames either side of a cue for its peak.
CUE_SEARCH_FRAMES: float = 2.0
# RMS window for the non-voice stem checks: 100 ms at 48 kHz.
RMS_WINDOW: int = 4800


@dataclass(frozen=True)
class VideoInfo:
    """Stream facts read from ffprobe.

    Attributes:
        width: video width in pixels.
        height: video height in pixels.
        fps: video frame rate.
        duration: container duration in seconds.
        has_audio: whether an audio stream is present.
    """

    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool

    def to_json(self) -> dict[str, object]:
        """Returns the info as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class FrameStats:
    """Per-frame statistics streamed from a video's tiny greyscale frames.

    Attributes:
        count: number of frames read.
        mean: per-frame mean brightness (0-255).
        std: per-frame brightness standard deviation (0-255).
        change: per-frame mean absolute change from the previous frame; ``change[0]`` is 0.
        skip: ``|frame[i+1] - frame[i-1]|`` stored at index ``i``; NaN at the ends.
        seam: mean absolute change from the last frame to the first, or NaN.
    """

    count: int
    mean: np.ndarray
    std: np.ndarray
    change: np.ndarray
    skip: np.ndarray
    seam: float


@dataclass(frozen=True)
class FreezeRun:
    """A stretch of effectively identical consecutive frames.

    Attributes:
        start_seconds: film time the freeze starts.
        end_seconds: film time the freeze ends.
        seconds: freeze length.
        to_end: True when the freeze runs to the last frame (a final hold).
    """

    start_seconds: float
    end_seconds: float
    seconds: float
    to_end: bool


@dataclass(frozen=True)
class FlatRun:
    """A stretch of near-uniform (near-blank) frames.

    Attributes:
        start_seconds: film time the stretch starts.
        end_seconds: film time the stretch ends.
    """

    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class LoopCheck:
    """Loop-seam measurements for a film meant to loop.

    Attributes:
        seam: last->first mean absolute change (0-255 scale).
        seam_vs_median: seam divided by the median frame step.
        speed_ratio: incoming/outgoing motion speed ratio.
        ok: True when the seam is invisible and the speed is balanced.
    """

    seam: float
    seam_vs_median: float
    speed_ratio: float
    ok: bool


@dataclass(frozen=True)
class MotionReport:
    """Picture measurements and pass/fail flags for one film.

    Attributes:
        frames: number of frames analyzed.
        fps: frame rate used for seconds.
        median_step: median per-frame change (0-255 scale).
        per_second: motion graph: mean frame change for each second of film.
        frozen: stretches at least ``freeze_seconds`` long below ``freeze_eps``.
        flat: near-uniform stretches after frame 0.
        flashes: seconds of single-frame flashes.
        pops: seconds of small one-frame spikes that are not cuts or flashes.
        cuts: seconds of detected hard cuts.
        frame0_mean: frame 0 mean brightness.
        frame0_contrast: frame 0 brightness standard deviation.
        frame0_ok: frame 0 is not black or flat.
        loop: loop-seam check when requested, else None.
        freezes_ok: no frozen stretches.
        flashes_ok: no single-frame flashes.
        passed: frame 0, freezes, flashes and (if requested) loop all pass.
    """

    frames: int
    fps: float
    median_step: float
    per_second: list[float]
    frozen: list[FreezeRun]
    flat: list[FlatRun]
    flashes: list[float]
    pops: list[float]
    cuts: list[float]
    frame0_mean: float
    frame0_contrast: float
    frame0_ok: bool
    loop: LoopCheck | None
    freezes_ok: bool
    flashes_ok: bool
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the report as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class CutComparison:
    """Detected cuts compared against planned cut times.

    Attributes:
        max_err_frames: largest absolute offset of a matched cut, in frames.
        errors_frames: signed offset per matched cut, in frames.
        missing: planned cut times with no detected cut within 0.5 s.
        unplanned: detected cut times with no planned cut within 0.5 s.
        passed: every planned cut found within one frame (unplanned cuts are listed).
    """

    max_err_frames: float
    errors_frames: list[float]
    missing: list[float]
    unplanned: list[float]
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the comparison as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class SilenceRun:
    """A measured quiet stretch in the audio.

    Attributes:
        start_seconds: start time in seconds.
        end_seconds: end time in seconds.
    """

    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class PlannedSilenceCheck:
    """Whether a planned silence is actually quiet in the mix.

    Attributes:
        start_seconds: planned start time in seconds.
        end_seconds: planned end time in seconds.
        max_db: loudest 100 ms window inside the silence, in dBFS.
        depth_db: how far that peak sits below the film's p90 level, in dB.
        ok: max_db is below the silence threshold.
    """

    start_seconds: float
    end_seconds: float
    max_db: float
    depth_db: float
    ok: bool


@dataclass(frozen=True)
class AudioReport:
    """Loudness and silence measurements for one film.

    Attributes:
        lufs: integrated loudness in LUFS, or None if unmeasurable.
        true_peak: true peak in dBTP, or None if unmeasurable.
        loudness_ok: loudness within tolerance and true peak under the limit.
        loudest_at: midpoint time of the loudest 100 ms window, in seconds.
        loudest_db: level of that window in dBFS.
        p90_db: 90th-percentile 100 ms level, in dBFS.
        silence_threshold_db: absolute level below which a stretch counts as silence.
        silences: measured silences of at least ``MIN_SILENCE_SECONDS``.
        silence_before_peak: a silence ends just before the loudest moment.
        planned_silences: depth checks for requested silence intervals.
        passed: loudness passes and every planned silence passes.
    """

    lufs: float | None
    true_peak: float | None
    loudness_ok: bool
    loudest_at: float | None
    loudest_db: float | None
    p90_db: float | None
    silence_threshold_db: float | None
    silences: list[SilenceRun]
    silence_before_peak: bool
    planned_silences: list[PlannedSilenceCheck]
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the report as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class CueCheck:
    """Whether one sound cue's peak lands on its clock frame in the non-voice stem.

    Attributes:
        frame: clock frame the cue is scheduled on.
        cue: cue name from the plan.
        expected_seconds: ``frame / fps``.
        measured_peak_seconds: where the stem's local peak was found.
        offset_frames: measured minus expected, in frames.
        ok: absolute offset is within the tolerance.
    """

    frame: int
    cue: str
    expected_seconds: float
    measured_peak_seconds: float
    offset_frames: float
    ok: bool


@dataclass(frozen=True)
class SilencePeakCheck:
    """Peak level inside a planned silence on the non-voice stem.

    Attributes:
        start_seconds: planned start time in seconds.
        end_seconds: planned end time in seconds.
        peak_dbfs: loudest 100 ms RMS inside the silence, in dBFS.
        ok: peak is below the silence threshold.
    """

    start_seconds: float
    end_seconds: float
    peak_dbfs: float
    ok: bool


@dataclass(frozen=True)
class SoundReport:
    """Cue-alignment and silence results for a ``mix_sound`` non-voice stem.

    Attributes:
        cues: one check per plan cue in film order.
        silences: one check per requested silence interval.
        passed: every cue and silence check passes.
    """

    cues: list[CueCheck]
    silences: list[SilencePeakCheck]
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the report as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class FormatReport:
    """Delivery format check against the plan's lock.

    Attributes:
        width: video width in pixels.
        height: video height in pixels.
        fps: video frame rate.
        duration: container duration in seconds.
        has_audio: whether an audio stream is present.
        expected_size: locked ``(width, height)``.
        expected_fps: locked frame rate.
        expected_frames: locked duration in frames, or None to skip.
        size_ok: resolution matches the lock.
        fps_ok: frame rate matches the lock.
        duration_ok: duration matches within the frame tolerance, or None if skipped.
        audio_ok: an audio stream is present.
        passed: every requested check passes.
    """

    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool
    expected_size: tuple[int, int]
    expected_fps: float
    expected_frames: int | None
    size_ok: bool
    fps_ok: bool
    duration_ok: bool | None
    audio_ok: bool
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the report as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class VideoQAReport:
    """The complete QA report for one rendered file.

    Attributes:
        video: path of the file measured.
        info: stream facts from ffprobe.
        format: delivery format check.
        motion: picture measurements.
        cuts_vs_plan: cut alignment when planned cuts were given, else None.
        audio: loudness and silence report, or None when there is no audio stream.
        passed: every sub-check passes.
    """

    video: str
    info: VideoInfo
    format: FormatReport
    motion: MotionReport
    cuts_vs_plan: CutComparison | None
    audio: AudioReport | None
    passed: bool

    def to_json(self) -> dict[str, object]:
        """Returns the report as plain JSON-ready data."""
        return asdict(self)


def _run_bytes(cmd: list[str]) -> bytes:
    """Runs a subprocess and returns its stdout bytes.

    Args:
        cmd: command and arguments.

    Returns:
        Raw standard output.

    Raises:
        RuntimeError: the command exits non-zero.
    """
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise RuntimeError(f"{cmd[0]} failed: {stderr[-800:]}")
    return result.stdout


def _run_text(cmd: list[str]) -> str:
    """Runs a subprocess and returns its stdout decoded as text."""
    return _run_bytes(cmd).decode()


def probe(path: Path) -> VideoInfo:
    """Reads a video's resolution, frame rate, duration and audio presence.

    Args:
        path: media file readable by ffprobe.

    Returns:
        The stream facts.

    Raises:
        RuntimeError: ffprobe fails or the file has no video stream.
    """
    output = json.loads(
        _run_text(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,r_frame_rate:format=duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    video = next((s for s in output["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise RuntimeError(f"{path}: no video stream")
    numerator, denominator = (int(part) for part in video["r_frame_rate"].split("/"))
    return VideoInfo(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=numerator / denominator,
        duration=float(output["format"]["duration"]),
        has_audio=any(s["codec_type"] == "audio" for s in output["streams"]),
    )


def frame_stats(path: Path, info: VideoInfo) -> FrameStats:
    """Streams tiny greyscale frames and keeps per-frame stats, never the film.

    Args:
        path: media file readable by ffmpeg.
        info: its probed stream facts (for aspect ratio).

    Returns:
        Per-frame statistics for motion analysis.

    Raises:
        RuntimeError: ffmpeg cannot decode the video.
    """
    analysis_width = ANALYSIS_WIDTH
    analysis_height = max(2, int(round(analysis_width * info.height / info.width / 2)) * 2)
    frame_bytes = analysis_width * analysis_height
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"scale={analysis_width}:{analysis_height}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None  # Popen was given a stdout pipe
    means: list[float] = []
    stds: list[float] = []
    changes: list[float] = []
    skips: list[float] = []
    previous: np.ndarray | None = None
    previous_two: np.ndarray | None = None
    first: np.ndarray | None = None
    while True:
        buffer = process.stdout.read(frame_bytes)
        if len(buffer) < frame_bytes:
            break
        frame = np.frombuffer(buffer, np.uint8).reshape(analysis_height, analysis_width)
        frame = frame.astype(np.int16)
        means.append(float(frame.mean()))
        stds.append(float(frame.std()))
        changes.append(float(np.abs(frame - previous).mean()) if previous is not None else 0.0)
        # skip[n] = |frame[n+1] - frame[n-1]|, recorded once frame n+1 arrives.
        if previous_two is not None:
            skips.append(float(np.abs(frame - previous_two).mean()))
        if first is None:
            first = frame
        previous_two, previous = previous, frame
    stderr = process.stderr.read() if process.stderr is not None else b""
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg frame decode failed: {stderr.decode(errors='replace')[-800:]}")

    count = len(means)
    skip = [math.nan, *skips, math.nan] if count >= 2 else [math.nan] * count
    seam = (
        float(np.abs(previous - first).mean())
        if count >= 2 and previous is not None and first is not None
        else math.nan
    )
    return FrameStats(
        count=count,
        mean=np.array(means),
        std=np.array(stds),
        change=np.array(changes),
        skip=np.array(skip[:count]),
        seam=seam,
    )


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Finds runs of consecutive True values.

    Args:
        mask: boolean array.

    Returns:
        ``(start, end)`` index pairs, end exclusive, in order.
    """
    found: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            found.append((start, index))
            start = None
    if start is not None:
        found.append((start, len(mask)))
    return found


def motion_graph(changes: np.ndarray, fps: float) -> list[float]:
    """Computes the motion graph: mean frame-to-frame change per second.

    Args:
        changes: per-frame mean absolute change (0-255 scale), length ``frames - 1``.
        fps: frame rate.

    Returns:
        Mean change for each one-second window of the film.
    """
    per_second = max(1, int(round(fps)))
    return [
        round(float(changes[start : start + per_second].mean()), 3)
        for start in range(0, len(changes), per_second)
    ]


def analyse_motion(
    stats: FrameStats,
    fps: float,
    *,
    loop: bool = False,
    freeze_seconds: float = FREEZE_MIN_SECONDS,
    freeze_eps: float = FREEZE_EPS,
) -> MotionReport:
    """Measures motion, freezes, flashes, cuts and the loop seam.

    Args:
        stats: per-frame statistics from ``frame_stats``.
        fps: frame rate used to convert frame indices to seconds.
        loop: whether to run the loop-seam check.
        freeze_seconds: minimum still stretch reported as a freeze.
        freeze_eps: mean absolute change below which a frame pair is still.

    Returns:
        Structured measurements and pass/fail flags.
    """
    changes = stats.change
    skip = stats.skip
    count = stats.count
    median_step = float(np.median(changes[1:])) if count > 2 else 0.0

    # Single-frame flashes: the frame differs from both neighbours, which resemble each other.
    flash_threshold = max(2.0, 4 * median_step)
    flashes = [
        index
        for index in range(1, count - 1)
        if changes[index] > flash_threshold
        and changes[index + 1] > flash_threshold
        and skip[index] < 0.35 * min(changes[index], changes[index + 1])
    ]
    flash_frames = set(flashes) | {index + 1 for index in flashes}

    # Cuts: a persistent jump well above the local motion level.
    cuts: list[int] = []
    for index in range(1, count):
        if index in flash_frames:
            continue
        low, high = max(1, index - 15), min(count, index + 16)
        local = np.concatenate([changes[low:index], changes[index + 1 : high]])
        local_median = float(np.median(local)) if local.size else 0.0
        if changes[index] > max(6.0, 3.5 * (local_median + 0.5)):
            cuts.append(index)

    # Pops: smaller spikes (3x both neighbours) that are neither cuts nor flashes.
    pops = [
        index
        for index in range(1, count - 1)
        if index not in flash_frames
        and index not in cuts
        and changes[index] > 2.0
        and changes[index] > 3 * max(changes[index - 1], changes[index + 1])
    ]

    # Frozen stretches and flat (near-uniform) frames.
    still = changes < freeze_eps
    if count:
        still[0] = False  # change[0] has no previous frame
    frozen = [
        FreezeRun(
            start_seconds=round((start - 1) / fps, 2),
            end_seconds=round(end / fps, 2),
            seconds=round((end - start + 1) / fps, 2),
            to_end=end >= count,
        )
        for start, end in runs(still)
        if (end - start + 1) / fps >= freeze_seconds
    ]
    flat = [
        FlatRun(start_seconds=round(start / fps, 2), end_seconds=round(end / fps, 2))
        for start, end in runs(stats.std < 6.0)
        if start > 0
    ]

    frame0_mean = round(float(stats.mean[0]), 1) if count else 0.0
    frame0_contrast = round(float(stats.std[0]), 1) if count else 0.0
    frame0_ok = count > 0 and frame0_mean >= 8.0 and frame0_contrast >= 6.0

    loop_check: LoopCheck | None = None
    if loop and count > 3:
        seam_vs_median = stats.seam / (median_step + 1e-6)
        speed_ratio = float((changes[count - 1] + 0.05) / (changes[1] + 0.05))
        # A mostly-still film has a median step near zero, so a tiny seam (< 0.5/255)
        # passes even when the ratio is large; nobody can see that join.
        loop_ok = bool(
            (seam_vs_median <= 2.0 or stats.seam < 0.5) and 0.5 <= speed_ratio <= 2.0
        )
        loop_check = LoopCheck(
            seam=round(stats.seam, 3),
            seam_vs_median=round(seam_vs_median, 2),
            speed_ratio=round(speed_ratio, 2),
            ok=loop_ok,
        )

    freezes_ok = not frozen
    flashes_ok = not flashes
    passed = (
        frame0_ok
        and freezes_ok
        and flashes_ok
        and (loop_check is None or loop_check.ok)
    )
    return MotionReport(
        frames=count,
        fps=fps,
        median_step=round(median_step, 3),
        per_second=motion_graph(changes[1:], fps),
        frozen=frozen,
        flat=flat,
        flashes=[round(index / fps, 3) for index in flashes],
        pops=[round(index / fps, 3) for index in pops],
        cuts=[round(index / fps, 3) for index in cuts],
        frame0_mean=frame0_mean,
        frame0_contrast=frame0_contrast,
        frame0_ok=frame0_ok,
        loop=loop_check,
        freezes_ok=freezes_ok,
        flashes_ok=flashes_ok,
        passed=passed,
    )


def compare_cuts(
    detected: list[float], expected: Sequence[float], fps: float
) -> CutComparison | None:
    """Compares detected cut times with the planned ones.

    Args:
        detected: cut times in seconds from ``analyse_motion``.
        expected: planned cut times in seconds.
        fps: frame rate for reporting offsets in frames.

    Returns:
        The comparison, or None when there are no planned cuts.
    """
    if not expected:
        return None
    errors: list[float] = []
    missing: list[float] = []
    for planned in expected:
        if not detected:
            missing.append(planned)
            continue
        nearest = min(detected, key=lambda cut: abs(cut - planned))
        if abs(nearest - planned) > 0.5:
            missing.append(planned)
        else:
            errors.append(round((nearest - planned) * fps, 2))
    unplanned = [
        cut for cut in detected if all(abs(cut - planned) > 0.5 for planned in expected)
    ]
    max_err = max((abs(error) for error in errors), default=0.0)
    return CutComparison(
        max_err_frames=max_err,
        errors_frames=errors,
        missing=missing,
        unplanned=unplanned,
        passed=max_err <= 1.0 and not missing,
    )


def measure_loudness(path: Path) -> tuple[float | None, float | None]:
    """Measures integrated loudness and true peak with ffmpeg's ebur128 filter.

    Args:
        path: media file with an audio stream.

    Returns:
        ``(lufs, true_peak_db)``; either is None when ffmpeg prints no value.

    Raises:
        RuntimeError: ffmpeg fails (for example, the file has no audio stream).
    """
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    )
    log = result.stderr.decode(errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg ebur128 failed: {log[-800:]}")
    summary = log[log.rfind("Summary:") :] if "Summary:" in log else ""
    integrated = re.search(r"I:\s+(-?[\d.]+|-inf)\s+LUFS", summary)
    peak = re.search(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf)\s+dBFS", summary)
    return (
        float(integrated.group(1)) if integrated else None,
        float(peak.group(1)) if peak else None,
    )


def analyse_audio(
    path: Path,
    *,
    planned_silences: Sequence[tuple[float, float]] = (),
    target_lufs: float = TARGET_LUFS,
    max_true_peak: float = MAX_TRUE_PEAK_DBTP,
    lufs_tolerance: float = LUFS_TOLERANCE,
    silence_rel: float = SILENCE_REL_DB,
    silence_abs: float = SILENCE_ABS_DBFS,
) -> AudioReport:
    """Measures loudness, true peak, the loudest moment, and silences.

    Args:
        path: media file with an audio stream.
        planned_silences: ``(from, to)`` seconds that should be quiet.
        target_lufs: integrated loudness target.
        max_true_peak: maximum allowed true peak in dBTP.
        lufs_tolerance: allowed distance from ``target_lufs``.
        silence_rel: a silence must be this many dB below the film's p90 level.
        silence_abs: ...and below this absolute level in dBFS.

    Returns:
        Structured measurements and pass/fail flags.

    Raises:
        RuntimeError: ffmpeg fails to measure or decode the audio.
    """
    lufs, true_peak = measure_loudness(path)
    loudness_ok = (
        lufs is not None
        and abs(lufs - target_lufs) <= lufs_tolerance
        and (true_peak if true_peak is not None else -99.0) <= max_true_peak
    )

    # Decode to 16 kHz mono for the 100 ms / 50 ms hop RMS envelope.
    sample_rate = 16_000
    raw = _run_bytes(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = np.frombuffer(raw, np.float32)
    window, hop = int(0.1 * sample_rate), int(0.05 * sample_rate)
    if samples.size < window:
        return AudioReport(
            lufs=lufs,
            true_peak=true_peak,
            loudness_ok=loudness_ok,
            loudest_at=None,
            loudest_db=None,
            p90_db=None,
            silence_threshold_db=None,
            silences=[],
            silence_before_peak=False,
            planned_silences=[],
            passed=loudness_ok,
        )
    window_count = 1 + (samples.size - window) // hop
    rms = np.array(
        [
            math.sqrt(float(np.mean(samples[k * hop : k * hop + window] ** 2)) + 1e-12)
            for k in range(window_count)
        ]
    )
    levels = 20 * np.log10(rms)
    loudest_index = int(np.argmax(levels))
    loudest_at = round((loudest_index * hop + window / 2) / sample_rate, 2)
    loudest_db = round(float(levels[loudest_index]), 1)
    p90 = float(np.percentile(levels, 90))
    threshold = min(p90 - silence_rel, silence_abs)
    silence_spans = [
        (start * hop / sample_rate, ((end - 1) * hop + window) / sample_rate)
        for start, end in runs(levels < threshold)
    ]
    silence_spans = [
        (start, end) for start, end in silence_spans if end - start >= MIN_SILENCE_SECONDS
    ]
    silences = [
        SilenceRun(start_seconds=round(start, 2), end_seconds=round(end, 2))
        for start, end in silence_spans
    ]
    silence_before_peak = any(
        end <= loudest_at + 0.05 and loudest_at - end <= 4.0 for _, end in silence_spans
    )

    planned_checks: list[PlannedSilenceCheck] = []
    for start_seconds, end_seconds in planned_silences:
        inside = [
            float(levels[index])
            for index in range(window_count)
            if index * hop / sample_rate >= start_seconds
            and (index * hop + window) / sample_rate <= end_seconds
        ]
        if not inside:
            continue
        loudest_inside = max(inside)
        planned_checks.append(
            PlannedSilenceCheck(
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                max_db=round(loudest_inside, 1),
                depth_db=round(p90 - loudest_inside, 1),
                ok=loudest_inside < threshold,
            )
        )
    passed = loudness_ok and all(check.ok for check in planned_checks)
    return AudioReport(
        lufs=lufs,
        true_peak=true_peak,
        loudness_ok=loudness_ok,
        loudest_at=loudest_at,
        loudest_db=loudest_db,
        p90_db=round(p90, 1),
        silence_threshold_db=round(threshold, 1),
        silences=silences,
        silence_before_peak=silence_before_peak,
        planned_silences=planned_checks,
        passed=passed,
    )


def rms_envelope(mono: np.ndarray, window: int = RMS_WINDOW) -> np.ndarray:
    """Computes a trailing 100 ms RMS envelope without quadratic convolution.

    Args:
        mono: one-dimensional audio samples.
        window: window length in samples; 4,800 is 100 ms at 48 kHz.

    Returns:
        RMS values of length ``len(mono) - window + 1`` (empty if too short).
    """
    if len(mono) < window:
        return np.empty(0, dtype=np.float64)
    cumulative = np.cumsum(np.insert(mono * mono, 0, 0))
    return np.sqrt((cumulative[window:] - cumulative[:-window]) / window)


def verify_sound(
    nonvoice_path: Path,
    clock: Clock,
    *,
    silences: Sequence[tuple[float, float]] = (),
    silence_threshold_db: float = -30.0,
    tolerance_frames: float = CUE_TOLERANCE_FRAMES,
) -> SoundReport:
    """Checks cue-peak timing and silence depth on a ``mix_sound`` non-voice stem.

    Args:
        nonvoice_path: 48 kHz PCM16 stereo ``nonvoice.wav`` written by ``mix_sound``.
        clock: the timed film; its cues are the expected peak frames.
        silences: ``(from, to)`` seconds that should be quiet.
        silence_threshold_db: peak level a silence must stay below, in dBFS.
        tolerance_frames: allowed cue-peak offset in frames.

    Returns:
        One cue check per plan cue, one silence check per requested silence, and
        an overall pass flag.

    Raises:
        ValueError: the stem is not 48 kHz PCM16 mono or stereo.
    """
    samples, rate = read_wav(nonvoice_path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"non-voice stem must use {SAMPLE_RATE} Hz, got {rate}")
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    envelope = rms_envelope(mono)

    cue_checks: list[CueCheck] = []
    radius = round(CUE_SEARCH_FRAMES * SAMPLE_RATE / clock.fps)
    for take in clock.takes:
        for shot in take.shots:
            for timed in shot.sfx:
                expected = timed.frame / clock.fps
                center = round(expected * SAMPLE_RATE)
                local = mono[max(0, center - radius) : min(len(mono), center + radius)]
                local_peak = int(np.argmax(np.abs(local))) if local.size else 0
                measured = (max(0, center - radius) + local_peak) / SAMPLE_RATE
                offset_frames = (measured - expected) * clock.fps
                cue_checks.append(
                    CueCheck(
                        frame=timed.frame,
                        cue=timed.cue,
                        expected_seconds=round(expected, 6),
                        measured_peak_seconds=round(measured, 6),
                        offset_frames=round(offset_frames, 4),
                        ok=abs(offset_frames) <= tolerance_frames,
                    )
                )

    silence_checks: list[SilencePeakCheck] = []
    for start_seconds, end_seconds in silences:
        start = round(start_seconds * SAMPLE_RATE)
        end = round(end_seconds * SAMPLE_RATE)
        # Only windows fully inside the silence count, matching the archive verifier.
        peak = float(envelope[start : max(start + 1, end - RMS_WINDOW)].max(initial=0.0))
        peak_db = 20 * math.log10(max(1e-9, peak))
        silence_checks.append(
            SilencePeakCheck(
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                peak_dbfs=round(peak_db, 2),
                ok=peak_db < silence_threshold_db,
            )
        )

    passed = all(check.ok for check in cue_checks) and all(
        check.ok for check in silence_checks
    )
    return SoundReport(cues=cue_checks, silences=silence_checks, passed=passed)


def check_format(
    info: VideoInfo,
    *,
    fps: float,
    size: tuple[int, int],
    duration_frames: int | None = None,
    frame_tolerance: float = 1.0,
) -> FormatReport:
    """Checks a video's stream facts against the episode's format lock.

    Args:
        info: stream facts from ``probe``.
        fps: locked frame rate.
        size: locked ``(width, height)`` in pixels.
        duration_frames: locked duration in frames, or None to skip that check.
        frame_tolerance: allowed duration difference in frames.

    Returns:
        Per-check pass/fail flags and an overall pass flag.
    """
    size_ok = (info.width, info.height) == tuple(size)
    fps_ok = abs(info.fps - fps) <= 0.01
    duration_ok = (
        None
        if duration_frames is None
        else abs(info.duration * fps - duration_frames) <= frame_tolerance
    )
    audio_ok = info.has_audio
    passed = size_ok and fps_ok and audio_ok and duration_ok is not False
    return FormatReport(
        width=info.width,
        height=info.height,
        fps=info.fps,
        duration=info.duration,
        has_audio=info.has_audio,
        expected_size=tuple(size),
        expected_fps=fps,
        expected_frames=duration_frames,
        size_ok=size_ok,
        fps_ok=fps_ok,
        duration_ok=duration_ok,
        audio_ok=audio_ok,
        passed=passed,
    )


def qa_video(
    video: Path,
    *,
    fps: int,
    size: tuple[int, int],
    duration_frames: int | None = None,
    loop: bool = False,
    expected_cuts: Sequence[float] = (),
    planned_silences: Sequence[tuple[float, float]] = (),
    freeze_seconds: float = FREEZE_MIN_SECONDS,
    freeze_eps: float = FREEZE_EPS,
    target_lufs: float = TARGET_LUFS,
    max_true_peak: float = MAX_TRUE_PEAK_DBTP,
) -> VideoQAReport:
    """Runs every renderer-independent QA check on one rendered video.

    Args:
        video: path to the rendered MP4 (or any ffmpeg-readable file).
        fps: locked frame rate.
        size: locked ``(width, height)`` in pixels.
        duration_frames: locked duration in frames, or None to skip.
        loop: whether to run the loop-seam check.
        expected_cuts: planned cut times in seconds.
        planned_silences: ``(from, to)`` seconds that should be quiet.
        freeze_seconds: minimum still stretch reported as a freeze.
        freeze_eps: mean absolute change below which a frame pair is still.
        target_lufs: integrated loudness target.
        max_true_peak: maximum allowed true peak in dBTP.

    Returns:
        The combined report; ``passed`` is true only when every sub-check passes.
    """
    info = probe(video)
    format_report = check_format(info, fps=fps, size=size, duration_frames=duration_frames)
    stats = frame_stats(video, info)
    motion = analyse_motion(
        stats, info.fps, loop=loop, freeze_seconds=freeze_seconds, freeze_eps=freeze_eps
    )
    cuts_vs_plan = compare_cuts(motion.cuts, expected_cuts, info.fps)
    audio = (
        analyse_audio(
            video,
            planned_silences=planned_silences,
            target_lufs=target_lufs,
            max_true_peak=max_true_peak,
        )
        if info.has_audio
        else None
    )
    passed = (
        format_report.passed
        and motion.passed
        and (cuts_vs_plan is None or cuts_vs_plan.passed)
        and (audio is None or audio.passed)
    )
    return VideoQAReport(
        video=str(video),
        info=info,
        format=format_report,
        motion=motion,
        cuts_vs_plan=cuts_vs_plan,
        audio=audio,
        passed=passed,
    )
