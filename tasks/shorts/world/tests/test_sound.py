"""Tests the sound stage: SFX synthesis, score ducking, mixing and mastering."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from studio.clock import build_clock
from studio.plan import Plan
from studio.providers.base import JSONValue
from studio.qa import measure_loudness, verify_sound
from studio.sound import (
    SAMPLE_RATE,
    envelope,
    make_sfx,
    mix_sound,
    place,
    read_wav,
    stereo,
    synthesize_score,
    write_wav,
)
from studio.words import TimedToken

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)


def _voice(duration: float, amplitude: float = 0.5) -> np.ndarray:
    """Returns a mono 48 kHz tone of ``duration`` seconds at ``amplitude``."""
    t = np.arange(round(duration * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_every_cue_is_deterministic_and_peak_normalized() -> None:
    """Known cue names synthesize the same peak-normalized audio every call."""
    for name in (
        "synth_brass",
        "sting",
        "whoosh",
        "gavel",
        "paper_tick",
        "paper_land",
        "paper_land_alt",
        "lens_click",
        "paper_return",
        "brush_accent",
        "path_tick",
        "payoff_stab",
        "resolve_chord",
        "final_resolve",
    ):
        first = make_sfx(name)
        second = make_sfx(name)
        assert first.ndim == 1 and first.size > 0
        assert np.array_equal(first, second)
        assert float(np.max(np.abs(first))) == pytest.approx(1.0, abs=1e-3)


def test_unknown_cue_is_refused() -> None:
    """A typo in plan.yaml's cue name fails with the bad name in the message."""
    with pytest.raises(ValueError, match="unknown SFX cue: laser"):
        make_sfx("laser")


def test_envelope_starts_and_ends_at_zero() -> None:
    """The click-safe envelope ramps up from 0 and back down to 0."""
    result = envelope(48_000, attack=0.01, release=0.1)
    assert result[0] == 0.0
    assert result[-1] == pytest.approx(0.0, abs=0.02)
    assert result[24_000] == 1.0


def test_stereo_constant_power_and_place_bounds() -> None:
    """Panning keeps constant power and placement clips at either edge safely."""
    mono = np.ones(100, dtype=np.float32)
    left = stereo(mono, pan=-1.0)
    assert left[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert left[0, 1] == pytest.approx(0.0, abs=1e-5)
    center = stereo(mono, pan=0.0)
    assert np.allclose(np.sum(center**2, axis=1), 1.0, atol=1e-5)

    destination = np.zeros(5, dtype=np.float32)
    place(destination, np.array([1, 2, 3, 4], dtype=np.float32), -2, gain=2.0)
    assert np.allclose(destination, [6, 8, 0, 0, 0])


def test_wav_round_trip_keeps_channels_and_rate(tmp_path: Path) -> None:
    """Stereo samples survive a PCM16 write/read round trip at 48 kHz."""
    samples = np.column_stack([_voice(0.1), -_voice(0.1)])
    path = tmp_path / "audio.wav"
    write_wav(path, samples)
    loaded, rate = read_wav(path)
    assert rate == SAMPLE_RATE
    assert loaded.shape == samples.shape
    assert np.allclose(loaded, samples, atol=1e-3)


def test_score_ducks_about_12_db_under_narration() -> None:
    """Active narration drops the music bed by roughly the ducking depth."""
    duration = 2.0
    silent = synthesize_score(duration, np.zeros(round(duration * SAMPLE_RATE)))
    loud = synthesize_score(duration, _voice(duration))
    # Compare a window away from the start/end fades where the bed is active.
    start, end = round(0.5 * SAMPLE_RATE), round(1.5 * SAMPLE_RATE)
    silent_rms = float(np.sqrt(np.mean(silent[start:end] ** 2)))
    loud_rms = float(np.sqrt(np.mean(loud[start:end] ** 2)))
    assert loud_rms < silent_rms
    ratio_db = 20 * np.log10(loud_rms / silent_rms)
    assert ratio_db == pytest.approx(-12.0, abs=1.0)


def test_score_matches_film_length_and_is_stereo() -> None:
    """The bed has one stereo sample pair per film sample."""
    score = synthesize_score(1.5, np.zeros(round(1.5 * SAMPLE_RATE)))
    assert score.shape == (round(1.5 * SAMPLE_RATE), 2)
    assert score.dtype == np.float32


def test_mix_sound_rejects_unknown_cue_before_mastering(
    tmp_path: Path,
    plan_data: dict[str, JSONValue],
    transcript: list[TimedToken],
) -> None:
    """An unknown plan cue stops the mix with a clear error."""
    plan_data["takes"][0]["shots"][0]["sfx"][0]["cue"] = "laser"
    plan = Plan.model_validate(plan_data)
    clock = build_clock(plan, transcript)
    voice_path = tmp_path / "voice.wav"
    write_wav(voice_path, _voice(clock.duration_frames / clock.fps))
    with pytest.raises(ValueError, match="unknown SFX cue"):
        mix_sound(plan, clock, voice_path, tmp_path / "audio" / "mix.wav")


@needs_ffmpeg
def test_mix_sound_writes_mastered_mix_and_aligned_cues(
    tmp_path: Path,
    plan_data: dict[str, JSONValue],
    transcript: list[TimedToken],
) -> None:
    """The full mix writes all stems, hits -14 LUFS, and passes cue QA."""
    plan = Plan.model_validate(plan_data)
    clock = build_clock(plan, transcript)
    voice_path = tmp_path / "voice.wav"
    write_wav(voice_path, _voice(clock.duration_frames / clock.fps))

    result = mix_sound(plan, clock, voice_path, tmp_path / "audio" / "mix.wav")

    for path in (result.mix_path, result.raw_path, result.score_path, result.nonvoice_path):
        assert path.is_file()
    assert result.duration_seconds == pytest.approx(7.5)
    assert len(result.cues) == 1
    cue = result.cues[0]
    assert (cue.shot, cue.cue, cue.frame) == ("S1", "gavel", 75)

    report = verify_sound(result.nonvoice_path, clock)
    assert report.passed, report
    assert report.cues[0].ok and abs(report.cues[0].offset_frames) <= 1.0

    lufs, true_peak = measure_loudness(result.mix_path)
    assert lufs is not None and true_peak is not None
    assert lufs == pytest.approx(-14.0, abs=1.0)
    assert true_peak <= -1.0
