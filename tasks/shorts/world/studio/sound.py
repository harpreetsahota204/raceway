"""Synthesizes sound effects, the music bed, and the voice-led final mix.

Ported from the 001 episode's ``synthesize_sound.py``. Everything is original,
deterministic synthesis: no samples and no paid calls. ``studio.clock`` places
every plan cue on a frame, ``mix_sound`` aligns each cue by its measured peak
on that frame, ducks the synthwave score under the narration, and masters the
mix to -14 LUFS / -2 dBTP with ffmpeg's two-pass loudnorm.

Entry points:
- ``mix_sound``: the stage entry point; writes ``mix.wav`` plus the ``score``,
  ``nonvoice`` and ``mix_raw`` stems alongside it and returns a ``MixResult``.
- ``make_sfx``: the cue vocabulary a ``plan.yaml`` names in ``sfx[].cue``.
- ``synthesize_score``, ``master_loudness``: the two halves of ``mix_sound``,
  usable on their own.

Called by the sound stage of the pipeline; ``studio.qa`` verifies the
``nonvoice`` stem and the mastered mix.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from studio.clock import Clock
from studio.plan import Plan

SAMPLE_RATE: int = 48_000

# 112.5 BPM was the 001 film's designed tempo: half-beat steps fall on exact
# 16-frame beats at 30 fps, so the bed lines up with cuts without drift.
DEFAULT_BPM: float = 112.5

# Linear gain applied to every plan cue; 001's cue gains sat in 0.10-0.16.
DEFAULT_SFX_GAIN: float = 0.14

# Delivery target (DESIGN.md §5): -14 LUFS integrated, true peak under -2 dBTP.
TARGET_LUFS: float = -14.0
TARGET_TRUE_PEAK_DBTP: float = -2.0
TARGET_LRA: float = 11.0

# Music-bed shape: short fades so the first and last frames never click.
SCORE_FADE_IN_S: float = 0.2
SCORE_FADE_OUT_S: float = 0.6

# Voice ducking: 50 ms RMS window, 12 dB of ducking once the voice passes the
# 0.05 activity threshold (roughly -26 dBFS), so technical words survive.
DUCK_WINDOW_SAMPLES: int = 2400
DUCK_THRESHOLD: float = 0.05
DUCK_DB: float = 12.0

# Each cue gets 80 ms of musical space with 20 ms edge ramps, so a physical
# transient never fights the arpeggio underneath it.
CUE_SPACE_SAMPLES: int = 3840
CUE_RAMP_SAMPLES: int = 960
CUE_SPACE_GAIN: float = 0.65


@dataclass(frozen=True)
class CueRecord:
    """One placed sound effect, recorded for the cue ledger and QA.

    Attributes:
        shot: shot id the cue came from.
        frame: film frame the cue's peak is scheduled on.
        cue: cue name from the plan.
        start_seconds: where the source audio starts in the film (peak-aligned).
        peak_offset_seconds: time from the source's start to its peak.
        gain: linear gain applied to the source.
        pan: stereo position in [-1, 1].
    """

    shot: str
    frame: int
    cue: str
    start_seconds: float
    peak_offset_seconds: float
    gain: float
    pan: float

    def to_json(self) -> dict[str, object]:
        """Returns the record as plain JSON-ready data."""
        return asdict(self)


@dataclass(frozen=True)
class MixResult:
    """The files and cue records written by ``mix_sound``.

    Attributes:
        mix_path: mastered stereo mix at -14 LUFS.
        raw_path: unmastered stereo mix, kept for debugging loudnorm.
        score_path: music bed alone, ducked under the voice.
        nonvoice_path: score plus sound effects, without the voice.
        duration_seconds: film duration in seconds.
        cues: placed cues in film order.
    """

    mix_path: Path
    raw_path: Path
    score_path: Path
    nonvoice_path: Path
    duration_seconds: float
    cues: list[CueRecord]

    def to_json(self) -> dict[str, object]:
        """Returns the result as plain JSON-ready data with string paths."""
        data = asdict(self)
        for key in ("mix_path", "raw_path", "score_path", "nonvoice_path"):
            data[key] = str(data[key])
        return data


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Reads PCM16 mono or stereo audio into floating-point samples.

    Args:
        path: PCM16 WAV file.

    Returns:
        Array shaped ``(samples,)`` for mono or ``(samples, 2)`` for stereo,
        with samples scaled to [-1, 1), plus the source sample rate in Hz.

    Raises:
        ValueError: the file is not PCM16 mono or stereo.
    """
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        rate = source.getframerate()
        if source.getsampwidth() != 2 or channels not in (1, 2):
            raise ValueError("expected PCM16 mono or stereo WAV")
        frames = source.readframes(source.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    if channels == 2:
        samples = samples.reshape(-1, 2)
    return samples, rate


def write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    """Writes floating-point audio as PCM16 without changing channel layout.

    Args:
        path: destination WAV file; parent folders are created.
        samples: mono ``(n,)`` or stereo ``(n, 2)`` float array in [-1, 1].
        rate: output sample rate in Hz.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(channels)
        destination.setsampwidth(2)
        destination.setframerate(rate)
        destination.writeframes(pcm.tobytes())


def stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Pans mono audio with constant-power left/right gains.

    Args:
        mono: one-dimensional source samples.
        pan: position in [-1, 1], where negative is left and positive is right.

    Returns:
        Stereo array shaped ``(len(mono), 2)``.
    """
    angle = (pan + 1) * math.pi / 4
    return np.column_stack((mono * math.cos(angle), mono * math.sin(angle))).astype(np.float32)


def place(
    destination: np.ndarray, source: np.ndarray, start_sample: int, gain: float = 1.0
) -> None:
    """Adds a source into a destination with bounds-safe clipping.

    Args:
        destination: mono or stereo mix array modified in place.
        source: audio to add, with the same channel count as ``destination``.
        start_sample: destination offset; negative offsets trim the source head.
        gain: linear source gain.
    """
    source_start = max(0, -start_sample)
    destination_start = max(0, start_sample)
    count = min(len(source) - source_start, len(destination) - destination_start)
    if count > 0:
        destination[destination_start : destination_start + count] += (
            source[source_start : source_start + count] * gain
        )


def envelope(length: int, attack: float = 0.01, release: float = 0.1) -> np.ndarray:
    """Builds a click-safe linear attack/release envelope.

    Args:
        length: number of samples.
        attack: attack duration in seconds.
        release: release duration in seconds.

    Returns:
        Float32 envelope of the requested length.
    """
    result = np.ones(length, dtype=np.float32)
    attack_samples = min(length, round(attack * SAMPLE_RATE))
    release_samples = min(length, round(release * SAMPLE_RATE))
    if attack_samples:
        result[:attack_samples] = np.linspace(0, 1, attack_samples, endpoint=False)
    if release_samples:
        result[-release_samples:] *= np.linspace(1, 0, release_samples, endpoint=False)
    return result


def tone(
    frequency: float, duration: float, wave_shape: str = "sine", release: float = 0.08
) -> np.ndarray:
    """Synthesizes one harmonic-rich note with a click-safe envelope.

    Args:
        frequency: fundamental frequency in Hz.
        duration: note duration in seconds.
        wave_shape: ``sine``, ``saw``, ``square``, or ``triangle``.
        release: release duration in seconds.

    Returns:
        Mono float32 note.
    """
    length = round(duration * SAMPLE_RATE)
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    phase = frequency * t
    if wave_shape == "saw":
        signal = 2 * (phase % 1) - 1
    elif wave_shape == "square":
        signal = np.sign(np.sin(2 * np.pi * phase))
    elif wave_shape == "triangle":
        signal = 2 * np.abs(2 * (phase % 1) - 1) - 1
    else:
        signal = np.sin(2 * np.pi * phase)
    if wave_shape != "sine":
        # A short moving average softens digital edges into an analog-like timbre.
        signal = np.convolve(signal, np.ones(7) / 7, mode="same")
    return (signal * envelope(length, release=release)).astype(np.float32)


def noise_hit(
    duration: float, decay: float, seed: int, tonal_frequency: float | None = None
) -> np.ndarray:
    """Synthesizes deterministic noise and an optional decaying tonal body.

    Args:
        duration: duration in seconds.
        decay: exponential decay constant in seconds.
        seed: deterministic noise seed.
        tonal_frequency: optional sine body frequency in Hz.

    Returns:
        Peak-normalized mono float32 hit.
    """
    length = round(duration * SAMPLE_RATE)
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(length).astype(np.float32) * 0.35
    if tonal_frequency is not None:
        signal += np.sin(2 * np.pi * tonal_frequency * t).astype(np.float32)
    signal *= np.exp(-t / max(decay, 1e-4)).astype(np.float32)
    signal *= envelope(length, attack=0.003, release=min(0.04, duration / 2))
    return (signal / max(1e-6, float(np.max(np.abs(signal))))).astype(np.float32)


def chord(frequencies: list[float], duration: float, sub: bool = False) -> np.ndarray:
    """Builds a peak-normalized synth chord from independent tone voices.

    Args:
        frequencies: voice frequencies in Hz.
        duration: chord duration in seconds.
        sub: whether to add a sine voice one octave below the root.

    Returns:
        Peak-normalized mono float32 chord suitable for stereo placement.
    """
    signal = np.zeros(round(duration * SAMPLE_RATE), dtype=np.float32)
    for frequency in frequencies:
        voice = tone(frequency, duration, "saw", release=min(0.3, duration / 2))
        signal += voice / len(frequencies)
    if sub:
        signal += 0.45 * tone(frequencies[0] / 2, duration, "sine", release=min(0.3, duration / 2))
    return (signal / max(1e-6, float(np.max(np.abs(signal))))).astype(np.float32)


def _whoosh() -> np.ndarray:
    """Synthesizes a swept-noise whoosh under a sine-squared envelope.

    The archive motion-spec's recipe (``references/motion-spec.md``): band-passed
    noise with a sweeping cutoff. With numpy alone, the band-pass is approximated
    by blending smoothed noise (low) into its residual (high) across the sweep.
    """
    duration = 0.28
    length = round(duration * SAMPLE_RATE)
    rng = np.random.default_rng(19)
    noise = rng.standard_normal(length).astype(np.float32)
    low = np.convolve(noise, np.ones(24, dtype=np.float32) / 24, mode="same")
    high = noise - low
    sweep = np.linspace(0.0, 1.0, length, dtype=np.float32)
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    shape = np.sin(np.pi * t / duration) ** 2
    signal = (low * (1 - sweep) + high * sweep) * shape
    return (signal / max(1e-6, float(np.max(np.abs(signal))))).astype(np.float32)


def make_sfx(name: str) -> np.ndarray:
    """Creates one named material or tonal SFX source.

    The vocabulary is the 001 library plus the plan-facing names already used in
    this repo: ``sting`` (alias of the brass chord), ``whoosh``, and ``gavel``.

    Args:
        name: cue name from ``plan.yaml``'s ``sfx[].cue``.

    Returns:
        Peak-normalized mono float32 source.

    Raises:
        ValueError: the plan names an unknown sound.
    """
    if name in {"synth_brass", "sting"}:
        return chord([293.66, 349.23, 440.0], 0.42)
    if name == "whoosh":
        return _whoosh()
    if name == "gavel":
        return noise_hit(0.2, 0.045, 18, 160)
    if name == "paper_tick":
        return noise_hit(0.08, 0.018, 11, 1200)
    if name == "paper_land":
        return noise_hit(0.24, 0.055, 12, 95)
    if name == "paper_land_alt":
        return noise_hit(0.2, 0.045, 13, 72)
    if name == "lens_click":
        return noise_hit(0.09, 0.016, 14, 1800)
    if name == "paper_return":
        return noise_hit(0.28, 0.09, 15, 140)
    if name == "brush_accent":
        return noise_hit(0.18, 0.05, 16, 240)
    if name == "path_tick":
        return noise_hit(0.12, 0.03, 17, 880)
    if name == "payoff_stab":
        signal = chord([146.83, 220.0, 293.66, 349.23], 0.52, sub=True)
        t = np.arange(len(signal), dtype=np.float32) / SAMPLE_RATE
        # Force an early transient so the stab's attack never spills into the silence.
        signal *= np.exp(-t / 0.14).astype(np.float32)
        return (signal / max(1e-6, float(np.max(np.abs(signal))))).astype(np.float32)
    if name == "resolve_chord":
        return chord([174.61, 220.0, 261.63], 0.9)
    if name == "final_resolve":
        return chord([146.83, 174.61, 220.0, 293.66], 1.4, sub=True)
    raise ValueError(f"unknown SFX cue: {name}")


def synthesize_score(duration: float, voice: np.ndarray, bpm: float = DEFAULT_BPM) -> np.ndarray:
    """Synthesizes an original voice-ducked synthwave score on a beat grid.

    Ported from 001's ``synthesize_score`` with the film-specific riser, final
    chord and keyframe gain curve removed; a short fade in/out replaces them so
    any episode length works.

    Args:
        duration: film duration in seconds.
        voice: film-length mono narration used to compute the ducking envelope;
            it is trimmed or zero-padded to the film length.
        bpm: tempo of the score grid.

    Returns:
        Stereo float32 score shaped ``(round(duration * SAMPLE_RATE), 2)``.
    """
    length = round(duration * SAMPLE_RATE)
    score = np.zeros((length, 2), dtype=np.float32)
    if length == 0:
        return score

    beat = 60.0 / bpm
    step = beat / 2
    progression = [
        ([146.83, 174.61, 220.0], 73.415),
        ([116.54, 146.83, 174.61], 58.27),
        ([174.61, 220.0, 261.63], 87.305),
        ([130.81, 164.81, 196.0], 65.405),
    ]
    arp_pattern = [0, 1, 2, 1, 2, 1, 0, 2]

    # Arpeggio, bass, and drums all derive from the same beat grid.
    for index in range(math.ceil(duration / step)):
        start = index * step
        bar = int(start / (beat * 4))
        notes, root = progression[(bar // 4) % len(progression)]
        frequency = notes[arp_pattern[index % len(arp_pattern)] % len(notes)] * 2
        note = stereo(tone(frequency, step * 0.78, "saw"), pan=0.18 if index % 2 else -0.18)
        place(score, note, round(start * SAMPLE_RATE), gain=0.055)
        if index % 2 == 0:
            bass = stereo(tone(root, beat * 0.82, "sine"), pan=-0.05)
            place(score, bass, round(start * SAMPLE_RATE), gain=0.12)
            kick = stereo(noise_hit(0.16, 0.035, 100 + index, 52), pan=0.0)
            place(score, kick, round(start * SAMPLE_RATE), gain=0.12)
        else:
            hat = stereo(noise_hit(0.055, 0.012, 200 + index), pan=0.25)
            place(score, hat, round(start * SAMPLE_RATE), gain=0.025)
        if index % 4 == 2:
            snare = stereo(noise_hit(0.14, 0.035, 300 + index, 180), pan=0.08)
            place(score, snare, round(start * SAMPLE_RATE), gain=0.055)

    # Fade the ends so the bed never clicks on the first or last frame.
    times = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    fade_in = min(SCORE_FADE_IN_S, duration / 2)
    fade_out = min(SCORE_FADE_OUT_S, duration / 2)
    gains = np.interp(
        times, [0.0, fade_in, duration - fade_out, duration], [0.0, 1.0, 1.0, 0.0]
    ).astype(np.float32)
    score *= gains[:, None]

    # Duck roughly 12 dB under active narration so technical words survive the mix.
    voice = voice[:length]
    if len(voice) < length:
        voice = np.pad(voice, (0, length - len(voice)))
    if length >= DUCK_WINDOW_SAMPLES:
        cumulative = np.cumsum(np.insert(voice * voice, 0, 0))
        mean_square = (
            cumulative[DUCK_WINDOW_SAMPLES:] - cumulative[:-DUCK_WINDOW_SAMPLES]
        ) / DUCK_WINDOW_SAMPLES
        activity = np.sqrt(mean_square).astype(np.float32)
        activity = np.pad(
            activity,
            (DUCK_WINDOW_SAMPLES // 2, length - len(activity) - DUCK_WINDOW_SAMPLES // 2),
            mode="edge",
        )
    else:
        activity = np.zeros(length, dtype=np.float32)
    activity = np.clip(activity / DUCK_THRESHOLD, 0, 1).astype(np.float32)
    duck = np.power(10, -DUCK_DB * activity / 20).astype(np.float32)
    score *= duck[:, None]
    return score


def _carve_cue_space(score: np.ndarray, center: int) -> None:
    """Dips the score briefly around a cue so the transient reads clearly.

    Args:
        score: stereo score array modified in place.
        center: sample index of the cue's peak.
    """
    start = max(0, center - CUE_SPACE_SAMPLES)
    end = min(len(score), center + CUE_SPACE_SAMPLES)
    if end - start <= 2 * CUE_RAMP_SAMPLES:
        score[start:end] *= CUE_SPACE_GAIN
        return
    ramp = CUE_RAMP_SAMPLES
    down = np.linspace(1.0, CUE_SPACE_GAIN, ramp, endpoint=False, dtype=np.float32)[:, None]
    up = np.linspace(CUE_SPACE_GAIN, 1.0, ramp, endpoint=False, dtype=np.float32)[:, None]
    score[start : start + ramp] *= down
    score[start + ramp : end - ramp] *= CUE_SPACE_GAIN
    score[end - ramp : end] *= up


def master_loudness(raw_path: Path, final_path: Path) -> None:
    """Masters a WAV to -14 LUFS and -2 dBTP using two-pass loudnorm.

    Args:
        raw_path: unmastered stereo mix.
        final_path: destination mastered WAV.

    Raises:
        RuntimeError: ffmpeg fails or its measurement JSON cannot be parsed.
    """
    try:
        first = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(raw_path),
                "-af",
                f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TRUE_PEAK_DBTP}:LRA={TARGET_LRA}:"
                "print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffmpeg loudnorm measurement failed: {error.stderr[-400:]}") from error
    matches = re.findall(r"\{\s*\"input_i\"[\s\S]*?\}", first.stderr)
    if not matches:
        raise RuntimeError("could not parse first-pass loudnorm measurements")
    measured = json.loads(matches[-1])
    filters = (
        f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TRUE_PEAK_DBTP}:LRA={TARGET_LRA}:"
        f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:linear=true"
    )
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_path),
                "-af",
                filters,
                "-ar",
                str(SAMPLE_RATE),
                str(final_path),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"ffmpeg loudnorm pass failed: {error.stderr[-400:]}") from error


def mix_sound(
    plan: Plan,
    clock: Clock,
    voice_path: Path,
    out_path: Path,
    *,
    bpm: float = DEFAULT_BPM,
    sfx_gain: float = DEFAULT_SFX_GAIN,
) -> MixResult:
    """Builds the score, SFX stem, voice mix, and mastered delivery WAV.

    Writes ``score.wav``, ``nonvoice.wav``, ``mix_raw.wav`` and the mastered
    ``out_path`` in ``out_path``'s folder. The voice file is placed at
    ``plan.lead_in`` seconds so it lines up with the clock's frames.

    Args:
        plan: the episode plan (supplies ``lead_in``).
        clock: the timed film (supplies duration and cue frames).
        voice_path: 48 kHz mono PCM16 narration WAV.
        out_path: destination for the mastered mix, normally ``build/audio/mix.wav``.
        bpm: tempo of the music bed.
        sfx_gain: linear gain applied to every plan cue.

    Returns:
        Paths written and the placed cue records.

    Raises:
        ValueError: the voice is not 48 kHz mono PCM16, or a cue name is unknown.
        RuntimeError: ffmpeg loudnorm mastering fails.
    """
    duration = clock.duration_frames / clock.fps
    length = round(duration * SAMPLE_RATE)

    # Place the narration on the film timeline (lead-in is picture before voice).
    voice, rate = read_wav(voice_path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"voice must be {SAMPLE_RATE} Hz PCM16, got {rate} Hz")
    if voice.ndim != 1:
        raise ValueError("voice must be mono")
    film_voice = np.zeros(length, dtype=np.float32)
    place(film_voice, voice, round(plan.lead_in * SAMPLE_RATE))
    film_voice *= 0.8 / max(1e-6, float(np.max(np.abs(film_voice))))

    score = synthesize_score(duration, film_voice, bpm=bpm)
    sfx_mix = np.zeros((length, 2), dtype=np.float32)
    records: list[CueRecord] = []
    for take in clock.takes:
        for shot in take.shots:
            for timed in shot.sfx:
                mono = make_sfx(timed.cue)
                peak_index = int(np.argmax(np.abs(mono)))
                sound_time = timed.frame / clock.fps
                start_seconds = sound_time - peak_index / SAMPLE_RATE
                source = stereo(mono, pan=0.0)
                place(sfx_mix, source, round(start_seconds * SAMPLE_RATE), gain=sfx_gain)
                _carve_cue_space(score, round(sound_time * SAMPLE_RATE))
                records.append(
                    CueRecord(
                        shot=shot.id,
                        frame=timed.frame,
                        cue=timed.cue,
                        start_seconds=round(start_seconds, 6),
                        peak_offset_seconds=round(peak_index / SAMPLE_RATE, 6),
                        gain=sfx_gain,
                        pan=0.0,
                    )
                )

    nonvoice = score + sfx_mix
    mix = nonvoice + stereo(film_voice)
    mix *= 0.95 / max(0.95, float(np.max(np.abs(mix))))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    score_path = out_path.parent / "score.wav"
    nonvoice_path = out_path.parent / "nonvoice.wav"
    raw_path = out_path.parent / "mix_raw.wav"
    write_wav(score_path, score)
    write_wav(nonvoice_path, nonvoice)
    write_wav(raw_path, mix)
    master_loudness(raw_path, out_path)

    return MixResult(out_path, raw_path, score_path, nonvoice_path, duration, records)
