"""The voice stage: produces ``voice.wav`` and its word transcript.

Two routes share the same output contract (a 48 kHz mono PCM16 WAV of the
narration plus a faster-whisper JSON transcript at ``build/voice/words.json``):

- ``real_voice``: the local Qwen3-TTS CustomVoice model, one preset speaker per
  shot's ``speaker`` (so the episode's author picks a voice for any character).
  Each shot is synthesized through the gateway (cache, budget, ledger), the
  shots are joined into one narration WAV, and faster-whisper measures the word
  timings.
- ``mock_voice``: a deterministic stand-in that speaks the plan's words at a
  fixed pace with a soft tone per word — the ``--mock`` flag.

Entry points: ``real_voice`` and ``mock_voice``, called by ``studio voice``
(``studio.cli``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from studio.cache import Cache
from studio.gateway import run_stage
from studio.ledger import Ledger
from studio.plan import Plan
from studio.providers.base import GenerationRequest, JSONValue, Provider
from studio.providers.qwen_tts import MODEL_ID, SPEAKERS
from studio.sound import SAMPLE_RATE, place, read_wav, tone, write_wav

# Silence between two shots' voice clips, so consecutive shots breathe.
SHOT_GAP_S: float = 0.35

# The series' measured narration pace (2.7 words per second): the word band
# gates and the mock voice both use it, so a mock-timed film runs at the same
# speed the real voice will.
PACE_WPS: float = 2.7
# A spoken word fills most of its slot; the rest is the gap to the next word.
WORD_FILL: float = 0.8
# Silence after the last word, so the transcript never ends on a hard cut.
TAIL_S: float = 0.25
# Frequency of the mock voice's tone per word, in Hz; a gentle rising pattern
# makes word boundaries audible to the ear without sounding like speech.
MOCK_TONE_HZ: tuple[float, ...] = (196.0, 220.0, 247.0, 262.0, 294.0)
MOCK_TONE_GAIN: float = 0.25


@dataclass(frozen=True)
class MockVoiceResult:
    """The files a mock voice run wrote.

    Attributes:
        voice_path: the synthesized WAV.
        words_path: the faster-whisper JSON transcript.
        words: number of words spoken.
        duration_seconds: length of the voice WAV.
    """

    voice_path: Path
    words_path: Path
    words: int
    duration_seconds: float

    def to_json(self) -> dict[str, object]:
        """Returns the result as plain JSON-ready data with string paths."""
        data = asdict(self)
        data["voice_path"] = str(self.voice_path)
        data["words_path"] = str(self.words_path)
        return data


def narration_words(plan: Plan) -> list[str]:
    """Returns the plan's narration words in film order, case and punctuation kept.

    Args:
        plan: the episode plan.

    Returns:
        Every whitespace-separated word of every shot's narration, in order.
    """
    words: list[str] = []
    for shot in plan.shots():
        words.extend(shot.words.split())
    return words


def mock_voice(plan: Plan, voice_path: Path, words_path: Path) -> MockVoiceResult:
    """Synthesizes a stand-in voice WAV and matching word transcript.

    Each narration word gets a fixed slot at ``PACE_WPS``; the WAV places a
    soft tone in each word's slot, and the transcript reports each word's
    exact start and end in the faster-whisper format ``studio.words`` reads.

    Args:
        plan: the episode plan (supplies the narration words).
        voice_path: destination WAV (48 kHz mono PCM16).
        words_path: destination transcript JSON.

    Returns:
        The result with word count and duration.

    Raises:
        ValueError: the plan has no narration words.
    """
    words = narration_words(plan)
    if not words:
        raise ValueError("plan narration has no words to voice")

    slot = 1.0 / PACE_WPS
    word_duration = slot * WORD_FILL
    entries: list[dict[str, object]] = []
    last_end = 0.0
    for index, word in enumerate(words):
        start = round(index * slot, 4)
        end = round(start + word_duration, 4)
        entries.append({"word": f" {word}", "start": start, "end": end})
        last_end = end

    duration = last_end + TAIL_S
    signal = np.zeros(round(duration * SAMPLE_RATE), dtype=np.float32)
    for index, entry in enumerate(entries):
        start = float(entry["start"])  # type: ignore[arg-type]
        end = float(entry["end"])  # type: ignore[arg-type]
        # A short tone in each word slot: the mixer's voice-activity detector
        # and QA's cue/silence checks need a real signal, not silence.
        note = tone(MOCK_TONE_HZ[index % len(MOCK_TONE_HZ)], end - start, release=0.05)
        place(signal, note, round(start * SAMPLE_RATE), gain=MOCK_TONE_GAIN)
    write_wav(voice_path, signal, SAMPLE_RATE)

    transcript = {"segments": [{"words": entries}]}
    words_path.parent.mkdir(parents=True, exist_ok=True)
    words_path.write_text(json.dumps(transcript, indent=2))
    return MockVoiceResult(voice_path, words_path, len(words), round(duration, 4))


@dataclass(frozen=True)
class RealVoiceResult:
    """What a real voice run produced.

    Attributes:
        voice_path: the joined 48 kHz mono narration WAV.
        words_path: the faster-whisper transcript measured from that WAV.
        shots: number of shot clips synthesized.
        speakers: preset speakers used, in shot order.
        duration_seconds: length of the narration WAV.
        dry_run: True when nothing was synthesized (no ``--spend``).
    """

    voice_path: Path
    words_path: Path
    shots: int
    speakers: list[str]
    duration_seconds: float
    dry_run: bool

    def to_json(self) -> dict[str, object]:
        """Returns the result as plain JSON-ready data with string paths."""
        data = asdict(self)
        data["voice_path"] = str(self.voice_path)
        data["words_path"] = str(self.words_path)
        return data


def real_voice(
    plan: Plan,
    cache: Cache,
    ledger: Ledger,
    provider: Provider,
    *,
    spend: bool,
    words_path: Path,
    voice_path: Path | None = None,
    asr_model: str = "small",
    transcribe: Callable[[Path, str], dict[str, object]] | None = None,
) -> RealVoiceResult:
    """Synthesizes every shot with its chosen speaker and measures word timings.

    Args:
        plan: the episode plan; must declare a ``voices`` block and each shot's
            ``speaker`` must name one of its entries.
        cache: the repo-wide output cache.
        ledger: the episode's spend ledger.
        provider: the TTS backend (the local Qwen3-TTS CustomVoice provider).
        spend: make real calls; otherwise price only and return a dry run.
        words_path: destination for the transcript JSON.
        voice_path: destination for the narration WAV; defaults beside ``words_path``.
        asr_model: faster-whisper model size for word timings.
        transcribe: optional ``(wav_path, model_name) -> transcript`` override
            (tests inject a fake); defaults to ``studio.transcribe.transcribe_voice``.

    Returns:
        The result with paths, speakers and duration (dry runs write nothing).

    Raises:
        ValueError: the plan has no voices or names an unknown preset speaker.
        ProviderError: a synthesis call fails.
        ImportError: faster-whisper (the ``voice`` extra) is missing.
    """
    if not plan.voices:
        raise ValueError("plan has no voices; add a voices: block naming a speaker per shot")
    for shot in plan.shots():
        voice = plan.voices[shot.speaker]
        if voice.speaker.lower() not in SPEAKERS:
            raise ValueError(
                f"shot {shot.id}: unknown speaker {voice.speaker!r}; "
                f"choose one of: {', '.join(SPEAKERS)}"
            )

    target = voice_path or words_path.parent / "voice.wav"
    requests: list[tuple[str, GenerationRequest]] = []
    for shot in plan.shots():
        voice = plan.voices[shot.speaker]
        params: dict[str, JSONValue] = {
            "speaker": voice.speaker.lower(),
            "language": voice.language,
        }
        if voice.instruct:
            params["instruct"] = voice.instruct
        requests.append(
            (
                shot.id,
                GenerationRequest(
                    kind="tts",
                    model=MODEL_ID,
                    prompt=shot.words,
                    stage="voice",
                    params=params,
                ),
            )
        )

    results, _ = run_stage(
        "voice", requests, provider, cache, ledger, plan.budget_usd, spend, "voice clips"
    )
    speakers = [str(request.params["speaker"]) for _, request in requests]
    if not spend:
        return RealVoiceResult(target, words_path, len(requests), speakers, 0.0, True)

    # Join the shot clips in film order with a short breath between shots.
    clips: list[np.ndarray] = []
    for label, result in results:
        if result.path is None:
            raise ValueError(f"shot {label}: no audio produced")
        samples, rate = read_wav(result.path)
        if rate != SAMPLE_RATE:
            raise ValueError(f"shot {label}: expected {SAMPLE_RATE} Hz audio, got {rate} Hz")
        clips.append(samples if samples.ndim == 1 else samples.mean(axis=1))
    gap = np.zeros(round(SHOT_GAP_S * SAMPLE_RATE), dtype=np.float32)
    total = sum(len(clip) for clip in clips) + len(gap) * (len(clips) - 1)
    joined = np.zeros(total, dtype=np.float32)
    cursor = 0
    for clip in clips:
        place(joined, clip, cursor)
        cursor += len(clip) + len(gap)
    write_wav(target, joined, SAMPLE_RATE)

    # Measure word timings from the joined narration (real timings, not assumed).
    if transcribe is None:
        from studio.transcribe import transcribe_voice, write_transcript

        transcript = transcribe_voice(target, model_name=asr_model)
        write_transcript(transcript, words_path)
    else:
        transcript = transcribe(target, asr_model)
        words_path.parent.mkdir(parents=True, exist_ok=True)
        words_path.write_text(json.dumps(transcript, indent=2))
    return RealVoiceResult(
        target, words_path, len(clips), speakers, round(total / SAMPLE_RATE, 4), False
    )
