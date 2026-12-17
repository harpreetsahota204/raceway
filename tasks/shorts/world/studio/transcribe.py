"""Measures word-level timestamps in a narration recording with local ASR.

Ported from 001's ``transcribe_voice.py``; it is the voice stage's bridge from
``voice.wav`` to the transcript JSON that ``studio.words.load_words`` reads and
``studio.clock`` times the plan against (milestone 4). Runs faster-whisper on
CPU in int8 so it works on any Mac without a GPU, decoding audio through the
project's ffmpeg path first.

Entry point: ``transcribe_voice``. Needs the optional ``voice`` extra
(``uv sync --extra voice``); importing this module does not.

Called by the voice stage; writes the transcript to
``<episode>/build/voice/words.json`` (the CLI's default words path).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import TypedDict

import numpy as np

# Whisper's fixed input sample rate; ffmpeg resamples any narration WAV to this.
WHISPER_SAMPLE_RATE: int = 16_000


class WordTiming(TypedDict):
    """One recognized word and its location in the narration."""

    word: str
    start: float
    end: float
    probability: float


class SegmentTiming(TypedDict):
    """One ASR segment and the words recognized inside it."""

    start: float
    end: float
    text: str
    words: list[WordTiming]


class Transcript(TypedDict):
    """The JSON contract consumed by ``studio.words`` and caption timing."""

    source: str
    model: str
    language: str
    duration: float
    text: str
    segments: list[SegmentTiming]


def decode_with_ffmpeg(voice_path: Path) -> np.ndarray:
    """Decodes narration to the 16 kHz mono float array expected by Whisper.

    Args:
        voice_path: narration audio in any format ffmpeg can decode.

    Returns:
        One-dimensional float32 audio sampled at 16 kHz.

    Raises:
        subprocess.CalledProcessError: ffmpeg cannot decode the input.
    """
    # Passing an array avoids a faster-whisper/PyAV 19 incompatibility in
    # ``av.open`` while keeping decoding in the project's required ffmpeg path.
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(voice_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(WHISPER_SAMPLE_RATE),
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe_voice(voice_path: Path, model_name: str = "small") -> Transcript:
    """Measures word timestamps in a narration recording with local ASR.

    Args:
        voice_path: mono narration audio readable by ffmpeg.
        model_name: faster-whisper model size, such as ``small`` or ``base``.

    Returns:
        A JSON-serializable transcript with times in seconds from voice start.

    Raises:
        ImportError: the optional ``voice`` extra is not installed.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise ImportError(
            "transcribe_voice needs the optional voice extra: run `uv sync --extra voice`"
        ) from error

    # CPU int8 keeps the stage portable across Macs without requiring a GPU.
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    audio = decode_with_ffmpeg(voice_path)
    segment_iter, info = model.transcribe(
        audio,
        language="en",
        word_timestamps=True,
        condition_on_previous_text=True,
    )

    segments: list[SegmentTiming] = []
    for segment in segment_iter:
        words = [
            WordTiming(
                word=word.word,
                start=round(word.start, 6),
                end=round(word.end, 6),
                probability=round(word.probability, 6),
            )
            for word in (segment.words or [])
        ]
        segments.append(
            SegmentTiming(
                start=round(segment.start, 6),
                end=round(segment.end, 6),
                text=segment.text.strip(),
                words=words,
            )
        )

    # Joining segment text preserves the ASR result exactly for later word checks.
    return Transcript(
        source=voice_path.name,
        model=model_name,
        language=info.language,
        duration=round(info.duration, 6),
        text=" ".join(segment["text"] for segment in segments),
        segments=segments,
    )


def write_transcript(transcript: Transcript, path: Path) -> None:
    """Writes a transcript as the JSON file ``studio.words.load_words`` reads.

    Args:
        transcript: the measured transcript.
        path: destination JSON file; parent folders are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False) + "\n")
