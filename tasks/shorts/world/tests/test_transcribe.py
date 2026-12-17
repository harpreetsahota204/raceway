"""Tests the transcription helpers: ffmpeg decoding and transcript JSON."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from studio.sound import SAMPLE_RATE, write_wav
from studio.transcribe import Transcript, decode_with_ffmpeg, write_transcript
from studio.words import load_words

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH"
)


@needs_ffmpeg
def test_decode_with_ffmpeg_resamples_stereo_to_16k_mono(tmp_path: Path) -> None:
    """Narration audio becomes a 16 kHz mono float32 array for Whisper."""
    duration = 0.5
    t = np.arange(round(duration * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "voice.wav"
    write_wav(path, np.column_stack([tone, tone]))

    decoded = decode_with_ffmpeg(path)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert len(decoded) == pytest.approx(duration * 16_000, abs=64)
    assert float(np.max(np.abs(decoded))) > 0.1


def test_transcript_round_trips_through_load_words(tmp_path: Path) -> None:
    """The transcript contract is the faster-whisper JSON ``load_words`` reads."""
    transcript = Transcript(
        source="voice.wav",
        model="small",
        language="en",
        duration=1.0,
        text="Hello world.",
        segments=[
            {
                "start": 0.0,
                "end": 1.0,
                "text": "Hello world.",
                "words": [
                    {"word": " Hello", "start": 0.0, "end": 0.5, "probability": 0.99},
                    {"word": " world.", "start": 0.5, "end": 1.0, "probability": 0.98},
                ],
            }
        ],
    )
    path = tmp_path / "words.json"
    write_transcript(transcript, path)

    tokens = load_words(path)
    assert [(token.token, token.start, token.end) for token in tokens] == [
        ("hello", 0.0, 0.5),
        ("world", 0.5, 1.0),
    ]
