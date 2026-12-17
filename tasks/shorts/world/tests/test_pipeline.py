"""Tests the milestone-3 stages end to end: voice mock, clock, render, finish, QA.

A tiny 64x96-grid episode keeps each encode fast while exercising the real
contract: PNG frames on the logical grid, nearest upscale, caption burn in the
pixel font, sound mix and the QA report.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from studio.cache import Cache
from studio.captions import burn_caption
from studio.clock import build_clock, load_clock
from studio.episode import Episode, load_episode
from studio.finish import finish
from studio.ledger import Ledger
from studio.providers.base import GenerationRequest
from studio.qa import probe, qa_video
from studio.render import (
    RenderError,
    encode_video,
    render,
    upscale_nearest,
    validate_frame,
)
from studio.sound import SAMPLE_RATE, read_wav, tone, write_wav
from studio.voice import mock_voice, real_voice
from studio.words import load_words

# A one-shot episode on a 64x96 logical grid, upscaled 2x to 128x192.
TINY_PLAN = {
    "series": "test",
    "fps": 24,
    "size": [128, 192],
    "budget_usd": 1.0,
    "lead_in": 0.0,
    "tail": 0.25,
    "voices": {"narrator": {"speaker": "ryan"}},
    "takes": [
        {
            "id": "T1",
            "set": "room",
            "shots": [
                {
                    "id": "S1",
                    "words": "Hello world.",
                    "idea": "a greeting",
                    "camera": "still",
                    "pins": [{"at": {"word": "hello"}, "shot": "a wave"}],
                    "sfx": [{"at": {"word": "world"}, "cue": "sting"}],
                }
            ],
        }
    ],
}

TINY_SERIES = {
    "look": "Pixel art on a visible grid.",
    "lens": "Close shots are bigger.",
    "grid": [64, 96],
    "sets": {"room": "A plain room."},
}


def _tiny_episode(tmp_path: Path) -> Episode:
    """Writes the tiny episode to disk and loads it."""
    series_dir = tmp_path / "series" / "test"
    series_dir.mkdir(parents=True, exist_ok=True)
    (series_dir / "series.yaml").write_text(yaml.safe_dump(TINY_SERIES))
    root = tmp_path / "episodes" / "tiny"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.yaml").write_text(yaml.safe_dump(TINY_PLAN))
    return load_episode(root, tmp_path / "series")


def _write_frames(root: Path, count: int, grid: tuple[int, int]) -> None:
    """Writes ``count`` simple logical PNG frames with a moving block."""
    frames_dir = root / "build" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    width, height = grid
    for index in range(count):
        frame = np.full((height, width, 3), (30, 24, 34), dtype=np.uint8)
        frame[10:40, 8 + (index % 20) : 20 + (index % 20)] = (226, 87, 31)
        Image.fromarray(frame, mode="RGB").save(frames_dir / f"{index:05d}.png")


def test_upscale_nearest_repeats_each_pixel() -> None:
    """Each logical pixel becomes a scale x scale block of the same colour."""
    frame = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    big = upscale_nearest(frame, 2)
    assert big.shape == (2, 4, 3)
    assert big[0, 0].tolist() == [1, 2, 3]
    assert big[1, 1].tolist() == [1, 2, 3]
    assert big[0, 3].tolist() == [4, 5, 6]


def test_validate_frame_rejects_off_grid_and_bad_shapes() -> None:
    """Wrong size, channel count, dtype or type all fail with a clear message."""
    good = np.zeros((96, 64, 3), dtype=np.uint8)
    assert validate_frame(good, (64, 96), "f").shape == (96, 64, 3)
    assert validate_frame(Image.fromarray(good), (64, 96), "f").shape == (96, 64, 3)
    with pytest.raises(RenderError, match="logical grid 64x96"):
        validate_frame(np.zeros((32, 32, 3), dtype=np.uint8), (64, 96), "f")
    with pytest.raises(RenderError, match="RGB frame"):
        validate_frame(np.zeros((96, 64), dtype=np.uint8), (64, 96), "f")
    with pytest.raises(RenderError, match="uint8"):
        validate_frame(np.zeros((96, 64, 3), dtype=np.float32), (64, 96), "f")
    with pytest.raises(RenderError, match="numpy array or PIL image"):
        validate_frame("nope", (64, 96), "f")


def test_mock_voice_times_plan_words_and_clock_reads_them(tmp_path: Path) -> None:
    """The mock voice speaks every plan word at 2.7 wps and the clock matches 100%."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    result = mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    assert result.words == 2
    assert result.voice_path.is_file() and result.words_path.is_file()

    clock = build_clock(episode.plan, load_words(result.words_path))
    assert clock.match_ratio == 1.0
    # Two words at 2.7 wps: last word ends at 1*0.37 + 0.296 = 0.666 s; tail 0.25 s.
    assert clock.duration_frames == round((0.666 + 0.25) * 24)


def test_clock_json_round_trips(tmp_path: Path) -> None:
    """load_clock rebuilds the exact clock the pipeline wrote."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    clock = build_clock(episode.plan, load_words(voice_dir / "words.json"))
    path = episode.build / "clock.json"
    path.write_text(json.dumps(clock.to_json()))
    assert load_clock(path) == clock
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="not a clock file"):
        load_clock(bad)


def test_render_encodes_logical_frames_with_nearest_upscale(tmp_path: Path) -> None:
    """PNG frames on the grid become an MP4 at the plan size and frame count."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    clock = build_clock(episode.plan, load_words(voice_dir / "words.json"))
    _write_frames(episode.root, clock.duration_frames, episode.series.grid)

    result = render(episode, clock)

    assert result.frames == clock.duration_frames
    assert (result.logical, result.scale, result.size, result.fps) == ((64, 96), 2, (128, 192), 24)
    assert result.path.is_file()
    info = probe(result.path)
    assert (info.width, info.height) == (128, 192)
    assert abs(info.fps - 24) < 0.01
    assert abs(info.duration * 24 - clock.duration_frames) <= 1


def test_render_accepts_a_logical_resolution_video(tmp_path: Path) -> None:
    """Scene code in another language may write build/logical.mp4 instead of PNGs."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    clock = build_clock(episode.plan, load_words(voice_dir / "words.json"))
    frames = [
        np.full((96, 64, 3), (30 + i * 5, 24, 34), dtype=np.uint8)
        for i in range(clock.duration_frames)
    ]
    encode_video(frames, 24, (64, 96), episode.build / "logical.mp4")

    result = render(episode, clock)

    assert result.source == episode.build / "logical.mp4"
    assert result.frames == clock.duration_frames


@pytest.mark.parametrize("problem", ["missing", "count", "grid", "scale"])
def test_render_refuses_a_broken_source(tmp_path: Path, problem: str) -> None:
    """Missing frames, wrong count, off-grid video or a non-integer upscale fail."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    clock = build_clock(episode.plan, load_words(voice_dir / "words.json"))

    if problem == "missing":
        with pytest.raises(RenderError, match="no logical frames"):
            render(episode, clock)
    elif problem == "count":
        _write_frames(episode.root, clock.duration_frames - 1, episode.series.grid)
        with pytest.raises(RenderError, match="the clock needs"):
            render(episode, clock)
    elif problem == "grid":
        frames = [np.zeros((10, 10, 3), dtype=np.uint8)] * clock.duration_frames
        encode_video(frames, 24, (10, 10), episode.build / "logical.mp4")
        with pytest.raises(RenderError, match="expected logical grid 64x96"):
            render(episode, clock)
    else:
        _write_frames(episode.root, clock.duration_frames, episode.series.grid)
        odd = replace(episode, plan=episode.plan.model_copy(update={"size": (130, 192)}))
        with pytest.raises(RenderError, match="one integer factor"):
            render(odd, clock)


def test_burn_caption_draws_pixels_and_wraps() -> None:
    """Caption text is uppercased, outlined and kept inside the frame."""
    frame = np.zeros((96, 64, 3), dtype=np.uint8)
    burn_caption(frame, "Hello world, this is a longer caption.")
    assert (frame != 0).any()
    # The fill colour is present somewhere in the drawn glyphs.
    assert ((frame == (255, 246, 229)).all(axis=2)).any()


def test_finish_builds_a_film_that_passes_qa(tmp_path: Path) -> None:
    """Finish burns captions, mixes sound and produces a film QA passes."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    mock_voice(episode.plan, voice_dir / "voice.wav", voice_dir / "words.json")
    heard = load_words(voice_dir / "words.json")
    clock = build_clock(episode.plan, heard)
    _write_frames(episode.root, clock.duration_frames, episode.series.grid)

    result = finish(episode, clock, heard, voice_dir / "voice.wav")

    assert result.path.is_file()
    assert result.captions == 1
    assert result.frames == clock.duration_frames
    assert result.captions_srt.read_text().strip()
    assert result.captions_ass.read_text().startswith("[Script Info]")
    info = probe(result.path)
    assert info.has_audio and (info.width, info.height) == (128, 192)
    report = qa_video(
        result.path, fps=24, size=(128, 192), duration_frames=clock.duration_frames
    )
    assert report.passed, report.to_json()


class FakeTTS:
    """A local stand-in for the Qwen3-TTS provider: writes a short tone WAV."""

    name = "fake-tts"

    def __init__(self) -> None:
        """Creates the fake with an empty call log."""
        self.calls: list[GenerationRequest] = []

    def extension(self, request: GenerationRequest) -> str:
        """Returns ``wav`` for every request."""
        return "wav"

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns 0.0: the local model is free."""
        return 0.0

    def generate(self, request: GenerationRequest, out_path: Path) -> float:
        """Writes half a second of tone at 48 kHz mono PCM16 and returns 0.0."""
        self.calls.append(request)
        write_wav(out_path, tone(220.0, 0.5) * 0.25, SAMPLE_RATE)
        return 0.0


def _fake_transcribe(path: Path, model_name: str) -> dict[str, object]:
    """Returns a tiny transcript matching the tiny episode's narration."""
    return {
        "segments": [
            {
                "words": [
                    {"word": " Hello", "start": 0.0, "end": 0.4, "probability": 1.0},
                    {"word": " world.", "start": 0.45, "end": 0.9, "probability": 1.0},
                ]
            }
        ]
    }


def test_real_voice_dry_run_calls_nothing(tmp_path: Path) -> None:
    """Without spend, the real voice stage prices the clips and writes nothing."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    provider = FakeTTS()
    result = real_voice(
        episode.plan,
        Cache(tmp_path / "cache"),
        Ledger(episode.root / "ledger.jsonl"),
        provider,
        spend=False,
        words_path=voice_dir / "words.json",
        transcribe=_fake_transcribe,
    )
    assert result.dry_run and result.shots == 1 and result.speakers == ["ryan"]
    assert provider.calls == []
    assert not voice_dir.exists()


def test_real_voice_synthesizes_joins_and_transcribes(tmp_path: Path) -> None:
    """Each shot is synthesized with its speaker, joined with a gap, then transcribed."""
    episode = _tiny_episode(tmp_path)
    voice_dir = episode.build / "voice"
    provider = FakeTTS()
    cache, ledger = Cache(tmp_path / "cache"), Ledger(episode.root / "ledger.jsonl")

    result = real_voice(
        episode.plan,
        cache,
        ledger,
        provider,
        spend=True,
        words_path=voice_dir / "words.json",
        transcribe=_fake_transcribe,
    )

    assert not result.dry_run and result.shots == 1
    assert provider.calls[0].prompt == "Hello world."
    assert provider.calls[0].params == {"speaker": "ryan", "language": "English"}
    assert result.voice_path.is_file() and result.words_path.is_file()
    samples, rate = read_wav(result.voice_path)
    assert rate == SAMPLE_RATE and samples.ndim == 1
    assert abs(len(samples) / rate - 0.5) < 0.01
    clock = build_clock(episode.plan, load_words(result.words_path))
    assert clock.match_ratio == 1.0

    # A second run is served from the cache: the provider is not called again.
    again = real_voice(
        episode.plan,
        cache,
        ledger,
        provider,
        spend=True,
        words_path=voice_dir / "words.json",
        transcribe=_fake_transcribe,
    )
    assert again.voice_path == result.voice_path
    assert len(provider.calls) == 1


def test_real_voice_rejects_missing_or_unknown_voices(tmp_path: Path) -> None:
    """A plan without voices or with an unknown speaker fails before any call."""
    episode = _tiny_episode(tmp_path)
    no_voices = episode.plan.model_copy(update={"voices": {}})
    with pytest.raises(ValueError, match="plan has no voices"):
        real_voice(
            no_voices,
            Cache(tmp_path / "cache"),
            Ledger(tmp_path / "ledger.jsonl"),
            FakeTTS(),
            spend=False,
            words_path=tmp_path / "words.json",
        )
    bad_voice = episode.plan.voices["narrator"].model_copy(update={"speaker": "nobody"})
    bad_plan = episode.plan.model_copy(update={"voices": {"narrator": bad_voice}})
    with pytest.raises(ValueError, match="unknown speaker 'nobody'"):
        real_voice(
            bad_plan,
            Cache(tmp_path / "cache"),
            Ledger(tmp_path / "ledger.jsonl"),
            FakeTTS(),
            spend=False,
            words_path=tmp_path / "words.json",
        )
