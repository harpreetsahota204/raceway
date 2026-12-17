"""The finish stage: burns captions and muxes the sound mix into the film.

Takes the episode's logical frames (the same source ``studio.render`` reads),
the voice WAV and transcript, and the clock, then:

1. builds word-timed captions (``studio.captions``) and writes
   ``build/captions/captions.srt`` (and ``.ass`` for tools with libass);
2. mixes the score, plan cues and voice (``studio.sound.mix_sound``) to
   ``build/audio/mix.wav``;
3. draws each active caption onto its logical frame in the pixel bitmap font
   (``studio.captions.burn_caption``), upscales nearest by the series factor
   and encodes the picture with the mix as audio in one ffmpeg pass to
   ``<episode>/episode.mp4``.

Burning captions at the logical resolution keeps them on the same pixel grid
as the art and needs no libass; this ffmpeg build has no subtitle filters.

Entry point: ``finish``. Called by ``studio finish`` (``studio.cli``).
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from studio.captions import Caption, build_captions, burn_caption, to_ass, to_srt
from studio.clock import Clock
from studio.episode import Episode
from studio.render import RenderError, encode_video, load_frames, upscale_nearest
from studio.sound import MixResult, mix_sound
from studio.words import TimedToken


class FinishError(ValueError):
    """Raised when the finish stage's inputs are missing or ffmpeg fails."""


@dataclass(frozen=True)
class FinishResult:
    """What the finish stage produced.

    Attributes:
        path: the finished film (``<episode>/episode.mp4``).
        captions_ass: the ASS copy (for tools that can burn ASS).
        captions_srt: the plain SRT copy for uploads.
        captions: number of captions.
        frames: number of film frames encoded.
        mix: the sound mix result.
    """

    path: Path
    captions_ass: Path
    captions_srt: Path
    captions: int
    frames: int
    mix: MixResult

    def to_json(self) -> dict[str, object]:
        """Returns the result as plain JSON-ready data with string paths."""
        data = asdict(self)
        for key in ("path", "captions_ass", "captions_srt"):
            data[key] = str(data[key])
        data["mix"] = self.mix.to_json()
        return data


def finish(
    episode: Episode,
    clock: Clock,
    heard: list[TimedToken],
    voice_path: Path,
    out_path: Path | None = None,
) -> FinishResult:
    """Burns captions and muxes the mastered sound mix into the finished film.

    Args:
        episode: the validated episode (plan and series).
        clock: the timed film.
        heard: the voice transcript as timed tokens.
        voice_path: ``build/voice/voice.wav`` from the voice stage.
        out_path: destination MP4; defaults to ``<episode>/episode.mp4``.

    Returns:
        The finish result with caption and mix paths.

    Raises:
        FinishError: an input is missing, ffmpeg is unavailable, or the
            encode fails.
        RenderError: the episode's logical frames are missing or off-grid.
    """
    if not voice_path.is_file():
        raise FinishError(f"missing voice file: {voice_path}")
    if shutil.which("ffmpeg") is None:
        raise FinishError("ffmpeg is not installed")

    # 1. Captions: timed from the plan words and the measured transcript.
    captions: list[Caption] = build_captions(episode.plan, heard)
    captions_dir = episode.build / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)
    ass_path = captions_dir / "captions.ass"
    srt_path = captions_dir / "captions.srt"
    ass_path.write_text(to_ass(captions, size=episode.plan.size))
    srt_path.write_text(to_srt(captions))

    # 2. Sound: voice, score and plan cues mixed and mastered to -14 LUFS.
    mix = mix_sound(episode.plan, clock, voice_path, episode.build / "audio" / "mix.wav")

    # 3. Picture: logical frames + caption overlay, upscaled nearest, with audio.
    logical = episode.series.grid
    width, height = episode.plan.size
    scale = width // logical[0]
    try:
        frames, _ = load_frames(episode.root, clock, logical)
    except RenderError as error:
        raise FinishError(str(error)) from error
    by_frame: dict[int, Caption] = {}
    for caption in captions:
        for frame_index in range(max(0, caption.frame_in), min(len(frames), caption.frame_out)):
            by_frame[frame_index] = caption
    upscaled: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        caption = by_frame.get(index)
        if caption is not None:
            frame = frame.copy()
            burn_caption(frame, caption.text)
        upscaled.append(upscale_nearest(frame, scale))

    target = out_path or episode.root / "episode.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        encode_video(upscaled, clock.fps, (width, height), target, audio_path=mix.mix_path)
    except RenderError as error:
        raise FinishError(str(error)) from error
    return FinishResult(target, ass_path, srt_path, len(captions), len(frames), mix)
