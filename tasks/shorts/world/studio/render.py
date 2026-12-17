"""Turns an episode's logical-resolution picture into the film's picture track.

The episode's own scene code draws every frame at the series' logical grid
(``series.grid``, e.g. 180x320) in whatever language or library it likes, and
leaves the result under ``<episode>/build/`` as one of:

- ``build/frames/`` — PNG frames named in playback order (``00000.png`` ...),
  one per film frame at the plan's fps, or
- ``build/logical.mp4`` — a video at the logical grid size, one frame per film
  frame.

This module is the contract around that code: it reads the frames, checks the
grid and the frame count against the clock, upscales by the integer factor with
nearest-neighbour (so every logical pixel stays a crisp square and no
anti-aliasing can creep in), and encodes ``build/picture.mp4`` via ffmpeg.

Entry point: ``render``. Called by ``studio render`` (``studio.cli``).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from studio.clock import Clock
from studio.episode import Episode

# Frames decoded from build/logical.mp4 are read in one ffmpeg pass.
_RGB_CHANNELS = 3


class RenderError(ValueError):
    """Raised when the episode's logical frames can't be turned into a picture."""


@dataclass(frozen=True)
class RenderResult:
    """What the render stage produced.

    Attributes:
        path: the encoded picture file (``build/picture.mp4``).
        source: the episode file the frames came from (frames folder or video).
        frames: number of film frames rendered.
        logical: the logical grid ``(width, height)``.
        scale: integer upscale factor to the plan's output size.
        size: output size ``(width, height)`` in pixels.
        fps: output frame rate.
    """

    path: Path
    source: Path
    frames: int
    logical: tuple[int, int]
    scale: int
    size: tuple[int, int]
    fps: int

    def to_json(self) -> dict[str, object]:
        """Returns the result as plain JSON-ready data with string paths."""
        data = asdict(self)
        data["path"] = str(self.path)
        data["source"] = str(self.source)
        return data


def upscale_nearest(frame: np.ndarray, scale: int) -> np.ndarray:
    """Upscales a logical RGB frame by an integer factor, repeating every pixel.

    Args:
        frame: ``(height, width, 3)`` uint8 array on the logical grid.
        scale: integer factor of at least 1.

    Returns:
        ``(height * scale, width * scale, 3)`` uint8 array; each logical pixel
        becomes a ``scale x scale`` square block with the same colour.
    """
    if scale < 1:
        raise RenderError(f"upscale factor must be at least 1, got {scale}")
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def validate_frame(frame: object, logical: tuple[int, int], label: str) -> np.ndarray:
    """Checks one logical frame and returns it as an ``(H, W, 3)`` uint8 array.

    Args:
        frame: a numpy array or a Pillow image at the logical grid size.
        logical: the expected ``(width, height)`` of the logical grid.
        label: name for the frame in error messages.

    Returns:
        The frame as a contiguous ``(height, width, 3)`` uint8 array.

    Raises:
        RenderError: the frame isn't RGB at the logical grid size.
    """
    if isinstance(frame, Image.Image):
        frame = np.asarray(frame.convert("RGB"))
    if not isinstance(frame, np.ndarray):
        raise RenderError(f"{label}: expected a numpy array or PIL image, got {type(frame)}")
    if frame.ndim != 3 or frame.shape[2] != _RGB_CHANNELS:
        raise RenderError(
            f"{label}: expected an RGB frame (H, W, 3), got shape {frame.shape}"
        )
    height, width = logical[1], logical[0]
    if frame.shape[0] != height or frame.shape[1] != width:
        raise RenderError(
            f"{label}: expected logical grid {width}x{height}, "
            f"got {frame.shape[1]}x{frame.shape[0]}"
        )
    if frame.dtype != np.uint8:
        raise RenderError(f"{label}: expected uint8 pixels, got {frame.dtype}")
    return np.ascontiguousarray(frame)


def _png_paths(frames_dir: Path) -> list[Path]:
    """Returns the PNG frames in a frames folder, sorted by name."""
    return sorted(path for path in frames_dir.iterdir() if path.suffix.lower() == ".png")


def _probe_size(path: Path) -> tuple[int, int]:
    """Returns a video's ``(width, height)`` via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    width, height = result.stdout.strip().splitlines()[0].split("x")
    return int(width), int(height)


def _load_png_frames(frames_dir: Path, logical: tuple[int, int], count: int) -> list[np.ndarray]:
    """Loads and validates PNG frames from a frames folder.

    Args:
        frames_dir: folder of PNG frames in playback order.
        logical: the logical grid ``(width, height)``.
        count: the exact number of frames the clock requires.

    Returns:
        The frames as uint8 arrays.

    Raises:
        RenderError: the folder is empty, has the wrong count, or a frame is
            off-grid.
    """
    paths = _png_paths(frames_dir)
    if not paths:
        raise RenderError(f"{frames_dir}: no PNG frames found")
    if len(paths) != count:
        raise RenderError(
            f"{frames_dir}: found {len(paths)} frames, the clock needs {count} "
            f"(one per film frame)"
        )
    frames: list[np.ndarray] = []
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        frames.append(validate_frame(rgb, logical, f"frame {index} ({path.name})"))
    return frames


def _load_video_frames(video: Path, logical: tuple[int, int], count: int) -> list[np.ndarray]:
    """Decodes and validates every frame of a logical-resolution video.

    Args:
        video: the episode's ``build/logical.mp4``.
        logical: the logical grid ``(width, height)``.
        count: the exact number of frames the clock requires.

    Returns:
        The frames as uint8 arrays.

    Raises:
        RenderError: the video is off-grid or has the wrong frame count.
    """
    width, height = _probe_size(video)
    if (width, height) != logical:
        raise RenderError(
            f"{video}: expected logical grid {logical[0]}x{logical[1]}, got {width}x{height}"
        )
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True,
        capture_output=True,
    )
    frame_bytes = width * height * _RGB_CHANNELS
    raw = result.stdout
    if len(raw) % frame_bytes:
        raise RenderError(f"{video}: decoded bytes are not whole frames")
    found = len(raw) // frame_bytes
    if found != count:
        raise RenderError(
            f"{video}: found {found} frames, the clock needs {count} (one per film frame)"
        )
    frames: list[np.ndarray] = []
    for index in range(found):
        chunk = raw[index * frame_bytes : (index + 1) * frame_bytes]
        frame = np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, _RGB_CHANNELS)
        frames.append(validate_frame(frame, logical, f"frame {index}"))
    return frames


def load_frames(
    root: Path, clock: Clock, logical: tuple[int, int]
) -> tuple[list[np.ndarray], Path]:
    """Finds the episode's logical frames and loads them against the clock.

    Looks for ``build/frames/*.png`` first, then ``build/logical.mp4``.

    Args:
        root: the episode folder.
        clock: the timed film; its frame count must match the source.
        logical: the logical grid ``(width, height)``.

    Returns:
        The frames and the source path they came from.

    Raises:
        RenderError: no logical picture exists, or it doesn't match the grid
            and frame count.
    """
    build = root / "build"
    frames_dir = build / "frames"
    if frames_dir.is_dir() and _png_paths(frames_dir):
        return _load_png_frames(frames_dir, logical, clock.duration_frames), frames_dir
    video = build / "logical.mp4"
    if video.is_file():
        return _load_video_frames(video, logical, clock.duration_frames), video
    raise RenderError(
        f"{root}: no logical frames found; scene code must write build/frames/*.png "
        "or build/logical.mp4 at the series grid"
    )


def encode_video(
    frames: list[np.ndarray],
    fps: int,
    size: tuple[int, int],
    out_path: Path,
    audio_path: Path | None = None,
) -> None:
    """Encodes RGB frames (and an optional audio track) to an H.264 MP4.

    Args:
        frames: output-resolution RGB uint8 frames in playback order.
        fps: output frame rate.
        size: ``(width, height)`` of every frame.
        out_path: destination MP4.
        audio_path: a WAV mix to mux as AAC, or ``None`` for a silent picture.

    Raises:
        RenderError: ffmpeg is missing or fails.
    """
    if shutil.which("ffmpeg") is None:
        raise RenderError("ffmpeg is not installed")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_path is not None:
        command += ["-i", str(audio_path.resolve())]
    command += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
    ]
    if audio_path is not None:
        command += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    command += ["-movflags", "+faststart", str(out_path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None and process.stderr is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode(errors="replace")
        code = process.wait()
    except BrokenPipeError:
        stderr = process.stderr.read().decode(errors="replace")
        code = process.wait()
    if code != 0:
        raise RenderError(f"ffmpeg failed encoding {out_path}: {stderr.strip()}")


def render(episode: Episode, clock: Clock, out_path: Path | None = None) -> RenderResult:
    """Validates the episode's logical frames and encodes the picture track.

    Args:
        episode: the validated episode (its series supplies the logical grid).
        clock: the timed film; frames must match its duration.
        out_path: destination MP4; defaults to ``<episode>/build/picture.mp4``.

    Returns:
        The render result with frame count, grid, scale and output path.

    Raises:
        RenderError: the logical frames are missing, off-grid, the wrong
            count, or the plan's output size is not an integer multiple of the
            logical grid.
    """
    logical = episode.series.grid
    width, height = episode.plan.size
    if width % logical[0] or height % logical[1] or width // logical[0] != height // logical[1]:
        raise RenderError(
            f"output size {width}x{height} must be the logical grid "
            f"{logical[0]}x{logical[1]} scaled by one integer factor"
        )
    scale = width // logical[0]

    frames, source = load_frames(episode.root, clock, logical)
    upscaled = [upscale_nearest(frame, scale) for frame in frames]
    target = out_path or episode.build / "picture.mp4"
    encode_video(upscaled, clock.fps, (width, height), target)
    return RenderResult(
        target, source, len(frames), logical, scale, (width, height), clock.fps
    )
