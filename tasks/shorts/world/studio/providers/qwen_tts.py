"""Local TTS provider: Qwen3-TTS-12Hz-1.7B-CustomVoice, one of 9 preset voices.

Runs fully locally on Apple Silicon through PyTorch MPS (bfloat16, eager
attention). Each request speaks one text with one preset speaker and optional
style instruction, and produces a 48 kHz mono PCM16 WAV (the model outputs
24 kHz; ffmpeg resamples) so ``studio.sound.mix_sound`` can place it directly.

Called by the voice stage (``studio.voice``) through ``studio.gateway``; the
gateway handles cache, budget and ledger, so this module only talks to the
model. The optional ``voice`` extra provides ``qwen-tts``, ``soundfile`` and
``torch``; imports are lazy so the rest of the studio runs without them.

Entry point: ``QwenTTSProvider.generate``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from studio.providers.base import GenerationRequest, ProviderError

MODEL_ID: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

# The model's preset speakers (case-insensitive; the model reports lowercase).
SPEAKERS: tuple[str, ...] = (
    "vivian",
    "serena",
    "uncle_fu",
    "dylan",
    "eric",
    "ryan",
    "aiden",
    "ono_anna",
    "sohee",
)

# The model synthesizes at 24 kHz; the mix stage wants 48 kHz mono PCM16.
MODEL_SAMPLE_RATE: int = 24_000
MIX_SAMPLE_RATE: int = 48_000


class QwenTTSProvider:
    """Generates speech locally with the Qwen3-TTS CustomVoice model.

    One instance per process: the model (~4.5 GB) loads lazily on the first
    ``generate`` call and stays loaded for every later call.
    """

    name: str = "qwen3-tts-customvoice"

    def __init__(self, device: str = "mps") -> None:
        """Creates the provider; ``device`` is ``mps`` (Apple Silicon) or ``cpu``."""
        self.device = device
        self._model: object | None = None

    def extension(self, request: GenerationRequest) -> str:
        """Returns the output extension: WAV."""
        return "wav"

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns 0.0: the model runs locally and costs nothing."""
        return 0.0

    def _load(self) -> object:
        """Loads the model on first use; raises ``ProviderError`` if the extra is missing."""
        if self._model is not None:
            return self._model
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as error:
            raise ProviderError(
                "the local voice provider needs the optional voice extra: "
                "run `uv sync --extra voice`"
            ) from error
        dtype = torch.bfloat16 if self.device == "mps" else torch.float32
        self._model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map=self.device,
            dtype=dtype,
            attn_implementation="eager",
        )
        return self._model

    def generate(self, request: GenerationRequest, out_path: Path) -> float:
        """Synthesizes one request to a 48 kHz mono PCM16 WAV and returns 0.0.

        Args:
            request: a ``tts`` request whose ``prompt`` is the text to speak and
                whose params carry ``speaker`` (required), ``language`` and
                ``instruct`` (optional).
            out_path: destination WAV path.

        Returns:
            0.0: the local model is free.

        Raises:
            ProviderError: the extra is missing, the speaker is unknown, or the
                model or ffmpeg fails.
        """
        import soundfile as sf

        speaker = str(request.params.get("speaker", "")).lower()
        if speaker not in SPEAKERS:
            raise ProviderError(
                f"unknown speaker {request.params.get('speaker')!r}; choose one of: "
                f"{', '.join(SPEAKERS)}"
            )
        language = str(request.params.get("language", "English"))
        instruct = request.params.get("instruct")

        model = self._load()
        kwargs: dict[str, object] = {
            "text": request.prompt,
            "language": language,
            "speaker": speaker,
        }
        if instruct:
            kwargs["instruct"] = str(instruct)
        try:
            wavs, rate = model.generate_custom_voice(**kwargs)  # type: ignore[attr-defined]
        except Exception as error:  # the model raises many exception types
            raise ProviderError(f"Qwen3-TTS generation failed: {error}") from error

        # The model returns a list even for one text; write 24 kHz then resample.
        with tempfile.TemporaryDirectory() as temp_dir:
            raw = Path(temp_dir) / "raw.wav"
            sf.write(raw, wavs[0], rate)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(raw),
                    "-ar",
                    str(MIX_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
            )
        if result.returncode != 0:
            raise ProviderError(f"ffmpeg resample failed: {result.stderr.strip()}")
        return 0.0
