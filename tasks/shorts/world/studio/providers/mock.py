"""A free, offline provider used to prove the pipeline before any real spend.

The mock writes a labelled placeholder image whose colour and text come from the
request, so a storyboard built from it shows which prompt produced which frame.
It is deterministic: the same request always yields the same pixels, which keeps
cache and determinism tests meaningful. The video and TTS stages are not built
yet; until they are, mock instances raise ``ProviderError`` for those kinds.
"""

from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from studio.providers.base import GenerationRequest, ProviderError, requested_size

# Placeholder size when a request doesn't say: the locked vertical format.
DEFAULT_SIZE: tuple[int, int] = (1080, 1920)


class MockProvider:
    """Produces placeholder outputs locally at a configurable fake price.

    Attributes:
        name: provider id used in cache keys and the ledger.
        price_usd: what each call claims to cost, so budget logic can be tested
            without a real provider. Defaults to free.
        calls: number of times ``generate`` actually ran; tests use it to prove
            that cache hits and dry runs never reach the provider.
    """

    name = "mock"

    def __init__(self, price_usd: float = 0.0) -> None:
        """Creates a mock that charges ``price_usd`` per generated output."""
        self.price_usd = price_usd
        self.calls = 0

    def extension(self, request: GenerationRequest) -> str:
        """Returns ``png`` for images.

        Raises:
            ProviderError: for kinds the mock doesn't support yet.
        """
        self._require_image(request)
        return "png"

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns the configured fake price."""
        return self.price_usd

    def generate(self, request: GenerationRequest, out_path: Path) -> float:
        """Draws a placeholder card for the request and returns the fake price.

        Args:
            request: an image request; ``params["size"]`` may override the
                ``[width, height]`` in pixels.
            out_path: where to write the PNG.

        Returns:
            The configured fake price in USD.

        Raises:
            ProviderError: for kinds the mock doesn't support yet.
        """
        self._require_image(request)
        self.calls += 1
        width, height = requested_size(request, DEFAULT_SIZE)

        # Background colour is derived from the prompt, so distinct prompts are
        # visibly distinct on a storyboard and identical prompts match.
        digest = hashlib.sha256(request.prompt.encode()).digest()
        background = (60 + digest[0] % 140, 60 + digest[1] % 140, 60 + digest[2] % 140)
        image = Image.new("RGB", (width, height), background)

        # Label with what differs between keyframes: the "Shot:" paragraph (every
        # prompt opens with the same LOOK block, so showing that would make all
        # cards look alike), in type large enough to read on a storyboard.
        paragraphs = request.prompt.split("\n\n")
        focus = next((p for p in paragraphs if p.startswith("Shot:")), paragraphs[-1])
        font_px = max(12, width // 20)
        # ~0.55 em per character is a typical average advance for a sans font.
        chars_per_line = max(10, int(width / (font_px * 0.55)) - 2)
        header = [f"MOCK {request.kind} · {request.model}"]
        header += [f"ref: {path.name}" for path in request.inputs]
        draw = ImageDraw.Draw(image)
        draw.multiline_text(
            (24, 24), "\n".join(header), fill=(255, 255, 255), font=_font(font_px // 2)
        )
        draw.multiline_text(
            (24, 24 + font_px * (len(header) + 1)),
            "\n".join(textwrap.wrap(focus, width=chars_per_line)),
            fill=(255, 255, 255),
            font=_font(font_px),
            spacing=font_px // 4,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path, format="PNG")
        return self.price_usd

    @staticmethod
    def _require_image(request: GenerationRequest) -> None:
        """Raises ``ProviderError`` unless the request is for an image."""
        if request.kind != "image":
            raise ProviderError(f"mock provider has no {request.kind} support yet (milestone 3)")


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Returns Pillow's built-in font at ``size`` pixels."""
    return ImageFont.load_default(size=size)
