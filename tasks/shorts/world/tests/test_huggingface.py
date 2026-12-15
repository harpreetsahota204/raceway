"""Tests the Hugging Face provider offline: pricing, call shape, output handling.

A fake client stands in for ``InferenceClient``, so nothing here touches the
network or spends money. One test runs the library's own fal payload builder
(offline) to prove every reference picture reaches fal, not just the first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from huggingface_hub.hf_api import InferenceProviderMapping
from huggingface_hub.inference._providers.fal_ai import FalAIImageToImageTask
from PIL import Image

from studio.providers.base import GenerationRequest, JSONValue, ProviderError
from studio.providers.huggingface import HuggingFaceProvider

EDIT = "Qwen/Qwen-Image-Edit-2511"
TEXT = "Qwen/Qwen-Image"
FLUX = "black-forest-labs/FLUX.2-dev"


class FakeClient:
    """Records calls and returns a fixed image, like ``InferenceClient`` would.

    Attributes:
        calls: ``(method, kwargs)`` per call, ``kwargs`` including the prompt.
        colour: RGB colour of the returned image; black mimics the safety filter.
        size: size of the returned image, deliberately not the requested one.
    """

    def __init__(self, colour: tuple[int, int, int] = (90, 140, 200)) -> None:
        """Creates a fake that answers with a ``colour`` image of an odd size."""
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.colour = colour
        self.size = (1100, 1900)

    def text_to_image(self, prompt: str, **kwargs: Any) -> Image.Image:
        """Records a text-to-image call."""
        self.calls.append(("text_to_image", {"prompt": prompt, **kwargs}))
        return Image.new("RGB", self.size, self.colour)

    def image_to_image(self, image: bytes, prompt: str | None = None, **kwargs: Any) -> Image.Image:
        """Records an image-to-image call."""
        self.calls.append(("image_to_image", {"image": image, "prompt": prompt, **kwargs}))
        return Image.new("RGB", self.size, self.colour)


def _request(model: str, inputs: tuple[Path, ...] = (), **params: JSONValue) -> GenerationRequest:
    """Returns a 1080x1920 image request for ``model``, with extra params."""
    return GenerationRequest(
        kind="image",
        model=model,
        prompt="A man at a bar.",
        stage="keyframes",
        inputs=inputs,
        params={"size": [1080, 1920], **params},
    )


@pytest.fixture
def pictures(tmp_path: Path) -> tuple[Path, ...]:
    """Returns four small real PNGs to use as reference pictures."""
    paths = []
    for n in range(4):
        path = tmp_path / f"ref{n}.png"
        Image.new("RGB", (8, 8), (n * 40, 80, 120)).save(path)
        paths.append(path)
    return tuple(paths)


def test_estimates_round_up_megapixels_and_bill_inputs(pictures: tuple[Path, ...]) -> None:
    """1080x1920 pads to 1088x1920 = 2.09 MP, billed as 3; FLUX.2 also bills each input."""
    provider = HuggingFaceProvider("fal-ai")
    assert provider.estimate_usd(_request(TEXT)) == pytest.approx(3 * 0.02)
    assert provider.estimate_usd(_request(EDIT, pictures[:2])) == pytest.approx(3 * 0.03)
    assert provider.estimate_usd(_request(FLUX, pictures[:2])) == pytest.approx(
        3 * 0.012 + 2 * 0.012
    )


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        (_request("someone/unpriced"), "no price for"),
        (_request(EDIT), "needs at least one reference"),
        (GenerationRequest("video", TEXT, "p", "s", params={"size": [8, 8]}), "images only"),
        (GenerationRequest("image", TEXT, "p", "s"), "params.size"),
    ],
    ids=["unpriced", "edit-without-reference", "video", "no-size"],
)
def test_requests_the_model_cannot_take_fail_at_pricing(
    request_: GenerationRequest, message: str
) -> None:
    """Problems surface in the dry run, before any money could be spent."""
    with pytest.raises(ProviderError, match=message):
        HuggingFaceProvider("fal-ai").estimate_usd(request_)


def test_reference_count_limits(pictures: tuple[Path, ...]) -> None:
    """Text models take no pictures; Qwen edit takes at most three."""
    provider = HuggingFaceProvider("fal-ai")
    with pytest.raises(ProviderError, match="text-to-image"):
        provider.estimate_usd(_request(TEXT, pictures[:1]))
    with pytest.raises(ProviderError, match="at most 3"):
        provider.estimate_usd(_request(EDIT, pictures))


def test_edit_call_sends_every_reference_and_fits_the_output(
    pictures: tuple[Path, ...], tmp_path: Path
) -> None:
    """All pictures go out as data URIs; the odd-sized answer is saved at the exact size."""
    client = FakeClient()
    provider = HuggingFaceProvider("fal-ai", client=client)
    out = tmp_path / "out.png"

    cost = provider.generate(_request(EDIT, pictures[:2], seed=7), out)

    [(method, kwargs)] = client.calls
    assert method == "image_to_image" and kwargs["model"] == EDIT
    assert kwargs["image"] == pictures[0].read_bytes()
    assert len(kwargs["image_urls"]) == 2
    assert all(url.startswith("data:image/png;base64,") for url in kwargs["image_urls"])
    assert kwargs["target_size"] == {"width": 1088, "height": 1920}
    assert kwargs["seed"] == 7
    assert Image.open(out).size == (1080, 1920)
    assert cost == pytest.approx(provider.estimate_usd(_request(EDIT, pictures[:2])))


def test_text_call_uses_text_to_image(tmp_path: Path) -> None:
    """A request with no pictures goes to text-to-image with the padded size."""
    client = FakeClient()
    HuggingFaceProvider("fal-ai", client=client).generate(_request(TEXT), tmp_path / "out.png")
    [(method, kwargs)] = client.calls
    assert method == "text_to_image"
    assert (kwargs["width"], kwargs["height"], kwargs["seed"]) == (1088, 1920, None)


def test_blank_image_from_the_safety_filter_is_an_error(tmp_path: Path) -> None:
    """An all-black answer is reported, not saved as a keyframe."""
    provider = HuggingFaceProvider("fal-ai", client=FakeClient(colour=(0, 0, 0)))
    with pytest.raises(ProviderError, match="blank image"):
        provider.generate(_request(TEXT), tmp_path / "out.png")
    assert not (tmp_path / "out.png").exists()


def test_client_errors_become_provider_errors(tmp_path: Path) -> None:
    """Network or API failures surface as ``ProviderError`` naming the model."""

    class Failing(FakeClient):
        """A client whose calls always fail."""

        def text_to_image(self, prompt: str, **kwargs: Any) -> Image.Image:
            """Raises like a refused HTTP call."""
            raise RuntimeError("402 payment required")

    provider = HuggingFaceProvider("fal-ai", client=Failing())
    with pytest.raises(ProviderError, match="Qwen/Qwen-Image: 402"):
        provider.generate(_request(TEXT), tmp_path / "out.png")


def test_fal_payload_keeps_every_reference() -> None:
    """The library's fal payload lets our ``image_urls`` replace its first-picture-only list.

    Uses a private ``huggingface_hub`` helper on purpose: if an upgrade changes
    how the payload is merged, this fails before a keyframe silently loses a sheet.
    """
    mapping = InferenceProviderMapping(
        provider="fal-ai",
        hf_model_id=EDIT,
        providerId="fal-ai/qwen-image-edit-plus",
        status="live",
        task="image-to-image",
    )
    payload = FalAIImageToImageTask()._prepare_payload_as_dict(
        b"\x89PNG",
        {"prompt": "p", "target_size": {"width": 16, "height": 16}, "image_urls": ["a", "b"]},
        mapping,
    )
    assert payload["image_urls"] == ["a", "b"]
    assert payload["image_size"] == {"width": 16, "height": 16}
