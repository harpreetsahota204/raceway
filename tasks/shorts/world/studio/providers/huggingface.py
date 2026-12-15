"""Image generation through Hugging Face Inference Providers.

Hugging Face routes each call to a partner (``fal-ai`` today) and bills the
partner's price to your HF account. The token comes from the ``HF_TOKEN``
environment variable or the login cached by ``hf auth login``; this module
never reads or stores it.

Two kinds of image call, picked by how many reference pictures a request has:

- no references: text-to-image (``InferenceClient.text_to_image``);
- one or more: image-to-image (``InferenceClient.image_to_image``). The fal
  route sends every reference in ``image_urls`` as a data URI, so a keyframe
  with two characters can attach both sheets.

Only models in ``PRICES`` can be used: the gateway must price a call before
it is made, and HF doesn't report what a call cost. Prices come from each
model's fal.ai page (checked 2026-12-03); fal rounds output size up to the
next whole megapixel, and so does ``estimate_usd``.

Entry point: ``HuggingFaceProvider``, registered in ``studio.cli.PROVIDERS``.
"""

from __future__ import annotations

import base64
import math
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from PIL import Image, ImageOps

from studio.providers.base import GenerationRequest, ProviderError, requested_size

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

Task = Literal["text-to-image", "image-to-image"]

# Request sizes are rounded up to this multiple: diffusion models work in 16 px
# latent patches. The output is then fitted back to the exact requested size.
SIZE_STEP = 16


@dataclass(frozen=True)
class Price:
    """What one call to a routed model costs and accepts.

    Attributes:
        task: which kind of call the model serves.
        usd_per_megapixel: output price per started megapixel.
        usd_per_input: price per reference picture (FLUX.2 resizes each one to
            1 MP and bills it); 0 when inputs are free.
        max_inputs: most reference pictures the model reads; 0 for text-to-image.
    """

    task: Task
    usd_per_megapixel: float
    usd_per_input: float
    max_inputs: int


# (route, model id) -> price. Sources: fal.ai/models/fal-ai/qwen-image,
# .../qwen-image-edit-plus and .../flux-2/edit, which HF maps these ids to.
PRICES: dict[tuple[str, str], Price] = {
    ("fal-ai", "Qwen/Qwen-Image"): Price("text-to-image", 0.02, 0.0, 0),
    # Qwen-Image-Edit-2511 is trained on one to three input pictures.
    ("fal-ai", "Qwen/Qwen-Image-Edit-2511"): Price("image-to-image", 0.03, 0.0, 3),
    ("fal-ai", "black-forest-labs/FLUX.2-dev"): Price("image-to-image", 0.012, 0.012, 4),
}


class ImageClient(Protocol):
    """The two ``huggingface_hub.InferenceClient`` methods this provider uses.

    Tests pass a fake with the same shape, so no test touches the network.
    """

    def text_to_image(self, prompt: str, **kwargs: Any) -> PILImage:
        """Returns an image generated from ``prompt``."""
        ...

    def image_to_image(self, image: bytes, prompt: str | None = None, **kwargs: Any) -> PILImage:
        """Returns an image generated from ``image`` and ``prompt``."""
        ...


class HuggingFaceProvider:
    """Makes image calls through one HF Inference Providers route.

    Created by the CLI when a series names ``hf-<route>`` as its image
    provider; used only through ``studio.gateway.Gateway``.

    Attributes:
        name: ``hf/<route>``; part of the cache key, so outputs from different
            routes are never mixed up.
        route: the HF inference provider, e.g. ``fal-ai``.
    """

    def __init__(self, route: str, client: ImageClient | None = None) -> None:
        """Creates a provider for ``route``.

        Args:
            route: HF inference provider name, e.g. ``fal-ai``.
            client: stand-in for ``InferenceClient``; tests use it. By default a
                real client is created on the first ``generate``, so dry runs
                never need the library to reach the network.
        """
        self.route = route
        self.name = f"hf/{route}"
        self._client = client

    def extension(self, request: GenerationRequest) -> str:
        """Returns ``png``: outputs are re-encoded as PNG whatever the route sends."""
        self._price(request)
        return "png"

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns the cost of ``request``: started output megapixels plus inputs.

        Raises:
            ProviderError: unknown model, wrong kind, or a reference count the
                model can't take.
        """
        price = self._price(request)
        width, height = requested_size(request)
        megapixels = math.ceil(_padded(width) * _padded(height) / 1_000_000)
        return megapixels * price.usd_per_megapixel + len(request.inputs) * price.usd_per_input

    def generate(self, request: GenerationRequest, out_path: Path) -> float:
        """Makes the call, fits the result to the requested size and saves a PNG.

        Args:
            request: an image request; ``params["size"]`` is ``[width, height]``
                in pixels and ``params["seed"]`` (optional) an integer seed.
            out_path: where to write the PNG.

        Returns:
            The estimated cost in USD. HF doesn't report the charge per call;
            the real total is on the HF billing page.

        Raises:
            ProviderError: the request can't be priced, the call failed, or the
                route's safety filter returned a blank image.
        """
        price = self._price(request)
        width, height = requested_size(request)
        seed = request.params.get("seed")
        client = self._client or self._default_client()

        # Ask for a size the model accepts; fitting back to the exact size
        # happens after the call, so every frame matches the plan's format.
        size = {"width": _padded(width), "height": _padded(height)}
        try:
            if price.task == "text-to-image":
                image = client.text_to_image(request.prompt, model=request.model, seed=seed, **size)
            else:
                # The fal route builds ``image_urls`` from the first picture only;
                # passing it explicitly replaces that with every reference.
                image = client.image_to_image(
                    request.inputs[0].read_bytes(),
                    prompt=request.prompt,
                    model=request.model,
                    target_size=size,
                    image_urls=[_data_uri(path) for path in request.inputs],
                    seed=seed,
                    output_format="png",
                )
        except Exception as error:
            raise ProviderError(f"{self.name} {request.model}: {error}") from error

        # fal's safety filter answers a flagged request with an all-black image.
        rgb = image.convert("RGB")
        if all(high == 0 for _, high in rgb.getextrema()):
            raise ProviderError(
                f"{self.name} {request.model}: blank image (likely the route's safety filter)"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        ImageOps.fit(rgb, (width, height), Image.Resampling.LANCZOS).save(out_path, format="PNG")
        return self.estimate_usd(request)

    def _price(self, request: GenerationRequest) -> Price:
        """Returns the price entry for a request after checking it fits the model.

        Raises:
            ProviderError: not an image request, the model isn't priced for this
                route, or the number of reference pictures doesn't suit the model.
        """
        if request.kind != "image":
            raise ProviderError(f"{self.name} supports images only, not {request.kind}")
        price = PRICES.get((self.route, request.model))
        if price is None:
            known = ", ".join(model for route, model in PRICES if route == self.route)
            raise ProviderError(
                f"{self.name} has no price for {request.model!r}; priced models: {known}"
            )

        count = len(request.inputs)
        if price.task == "text-to-image" and count:
            raise ProviderError(
                f"{request.model} is text-to-image and can't take {count} reference pictures"
            )
        if price.task == "image-to-image" and not count:
            raise ProviderError(
                f"{request.model} edits pictures and needs at least one reference; "
                "set models.image.text_model in series.yaml for frames without one"
            )
        if count > price.max_inputs:
            raise ProviderError(
                f"{request.model} reads at most {price.max_inputs} reference pictures, "
                f"this request has {count}"
            )
        return price

    def _default_client(self) -> ImageClient:
        """Creates the real ``InferenceClient`` on first use and keeps it."""
        # Imported here so dry runs and tests don't pay for the import.
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(provider=self.route)  # type: ignore[arg-type]
        return self._client


def _padded(pixels: int) -> int:
    """Rounds a side length up to the next multiple of ``SIZE_STEP``."""
    return math.ceil(pixels / SIZE_STEP) * SIZE_STEP


def _data_uri(path: Path) -> str:
    """Returns a file as a ``data:`` URI, the inline form fal accepts for pictures."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
