"""The contract every model backend implements.

Stages build a ``GenerationRequest`` and hand it to ``studio.gateway.Gateway``
together with a provider. The gateway decides whether the provider is actually
called (cache hit, dry run, budget), so providers never need to know about any
of that. The renderer is code and spends nothing, so the first concrete backend
is the voice-cloning provider (TTS), added in milestone 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

Kind = Literal["image", "video", "tts"]

# Values allowed in request params: they are hashed into the cache key and
# written to the ledger, so they must round-trip through JSON unchanged.
type JSONValue = str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]


@dataclass(frozen=True)
class GenerationRequest:
    """One model call, described completely enough to cache, price and log it.

    Created by a pipeline stage, consumed by the gateway and then the provider.

    Attributes:
        kind: what the call produces.
        model: provider-specific model id.
        prompt: the exact text sent to the model, already assembled and linted.
        stage: pipeline stage that asked for it, e.g. ``"voice"``; used by the ledger
            only, never by the cache key.
        inputs: reference files sent with the prompt (e.g. reference audio), in order.
        params: provider parameters such as size, duration or seed.
    """

    kind: Kind
    model: str
    prompt: str
    stage: str
    inputs: tuple[Path, ...] = ()
    params: dict[str, JSONValue] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised by a provider when it cannot complete a call."""


class Provider(Protocol):
    """A backend that turns a ``GenerationRequest`` into one output file.

    Attributes:
        name: stable identifier. It is part of the cache key, so two providers
            never share outputs even for identical prompts.
    """

    name: str

    def extension(self, request: GenerationRequest) -> str:
        """Returns the output file extension for this request, without the dot."""
        ...

    def estimate_usd(self, request: GenerationRequest) -> float:
        """Returns the expected cost of this call in US dollars, without making it."""
        ...

    def generate(self, request: GenerationRequest, out_path: Path) -> float:
        """Makes the call, writes the result to ``out_path`` and returns the cost in USD.

        Raises:
            ProviderError: the backend refused or failed the call.
        """
        ...
