"""Content-addressed store for every output a provider produced.

Paid outputs live here, in the repo's ``cache/`` folder, not in an episode's
disposable ``build/`` folder, so deleting a build never throws money away. The
key covers everything that changes the output (provider, model, prompt, params
and the bytes of each input file), so an identical request is a free cache hit
and any real change is a new entry. Only ``studio.gateway`` writes here.

Layout: ``<root>/<key[:2]>/<key>/output.<ext>`` plus ``request.json`` describing
the request that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from studio.providers.base import GenerationRequest, JSONValue

# Read input files in 1 MiB chunks so large video references don't load whole.
_CHUNK_BYTES = 1 << 20


def file_digest(path: Path) -> str:
    """Returns the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request_key(provider_name: str, request: GenerationRequest) -> str:
    """Computes the cache key for a request sent to a given provider.

    ``stage`` is deliberately excluded: the same prompt asked for by two stages
    is the same picture and should be paid for once. Inputs are keyed by content,
    not path, so re-exporting an identical reference image is still a hit.

    Args:
        provider_name: the provider's ``name``.
        request: the request to key.

    Returns:
        A 64-character SHA-256 hex string.
    """
    payload: dict[str, JSONValue] = {
        "provider": provider_name,
        "kind": request.kind,
        "model": request.model,
        "prompt": request.prompt,
        "params": request.params,
        "inputs": [file_digest(path) for path in request.inputs],
    }
    # Canonical JSON (sorted keys, no whitespace) so dict ordering never changes the key.
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


class Cache:
    """Stores and finds provider outputs by request key.

    Created by the CLI (one per repo) and passed to the gateway.

    Attributes:
        root: directory holding all entries.
    """

    def __init__(self, root: Path) -> None:
        """Creates a cache rooted at ``root``; the directory is made on first write."""
        self.root = root

    def _entry_dir(self, key: str) -> Path:
        """Returns the directory for one key, sharded by its first two characters."""
        return self.root / key[:2] / key

    def get(self, key: str) -> Path | None:
        """Returns the cached output for ``key``, or ``None`` on a miss."""
        entry = self._entry_dir(key)
        if not entry.is_dir():
            return None
        outputs = sorted(entry.glob("output.*"))
        return outputs[0] if outputs else None

    def scratch_path(self, key: str, extension: str) -> Path:
        """Returns a temporary path for a provider to write into before ``put``.

        It sits under the cache root so ``put`` can move it with an atomic rename.
        """
        scratch = self.root / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        return scratch / f"{key}.{extension}"

    def put(self, key: str, produced: Path, request: dict[str, JSONValue]) -> Path:
        """Moves a freshly produced file into the cache and records its request.

        The request description is written first and the output moved last, so a
        crash in between leaves no ``output.*`` and the entry still reads as a miss.

        Args:
            key: the request key.
            produced: file written by the provider, usually from ``scratch_path``.
            request: JSON description of the request, stored as ``request.json``.

        Returns:
            The output's final path inside the cache.
        """
        entry = self._entry_dir(key)
        entry.mkdir(parents=True, exist_ok=True)
        (entry / "request.json").write_text(json.dumps(request, indent=2, sort_keys=True))
        final = entry / f"output{produced.suffix}"
        os.replace(produced, final)
        return final
