"""The only path from the pipeline to a model API.

Every stage that needs a model output (today, the cloned voice) builds a
``GenerationRequest`` and calls ``Gateway.run``. In order, the gateway:

1. returns the cached output if this exact request was made before (free);
2. in dry-run mode (the default), returns the estimate without calling anything;
3. refuses the call if it would take the episode over its budget;
4. calls the provider, caches the output and appends a ledger entry.

Stages that make many calls use ``run_stage``, which prices the whole stage
before the first call so a stage never stops half-done on budget.

The agent never calls a provider itself, so these guarantees hold for every
episode. See DESIGN.md §7.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from studio.cache import Cache, request_key
from studio.ledger import Ledger, LedgerEntry, Status
from studio.providers.base import GenerationRequest, JSONValue, Provider, ProviderError


class BudgetExceeded(RuntimeError):
    """Raised before a call that would take the episode over its budget."""


@dataclass(frozen=True)
class GenerationResult:
    """What happened to one request.

    Attributes:
        status: ``cached`` (free hit), ``dry_run`` (nothing called) or ``generated``.
        key: the request's cache key.
        estimate_usd: the provider's estimate; 0 for a cache hit.
        cost_usd: what this call actually charged; 0 unless ``generated``.
        path: the output file, or ``None`` for a dry run.
    """

    status: Literal["cached", "dry_run", "generated"]
    key: str
    estimate_usd: float
    cost_usd: float
    path: Path | None


class Gateway:
    """Applies cache, dry run, budget and ledger rules to every model call.

    Created by the CLI once per episode command.

    Attributes:
        cache: shared output store.
        ledger: this episode's spend record.
        budget_usd: hard cap on this episode's total spend.
        spend: if False (default), never call a provider; report estimates only.
    """

    def __init__(
        self, cache: Cache, ledger: Ledger, budget_usd: float, spend: bool = False
    ) -> None:
        """Creates a gateway; pass ``spend=True`` only on an explicit user go-ahead."""
        self.cache = cache
        self.ledger = ledger
        self.budget_usd = budget_usd
        self.spend = spend

    def run(self, request: GenerationRequest, provider: Provider) -> GenerationResult:
        """Resolves one request through cache, dry run, budget and provider.

        Args:
            request: the call to make.
            provider: the backend to make it with.

        Returns:
            The outcome, including the output path unless this was a dry run.

        Raises:
            BudgetExceeded: the estimate would push spend past ``budget_usd``.
            Exception: whatever the provider raised, after the failure is logged.
        """
        key = request_key(provider.name, request)

        # 1. A cache hit is free and needs no permission to spend.
        cached = self.cache.get(key)
        if cached is not None:
            return GenerationResult("cached", key, 0.0, 0.0, cached)

        # 2. Dry run: report what the call would cost and stop.
        estimate = provider.estimate_usd(request)
        if not self.spend:
            return GenerationResult("dry_run", key, estimate, 0.0, None)

        # 3. Budget check uses the ledger, i.e. real spend across every session.
        spent = self.ledger.spent_usd()
        if spent + estimate > self.budget_usd:
            raise BudgetExceeded(
                f"{request.stage}: ${estimate:.2f} call would bring spend to "
                f"${spent + estimate:.2f}, over the ${self.budget_usd:.2f} budget"
            )

        # 4. Make the call into a scratch file, then move it into the cache.
        scratch = self.cache.scratch_path(key, provider.extension(request))
        try:
            cost = provider.generate(request, scratch)
        except Exception as error:
            # Log before re-raising: a failed call may still have been billed.
            scratch.unlink(missing_ok=True)
            self.ledger.append(_entry(request, provider, key, "failed", estimate, None, error))
            raise

        output = self.cache.put(key, scratch, _describe(request, provider))
        self.ledger.append(_entry(request, provider, key, "generated", cost, output, None))
        return GenerationResult("generated", key, estimate, cost, output)


def run_stage(
    stage: str,
    requests: list[tuple[str, GenerationRequest]],
    provider: Provider,
    cache: Cache,
    ledger: Ledger,
    budget_usd: float,
    spend: bool,
    noun: str,
) -> tuple[list[tuple[str, GenerationResult]], float]:
    """Prices every request of a stage, then makes them only if all fit the budget.

    Args:
        stage: the stage name, for messages.
        requests: ``(label, request)`` pairs; labels name items in messages,
            e.g. voice line ids.
        provider: the backend for every request.
        cache: the shared output cache.
        ledger: the episode's ledger.
        budget_usd: the episode budget.
        spend: make real calls; otherwise price only.
        noun: what the requests make, plural, for messages (``"voice clips"``).

    Returns:
        ``(label, result)`` per request in order, and the estimated cost of the
        requests that weren't cached.

    Raises:
        ProviderError: a request can't be priced; the message names its label.
        BudgetExceeded: with ``spend``, the uncached requests together would
            exceed the budget. Raised before any call is made.
    """
    # Price with a dry-run gateway; cache hits cost nothing. Two identical
    # requests are both priced, so this can only overestimate.
    pricing = Gateway(cache, ledger, budget_usd)
    priced: list[tuple[str, GenerationResult]] = []
    for label, request in requests:
        try:
            priced.append((label, pricing.run(request, provider)))
        except ProviderError as error:
            raise ProviderError(f"{label}: {error}") from error
    uncached = [result for _, result in priced if result.status == "dry_run"]
    to_spend = sum(result.estimate_usd for result in uncached)
    if not spend:
        return priced, to_spend

    spent = ledger.spent_usd()
    if spent + to_spend > budget_usd:
        raise BudgetExceeded(
            f"{stage}: ${to_spend:.2f} for {len(uncached)} {noun} would exceed the "
            f"${budget_usd:.2f} budget (${spent:.2f} already spent)"
        )
    gateway = Gateway(cache, ledger, budget_usd, spend=True)
    return [(label, gateway.run(request, provider)) for label, request in requests], to_spend


def _describe(request: GenerationRequest, provider: Provider) -> dict[str, JSONValue]:
    """Returns a JSON description of a request, stored next to its cached output."""
    return {
        "provider": provider.name,
        "kind": request.kind,
        "model": request.model,
        "stage": request.stage,
        "prompt": request.prompt,
        "inputs": [str(path) for path in request.inputs],
        "params": request.params,
    }


def _entry(
    request: GenerationRequest,
    provider: Provider,
    key: str,
    status: Status,
    cost_usd: float,
    output: Path | None,
    error: Exception | None,
) -> LedgerEntry:
    """Builds the ledger entry for a generated or failed call."""
    return {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": request.stage,
        "status": status,
        "provider": provider.name,
        "kind": request.kind,
        "model": request.model,
        "key": key,
        "cost_usd": cost_usd,
        "prompt": request.prompt,
        "inputs": [str(path) for path in request.inputs],
        "output": str(output) if output else None,
        "error": f"{type(error).__name__}: {error}" if error else None,
    }
