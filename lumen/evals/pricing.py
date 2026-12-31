"""
How evals count and price model requests.

Subjects normalize each model response once into a per-request
``lumen.usage.Usage`` record, the record the app keeps too, and ``aggregate``
sums a case's records into one eval ``Usage`` under a ``Pricing`` policy.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..usage import Usage as Request, model_rates

PRICING_PER_MILLION = {
    "gpt-4.1-mini": {"input": 0.40, "cached": 0.10, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "cached": 0.025, "output": 0.40},
    "gpt-5-nano": {"input": 0.05, "cached": 0.005, "output": 0.40},
    "gpt-6-luna": {"input": 0.10, "cached": 0.01, "output": 0.50},
    "gpt-6-sol": {"input": 2.00, "cached": 0.20, "output": 10.00},
    "qwen/qwen3-30b-a3b-instruct-2507": {"input": 0.10, "cached": 0.10, "output": 0.30},
    "qwen/qwen3.8-flash": {"input": 0.15, "cached": 0.016, "output": 0.47},
    "qwen/qwen3.8-27b": {"input": 0.42, "cached": 0.085, "output": 3.00},
    "google/gemma-3-27b-it": {"input": 0.08, "cached": 0.04, "output": 0.45},
    "moonshotai/kimi-k2.6": {"input": 0.95, "cached": 0.16, "output": 4.00},
    "google/gemini-3.8-flash": {"input": 0.75, "cached": 0.075, "output": 3.75},
    "xiaomi/mimo-v2.6-flash": {"input": 0.14, "cached": 0.0028, "output": 0.28},
    "z-ai/glm-5.3-flash": {"input": 0.15, "cached": 0.03, "output": 0.50},
    "anthropic/claude-sonnet-5": {"input": 2.00, "cached": 0.20, "output": 10.00, "cache_write": 2.50},
    "anthropic/claude-sonnet-5.6": {"input": 2.00, "cached": 0.10, "output": 10.00, "cache_write": 2.50},
    "anthropic/claude-haiku-4.5": {"input": 1.00, "cached": 0.10, "output": 5.00, "cache_write": 1.25},
    "anthropic/claude-haiku-5.5": {"input": 0.10, "cached": 0.01, "output": 0.50, "cache_write": 0.125},
    "ibm-granite/granite-4.2-8b": {"input": 0.06, "cached": 0.015, "output": 0.15},
    "mistralai/ministral-8b-2512": {"input": 0.15, "cached": 0.015, "output": 0.15},
    "qwen/qwen3.5-9b": {"input": 0.154, "cached": 0.138, "output": 0.226},
    # OpenRouter reports and bills cache writes for gpt-6-luna.
    "openai/gpt-6-luna": {"input": 0.10, "cached": 0.01, "output": 0.50, "cache_write": 0.125},
    "deepseek/deepseek-v4.1-flash": {"input": 0.003, "cached": 0.003, "output": 2.40},
}


@dataclass
class Usage:
    """
    Tokens and cost of model requests. ``cold_cost_usd`` is what they would
    cost if the case's first request found nothing in the provider's prompt
    cache, i.e. if cases did not run back to back: the cached tokens of that
    request are priced at the cache write rate, or else the input rate.
    """

    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float | None
    requests: int | None = None
    cold_cost_usd: float | None = None
    cache_write_tokens: int = 0

    @property
    def cached_percent(self) -> float | None:
        return 100 * self.cached_tokens / self.input_tokens if self.input_tokens else None


@dataclass(frozen=True)
class Pricing:
    """
    The pricing policy of an eval run: per-million-token ``rates`` by model
    (``input``, ``output``, and ``cached`` and ``cache_write`` where they
    differ from ``input``). A request's own ``cost_usd``, which the app takes
    from the provider's price list, is ignored, so runs stay comparable
    whenever and wherever they ran. A model without rates has an unknown cost,
    never zero, and so has every total that includes one of its requests.
    """

    rates: Mapping[str, Mapping[str, float]]

    def cost(self, request: Request) -> float | None:
        rates = model_rates(self.rates, request.model)
        if rates is None:
            return None
        uncached = request.input_tokens - request.cached_tokens - request.cache_write_tokens
        return (uncached * rates["input"]
                + request.cached_tokens * rates.get("cached", rates["input"])
                + request.cache_write_tokens * rates.get("cache_write", rates["input"])
                + request.output_tokens * rates["output"]) / 1_000_000

    def cold_surcharge(self, request: Request) -> float | None:
        """What the cached tokens of ``request`` would cost more if they were not in the cache."""
        rates = model_rates(self.rates, request.model)
        if rates is None:
            return None
        cached = rates.get("cached", rates["input"])
        return request.cached_tokens * (rates.get("cache_write", rates["input"]) - cached) / 1_000_000


EVAL_PRICING = Pricing(PRICING_PER_MILLION)


def aggregate(requests: Sequence[Request], first: bool = False, pricing: Pricing = EVAL_PRICING) -> Usage | None:
    """
    The ``Usage`` of ``requests`` priced by ``pricing``, or None without
    requests; ``first`` if they start the case, whose first request
    ``cold_cost_usd`` prices uncached.
    """
    if not requests:
        return None
    costs = [pricing.cost(request) for request in requests]
    cost = sum(costs) if all(c is not None for c in costs) else None
    surcharge = pricing.cold_surcharge(requests[0]) if first else 0
    return Usage(sum(r.input_tokens for r in requests), sum(r.output_tokens for r in requests),
                 sum(r.cached_tokens for r in requests), cost, len(requests),
                 cost + surcharge if cost is not None and surcharge is not None else None,
                 sum(r.cache_write_tokens for r in requests))


def total_usage(usages: Sequence[Usage | None]) -> Usage | None:
    """The sum of ``usages``; a cost is only summed when every part has one."""
    usages = [u for u in usages if u is not None]
    if not usages:
        return None

    def total(name):
        values = [getattr(u, name) for u in usages]
        return sum(values) if all(v is not None for v in values) else None

    return Usage(sum(u.input_tokens for u in usages), sum(u.output_tokens for u in usages),
                 sum(u.cached_tokens for u in usages), total("cost_usd"), total("requests"),
                 total("cold_cost_usd"), sum(u.cache_write_tokens for u in usages))
