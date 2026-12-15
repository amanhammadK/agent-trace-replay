"""Token pricing registry for deterministic cost attribution."""

from __future__ import annotations

import json
from pathlib import Path

from agent_trace_replay.models import PricingRate, Span

DEFAULT_RATES: dict[str, PricingRate] = {
    "default": PricingRate(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4o": PricingRate(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4o-mini": PricingRate(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4.1": PricingRate(input_per_1m=2.00, output_per_1m=8.00),
    "gpt-4.1-mini": PricingRate(input_per_1m=0.40, output_per_1m=1.60),
    "o3-mini": PricingRate(input_per_1m=1.10, output_per_1m=4.40),
    "claude-3-5-sonnet": PricingRate(input_per_1m=3.00, output_per_1m=15.00),
    "claude-3-7-sonnet": PricingRate(input_per_1m=3.00, output_per_1m=15.00),
    "claude-3-5-haiku": PricingRate(input_per_1m=0.80, output_per_1m=4.00),
    "gemini-2.5-pro": PricingRate(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.5-flash": PricingRate(input_per_1m=0.15, output_per_1m=0.60),
}


class PricingTable:
    """Resolves per-span USD cost from explicit span cost or model token rates."""

    def __init__(self, rates: dict[str, PricingRate] | None = None) -> None:
        merged = dict(DEFAULT_RATES)
        if rates:
            for model_name, rate in rates.items():
                merged[model_name.lower()] = rate
        self._rates = merged

    @classmethod
    def from_json_file(cls, path: str | Path) -> PricingTable:
        """Load custom pricing overrides from a JSON file.

        Expected shape:
        {
          "my-model": {"input_per_1m": 1.0, "output_per_1m": 3.0}
        }
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Pricing file root must be a JSON object mapping model names to rates")
        parsed: dict[str, PricingRate] = {}
        for model_name, entry in raw.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid pricing entry for model {model_name!r}")
            try:
                input_rate = float(entry["input_per_1m"])
                output_rate = float(entry["output_per_1m"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Model {model_name!r} must specify numeric 'input_per_1m' and 'output_per_1m'"
                ) from exc
            if input_rate < 0 or output_rate < 0:
                raise ValueError(f"Pricing rates for model {model_name!r} must be non-negative")
            parsed[model_name.lower()] = PricingRate(
                input_per_1m=input_rate,
                output_per_1m=output_rate,
            )
        return cls(parsed)

    def resolve_rate(self, model: str | None) -> PricingRate:
        """Resolve exact model match, prefix match (for versioned IDs), or default rate."""
        if not model:
            return self._rates["default"]
        normalized = model.strip().lower()
        if normalized in self._rates:
            return self._rates[normalized]
        # Match versioned model names like "gpt-4o-2024-11-20" or "claude-3-5-sonnet-20241022".
        best_match: str | None = None
        for key in self._rates:
            if key == "default":
                continue
            if normalized.startswith(key) and (best_match is None or len(key) > len(best_match)):
                best_match = key
        if best_match is not None:
            return self._rates[best_match]
        return self._rates["default"]

    def span_cost(self, span: Span) -> float:
        """Compute effective USD cost for a single span."""
        if span.cost_usd is not None:
            return float(span.cost_usd)
        rate = self.resolve_rate(span.model)
        return rate.compute_cost(span.tokens_in, span.tokens_out)
