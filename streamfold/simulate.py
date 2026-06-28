"""Compare a plain gateway against streamfold on the same workload.

Baseline runs an independent generation for every request. streamfold routes the
same trace through the coalescing gateway. Both are charged the same per-token
cost, so the only difference is how many model forward passes actually run. The
returned metrics are computed from the trace, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .gateway import CoalescingGateway
from .keys import Request
from .model import MockStreamingModel


@dataclass
class SimResult:
    requests: int
    coalescable_requests: int
    baseline_decode_tokens: int
    coalesced_decode_tokens: int
    token_savings_pct: float
    baseline_generations: int
    coalesced_generations: int
    redundant_generations_removed: int
    attach_count: int
    cache_count: int
    passthrough_count: int
    baseline_mean_ttft_ms: float
    coalesced_mean_ttft_ms: float
    ttft_reduction_pct: float

    def as_dict(self) -> Dict[str, float]:
        return self.__dict__.copy()


def run_simulation(
    requests: List[Request],
    prefill_time: float = 0.08,
    token_time: float = 0.02,
    cache_ttl: float = 0.0,
) -> SimResult:
    model = MockStreamingModel()

    def length_of(req: Request) -> int:
        return model.output_length(req.prompt, req.params)

    # Baseline: every request generates independently.
    baseline_tokens = sum(length_of(r) for r in requests)
    baseline_ttft = [prefill_time for _ in requests]

    # Coalesced: route through the gateway.
    gw = CoalescingGateway(
        length_of=length_of,
        prefill_time=prefill_time,
        token_time=token_time,
        cache_ttl=cache_ttl,
    )
    outcomes = gw.run(requests)

    coalesced_tokens = sum(o.charged_tokens for o in outcomes)
    coalesced_ttft = [o.ttft for o in outcomes]

    attach = sum(1 for o in outcomes if o.kind == "attach")
    cache = sum(1 for o in outcomes if o.kind == "cache")
    passthrough = sum(1 for o in outcomes if o.kind == "passthrough")
    origin = sum(1 for o in outcomes if o.kind == "origin")
    coalescable = sum(1 for r in requests if r.params.get("temperature", 0.0) == 0.0)

    baseline_mean_ttft = 1000.0 * sum(baseline_ttft) / len(baseline_ttft)
    coalesced_mean_ttft = 1000.0 * sum(coalesced_ttft) / len(coalesced_ttft)

    return SimResult(
        requests=len(requests),
        coalescable_requests=coalescable,
        baseline_decode_tokens=baseline_tokens,
        coalesced_decode_tokens=coalesced_tokens,
        token_savings_pct=100.0 * (1.0 - coalesced_tokens / baseline_tokens),
        baseline_generations=len(requests),
        coalesced_generations=origin + passthrough,
        redundant_generations_removed=len(requests) - (origin + passthrough),
        attach_count=attach,
        cache_count=cache,
        passthrough_count=passthrough,
        baseline_mean_ttft_ms=baseline_mean_ttft,
        coalesced_mean_ttft_ms=coalesced_mean_ttft,
        ttft_reduction_pct=100.0 * (1.0 - coalesced_mean_ttft / baseline_mean_ttft),
    )
