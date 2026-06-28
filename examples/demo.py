"""Run the coalescing simulation on a realistic workload and report metrics.

Usage:
    python examples/demo.py

Writes docs/metrics.json so the chart script can render real numbers.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from streamfold.simulate import run_simulation
from streamfold.workload import make_workload


def main() -> None:
    requests = make_workload(
        n_requests=3000,
        n_distinct=150,
        arrival_rate=45.0,
        zipf_s=1.1,
        sampled_fraction=0.1,
        seed=7,
    )
    result = run_simulation(requests, prefill_time=0.08, token_time=0.02, cache_ttl=0.0)

    rows = [
        ("requests in trace", result.requests),
        ("coalescable (deterministic)", result.coalescable_requests),
        ("baseline forward passes (tokens)", result.baseline_decode_tokens),
        ("streamfold forward passes (tokens)", result.coalesced_decode_tokens),
        ("forward pass savings", f"{result.token_savings_pct:.1f} percent"),
        ("baseline generations", result.baseline_generations),
        ("streamfold generations", result.coalesced_generations),
        ("redundant generations removed", result.redundant_generations_removed),
        ("attached to in-flight stream", result.attach_count),
        ("served from post-completion buffer", result.cache_count),
        ("passthrough (non-deterministic)", result.passthrough_count),
        ("baseline mean TTFT", f"{result.baseline_mean_ttft_ms:.1f} ms"),
        ("streamfold mean TTFT", f"{result.coalesced_mean_ttft_ms:.1f} ms"),
        ("TTFT reduction", f"{result.ttft_reduction_pct:.1f} percent"),
    ]

    width = max(len(label) for label, _ in rows)
    print("streamfold coalescing simulation")
    print("=" * (width + 18))
    for label, value in rows:
        print(f"{label.ljust(width)} : {value}")

    here = os.path.dirname(os.path.abspath(__file__))
    docs = os.path.join(here, os.pardir, "docs")
    os.makedirs(docs, exist_ok=True)
    out = os.path.join(docs, "metrics.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result.as_dict(), fh, indent=2)
    print(f"\nwrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
