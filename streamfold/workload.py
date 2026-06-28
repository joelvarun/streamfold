"""Synthetic workload generator for the coalescing simulation.

The workload mimics a gateway under bursty load where a small set of prompts is
disproportionately popular (retries, agent fan-out, dashboard refreshes, cron
batches). Prompt popularity follows a Zipf distribution, arrivals follow a
Poisson process, and a configurable fraction of requests are non-coalescable
(sampling with no fixed seed) so they exercise the passthrough path.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .keys import Request


def make_workload(
    n_requests: int = 3000,
    n_distinct: int = 150,
    arrival_rate: float = 45.0,
    zipf_s: float = 1.1,
    sampled_fraction: float = 0.1,
    seed: int = 7,
) -> List[Request]:
    """Generate a reproducible list of requests sorted by arrival time.

    Parameters
    ----------
    n_requests: total requests in the trace.
    n_distinct: number of distinct prompts.
    arrival_rate: mean arrivals per second (Poisson).
    zipf_s: skew of prompt popularity; higher means more concentrated.
    sampled_fraction: share of requests that use unsuspended sampling and thus
        cannot be coalesced.
    seed: RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    ranks = np.arange(1, n_distinct + 1)
    weights = 1.0 / np.power(ranks, zipf_s)
    weights /= weights.sum()
    prompt_ids = rng.choice(n_distinct, size=n_requests, p=weights)

    gaps = rng.exponential(1.0 / arrival_rate, size=n_requests)
    arrivals = np.cumsum(gaps)

    sampled = rng.random(n_requests) < sampled_fraction

    requests: List[Request] = []
    for i in range(n_requests):
        if sampled[i]:
            params = {"temperature": 0.7}  # no seed: not coalescable
        else:
            params = {"temperature": 0.0}
        requests.append(
            Request(
                prompt=f"prompt-{int(prompt_ids[i])}",
                params=params,
                arrival=float(arrivals[i]),
                request_id=i,
            )
        )
    return requests
