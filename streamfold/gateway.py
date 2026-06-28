"""Deterministic coalescing core driven by a virtual clock.

This is the algorithm streamfold implements, expressed without real threads so it
is exactly reproducible and easy to test. Requests are presented in arrival
order. For each request the gateway decides one of four outcomes:

  origin       first request for a key; starts a real generation (charged).
  attach       a generation for the key is in flight; subscribe to it (free).
  cache        a generation for the key finished within the TTL window (free).
  passthrough  request is not coalescable; runs on its own (charged).

Only origin and passthrough requests are charged model forward passes. attach
and cache requests reuse an existing stream and add zero forward passes, while
still receiving byte-identical output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from .keys import Request, is_coalescable, request_key


@dataclass
class Outcome:
    """Result of routing one request through the gateway."""

    request_id: int
    key: str
    kind: str              # origin | attach | cache | passthrough
    charged_tokens: int    # model forward passes attributable to this request
    ttft: float            # time to first token, seconds
    origin_id: int         # request_id of the generation actually serving it


@dataclass
class _Generation:
    key: str
    origin_id: int
    start: float
    first_token_at: float
    finish: float


class CoalescingGateway:
    """Single-flight coalescing for streaming generations.

    Parameters
    ----------
    length_of:
        Callable mapping a Request to its output length in tokens.
    prefill_time:
        Seconds before the first token of a fresh generation is available.
    token_time:
        Seconds between successive tokens of a generation.
    cache_ttl:
        Seconds after a generation finishes during which a new identical
        request is still served for free from the completed buffer. Set to 0
        to measure in-flight coalescing alone.
    """

    def __init__(
        self,
        length_of: Callable[[Request], int],
        prefill_time: float = 0.08,
        token_time: float = 0.02,
        cache_ttl: float = 0.0,
    ):
        self.length_of = length_of
        self.prefill_time = prefill_time
        self.token_time = token_time
        self.cache_ttl = cache_ttl
        self._active: Dict[str, _Generation] = {}
        self._completed: Dict[str, _Generation] = {}

    def _gen_duration(self, length: int) -> float:
        return self.prefill_time + length * self.token_time

    def submit(self, req: Request) -> Outcome:
        """Route a single request and return its outcome."""
        if not is_coalescable(req):
            length = self.length_of(req)
            return Outcome(
                request_id=req.request_id,
                key="passthrough",
                kind="passthrough",
                charged_tokens=length,
                ttft=self.prefill_time,
                origin_id=req.request_id,
            )

        key = request_key(req)
        self._expire(key, req.arrival)

        active = self._active.get(key)
        if active is not None and active.start <= req.arrival < active.finish:
            ttft = max(0.0, active.first_token_at - req.arrival)
            return Outcome(req.request_id, key, "attach", 0, ttft, active.origin_id)

        completed = self._completed.get(key)
        if completed is not None and completed.finish <= req.arrival <= completed.finish + self.cache_ttl:
            return Outcome(req.request_id, key, "cache", 0, 0.0, completed.origin_id)

        # No live or fresh-completed generation: this request originates one.
        length = self.length_of(req)
        gen = _Generation(
            key=key,
            origin_id=req.request_id,
            start=req.arrival,
            first_token_at=req.arrival + self.prefill_time,
            finish=req.arrival + self._gen_duration(length),
        )
        self._active[key] = gen
        return Outcome(req.request_id, key, "origin", length, self.prefill_time, req.request_id)

    def _expire(self, key: str, now: float) -> None:
        """Move a finished generation from active to completed."""
        active = self._active.get(key)
        if active is not None and now >= active.finish:
            self._completed[key] = active
            del self._active[key]

    def run(self, requests: List[Request]) -> List[Outcome]:
        """Route a workload presented in arrival order."""
        return [self.submit(r) for r in sorted(requests, key=lambda r: r.arrival)]
