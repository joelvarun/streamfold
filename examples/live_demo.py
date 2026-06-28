"""Show real threaded coalescing: many concurrent callers, one generation.

Usage:
    python examples/live_demo.py

Spawns a burst of identical requests against a mock streaming model with a small
per-token delay. Without coalescing each caller would invoke the model; with the
ThreadedCoalescer they share a single in-flight stream and receive identical
output. The model's generation counter proves only one generation ran.
"""

from __future__ import annotations

import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from streamfold.keys import Request
from streamfold.live import ThreadedCoalescer
from streamfold.model import MockStreamingModel


def main() -> None:
    model = MockStreamingModel(token_delay=0.002)
    coalescer = ThreadedCoalescer(generate=model.generate)

    n_callers = 25
    req = Request(prompt="prompt-summarize-ticket-4821", params={"temperature": 0.0})

    collected = [None] * n_callers
    barrier = threading.Barrier(n_callers)

    def caller(idx: int) -> None:
        barrier.wait()  # release all callers at once to force concurrency
        local = Request(prompt=req.prompt, params=req.params, request_id=idx)
        collected[idx] = list(coalescer.submit(local))

    threads = [threading.Thread(target=caller, args=(i,)) for i in range(n_callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    first = collected[0]
    identical = all(out == first for out in collected)

    print("streamfold live threaded coalescing")
    print("=" * 38)
    print(f"concurrent callers            : {n_callers}")
    print(f"model generations actually run: {model.generations}")
    print(f"originated streams            : {coalescer.originated}")
    print(f"attached to existing stream   : {coalescer.attached}")
    print(f"tokens per caller             : {len(first)}")
    print(f"all outputs byte-identical    : {identical}")

    assert identical, "coalesced outputs diverged"
    assert model.generations == 1, "expected exactly one underlying generation"
    print("\nOK: 25 callers served by 1 generation with identical output")


if __name__ == "__main__":
    main()
