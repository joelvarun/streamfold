"""A deterministic mock streaming model used for tests and the live demo.

The model stands in for a real LLM endpoint. It produces a reproducible token
stream for a given (prompt, params) pair and counts every forward pass, which is
the quantity streamfold is trying to reduce. One forward pass corresponds to one
generated token; prefill is charged as a single accounted step per generation.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Dict, Iterator


class MockStreamingModel:
    """Reproducible token generator with a forward-pass counter.

    The output length and token contents are a pure function of the prompt and
    params, so any two identical requests share the exact same stream. This is
    what makes coalescing lossless.
    """

    def __init__(self, token_delay: float = 0.0, min_tokens: int = 24, max_tokens: int = 320):
        self.token_delay = token_delay
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self._forward_passes = 0
        self._generations = 0
        self._lock = threading.Lock()

    @property
    def forward_passes(self) -> int:
        return self._forward_passes

    @property
    def generations(self) -> int:
        return self._generations

    def reset(self) -> None:
        with self._lock:
            self._forward_passes = 0
            self._generations = 0

    def output_length(self, prompt: str, params: Dict[str, Any]) -> int:
        """Deterministic output length for a request, in tokens."""
        seed = self._seed(prompt, params)
        span = self.max_tokens - self.min_tokens
        return self.min_tokens + (seed % (span + 1))

    def _seed(self, prompt: str, params: Dict[str, Any]) -> int:
        material = prompt + "|" + repr(sorted(params.items()))
        digest = hashlib.sha256(material.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def generate(self, prompt: str, params: Dict[str, Any] | None = None) -> Iterator[str]:
        """Yield the token stream for one request, charging forward passes."""
        params = params or {}
        length = self.output_length(prompt, params)
        with self._lock:
            self._generations += 1
            self._forward_passes += 1  # prefill
        base = self._seed(prompt, params)
        for i in range(length):
            with self._lock:
                self._forward_passes += 1  # one decode step per token
            if self.token_delay:
                time.sleep(self.token_delay)
            token_id = (base + i * 1099511628211) & 0xFFFFFFFF
            yield f"t{token_id:08x}"
