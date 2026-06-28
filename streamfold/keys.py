"""Canonical request keys and the coalescability test.

Coalescing two requests is sound only when the model would produce the exact
same token stream for both. That holds when the prompt and all generation
parameters match and decoding is deterministic (greedy, or a fixed seed with
temperature zero). Any request that does not meet this bar is passed straight
through and never shares another request's stream.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class Request:
    """A single generation request arriving at the gateway."""

    prompt: str
    params: Dict[str, Any] = field(default_factory=dict)
    arrival: float = 0.0
    request_id: int = 0


def is_deterministic(params: Dict[str, Any]) -> bool:
    """Return True when the params describe a reproducible decode.

    Greedy decoding (temperature 0) is always reproducible. Sampling is
    reproducible only when a concrete integer seed is pinned.
    """
    temperature = float(params.get("temperature", 0.0))
    if temperature == 0.0:
        return True
    return isinstance(params.get("seed"), int)


def is_coalescable(req: Request) -> bool:
    """A request may share another stream only if its decode is deterministic."""
    return is_deterministic(req.params)


def request_key(req: Request) -> str:
    """Stable key over the fields that fully determine the output stream.

    Two requests with the same key are guaranteed (under deterministic decoding)
    to yield byte-identical token streams, so one generation can serve both.
    """
    payload = {
        "prompt": req.prompt,
        "params": {k: req.params[k] for k in sorted(req.params)},
    }
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
