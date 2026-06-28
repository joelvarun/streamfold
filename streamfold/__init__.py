"""streamfold: concurrent request coalescing for LLM streaming gateways.

A gateway under bursty load often receives many identical, concurrent requests
that target the same prompt with the same deterministic sampling parameters.
streamfold runs a single real generation per key and attaches the duplicates as
live stream subscribers, so they reuse the in-flight tokens instead of issuing
their own model forward passes.
"""

from .keys import request_key, is_coalescable
from .model import MockStreamingModel
from .gateway import CoalescingGateway, Outcome
from .live import ThreadedCoalescer

__all__ = [
    "request_key",
    "is_coalescable",
    "MockStreamingModel",
    "CoalescingGateway",
    "Outcome",
    "ThreadedCoalescer",
]

__version__ = "0.1.0"
