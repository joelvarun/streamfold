"""A real, thread-safe single-flight coalescer over a streaming model.

Where gateway.py models the algorithm on a virtual clock, this class runs it for
real: concurrent callers asking for the same key share one underlying generation.
The originating thread pulls tokens from the model and appends them to a shared
buffer; subscriber threads replay the buffer and then follow the live tail. Every
subscriber receives the same tokens in the same order, and the model is invoked
exactly once per in-flight key.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Iterator, List, Optional

from .keys import Request, is_coalescable, request_key


class _Stream:
    """Shared, append-only token buffer that supports mid-stream subscribers."""

    def __init__(self) -> None:
        self.tokens: List[str] = []
        self.done = False
        self.error: Optional[BaseException] = None
        self._cv = threading.Condition()

    def append(self, token: str) -> None:
        with self._cv:
            self.tokens.append(token)
            self._cv.notify_all()

    def finish(self, error: Optional[BaseException] = None) -> None:
        with self._cv:
            self.done = True
            self.error = error
            self._cv.notify_all()

    def subscribe(self) -> Iterator[str]:
        """Yield every token from the start, then follow the live tail."""
        i = 0
        while True:
            with self._cv:
                while i >= len(self.tokens) and not self.done:
                    self._cv.wait()
                if i < len(self.tokens):
                    token = self.tokens[i]
                    i += 1
                else:
                    if self.error is not None:
                        raise self.error
                    return
            yield token


class ThreadedCoalescer:
    """Single-flight wrapper around a streaming generate callable."""

    def __init__(self, generate: Callable[[str, Dict[str, Any]], Iterator[str]]):
        self._generate = generate
        self._inflight: Dict[str, _Stream] = {}
        self._lock = threading.Lock()
        self.attached = 0
        self.originated = 0

    def submit(self, req: Request) -> Iterator[str]:
        """Return a token iterator for the request, coalescing where sound."""
        if not is_coalescable(req):
            with self._lock:
                self.originated += 1
            return self._generate(req.prompt, req.params)

        key = request_key(req)
        with self._lock:
            stream = self._inflight.get(key)
            if stream is not None:
                self.attached += 1
                return stream.subscribe()
            stream = _Stream()
            self._inflight[key] = stream
            self.originated += 1

        thread = threading.Thread(
            target=self._drive, args=(key, stream, req), daemon=True
        )
        thread.start()
        return stream.subscribe()

    def _drive(self, key: str, stream: _Stream, req: Request) -> None:
        try:
            for token in self._generate(req.prompt, req.params):
                stream.append(token)
            stream.finish()
        except BaseException as exc:  # surface the failure to every subscriber
            stream.finish(error=exc)
        finally:
            with self._lock:
                if self._inflight.get(key) is stream:
                    del self._inflight[key]
