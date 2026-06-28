"""Coalescing must be lossless: every subscriber gets byte-identical output."""

import threading

from streamfold.keys import Request
from streamfold.live import ThreadedCoalescer
from streamfold.model import MockStreamingModel


def reference_output(model, prompt, params):
    return list(model.generate(prompt, params))


def test_threaded_coalescing_is_byte_identical_and_single_flight():
    ref_model = MockStreamingModel()
    prompt = "prompt-42"
    params = {"temperature": 0.0}
    expected = reference_output(ref_model, prompt, params)

    model = MockStreamingModel(token_delay=0.001)
    coalescer = ThreadedCoalescer(generate=model.generate)

    n = 20
    results = [None] * n
    barrier = threading.Barrier(n)

    def worker(i):
        barrier.wait()
        req = Request(prompt=prompt, params=params, request_id=i)
        results[i] = list(coalescer.submit(req))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r == expected for r in results)
    assert model.generations == 1
    assert coalescer.originated == 1
    assert coalescer.attached == n - 1


def test_non_coalescable_requests_each_run():
    model = MockStreamingModel()
    coalescer = ThreadedCoalescer(generate=model.generate)

    out = []
    for i in range(5):
        req = Request(prompt="same", params={"temperature": 0.7}, request_id=i)
        out.append(list(coalescer.submit(req)))

    assert model.generations == 5
    assert coalescer.attached == 0
    assert all(o == out[0] for o in out)  # deterministic mock, still identical content
