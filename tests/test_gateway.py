"""Routing logic for the deterministic coalescing core."""

from streamfold.gateway import CoalescingGateway
from streamfold.keys import Request


def fixed_length(_req):
    return 100  # 100 tokens -> duration = 0.08 + 100 * 0.02 = 2.08 s


def test_in_flight_request_attaches_free():
    gw = CoalescingGateway(fixed_length, prefill_time=0.08, token_time=0.02)
    a = gw.submit(Request("p", {"temperature": 0.0}, arrival=0.0, request_id=0))
    b = gw.submit(Request("p", {"temperature": 0.0}, arrival=1.0, request_id=1))

    assert a.kind == "origin" and a.charged_tokens == 100
    assert b.kind == "attach" and b.charged_tokens == 0
    assert b.origin_id == 0


def test_request_after_finish_starts_new_generation():
    gw = CoalescingGateway(fixed_length, prefill_time=0.08, token_time=0.02, cache_ttl=0.0)
    gw.submit(Request("p", {"temperature": 0.0}, arrival=0.0, request_id=0))
    later = gw.submit(Request("p", {"temperature": 0.0}, arrival=5.0, request_id=1))

    assert later.kind == "origin" and later.charged_tokens == 100


def test_cache_ttl_window_serves_free():
    gw = CoalescingGateway(fixed_length, prefill_time=0.08, token_time=0.02, cache_ttl=1.0)
    gw.submit(Request("p", {"temperature": 0.0}, arrival=0.0, request_id=0))
    # generation finishes at 2.08; arrival 2.5 is within the 1.0 s TTL.
    cached = gw.submit(Request("p", {"temperature": 0.0}, arrival=2.5, request_id=1))

    assert cached.kind == "cache" and cached.charged_tokens == 0


def test_non_coalescable_passthrough():
    gw = CoalescingGateway(fixed_length)
    out = gw.submit(Request("p", {"temperature": 0.9}, arrival=0.0, request_id=0))

    assert out.kind == "passthrough" and out.charged_tokens == 100


def test_attach_lowers_ttft_for_mid_stream_joiner():
    gw = CoalescingGateway(fixed_length, prefill_time=0.08, token_time=0.02)
    gw.submit(Request("p", {"temperature": 0.0}, arrival=0.0, request_id=0))
    joiner = gw.submit(Request("p", {"temperature": 0.0}, arrival=1.0, request_id=1))

    # first token available at 0.08; joiner arrives at 1.0 so it is already buffered.
    assert joiner.ttft == 0.0
