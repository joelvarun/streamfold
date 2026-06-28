# streamfold

Concurrent request coalescing for LLM streaming gateways. One generation serves every identical in-flight request.

## Problem

An LLM gateway under bursty load regularly receives many identical requests at almost the same instant: client retries after a timeout, a multi-agent system fanning the same sub-query to several workers, a dashboard that refreshes for many viewers, a cron job that re-runs the same batch, or a popular autocomplete prefix. When those requests use deterministic decoding (temperature zero, or a fixed seed), they all compute the exact same token stream.

A response cache does not help here. The duplicates arrive **before** the first request has finished, so there is nothing in the cache yet. This is the classic thundering herd, or dogpile, problem. The gateway runs a full, independent decode for every duplicate and burns N times the model forward passes to produce one answer.

## What it does

streamfold is a coalescing layer that sits in front of the model, the streaming equivalent of a single-flight cache:

- The first request for a given key starts one real generation.
- Any identical request that arrives while that generation is in flight attaches as a subscriber. It immediately receives the tokens buffered so far, then follows the live tail to completion, and triggers zero additional model forward passes.
- A short, optional post-completion window serves requests that arrive just after a generation finishes from the same buffer.
- Requests that are not safe to coalesce (sampling without a fixed seed) are passed straight through and never share another stream.

Coalescing is lossless. Every subscriber receives byte-identical output to what it would have produced on its own, because the key covers the prompt and all generation parameters and coalescing is only applied to deterministic decodes.

The repository ships two implementations of the same algorithm:

- `streamfold/gateway.py`: a deterministic core driven by a virtual clock, used for measurement and tests.
- `streamfold/live.py`: a real thread-safe coalescer where concurrent callers share one in-flight stream through an append-only buffer and a condition variable.

## Why it is interesting

Caching deduplicates across time, after a result exists. Coalescing deduplicates across concurrency, while a result is still being produced. The hard part is the streaming case: a late joiner must not wait for the generation to finish. It replays the backlog instantly and then follows the same live token tail, so it can actually reach its first token sooner than if it had started its own decode. That makes streamfold reduce both compute and latency at once, with a formal guarantee of identical output rather than an approximation.

## Architecture

![streamfold architecture](docs/architecture.svg)

FigJam board: https://www.figma.com/board/p9PdaTSAtSRXXG3PTvwdD1

The diagram shows the request path: clients hit the coalescing gateway, which computes a canonical key and checks whether the decode is deterministic. Non-deterministic requests pass through to the model. Deterministic requests hit the in-flight registry, either originating a generation or attaching to one already running. Originated and passthrough generations pull tokens from the streaming model into a shared append-only buffer, and every subscriber replays the backlog then follows the live tail to receive a byte-identical stream.

```mermaid
graph TD
  A["Request arrives"] --> B{"Deterministic decode?"}
  B -->|"no"| P["Passthrough, charge full decode"]
  B -->|"yes"| C{"Generation in flight for key?"}
  C -->|"yes"| D["Attach as subscriber, charge zero"]
  C -->|"no"| E{"Finished within TTL window?"}
  E -->|"yes"| F["Serve from buffer, charge zero"]
  E -->|"no"| G["Originate generation, charge full decode"]
```

## Results

![Before vs After](docs/before_after.png)

The metric is the number of model forward passes (one prefill step plus one step per generated token) needed to serve a fixed workload, and the mean time to first token across all requests. The workload is a reproducible 3000 request trace with Poisson arrivals at 45 requests per second over 150 distinct prompts whose popularity follows a Zipf distribution, with 10 percent of requests using non-deterministic sampling so they cannot be coalesced. Output lengths are a deterministic function of each prompt.

Baseline runs an independent generation for every request. streamfold routes the identical trace through the coalescing gateway. Numbers are produced by running `examples/demo.py`, not assumed.

| Metric | Baseline | streamfold | Change |
| --- | --- | --- | --- |
| Model forward passes | 400,995 | 184,253 | 54.1 percent fewer |
| Generations run | 3,000 | 1,292 | 1,708 removed |
| Mean time to first token | 80.0 ms | 35.6 ms | 55.5 percent lower |

Of the 2,692 coalescable requests, 1,708 attached to an in-flight stream and contributed zero forward passes. The 308 non-deterministic requests were passed through untouched. The forward-pass reduction comes entirely from reusing in-flight generations, and the time to first token drops because attached subscribers read already-buffered tokens instead of waiting on a fresh prefill. The exact figures move with arrival rate, prompt skew, and output length, all of which are configurable in `streamfold/workload.py`.

The live threaded demo confirms the same behavior with real concurrency: 25 callers released simultaneously against one model produce a single generation and 25 byte-identical token streams.

## How to run it

```bash
git clone https://github.com/joelvarun/streamfold.git
cd streamfold
pip install -r requirements.txt

# run the coalescing simulation and write docs/metrics.json
python examples/demo.py

# render the before and after chart from the measured metrics
python scripts/make_chart.py

# show real threaded coalescing: 25 concurrent callers, one generation
python examples/live_demo.py

# run the test suite (byte-identical output and single-flight guarantees)
pip install pytest
python -m pytest -q
```

## Example outputs

`python examples/demo.py`:

```
streamfold coalescing simulation
====================================================
requests in trace                  : 3000
coalescable (deterministic)        : 2692
baseline forward passes (tokens)   : 400995
streamfold forward passes (tokens) : 184253
forward pass savings               : 54.1 percent
baseline generations               : 3000
streamfold generations             : 1292
redundant generations removed      : 1708
attached to in-flight stream       : 1708
served from post-completion buffer : 0
passthrough (non-deterministic)    : 308
baseline mean TTFT                 : 80.0 ms
streamfold mean TTFT               : 35.6 ms
TTFT reduction                     : 55.5 percent
```

`python examples/live_demo.py`:

```
streamfold live threaded coalescing
======================================
concurrent callers            : 25
model generations actually run: 1
originated streams            : 1
attached to existing stream   : 24
tokens per caller             : 214
all outputs byte-identical    : True

OK: 25 callers served by 1 generation with identical output
```

## Using the gateway in your own code

```python
from streamfold.keys import Request
from streamfold.live import ThreadedCoalescer

# generate(prompt, params) -> iterator of tokens from your model endpoint
coalescer = ThreadedCoalescer(generate=my_streaming_model)

req = Request(prompt="summarize ticket 4821", params={"temperature": 0.0})
for token in coalescer.submit(req):
    emit(token)
```

Concurrent `submit` calls with the same prompt and params share one underlying generation. Calls with sampling and no fixed seed are run independently.

## License

MIT, see [LICENSE](LICENSE).
