"""Render docs/before_after.png from docs/metrics.json.

Usage:
    python examples/demo.py        # produces docs/metrics.json
    python scripts/make_chart.py   # produces docs/before_after.png

The chart reads measured numbers only; it never hard codes results.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    docs = os.path.join(here, os.pardir, "docs")
    with open(os.path.join(docs, "metrics.json"), encoding="utf-8") as fh:
        m = json.load(fh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    navy = "#1f3a5f"
    teal = "#2a9d8f"

    # Panel 1: model forward passes (the headline metric).
    base_tok = m["baseline_decode_tokens"]
    coal_tok = m["coalesced_decode_tokens"]
    bars = ax1.bar(
        ["Baseline\n(per-request)", "streamfold\n(coalesced)"],
        [base_tok, coal_tok],
        color=[navy, teal],
        width=0.6,
    )
    ax1.set_ylabel("Model forward passes (tokens generated)")
    ax1.set_title("Forward passes on identical workload")
    ax1.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=10)
    ax1.margins(y=0.18)
    saving = m["token_savings_pct"]
    ax1.text(
        0.5,
        0.92,
        f"{saving:.1f} percent fewer forward passes",
        transform=ax1.transAxes,
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=teal,
    )

    # Panel 2: mean time to first token.
    base_ttft = m["baseline_mean_ttft_ms"]
    coal_ttft = m["coalesced_mean_ttft_ms"]
    bars2 = ax2.bar(
        ["Baseline", "streamfold"],
        [base_ttft, coal_ttft],
        color=[navy, teal],
        width=0.6,
    )
    ax2.set_ylabel("Mean time to first token (ms)")
    ax2.set_title("Mean TTFT across all requests")
    ax2.bar_label(bars2, fmt="{:.1f} ms", padding=3, fontsize=10)
    ax2.margins(y=0.18)
    ax2.text(
        0.5,
        0.92,
        f"{m['ttft_reduction_pct']:.1f} percent lower TTFT",
        transform=ax2.transAxes,
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=teal,
    )

    fig.suptitle(
        "streamfold: concurrent request coalescing for LLM streaming gateways",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = os.path.join(docs, "before_after.png")
    fig.savefig(out, dpi=140)
    print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
