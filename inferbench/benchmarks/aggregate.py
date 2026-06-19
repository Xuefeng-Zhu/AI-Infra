"""
inferbench — aggregate all per-model JSON results into a single summary,
then derive the Pareto frontier across (file_size, perplexity, tokens_per_second).

The Pareto frontier is the smallest set of quants where you can't improve one
metric without worsening another. It's the standard way to communicate
quality-vs-cost tradeoffs in AI infra.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def is_dominated(a: dict, b: dict) -> bool:
    """a is dominated by b if b is at least as good on every axis
    AND strictly better on at least one.
    We want SMALLER file_size, SMALLER perplexity, HIGHER tps.

    If perplexity is missing for either row, the frontier is computed on
    the (file_size, tps) axes only — see pareto_frontier() for the gate.
    """
    a_has_ppl = a.get("perplexity") is not None
    b_has_ppl = b.get("perplexity") is not None
    a_has_tps = (a.get("tokens_per_second_avg") or 0) > 0
    b_has_tps = (b.get("tokens_per_second_avg") or 0) > 0
    if not (a_has_tps and b_has_tps):
        return False
    if not (a_has_ppl and b_has_ppl):
        # Compare on size + tps only
        no_worse = (
            b["file_size_mb"] <= a["file_size_mb"]
            and b["tokens_per_second_avg"] >= a["tokens_per_second_avg"]
        )
        strictly_better = (
            b["file_size_mb"] < a["file_size_mb"]
            or b["tokens_per_second_avg"] > a["tokens_per_second_avg"]
        )
        return no_worse and strictly_better
    # Full three-axis comparison
    no_worse = (
        b["file_size_mb"] <= a["file_size_mb"]
        and b["perplexity"] <= a["perplexity"]
        and b["tokens_per_second_avg"] >= a["tokens_per_second_avg"]
    )
    strictly_better = (
        b["file_size_mb"] < a["file_size_mb"]
        or b["perplexity"] < a["perplexity"]
        or b["tokens_per_second_avg"] > a["tokens_per_second_avg"]
    )
    return no_worse and strictly_better


def pareto_frontier(rows: list[dict]) -> list[dict]:
    frontier = []
    for r in rows:
        dominated = any(is_dominated(r, other) for other in rows if other is not r)
        if not dominated:
            frontier.append(r)
    return frontier


def main() -> int:
    results_dir = Path("./results").resolve()
    files = sorted(results_dir.glob("*.json"))
    files = [f for f in files if f.name != "summary.json"]
    rows = [json.loads(f.read_text()) for f in files]
    rows.sort(key=lambda r: r["file_size_mb"])

    frontier = pareto_frontier(rows)

    summary = {
        "n_models": len(rows),
        "models": rows,
        "pareto_frontier": frontier,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote results/summary.json with {len(rows)} models, {len(frontier)} on the Pareto frontier.")

    # ASCII table for terminal output
    if rows:
        cols = ["quant_label", "file_size_mb", "cold_load_seconds", "ttft_p50_seconds",
                "tokens_per_second_avg", "perplexity"]
        widths = {c: max(len(c), max(len(str(r.get(c, ''))) for r in rows)) for c in cols}
        header = "  ".join(c.ljust(widths[c]) for c in cols)
        print(header)
        print("-" * len(header))
        for r in rows:
            line = "  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols)
            print(line)
        print()
        print("Pareto frontier (smaller size, lower ppl, higher tps is better):")
        for r in frontier:
            print(f"  - {r['quant_label']:10s} size={r['file_size_mb']}MB  ppl={r['perplexity']}  tps={r['tokens_per_second_avg']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())