#!/usr/bin/env python3
"""Top-level CLI: run all scenarios × all policies, write results + report."""
import json
import sys
from pathlib import Path

# Make sibling `infersim` package importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from infersim.run_policies import run_policies
from infersim.scenarios import ALL_SCENARIOS


def main() -> int:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    for scenario_fn in ALL_SCENARIOS:
        sc = scenario_fn()
        print(f"[infersim] scenario={sc['name']}  n={len(sc['requests'])}")
        data = run_policies(sc["name"], sc["requests"], sc["gpu"], seed=42)
        out = results_dir / f"{sc['name']}.json"
        out.write_text(json.dumps(data, indent=2))
        for p in data["policies"]:
            print(
                f"  {p['policy']:18s} "
                f"done={p['n_done']:3d}/{p['n_requests']}  "
                f"tps={p['throughput_tokens_per_sec']:7.1f}  "
                f"ttft_p50/p99={p['ttft_p50']:6.2f}/{p['ttft_p99']:7.2f}s  "
                f"e2e_p50/p99={p['e2e_p50']:6.2f}/{p['e2e_p99']:7.2f}s"
            )

    # Render report
    from infersim.report import main as report_main
    rc = report_main("results", "site/index.html")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())