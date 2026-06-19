"""Generate a single-file HTML report from per-scenario JSON results."""
from __future__ import annotations

import html
import json
from pathlib import Path


def _bar_chart(title: str, rows: list[tuple[str, float, str]], max_val: float, suffix: str = "") -> str:
    """Inline SVG bar chart. `rows` is (label, value, suffix) tuples."""
    pad = 60
    w, h = 720, 40 + 50 * len(rows) + 40
    bars = []
    labels = []
    for i, (lbl, val, _) in enumerate(rows):
        cy = pad + i * 50
        bar_w = (val / max_val) * (w - 2 * pad - 160) if max_val > 0 else 0
        bars.append(
            f'<rect x="{pad + 140}" y="{cy}" width="{bar_w:.1f}" height="32" fill="#7aa2f7" fill-opacity="0.6" rx="4"/>'
        )
        labels.append(
            f'<text x="{pad}" y="{cy + 22}" font-size="13" fill="#c0caf5">{html.escape(lbl)}</text>'
        )
        labels.append(
            f'<text x="{pad + 140 + bar_w + 8:.1f}" y="{cy + 22}" font-size="13" fill="#a9b1d6">{val:.2f}{suffix}</text>'
        )
    return f'''<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#1a1b26"/>
  <text x="{pad}" y="28" font-size="14" fill="#c0caf5" font-weight="600">{html.escape(title)}</text>
  {''.join(bars)}
  {''.join(labels)}
</svg>'''


def _scenario_section(scenario_data: dict) -> str:
    name = scenario_data["scenario"]
    rows = ""
    charts = []
    policies = scenario_data["policies"]

    # Throughput chart
    tps_rows = [(p["policy"], p["throughput_tokens_per_sec"], " tok/s") for p in policies]
    max_tps = max((p["throughput_tokens_per_sec"] for p in policies), default=1.0)
    charts.append(_bar_chart(f"{name} — decode throughput", tps_rows, max_tps, " tok/s"))

    # E2E p99 chart
    e2e_rows = [(p["policy"], p["e2e_p99"], " s") for p in policies]
    max_e2e = max((p["e2e_p99"] for p in policies), default=1.0)
    charts.append(_bar_chart(f"{name} — end-to-end latency p99", e2e_rows, max_e2e, " s"))

    # TTFT p99 chart
    ttft_rows = [(p["policy"], p["ttft_p99"], " s") for p in policies]
    max_ttft = max((p["ttft_p99"] for p in policies), default=1.0)
    charts.append(_bar_chart(f"{name} — TTFT p99", ttft_rows, max_ttft, " s"))

    # Table
    header = (
        "<tr><th>Policy</th><th>Throughput (tok/s)</th>"
        "<th>TTFT p50/p99 (s)</th><th>E2E p50/p99 (s)</th>"
        "<th>KV peak / avg (%)</th><th>End time (s)</th></tr>"
    )
    for p in policies:
        rows += (
            f"<tr>"
            f"<td><code>{html.escape(p['policy'])}</code></td>"
            f"<td>{p['throughput_tokens_per_sec']:.1f}</td>"
            f"<td>{p['ttft_p50']:.2f} / {p['ttft_p99']:.2f}</td>"
            f"<td>{p['e2e_p50']:.2f} / {p['e2e_p99']:.2f}</td>"
            f"<td>{p['kv_used_peak_pct']*100:.1f} / {p['kv_used_avg_pct']*100:.1f}</td>"
            f"<td>{p['end_time']:.2f}</td>"
            f"</tr>"
        )

    return f'''
    <div class="panel">
      <h2 style="margin-top:0;font-size:18px;">{html.escape(name)}</h2>
      <div class="charts">
        {charts[0]}
        {charts[1]}
        {charts[2]}
      </div>
      <table>
        <thead>{header}</thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    '''


def main(results_dir: str = "results", output_path: str = "site/index.html") -> int:
    rdir = Path(results_dir)
    if not rdir.exists():
        print(f"!! {rdir} not found")
        return 1
    files = sorted(rdir.glob("*.json"))
    if not files:
        print(f"!! no JSON files in {rdir}")
        return 1

    scenarios = [json.loads(f.read_text()) for f in files]
    sections = "\n".join(_scenario_section(s) for s in scenarios)

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>infersim — discrete-event simulator for LLM inference</title>
  <style>
    :root {{
      --bg: #1a1b26;
      --panel: #24283b;
      --text: #c0caf5;
      --muted: #a9b1d6;
      --accent: #7aa2f7;
      --good: #9ece6a;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; line-height: 1.5; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 32px 24px 80px; }}
    h1 {{ font-size: 28px; margin: 0 0 8px; }}
    .sub {{ color: var(--muted); margin-bottom: 28px; }}
    .panel {{ background: var(--panel); border-radius: 12px; padding: 20px; margin-bottom: 24px; }}
    .charts svg {{ max-width: 100%; height: auto; display: block; margin-bottom: 16px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; margin-top: 12px; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #2f334d; }}
    th {{ color: var(--muted); font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
    code {{ font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; font-size: 13px; color: var(--accent); }}
    .explain {{ font-size: 14px; color: var(--muted); }}
    .explain dt {{ color: var(--text); font-weight: 600; margin-top: 14px; }}
    .explain dd {{ margin-left: 16px; margin-bottom: 8px; }}
  </style>
</head>
<body>
  <main>
    <h1>infersim</h1>
    <div class="sub">Discrete-event simulator for LLM inference serving. Same workload, multiple policies.</div>

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">What this measures</h2>
      <dl class="explain">
        <dt>Throughput (tokens/sec)</dt>
        <dd>How fast the GPU produces output tokens across the whole workload. Continuous batching typically wins by 10-100× over naive batching because it keeps the GPU busy on every decode step instead of waiting for the longest request in a batch to finish.</dd>
        <dt>TTFT (time-to-first-token)</dt>
        <dd>How long a request waits before its first generated token. This is dominated by prefill cost, which scales with prompt length. TTFT p99 is what your users feel as "is this thing alive?"</dd>
        <dt>End-to-end latency</dt>
        <dd>Arrival to last generated token. Continuous batching minimizes median e2e by running short requests to completion first; SJF minimizes mean e2e but can starve the longest request.</dd>
        <dt>KV cache utilization</dt>
        <dd>The paged key-value cache is the scarce resource. Peak utilization tells you how close you came to OOM; average utilization tells you whether you're bottlenecked on memory.</dd>
      </dl>
    </div>

    {sections}

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">How the policies differ</h2>
      <dl class="explain">
        <dt><code>naive</code> — Naive batching</dt>
        <dd>Wait until the batch is full (max_batch_size requests), then run all of them to completion before admitting the next batch. Maximizes GPU utilization per step but leaves the GPU idle during admission gaps and during decode of mixed-length requests.</dd>
        <dt><code>continuous_fcfs</code> — Continuous batching + FCFS</dt>
        <dd>vLLM's approach: every step, decode all prefilled running requests; when one finishes, free its KV and admit the next pending request (oldest first). Always keeps the GPU busy.</dd>
        <dt><code>continuous_sjf</code> — Continuous batching + SJF</dt>
        <dd>Same as above but admits the shortest pending request first. Minimizes mean latency at the cost of potentially starving long requests. Real systems often use FCFS for fairness.</dd>
      </dl>
    </div>

    <p class="sub" style="margin-top:32px;">Generated by <code>infersim/report.py</code>. Run <code>python run.py</code> to regenerate.</p>
  </main>
</body>
</html>"""

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:] if len(sys.argv) > 1 else []))