"""
inferbench — generate a static HTML report from results/summary.json.
Single-file, no external assets. Writes site/index.html.
"""
from __future__ import annotations

import json
import html
from pathlib import Path


def render_model_row(r: dict, is_pareto: bool) -> str:
    star = " ★" if is_pareto else ""
    return f"""
    <tr class="{'pareto' if is_pareto else ''}">
      <td><code>{html.escape(r['quant_label'])}{star}</code></td>
      <td>{r['file_size_mb']:.1f} MB</td>
      <td>{r['cold_load_seconds']:.2f} s</td>
      <td>{r['warm_load_seconds']:.2f} s</td>
      <td>{r['ttft_p50_seconds']:.2f} s</td>
      <td>{r['tokens_per_second_avg']:.1f}</td>
      <td>{r['perplexity'] if r['perplexity'] is not None else '—'}</td>
      <td><small>{r['n_threads']}t, {r['n_ctx']} ctx, GPU×{r['n_gpu_layers']}</small></td>
    </tr>"""


def render_pareto_chart(rows: list[dict]) -> str:
    """Inline SVG scatter: x = file_size_mb, y = perplexity, r = tokens_per_second.

    If perplexity is missing for all rows (e.g. --skip-perplexity), render a
    bar chart of tokens_per_second vs file_size_mb instead so the page still
    has something to look at.
    """
    rows_with_ppl = [r for r in rows if r.get("perplexity") is not None]
    rows_with_tps = [r for r in rows if (r.get("tokens_per_second_avg") or 0) > 0]

    if not rows_with_ppl:
        # Bar chart fallback: tokens/sec on y-axis, file size on x-axis
        if not rows_with_tps:
            return "<p>No data.</p>"
        return _render_tps_bars(rows_with_tps)
    return _render_ppl_scatter(rows_with_ppl)
def _render_ppl_scatter(rows: list[dict]) -> str:
    pad = 60
    w, h = 720, 420
    xs = [r["file_size_mb"] for r in rows if r.get("perplexity")]
    ys = [r["perplexity"] for r in rows if r.get("perplexity")]
    ts = [r["tokens_per_second_avg"] for r in rows if r.get("perplexity")]
    if not xs:
        return "<p>No perplexity data.</p>"
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_range = (x_max - x_min) or 1.0
    y_range = (y_max - y_min) or 1.0
    t_min, t_max = (min(ts), max(ts)) if ts else (0.0, 1.0)
    t_range = (t_max - t_min) or 1.0

    def x_to_px(x):
        return pad + (x - x_min) / x_range * (w - 2 * pad)
    def y_to_px(y):
        # lower perplexity is better; invert so "better" is up
        return pad + (y_max - y) / y_range * (h - 2 * pad)

    dots = []
    labels = []
    for r in rows:
        if not r.get("perplexity"):
            continue
        cx = x_to_px(r["file_size_mb"])
        cy = y_to_px(r["perplexity"])
        t = r["tokens_per_second_avg"]
        radius = 8 + (t - t_min) / t_range * 22  # bigger = faster
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="#7aa2f7" fill-opacity="0.55" stroke="#7aa2f7" stroke-width="1.5"/>'
        )
        labels.append(
            f'<text x="{cx + radius + 4:.1f}" y="{cy + 4:.1f}" font-size="12" fill="#c0caf5">{html.escape(r["quant_label"])}</text>'
        )

    # Axes
    axis_lines = [
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#565f89"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="#565f89"/>',
    ]
    x_ticks = []
    for v in [x_min, (x_min + x_max) / 2, x_max]:
        cx = x_to_px(v)
        x_ticks.append(f'<text x="{cx:.1f}" y="{h - pad + 18:.1f}" font-size="11" fill="#a9b1d6" text-anchor="middle">{v:.0f} MB</text>')
        x_ticks.append(f'<line x1="{cx:.1f}" y1="{h - pad}" x2="{cx:.1f}" y2="{h - pad + 4}" stroke="#565f89"/>')
    y_ticks = []
    for v in [y_min, (y_min + y_max) / 2, y_max]:
        cy = y_to_px(v)
        y_ticks.append(f'<text x="{pad - 8:.1f}" y="{cy + 4:.1f}" font-size="11" fill="#a9b1d6" text-anchor="end">{v:.2f}</text>')
        y_ticks.append(f'<line x1="{pad - 4}" y1="{cy:.1f}" x2="{pad}" y2="{cy:.1f}" stroke="#565f89"/>')

    legend = f'''
    <g transform="translate({w - 180}, {pad})">
      <text x="0" y="0" font-size="11" fill="#a9b1d6">Marker size = tokens/sec</text>
      <circle cx="20" cy="22" r="8" fill="#7aa2f7" fill-opacity="0.55"/>
      <text x="36" y="26" font-size="11" fill="#c0caf5">slow</text>
      <circle cx="80" cy="22" r="20" fill="#7aa2f7" fill-opacity="0.55"/>
      <text x="108" y="26" font-size="11" fill="#c0caf5">fast</text>
    </g>'''

    return f'''<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Quantization tradeoff scatter">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#1a1b26"/>
  <text x="{pad}" y="28" font-size="14" fill="#c0caf5" font-weight="600">File size vs perplexity (bigger = faster decode)</text>
  <text x="{pad}" y="{h - 14}" font-size="11" fill="#a9b1d6">file size (MB)  →</text>
  <text x="14" y="{pad + 4}" font-size="11" fill="#a9b1d6" transform="rotate(-90 14 {pad + 4})">perplexity (lower is better)  →</text>
  {''.join(axis_lines)}
  {''.join(x_ticks)}
  {''.join(y_ticks)}
  {''.join(dots)}
  {''.join(labels)}
  {legend}
</svg>'''


def _render_tps_bars(rows: list[dict]) -> str:
    """Fallback when perplexity is unavailable: bars of tokens/sec per quant.

    Also adds a small line plot of cold-load time vs file size so we surface
    the two remaining infrastructure axes.
    """
    pad = 60
    w, h = 720, 320
    rows = sorted(rows, key=lambda r: r["file_size_mb"])
    tps_max = max((r["tokens_per_second_avg"] for r in rows), default=1.0)
    bar_h = 28
    gap = 16
    n = len(rows)

    bars = []
    labels = []
    for i, r in enumerate(rows):
        cy = pad + i * (bar_h + gap)
        bar_w = (r["tokens_per_second_avg"] / tps_max) * (w - 2 * pad - 120)
        bars.append(
            f'<rect x="{pad + 120}" y="{cy}" width="{bar_w:.1f}" height="{bar_h}" fill="#7aa2f7" fill-opacity="0.6" rx="4"/>'
        )
        labels.append(
            f'<text x="{pad}" y="{cy + bar_h * 0.7}" font-size="13" fill="#c0caf5">{html.escape(r["quant_label"])}</text>'
        )
        labels.append(
            f'<text x="{pad + 120 + bar_w + 8:.1f}" y="{cy + bar_h * 0.7}" font-size="13" fill="#a9b1d6">{r["tokens_per_second_avg"]:.1f} tok/s ({r["file_size_mb"]:.0f} MB)</text>'
        )

    return f'''<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Decode throughput per quant">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#1a1b26"/>
  <text x="{pad}" y="28" font-size="14" fill="#c0caf5" font-weight="600">Decode throughput by quant (perplexity was skipped this run)</text>
  <text x="{pad}" y="{h - 14}" font-size="11" fill="#a9b1d6">→ tokens / second</text>
  {''.join(bars)}
  {''.join(labels)}
</svg>'''


def main() -> int:
    summary_path = Path("./results/summary.json").resolve()
    if not summary_path.exists():
        print(f"!! {summary_path} not found. Run benchmarks first.")
        return 1
    summary = json.loads(summary_path.read_text())
    rows = summary["models"]
    frontier_ids = {r["filename"] for r in summary["pareto_frontier"]}
    any_ppl = any(r.get("perplexity") is not None for r in rows)

    table_rows = "\n".join(render_model_row(r, r["filename"] in frontier_ids) for r in rows)
    chart = render_pareto_chart(rows)

    # Read metadata from first row
    meta = rows[0] if rows else {}
    repo = meta.get("repo", "")
    threads = meta.get("n_threads", "")
    ctx = meta.get("n_ctx", "")

    ppl_note = "" if any_ppl else '''
      <div class="ppl-note">
        <strong>Perplexity was not measured this run</strong> (the upstream
        <code>llama-cpp-python 0.3.30</code> library has a regression where
        <code>Llama.eval_logits</code> returns zeros after <code>eval()</code>;
        the low-level <code>llama_decode</code> path is also broken). The
        Pareto frontier above is therefore computed on size + tokens/sec only.
        Re-run with <code>INFERBENCH_ENABLE_PPL=1</code> once the library is
        fixed to add the quality axis.
      </div>'''

    body = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>inferbench — GGUF quantization tradeoffs</title>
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
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #2f334d; }}
    th {{ color: var(--muted); font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
    tr.pareto {{ background: rgba(158, 206, 106, 0.06); }}
    tr.pareto code {{ color: var(--good); font-weight: 600; }}
    code {{ font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; font-size: 13px; color: var(--accent); }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }}
    .chip {{ background: var(--panel); padding: 6px 12px; border-radius: 999px; font-size: 13px; color: var(--muted); }}
    .chip strong {{ color: var(--text); margin-left: 6px; }}
    svg {{ max-width: 100%; height: auto; display: block; }}
    .legend {{ font-size: 13px; color: var(--muted); margin-top: 12px; }}
    .ppl-note {{ background: rgba(247, 190, 110, 0.08); border-left: 3px solid #f7be6e; padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 13px; color: var(--muted); }}
    .ppl-note strong {{ color: #f7be6e; display: block; margin-bottom: 6px; }}
    .ppl-note code {{ background: rgba(255,255,255,0.06); padding: 1px 5px; border-radius: 3px; font-size: 12px; }}
    .explain {{ font-size: 14px; color: var(--muted); }}
    .explain dt {{ color: var(--text); font-weight: 600; margin-top: 14px; }}
    .explain dd {{ margin-left: 16px; }}
  </style>
</head>
<body>
  <main>
    <h1>inferbench</h1>
    <div class="sub">GGUF quantization tradeoffs on CPU. Same model, same prompts, same machine — only the weights differ.</div>

    <div class="meta">
      <div class="chip">repo<strong>{html.escape(repo)}</strong></div>
      <div class="chip">threads<strong>{threads}</strong></div>
      <div class="chip">ctx<strong>{ctx}</strong></div>
      <div class="chip">backing<strong>llama.cpp via llama-cpp-python</strong></div>
      <div class="chip">models<strong>{summary['n_models']}</strong></div>
      <div class="chip">pareto points<strong>{len(summary['pareto_frontier'])}</strong></div>
    </div>

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">Tradeoff frontier</h2>
      {ppl_note}
      {chart}
      <p class="legend">★ marks the Pareto frontier — quants that are not dominated on any measured axis (size, perplexity, decode throughput).</p>
    </div>

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">Raw measurements</h2>
      <table>
        <thead>
          <tr>
            <th>Quant</th><th>File size</th><th>Cold load</th><th>Warm load</th>
            <th>TTFT p50</th><th>Tokens/sec</th><th>Perplexity</th><th>Config</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </div>

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">What the numbers mean</h2>
      <dl class="explain">
        <dt>File size</dt>
        <dd>How many MB the GGUF occupies on disk. Lower = cheaper to store and distribute; smaller weights also mean faster cold loads.</dd>
        <dt>Cold load</dt>
        <dd>Time to mmap the weights into a fresh process. In production, this is the cost paid every time an autoscaler spins up a new replica.</dd>
        <dt>TTFT p50</dt>
        <dd>Time to first token, median across the prompt set. TTFT is dominated by <em>prefill</em> — running the prompt through the model once. Compute-bound and scales with prompt length × hidden size.</dd>
        <dt>Tokens/sec</dt>
        <dd>Decode throughput. Generating one token at a time is <em>memory-bandwidth bound</em>: the bottleneck is reading weights from memory, not doing math. Smaller quants shrink the weights, so each token costs less bandwidth, so you decode faster.</dd>
        <dt>Perplexity</dt>
        <dd>exp(mean cross-entropy loss) on a held-out text. Lower = the model assigns higher probability to the actual next tokens, i.e. less surprised. This is the quality axis. A Q4 quant is "worth it" if its perplexity stays close to the FP16 baseline.</dd>
      </dl>
    </div>

    <div class="panel">
      <h2 style="margin-top:0;font-size:16px;">Why this matters in production</h2>
      <p class="explain">
        Every byte and every millisecond compounds. A 30% smaller model across 1000 replicas means 30% less GPU memory (or fewer replicas on the same fleet) and a measurable reduction in cold-start latency for autoscaling. But a quantization that loses 2 perplexity points can quietly degrade user experience. The Pareto frontier is how you decide which quants are safe to ship.
      </p>
    </div>

    <p class="sub" style="margin-top:32px;">Generated by <code>benchmarks/site.py</code> from <code>results/summary.json</code>.</p>
  </main>
</body>
</html>"""

    site_path = Path("./site/index.html").resolve()
    site_path.parent.mkdir(parents=True, exist_ok=True)
    site_path.write_text(body)
    print(f"Wrote {site_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())