#!/usr/bin/env bash
# End-to-end demo: bring up the gateway, run a load test, run the autoscaler,
# render the dashboard. Requires the inferbench venv (for llama-cpp-python).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

# Activate inferbench venv for its llama-cpp-python wheel
source ../inferbench/.venv/bin/activate
export PYTHONPATH="$HERE:${PYTHONPATH:-}"

# Some distros only ship `python3`; the venv makes `python` available, but
# be defensive in case it doesn't.
PY=${PYTHON:-python3}
command -v python >/dev/null || alias python=python3 || true
PY=$(command -v python3 || command -v python)
echo "[demo] using $PY"

echo "==> 1/4  bring up the gateway"
$PY serve.py start

echo "==> 2/4  show health"
$PY serve.py status

echo "==> 3/4  run load test (30s, 4 users)"
$PY -m loadtest.runner --users 4 --rate 1.0 --duration 30 --out results/loadtest.json

echo "==> 4/4  run autoscaler (60s, polling every 2s)"
$PY -m autoscaler.watcher --interval 2 --duration 60 --out results/autoscale.jsonl

echo "==> rendering dashboard"
$PY site/dashboard.py

echo
echo "Done. Open site/index.html"
echo "(leave the gateway running with 'python serve.py stop')"