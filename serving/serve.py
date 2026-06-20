#!/usr/bin/env python3
"""Top-level launcher: start the gateway in the background.

Usage:
  python serve.py start      # start gateway (returns when /health is OK)
  python serve.py stop       # kill the gateway
  python serve.py status     # show health + backends
  python serve.py logs       # tail the request log
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PID_FILE = HERE / "results" / "gateway.pid"
LOG_FILE = HERE / "results" / "gateway.log"
DEFAULT_PORT = int(os.environ.get("INFERSERV_PORT", "8080"))


def _gateway_cmd() -> list[str]:
    # Use the inferbench venv's python3 (symlink, but its location puts the
    # venv's site-packages on sys.path so llama_cpp is importable).
    py = HERE.parent / "inferbench" / ".venv" / "bin" / "python3"
    if not py.exists():
        py = Path(sys.executable)
    return [
        str(py), "-m", "gateway.app",
        "--host", "127.0.0.1",
        "--port", str(DEFAULT_PORT),
        "--log-path", str(HERE / "results" / "requests.jsonl"),
    ]


def _read_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    try:
        return int(PID_FILE.read_text().strip())
    except (ValueError, OSError):
        return None


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start() -> int:
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    if (pid := _read_pid()) and _is_alive(pid):
        print(f"[serve] gateway already running pid={pid}")
        return 0
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(HERE) + os.pathsep + env.get("PYTHONPATH", "")
    log_fh = open(LOG_FILE, "a")
    print(f"[serve] starting gateway: {' '.join(_gateway_cmd())}")
    proc = subprocess.Popen(_gateway_cmd(), cwd=str(HERE), stdout=log_fh,
                            stderr=subprocess.STDOUT, env=env,
                            preexec_fn=os.setsid)
    PID_FILE.write_text(str(proc.pid))
    # Wait for /health
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{DEFAULT_PORT}/health",
                                        timeout=2) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read())
                    print(f"[serve] gateway ready pid={proc.pid}  backends={body['backends_loaded']}  models={body['models']}")
                    return 0
        except Exception:
            time.sleep(1)
    print("[serve] gateway did not become healthy within 60s", file=sys.stderr)
    return 1


def stop() -> int:
    pid = _read_pid()
    if pid is None:
        print("[serve] no gateway running")
        return 0
    if not _is_alive(pid):
        print(f"[serve] pid {pid} not alive; cleaning up")
        PID_FILE.unlink(missing_ok=True)
        return 0
    print(f"[serve] killing gateway pid={pid}")
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except OSError:
        pass
    for _ in range(20):
        if not _is_alive(pid):
            break
        time.sleep(0.5)
    if _is_alive(pid):
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    PID_FILE.unlink(missing_ok=True)
    print("[serve] stopped")
    return 0


def status() -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{DEFAULT_PORT}/health",
                                    timeout=2) as resp:
            body = json.loads(resp.read())
        print(json.dumps(body, indent=2))
        with urllib.request.urlopen(f"http://127.0.0.1:{DEFAULT_PORT}/admin/backends",
                                    timeout=2) as resp:
            backends = json.loads(resp.read())
        print("\nBackends:")
        for b in backends["backends"]:
            print(f"  {b['backend_id']}: loaded={b['loaded']} load_time={b['load_time_seconds']}s in_flight={b['in_flight']} reqs={b['total_requests']} tokens={b['total_tokens']}")
    except Exception as e:
        print(f"[serve] gateway not reachable: {e}")
        return 1
    return 0


def logs() -> int:
    log = HERE / "results" / "requests.jsonl"
    if not log.exists():
        print(f"[serve] no log at {log}")
        return 1
    # Print last 50 lines
    lines = log.read_text().splitlines()
    for line in lines[-50:]:
        print(line)
    return 0


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    return {"start": start, "stop": stop, "status": status, "logs": logs}.get(cmd, status)()


if __name__ == "__main__":
    raise SystemExit(main())