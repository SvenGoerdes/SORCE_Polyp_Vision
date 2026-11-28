#!/usr/bin/env python3
"""Cross-platform full-stack dev launcher for SORCE Polyp Vision.

Starts:
  1. Local FastAPI sidecar (`uvicorn polyp_vision.api.main:app`) on `127.0.0.1:<free_port>`
  2. Vite React frontend (`frontend/`) on `127.0.0.1:<free_port>` proxying `/api` to FastAPI

Waits until both `/api/health` and Vite return HTTP 200, optionally seeds demo data,
and cleanly terminates BOTH child process groups on SIGINT/SIGTERM with zero orphans.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FRONTEND_DIR = REPO_ROOT / "frontend"

IS_WINDOWS = platform.system().lower() == "windows"


def find_free_port(exclude: set[int] | None = None) -> int:
    """Allocate an available ephemeral TCP port on loopback 127.0.0.1."""
    blocked = exclude or set()
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in blocked:
            return port
    raise RuntimeError("Failed to find an unused loopback TCP port.")


def resolve_python_executable() -> str:
    """Prefer workspace `.venv` Python, falling back to `sys.executable`."""
    candidates = (
        [REPO_ROOT / ".venv" / "Scripts" / "python.exe", REPO_ROOT / ".venv" / "bin" / "python"]
        if IS_WINDOWS
        else [REPO_ROOT / ".venv" / "bin" / "python", REPO_ROOT / ".venv" / "bin" / "python3"]
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def resolve_npm_executable() -> str:
    """Resolve `npm` (`npm.cmd` on Windows) from PATH."""
    names = ("npm.cmd", "npm.exe", "npm") if IS_WINDOWS else ("npm",)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("Could not find `npm` on PATH. Please install Node.js 20+.")


def terminate_process_tree(proc: subprocess.Popen[Any] | None, timeout: float = 5.0) -> None:
    """Terminate a child process and its entire process group cleanly with zero orphans."""
    if proc is None:
        return
    if proc.poll() is not None:
        return

    try:
        if IS_WINDOWS:
            # Gracefully signal process group first, then enforce full tree termination
            try:
                proc.terminate()
                proc.wait(timeout=min(timeout, 2.0))
                return
            except subprocess.TimeoutExpired:
                pass
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        else:
            try:
                pgid = os.getpgid(proc.pid)
            except ProcessLookupError:
                return
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass


def _http_get_ok(url: str, timeout: float = 1.5) -> bool:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_for_service(
    name: str,
    url: str,
    proc: subprocess.Popen[Any],
    timeout: float,
) -> None:
    """Poll `url` until HTTP 200 or raise if the child exits early / times out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"{name} exited prematurely with exit code {rc}")
        if _http_get_ok(url):
            return
        time.sleep(0.2)
    raise TimeoutError(f"Timed out after {timeout:.1f}s waiting for {name} at {url}")


def trigger_demo_seed(api_url: str, *, fast: bool = False, api_token: str | None = None) -> dict[str, Any]:
    """Optionally call `POST /api/demo/seed` once the backend is healthy."""
    suffix = "?fast=true" if fast else ""
    url = f"{api_url}/api/demo/seed{suffix}"
    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["X-Polyp-Token"] = api_token
    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch SORCE Polyp Vision FastAPI + Vite dev stack on free loopback ports."
    )
    parser.add_argument("--api-port", type=int, default=None, help="Explicit FastAPI port (default: ephemeral).")
    parser.add_argument("--vite-port", type=int, default=None, help="Explicit Vite port (default: ephemeral).")
    parser.add_argument("--timeout", type=float, default=45.0, help="Startup readiness timeout in seconds.")
    parser.add_argument("--seed", action="store_true", help="Seed real SORCE demo data via POST /api/demo/seed.")
    parser.add_argument(
        "--seed-fast",
        action="store_true",
        help="Use ?fast=true when --seed is enabled.",
    )
    parser.add_argument(
        "--json-ports",
        action="store_true",
        help="Emit a single JSON line with allocated ports/URLs once both services are ready.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Redirect backend/frontend child stdout/stderr to DEVNULL (handy with --json-ports).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    api_port = args.api_port if args.api_port is not None else find_free_port()
    vite_port = args.vite_port if args.vite_port is not None else find_free_port(exclude={api_port})

    python_exe = resolve_python_executable()
    npm_exe = resolve_npm_executable()

    if not (FRONTEND_DIR / "package.json").is_file():
        print(f"ERROR: frontend/package.json not found under {FRONTEND_DIR}", file=sys.stderr)
        return 1

    # Build child environments
    backend_env = os.environ.copy()
    existing_pypath = backend_env.get("PYTHONPATH", "").strip()
    backend_env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pypath}" if existing_pypath else str(SRC_DIR)
    )
    backend_env["POLYP_REPO_ROOT"] = str(REPO_ROOT)
    backend_env["PYTHONUNBUFFERED"] = "1"
    models_dir = REPO_ROOT / "models"
    if models_dir.is_dir():
        backend_env.setdefault("POLYP_MODELS_DIR", str(models_dir))
        backend_env.setdefault("U2NET_HOME", str(models_dir / "rembg"))
        backend_env.setdefault("HF_HOME", str(models_dir / ".cache" / "huggingface"))

    frontend_env = os.environ.copy()
    frontend_env["API_PORT"] = str(api_port)
    frontend_env["VITE_PORT"] = str(vite_port)

    backend_cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "polyp_vision.api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(api_port),
        "--log-level",
        "warning" if (args.quiet or args.json_ports) else "info",
    ]
    frontend_cmd = [
        npm_exe,
        "run",
        "dev",
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        str(vite_port),
        "--strictPort",
    ]

    popen_kwargs: dict[str, Any] = {}
    if IS_WINDOWS:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    if args.quiet or args.json_ports:
        popen_kwargs["stdout"] = subprocess.DEVNULL
        popen_kwargs["stderr"] = subprocess.DEVNULL

    api_proc: subprocess.Popen[Any] | None = None
    vite_proc: subprocess.Popen[Any] | None = None
    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    api_url = f"http://127.0.0.1:{api_port}"
    health_url = f"{api_url}/api/health"
    vite_url = f"http://127.0.0.1:{vite_port}"

    try:
        api_proc = subprocess.Popen(
            backend_cmd,
            cwd=str(REPO_ROOT),
            env=backend_env,
            **popen_kwargs,
        )
        vite_proc = subprocess.Popen(
            frontend_cmd,
            cwd=str(FRONTEND_DIR),
            env=frontend_env,
            **popen_kwargs,
        )

        wait_for_service("FastAPI backend", health_url, api_proc, timeout=args.timeout)
        wait_for_service("Vite frontend", vite_url, vite_proc, timeout=args.timeout)

        seed_result: dict[str, Any] | None = None
        if args.seed:
            try:
                seed_result = trigger_demo_seed(
                    api_url,
                    fast=args.seed_fast,
                    api_token=backend_env.get("POLYP_API_TOKEN"),
                )
            except urllib.error.HTTPError as exc:
                print(f"WARNING: Demo seed returned HTTP {exc.code}: {exc.reason}", file=sys.stderr)

        if args.json_ports:
            payload: dict[str, Any] = {
                "api_port": api_port,
                "vite_port": vite_port,
                "api_url": api_url,
                "health_url": health_url,
                "vite_url": vite_url,
                "api_pid": api_proc.pid,
                "vite_pid": vite_proc.pid,
            }
            if seed_result is not None:
                payload["seed"] = seed_result
            print(json.dumps(payload), flush=True)
        else:
            print("\n============================================================", flush=True)
            print("  SORCE Polyp Vision — Local Dev Stack Ready", flush=True)
            print(f"  Frontend (Vite):  {vite_url}", flush=True)
            print(f"  Backend  (API):   {api_url}", flush=True)
            print(f"  Health check:     {health_url}", flush=True)
            if seed_result is not None:
                print(
                    f"  Demo seeded:      {seed_result.get('nursery_name')} "
                    f"({seed_result.get('measurements_seeded')} measurements)",
                    flush=True,
                )
            print("  Press Ctrl+C to stop both services cleanly.", flush=True)
            print("============================================================\n", flush=True)

        while not stop_requested:
            api_rc = api_proc.poll()
            vite_rc = vite_proc.poll()
            if api_rc is not None:
                print(f"FastAPI backend stopped unexpectedly (code {api_rc}).", file=sys.stderr)
                return api_rc or 1
            if vite_rc is not None:
                print(f"Vite frontend stopped unexpectedly (code {vite_rc}).", file=sys.stderr)
                return vite_rc or 1
            time.sleep(0.25)

        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        terminate_process_tree(vite_proc)
        terminate_process_tree(api_proc)


if __name__ == "__main__":
    raise SystemExit(main())
