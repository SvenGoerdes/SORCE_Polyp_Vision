#!/usr/bin/env python3
"""Build a standalone PyInstaller `--onedir` sidecar binary for SORCE Polyp Vision.

Supports Windows and macOS/Linux desktop bundling for Tauri v2 (`frontend/src-tauri/`).
Use `--dry-run` to validate dependencies, hidden imports, and the exact PyInstaller
command without performing a full bundle build.
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

SIDECAR_NAME = "polyp-vision-sidecar"

# Modules dynamically imported via importlib.import_module() in polyp_vision.api.main
DYNAMIC_ROUTE_MODULES: tuple[str, ...] = (
    "polyp_vision.api.routes.health",
    "polyp_vision.api.routes.imports",
    "polyp_vision.api.routes.nursery",
    "polyp_vision.api.routes.reid",
    "polyp_vision.api.routes.measurements",
    "polyp_vision.api.routes.analytics",
    "polyp_vision.api.routes.exports",
    "polyp_vision.api.routes.demo",
)

CORE_COLLECT_SUBMODULES: tuple[str, ...] = (
    "polyp_vision",
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic_settings",
    "uvicorn",
    "rembg",
    "onnxruntime",
    "chdb",
)

CORE_HIDDEN_IMPORTS: tuple[str, ...] = (
    "polyp_vision.api.main",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "cv2",
    "PIL",
    "scipy",
    "skimage",
    "openpyxl",
    "pyarrow",
    "chdb",
    "onnxruntime",
    "rembg",
    "timm",
    "ultralytics",
    "google.genai",
)

COLLECT_DATA_PACKAGES: tuple[str, ...] = (
    "onnxruntime",
    "rembg",
    "ultralytics",
)

ENTRY_SCRIPT_SOURCE = '''"""PyInstaller entrypoint for SORCE Polyp Vision local FastAPI sidecar."""

from __future__ import annotations

import argparse
import os

import uvicorn

from polyp_vision.api.main import app


def main() -> None:
    parser = argparse.ArgumentParser(description="SORCE Polyp Vision Local API Sidecar")
    parser.add_argument("--host", default=os.environ.get("POLYP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POLYP_PORT", "8000")))
    parser.add_argument("--log-level", default=os.environ.get("POLYP_LOG_LEVEL", "info"))
    args = parser.parse_args()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        access_log=False,
    )


if __name__ == "__main__":
    main()
'''


def _module_available(module_name: str) -> bool:
    """Return True if a top-level or nested module can be resolved in the active env."""
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    top_level = module_name.split(".")[0]
    if importlib.util.find_spec(top_level) is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _discover_present_routes() -> list[str]:
    """Return dynamic route modules currently present in `src/polyp_vision/api/routes/`."""
    present: list[str] = []
    routes_dir = SRC_DIR / "polyp_vision" / "api" / "routes"
    for mod in DYNAMIC_ROUTE_MODULES:
        leaf = mod.rsplit(".", 1)[-1]
        if (routes_dir / f"{leaf}.py").is_file():
            present.append(mod)
    return present


def build_pyinstaller_command(
    *,
    python_exe: str,
    entry_script: Path,
    dist_dir: Path,
    work_dir: Path,
    spec_dir: Path,
    onefile: bool = False,
    console: bool | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Construct the cross-platform PyInstaller invocation and report resolved modules."""
    is_windows = platform.system().lower() == "windows"
    use_console = (not is_windows) if console is None else console

    cmd: list[str] = [
        python_exe,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile" if onefile else "--onedir",
        "--console" if use_console else "--noconsole",
        "--name",
        SIDECAR_NAME,
        "--paths",
        str(SRC_DIR),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(spec_dir),
    ]

    collected_submodules: list[str] = []
    skipped_optional: list[str] = []

    for pkg in CORE_COLLECT_SUBMODULES:
        if _module_available(pkg):
            cmd.extend(["--collect-submodules", pkg])
            collected_submodules.append(pkg)
        else:
            skipped_optional.append(pkg)

    for pkg in COLLECT_DATA_PACKAGES:
        if _module_available(pkg):
            cmd.extend(["--collect-data", pkg])

    hidden_imports: list[str] = []
    for mod in (*_discover_present_routes(), *CORE_HIDDEN_IMPORTS):
        if mod in hidden_imports:
            continue
        if _module_available(mod):
            cmd.extend(["--hidden-import", mod])
            hidden_imports.append(mod)
        else:
            if mod not in skipped_optional:
                skipped_optional.append(mod)

    cmd.append(str(entry_script))

    summary = {
        "collected_submodules": collected_submodules,
        "hidden_imports": hidden_imports,
        "skipped_optional": skipped_optional,
    }
    return cmd, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build standalone PyInstaller --onedir sidecar for SORCE Polyp Vision."
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory for built sidecar bundle (default: ./dist).",
    )
    parser.add_argument(
        "--for-tauri",
        action="store_true",
        help="Output directly into frontend/src-tauri/sidecar for Tauri desktop bundling.",
    )
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Build single-file executable instead of the recommended --onedir bundle.",
    )
    parser.add_argument(
        "--console",
        dest="console",
        action="store_true",
        default=None,
        help="Force console subsystem (useful for Windows debugging).",
    )
    parser.add_argument(
        "--noconsole",
        dest="console",
        action="store_false",
        help="Hide console window (default on Windows).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate environment and print the resolved PyInstaller command without building.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not (SRC_DIR / "polyp_vision" / "api" / "main.py").is_file():
        print(f"ERROR: Expected API entrypoint missing under {SRC_DIR}", file=sys.stderr)
        return 1

    if not _module_available("PyInstaller"):
        print(
            "ERROR: PyInstaller is not installed in this Python environment. "
            "Run `uv sync --python 3.12` first.",
            file=sys.stderr,
        )
        return 1

    dist_dir = (
        (REPO_ROOT / "frontend" / "src-tauri" / "sidecar")
        if args.for_tauri
        else args.dist_dir.resolve()
    )
    build_root = REPO_ROOT / "build"
    work_dir = build_root / "pyinstaller"
    entry_script = build_root / "sidecar_entry.py"

    cmd, summary = build_pyinstaller_command(
        python_exe=sys.executable,
        entry_script=entry_script,
        dist_dir=dist_dir,
        work_dir=work_dir,
        spec_dir=build_root,
        onefile=args.onefile,
        console=args.console,
    )

    binary_suffix = ".exe" if platform.system().lower() == "windows" else ""
    expected_bin = (
        dist_dir / f"{SIDECAR_NAME}{binary_suffix}"
        if args.onefile
        else dist_dir / SIDECAR_NAME / f"{SIDECAR_NAME}{binary_suffix}"
    )

    print(f"Platform:             {platform.system()} ({platform.machine()})")
    print(f"Python:               {sys.executable}")
    print(f"Output target:        {expected_bin}")
    print(f"Collected submodules: {', '.join(summary['collected_submodules'])}")
    print(f"Hidden imports ({len(summary['hidden_imports'])}): {', '.join(summary['hidden_imports'])}")
    if summary["skipped_optional"]:
        print(f"Skipped unavailable:  {', '.join(summary['skipped_optional'])}")

    if args.dry_run:
        print("\n[dry-run] PyInstaller command:")
        print(" ", subprocess.list2cmdline(cmd))
        print("[dry-run] Validation passed — no files written.")
        return 0

    build_root.mkdir(parents=True, exist_ok=True)
    entry_script.write_text(ENTRY_SCRIPT_SOURCE, encoding="utf-8")

    if dist_dir.exists() and (dist_dir / SIDECAR_NAME).is_dir():
        shutil.rmtree(dist_dir / SIDECAR_NAME)

    print("\nRunning PyInstaller build...")
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if result.returncode != 0:
        print(f"ERROR: PyInstaller exited with code {result.returncode}", file=sys.stderr)
        return result.returncode

    if not expected_bin.is_file():
        print(f"ERROR: Expected sidecar binary not found at {expected_bin}", file=sys.stderr)
        return 1

    print(f"\nSidecar built successfully: {expected_bin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
