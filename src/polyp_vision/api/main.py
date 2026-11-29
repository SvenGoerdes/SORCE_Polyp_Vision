"""FastAPI application factory for SORCE Polyp Vision local sidecar."""

from __future__ import annotations

import hmac
import importlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from polyp_vision.api.config import Settings, set_settings
from polyp_vision.api.db import init_db
from polyp_vision.api.jobs import BatchJobManager
from polyp_vision.api.models import ModelRegistry, get_model_registry
from polyp_vision.api.routes import health, imports

logger = logging.getLogger(__name__)

_OPTIONAL_ROUTE_MODULES: tuple[str, ...] = (
    "polyp_vision.api.routes.nursery",
    "polyp_vision.api.routes.reid",
    "polyp_vision.api.routes.measurements",
    "polyp_vision.api.routes.analytics",
    "polyp_vision.api.routes.exports",
    "polyp_vision.api.routes.demo",
    "polyp_vision.api.routes.voice",
)

_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PATCH", "PUT", "DELETE"})


def _mount_optional_routers(app: FastAPI) -> None:
    """Auto-discover and mount sibling route modules without requiring edits to main.py."""
    for mod_name in _OPTIONAL_ROUTE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                logger.debug("Optional route module %s not present yet; skipping.", mod_name)
                continue
            logger.error("Failed importing optional route module %s due to missing dependency: %s", mod_name, exc)
            raise
        router = getattr(mod, "router", None)
        if router is not None:
            app.include_router(router)
            logger.info("Mounted optional route module: %s", mod_name)


def _mount_static_frontend(app: FastAPI, settings: Settings) -> None:
    """Serve built React/Vite SPA from `frontend/dist` when present (single-container Docker mode)."""
    dist_dir = (settings.resolved_repo_root / "frontend" / "dist").resolve()
    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        if full_path:
            raw = Path(full_path)
            if ".." not in raw.parts:
                candidate = (dist_dir / raw).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)
        return FileResponse(index_html)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure a SORCE Polyp Vision FastAPI instance."""
    active_settings = set_settings(settings)
    active_settings.ensure_dirs()
    init_db(active_settings.db_path)

    registry = get_model_registry(active_settings)
    job_manager = BatchJobManager(active_settings, registry)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_settings.ensure_dirs()
        init_db(active_settings.db_path)
        # Non-blocking background warmup of FastCoralPipeline (auto-skipped during pytest / POLYP_DISABLE_WARMUP=1)
        registry.warmup_async()
        yield
        job_manager.shutdown()

    app = FastAPI(
        title="SORCE Polyp Vision Local Sidecar API",
        version=active_settings.version,
        lifespan=lifespan,
    )
    app.state.settings = active_settings
    app.state.model_registry = registry
    app.state.job_manager = job_manager

    # Loopback + Tauri origins CORS policy
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^tauri://localhost$|^https://tauri\.localhost$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Optional token auth middleware for mutating requests when POLYP_API_TOKEN is set
    @app.middleware("http")
    async def verify_api_token_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        expected_token = app.state.settings.api_token
        if (
            expected_token
            and request.method.upper() in _MUTATING_METHODS
            and request.url.path.startswith("/api/")
        ):
            provided = request.headers.get("X-Polyp-Token") or ""
            if not hmac.compare_digest(provided, expected_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing X-Polyp-Token header."},
                )
        return await call_next(request)

    # Core routers
    app.include_router(health.router)
    app.include_router(imports.router)

    # Dynamic sibling routers (nursery, reid, measurements, analytics, exports, demo)
    _mount_optional_routers(app)

    # Optional built SPA frontend for single-container deployment
    _mount_static_frontend(app, active_settings)

    return app


app = create_app()
