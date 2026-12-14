"""Read-only FastAPI application serving pre-computed TRTM risk snapshots."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from caldera import __version__
from caldera.config import ALLOWED_CORS_ORIGINS

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_json(data_dir: Path, filename: str) -> dict[str, Any]:
    target = data_dir / filename
    if not target.is_file():
        raise HTTPException(status_code=503, detail=f"Snapshot file missing: {filename}")
    loaded: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    return loaded


def create_app(data_dir: Path | None = None) -> FastAPI:
    """Create the strictly read-only FastAPI risk dashboard application."""
    resolved_dir = data_dir
    if resolved_dir is None:
        env_dir = os.environ.get("CALDERA_DATA_DIR")
        resolved_dir = Path(env_dir) if env_dir else _DEFAULT_FIXTURES_DIR

    application = FastAPI(
        title="caldera Risk Monitor",
        version=__version__,
        docs_url=None,
        redoc_url=None,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "public, max-age=60"
        return response

    if _STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        summary = _load_json(resolved_dir, "summary.json")
        return {
            "status": "ok",
            "version": __version__,
            "latest_snapshot_utc": summary.get("latest_snapshot_utc"),
        }

    @application.get("/api/summary")
    def summary() -> dict[str, Any]:
        return _load_json(resolved_dir, "summary.json")

    @application.get("/api/outlyingness")
    def outlyingness(limit: int = Query(default=90, ge=1, le=365)) -> dict[str, Any]:
        payload = _load_json(resolved_dir, "outlyingness.json")
        days = payload.get("days", [])
        return {
            "latest_snapshot_utc": payload.get("latest_snapshot_utc"),
            "window": payload.get("window"),
            "gamma": payload.get("gamma"),
            "retained_count": payload.get("retained_count"),
            "trimmed_count": payload.get("trimmed_count"),
            "limit": limit,
            "days": days[-limit:],
        }

    @application.get("/api/rolling")
    def rolling() -> dict[str, Any]:
        return _load_json(resolved_dir, "rolling.json")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Dashboard static assets not found")
        return FileResponse(index_path)

    return application


app = create_app()
