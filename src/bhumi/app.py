"""FastAPI application for Bhumi, a multi-release Gaia source viewer.

Each enabled data release is served under its own root path (``/dr3``,
``/dr4``). ``/`` and legacy un-prefixed URLs (``/?source_id=...``,
``/api/...``) redirect to the default release from the server settings.

Run with::

    uv run uvicorn bhumi.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.web import make_release_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).parent
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_STATIC_DIR = _PACKAGE_DIR / "static"


def create_app(settings: Settings | None = None, releases=None) -> FastAPI:
    """Build the app. ``releases`` may be injected (e.g. fakes in tests)."""
    settings = settings or Settings.from_env()
    releases = releases if releases is not None else build_releases(settings)
    default = settings.default_release
    logger.info("Enabled releases: %s (default: %s)", list(releases), default)

    app = FastAPI(title="Bhumi — Gaia Source Viewer")
    app.state.settings = settings
    app.state.releases = releases

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    for name, release in releases.items():
        app.include_router(
            make_release_router(release, templates, releases),
            prefix=f"/{name}",
            tags=[name],
        )

    # -- redirects to the default release -----------------------------------

    def _with_query(path: str, request: Request) -> str:
        query = urlencode(list(request.query_params.multi_items()))
        return f"{path}?{query}" if query else path

    @app.get("/", include_in_schema=False)
    def root(request: Request) -> RedirectResponse:
        """``/`` and legacy ``/?source_id=...`` links → the default release."""
        return RedirectResponse(_with_query(f"/{default}/", request), status_code=307)

    @app.get("/api/{path:path}", include_in_schema=False)
    def legacy_api(path: str, request: Request) -> RedirectResponse:
        """Legacy un-prefixed API paths → the default release's API."""
        return RedirectResponse(
            _with_query(f"/{default}/api/{path}", request), status_code=307
        )

    return app


app = create_app()
