"""FastAPI application for Bhumi, a multi-release Gaia source viewer.

Each enabled data release is served under its own root path (``/dr3``,
``/dr4``). ``/`` and legacy un-prefixed URLs (``/?source_id=...``,
``/api/...``) redirect to the default release from the server settings.

Embargo: a release with a ``public_at`` time (``BHUMI_DR4_PUBLIC_AT``) is
hidden until then — every URL under ``/dr4`` or ``/static/dr4`` is a 404
(checked by middleware, before any route), and other releases' pages leave
it out (release switcher, cross-matches, search). It becomes visible at that
time with no restart: visibility is checked on every request.

Run with::

    uv run uvicorn bhumi.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from bhumi import ACKNOWLEDGEMENT, GAIA_LINKS, science
from bhumi.config import KNOWN_RELEASES, Settings
from bhumi.releases import build_releases
from bhumi.releases.base import Release
from bhumi.simbad import SIMBAD_WEB
from bhumi.web import make_release_router

# Most source_ids a visitor can step through as a list (static/source_list.js)
MAX_LIST_IDS = 1000

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).parent
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_STATIC_DIR = _PACKAGE_DIR / "static"
# Embargo-dependent responses must not be cached past the go-live time
_NO_STORE = {"Cache-Control": "no-store"}


def _warm_up_releases(releases: dict[str, Release]) -> None:
    for name, release in releases.items():
        t0 = time.monotonic()
        try:
            release.warm_up()
            logger.info("Warmed up %s in %.1fs", name, time.monotonic() - t0)
        except Exception:
            logger.exception("Warm-up failed for %s (will retry lazily)", name)


def create_app(
    settings: Settings | None = None,
    releases: dict[str, Release] | None = None,
    warm_up: bool = True,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """Build the app.

    Args:
        settings: Server settings (default: from environment variables).
        releases: Release backends to serve (default: built from settings);
            may be injected, e.g. fakes in tests.
        warm_up: Build each release's indexes in a background thread at
            startup, so the first request doesn't pay the cold-start cost.
            Embargoed releases are warmed up too (internal I/O only).
        clock: Current time, timezone-aware (default: the system clock in
            UTC); injectable for embargo tests.
    """
    settings = settings or Settings.from_env()
    releases = releases if releases is not None else build_releases(settings)
    clock = clock or (lambda: datetime.now(timezone.utc))
    embargo = {
        name: when for name, when in settings.public_at.items() if name in releases
    }
    logger.info(
        "Enabled releases: %s (default: %s)", list(releases), settings.default_release
    )
    for name, when in embargo.items():
        logger.info(
            "%s is embargoed until %s UTC",
            name,
            when.astimezone(timezone.utc).isoformat(),
        )
    _lifted: set[str] = set()

    def is_public(name: str) -> bool:
        when = embargo.get(name)
        if when is None:
            return True
        if clock() < when:
            return False
        if name not in _lifted:
            _lifted.add(name)
            logger.info("Embargo lifted: %s is now public", name)
        return True

    def visible_releases() -> dict[str, Release]:
        """Enabled releases that are public now, in release order."""
        return {n: r for n, r in releases.items() if is_public(n)}

    def default_release() -> str:
        """The configured default if public, else the latest public release."""
        if is_public(settings.default_release):
            return settings.default_release
        public = [n for n in releases if is_public(n)]
        return max(public, key=KNOWN_RELEASES.index) if public else ""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warm_up:
            threading.Thread(
                target=_warm_up_releases, args=(releases,), name="warm-up", daemon=True
            ).start()
        yield

    app = FastAPI(title="Bhumi — Gaia Source Viewer", lifespan=lifespan)
    app.state.settings = settings
    app.state.releases = releases

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    templates.env.globals["acknowledgement"] = ACKNOWLEDGEMENT
    templates.env.globals["gaia_links"] = GAIA_LINKS
    templates.env.globals["simbad_web"] = SIMBAD_WEB
    templates.env.globals["n_kinematics_samples"] = science.N_KINEMATICS_SAMPLES
    templates.env.globals["max_list_ids"] = MAX_LIST_IDS
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.middleware("http")
    async def embargo_gate(request: Request, call_next):
        """404 for any URL with an embargoed release as a path segment.

        Matching any segment (not just the prefix) also covers unnormalized
        paths such as ``/static/x/../dr4/...``, which StaticFiles resolves.
        """
        if embargo:
            segments = {s for s in request.url.path.split("/") if s}
            if any(name in segments and not is_public(name) for name in embargo):
                return PlainTextResponse(
                    "Not Found", status_code=404, headers=_NO_STORE
                )
        return await call_next(request)

    for name, release in releases.items():
        app.include_router(
            make_release_router(release, templates, visible_releases),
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
        return RedirectResponse(
            _with_query(f"/{default_release()}/", request),
            status_code=307,
            headers=_NO_STORE,
        )

    @app.get("/api/{path:path}", include_in_schema=False)
    def legacy_api(path: str, request: Request) -> RedirectResponse:
        """Legacy un-prefixed API paths → the default release's API."""
        return RedirectResponse(
            _with_query(f"/{default_release()}/api/{path}", request),
            status_code=307,
            headers=_NO_STORE,
        )

    return app


app = create_app()
