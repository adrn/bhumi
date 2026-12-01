"""Per-release routes: the source page and the JSON API used by the frontend.

``make_release_router(release, ...)`` returns an APIRouter that the app mounts
at ``/{release.name}``. Handlers are plain ``def`` so FastAPI runs the blocking
I/O and computation in its thread pool instead of on the event loop.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from bhumi import export, narrative, notebook, science
from bhumi.releases.base import (
    CAP_DOWNLOAD,
    CAP_NSS,
    CAP_ACTIONS,
    CAP_NOTEBOOK,
    CAP_RVS,
    CAP_RVS_PARAMS,
    EPOCH_SPECTRA_CAPS,
    CAP_XP,
    TIMESERIES_KINDS,
    Release,
    parse_source_id,
)
from bhumi.resolve import resolve
from bhumi.simbad import get_simbad_names

logger = logging.getLogger(__name__)


def _safe(what: str, source_id: int, fn, *args) -> Any:
    """Call an optional lookup; log and return None on any failure."""
    try:
        return fn(*args)
    except Exception:
        logger.exception("%s lookup failed for %d", what, source_id)
        return None


def apply_catalog_orbit(
    params: dict[str, Any] | None, actions: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Orbit parameters, with the actions catalog's values where it has them.

    The catalog's pericentre, apocentre, eccentricity and z_max replace the
    values from the integrated orbit (the page shows one set), and its
    guiding radius is added; ``source`` says which set it is. Returns a new
    dict (``params`` is not modified).
    """
    if params is None:
        return None
    orbit = (actions or {}).get("orbit")
    if not orbit:
        return {**params, "source": "integrated"}
    return {**params, **orbit, "source": "catalog"}


def release_links(
    current: Release,
    all_releases: dict[str, Release],
    crossmatch: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Links for the release switcher, keyed by release name.

    Each link goes to that release's landing page, except when ``crossmatch``
    names a counterpart in that release, in which case it goes straight to
    the counterpart's source page.
    """
    best = (crossmatch or {}).get("best")
    links: dict[str, dict[str, Any]] = {}
    for name, rel in all_releases.items():
        link = {"label": rel.label, "url": f"/{name}/", "counterpart": False}
        if name != current.name and best and crossmatch.get("release") == name:
            link["url"] = f"/{name}/?source_id={best['source_id']}"
            link["counterpart"] = True
        links[name] = link
    return links


def make_release_router(
    release: Release,
    templates: Jinja2Templates,
    visible_releases: Callable[[], dict[str, Release]],
) -> APIRouter:
    """Build the page + API routes for one release.

    ``visible_releases()`` gives the releases public right now (embargoed
    ones are left out; see ``bhumi.app``). It is called per request, so a
    release appears in links, cross-matches and search when its embargo ends.
    """
    router = APIRouter()

    def base_ctx() -> dict[str, Any]:
        visible = visible_releases()
        return {
            "release": release,
            "releases": visible,
            "url_base": f"/{release.name}",
            "api_base": f"/{release.name}/api",
            "release_links": release_links(release, visible),
        }

    def _get_source_or_404(source_id: int) -> dict[str, Any]:
        source = release.get_source(source_id)
        if source is None:
            raise HTTPException(status_code=404, detail="Source not found")
        return source

    # -- page ---------------------------------------------------------------

    @router.get("", response_class=HTMLResponse, include_in_schema=False)
    @router.get("/", response_class=HTMLResponse)
    def page(
        request: Request,
        source_id: str | None = Query(default=None),
        q: str | None = Query(default=None),
        resolved_from: str | None = Query(default=None, alias="from"),
    ) -> HTMLResponse:
        """Landing page, or a source page.

        ``source_id`` is the canonical, shareable form. ``q`` (the search
        box) may also be a Gaia designation or an object name: it is resolved
        (see ``bhumi.resolve``) and redirected to ``?source_id=…&from=…``.
        A non-numeric ``source_id`` is treated like ``q``.
        """
        ctx = base_ctx()
        visible = ctx["releases"]
        text = q if q is not None else source_id
        if text is None:
            return templates.TemplateResponse(request, "index.html", ctx)

        sid = parse_source_id(text)
        if q is not None or sid is None:
            res = resolve(text, release, visible)
            if not res.ok:
                return templates.TemplateResponse(
                    request,
                    "index.html",
                    {**ctx, "error": res.error, "query": text},
                )
            params = {"source_id": res.source_id}
            if parse_source_id(text) is None:
                params["from"] = res.query
            return RedirectResponse(
                f"/{release.name}/?{urlencode(params)}", status_code=303
            )

        source = release.get_source(sid)
        if source is None:
            return templates.TemplateResponse(
                request,
                "index.html",
                {
                    **ctx,
                    "error": f"Source ID {sid} not found in the {release.label} data.",
                    "requested_id": sid,  # keeps a source-list bar working
                },
            )

        enriched = science.compute_derived_quantities(source)
        vac = _safe("VAC", sid, release.get_vac, sid) or {}
        astro_params = _safe("Astrophysical params", sid, release.get_astro_params, sid)
        rvs_params = (
            _safe("GSP-Spec", sid, release.get_rvs_params, sid)
            if release.has(CAP_RVS_PARAMS)
            else None
        )
        variability = _safe("Variability", sid, release.get_variability, sid)
        nss_orbit = _safe("NSS orbit", sid, release.get_nss_orbit, sid)
        nss = _safe("NSS", sid, release.get_nss, sid) if release.has(CAP_NSS) else None
        crossmatch = _safe("Cross-match", sid, release.get_crossmatch, sid)
        if crossmatch and crossmatch.get("release") not in visible:
            crossmatch = None  # counterpart release is embargoed

        # Orbit computed server-side for the narrative description
        galcen = orbit_params = binding = None
        if enriched.get("has_6d"):
            try:
                galcen = science.compute_galactocentric(enriched)
                orbit_result = science.compute_orbit(enriched)
                if orbit_result is not None:
                    actions = (
                        _safe("Actions", sid, release.get_actions, sid)
                        if release.has(CAP_ACTIONS)
                        else None
                    )
                    orbit_params = apply_catalog_orbit(orbit_result["params"], actions)
                    binding = orbit_result["binding"]
            except Exception:
                logger.exception("Server-side orbit failed for %d", sid)

        stellar = narrative.pick_stellar_params(
            rvs_params,
            vac.get("zhang"),
            vac.get("andrae"),
            _safe("Stellar params", sid, release.get_stellar_params, sid),
        )
        description = narrative.describe_source(
            enriched,
            stellar=stellar,
            galcen=galcen,
            orbit_params=orbit_params,
            binding=binding,
            nss_orbit=nss_orbit,
            variability=variability,
        )

        return templates.TemplateResponse(
            request,
            "source.html",
            {
                **ctx,
                "source": enriched,
                "source_id": sid,
                "andrae": vac.get("andrae"),
                "zhang": vac.get("zhang"),
                "vac_dr3_source_id": vac.get("dr3_source_id"),
                "astro_params": astro_params,
                "rvs_params": rvs_params,
                "variability": variability,
                "nss_orbit": nss_orbit,
                "nss": nss,
                "crossmatch": crossmatch,
                "resolved_from": resolved_from,
                "release_links": release_links(release, visible, crossmatch),
                "narrative": description,
            },
        )

    # -- JSON API -----------------------------------------------------------

    @router.get("/api/resolve")
    def api_resolve(q: str) -> dict:
        """Resolve a source_id, Gaia designation, or object name (see bhumi.resolve)."""
        res = resolve(q, release, visible_releases())
        return {
            "query": res.query,
            "source_id": str(res.source_id) if res.ok else None,
            "error": res.error,
            "steps": res.steps,
        }

    @router.get("/api/simbad/{source_id}")
    def api_simbad(source_id: int) -> dict:
        """SIMBAD alternate names (fetched by the frontend after page load)."""
        fallback = None
        if release.name != "dr3":  # SIMBAD knows DR3 ids, not (yet) DR4 ones
            dr3_id = release.dr3_source_id_for(source_id)
            if dr3_id is not None:
                fallback = ("Gaia DR3", dr3_id)
        return get_simbad_names(release.label, source_id, fallback)

    @router.get("/api/random")
    @router.get("/api/random/{kind}")
    def api_random(kind: str = "any") -> dict:
        """A random source_id; kind is one of the release's ``random_kinds``."""
        if kind not in release.random_kinds:
            raise HTTPException(status_code=404, detail=f"Unknown kind {kind!r}")
        source_id = release.random_source_id(kind)
        if source_id is None:
            raise HTTPException(
                status_code=500, detail="Could not pick a random source"
            )
        return {"source_id": str(source_id)}

    @router.get("/api/source/{source_id}")
    def api_source(source_id: int) -> dict:
        return science.compute_derived_quantities(_get_source_or_404(source_id))

    @router.get("/api/cmd/{source_id}")
    def api_cmd(source_id: int) -> dict:
        result = release.get_cmd_neighbors(source_id)
        if result is None:
            raise HTTPException(status_code=404, detail="CMD data not available")
        return result

    @router.get("/api/rvs/{source_id}")
    def api_rvs(source_id: int) -> dict:
        if not release.has(CAP_RVS):
            raise HTTPException(
                status_code=404, detail="No RVS spectra in this release"
            )
        source = _get_source_or_404(source_id)
        result = release.get_rvs_spectrum(source_id, source)
        if result is None:
            raise HTTPException(status_code=404, detail="No RVS spectrum available")
        return result

    @router.get("/api/xp/{source_id}")
    def api_xp(source_id: int) -> dict:
        if not release.has(CAP_XP):
            raise HTTPException(status_code=404, detail="No XP spectra in this release")
        source = _get_source_or_404(source_id)
        result = release.get_xp_spectrum(source_id, source)
        if result is None:
            raise HTTPException(status_code=404, detail="No XP spectrum available")
        return result

    @router.get("/api/download/{source_id}")
    def api_download(source_id: int) -> Response:
        """All of the source's data as one HDF5 file (built on request)."""
        if not release.has(CAP_DOWNLOAD):
            raise HTTPException(
                status_code=404, detail="No HDF5 download for this release"
            )
        contents = release.export_contents(source_id)
        if contents is None:
            raise HTTPException(status_code=404, detail="Source not found")
        data = export.build_hdf5(*contents)
        filename = f"gaia_{release.name}_{source_id}.h5"
        return Response(
            content=data,
            media_type="application/x-hdf5",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.get("/api/epoch_spectra/{kind}/{source_id}")
    def api_epoch_spectra(kind: str, source_id: int) -> dict:
        """All per-epoch spectra of a kind ("rvs") for the epoch-spectra viewer."""
        cap = EPOCH_SPECTRA_CAPS.get(kind)
        if cap is None or not release.has(cap):
            raise HTTPException(
                status_code=404, detail=f"No {kind!r} epoch spectra in this release"
            )
        result = release.get_epoch_spectra(kind, source_id)
        if result is None:
            raise HTTPException(status_code=404, detail="No epoch spectra available")
        return result

    @router.get("/api/timeseries/{kind}/{source_id}")
    def api_timeseries(kind: str, source_id: int) -> dict:
        if kind not in TIMESERIES_KINDS or not release.has(kind):
            raise HTTPException(
                status_code=404, detail=f"No {kind!r} time series in this release"
            )
        result = release.get_timeseries(kind, source_id)
        if result is None:
            raise HTTPException(status_code=404, detail="No time series available")
        return result

    @router.get("/api/kinematics/{source_id}")
    def api_kinematics(source_id: int) -> dict:
        enriched = science.compute_derived_quantities(_get_source_or_404(source_id))
        galcen = science.compute_galactocentric(enriched)
        if galcen is None:
            raise HTTPException(status_code=404, detail="No 6D phase-space info")
        return galcen

    @router.get("/api/orbit/{source_id}")
    def api_orbit(source_id: int) -> dict:
        enriched = science.compute_derived_quantities(_get_source_or_404(source_id))
        try:
            galcen = science.compute_galactocentric(enriched)
            orbit = science.compute_orbit(enriched)
        except Exception:
            logger.exception("Orbit computation failed for source_id=%d", source_id)
            raise HTTPException(status_code=500, detail="Orbit computation failed")

        if orbit is None or galcen is None:
            raise HTTPException(status_code=404, detail="No 6D phase-space info")
        actions = (
            _safe("Actions", source_id, release.get_actions, source_id)
            if release.has(CAP_ACTIONS)
            else None
        )
        orbit = {**orbit, "params": apply_catalog_orbit(orbit["params"], actions)}
        return {"galactocentric": galcen, "orbit": orbit, "actions": actions}

    @router.get("/api/orbit_uncertainty/{source_id}")
    def api_orbit_uncertainty(source_id: int) -> dict:
        """Orbital-parameter percentiles from Monte Carlo orbits (~2-3 s);
        requested by a button on the page, never at page render."""
        return _orbit_uncertainty(source_id)

    @functools.lru_cache(maxsize=64)  # per router, i.e. per release
    def _orbit_uncertainty(source_id: int) -> dict:
        enriched = science.compute_derived_quantities(_get_source_or_404(source_id))
        result = science.compute_orbit_uncertainty(enriched)
        if result is None:
            raise HTTPException(status_code=404, detail="No 6D phase-space info")
        return result

    @router.get("/api/notebook/{source_id}")
    def api_notebook(source_id: int) -> Response:
        """A downloadable Jupyter notebook for this source."""
        if not release.has(CAP_NOTEBOOK):
            raise HTTPException(status_code=404, detail="No notebook for this release")
        source = _get_source_or_404(source_id)
        enriched = science.compute_derived_quantities(source)
        nb_json = notebook.generate_notebook(
            release,
            source_id,
            enriched,
            has_rvs=bool(source.get("has_rvs")),
            has_xp=bool(source.get("has_xp_continuous")),
            has_6d=bool(enriched.get("has_6d")),
        )
        filename = f"gaia_{release.name}_{source_id}.ipynb"
        return Response(
            content=nb_json,
            media_type="application/x-ipynb+json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return router
