"""Gaia data release backends."""

from __future__ import annotations

from bhumi.config import Settings
from bhumi.releases.base import Release
from bhumi.vac import ActionsCatalog, ValueAddedCatalogs


def build_releases(settings: Settings) -> dict[str, Release]:
    """Instantiate the enabled release backends, keyed by URL name."""
    vac = ValueAddedCatalogs(settings.andrae_catalog, settings.zhang_catalog)
    releases: dict[str, Release] = {}
    dr4 = None
    if "dr4" in settings.releases:
        from bhumi.releases.dr4 import DR4Release

        dr4 = DR4Release(
            settings.dr4_root,
            vac=vac,
            actions=ActionsCatalog(
                settings.dr4_actions_catalog,
                settings.dr4_root / "GaiaSourceWithRv",
            ),
        )
    for name in settings.releases:
        if name == "dr3":
            from bhumi.releases.dr3 import DR3Release

            # Link DR3 pages forward to DR4 when DR4 is also served
            xm = dr4.table("Dr3Neighbourhood") if dr4 is not None else None
            releases[name] = DR3Release(settings.dr3_root, vac=vac, dr4_crossmatch=xm)
        elif name == "dr4":
            releases[name] = dr4
    return releases
