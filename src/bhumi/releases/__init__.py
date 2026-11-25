"""Gaia data release backends."""

from __future__ import annotations

from bhumi.config import Settings
from bhumi.releases.base import Release
from bhumi.vac import ValueAddedCatalogs


def build_releases(settings: Settings) -> dict[str, Release]:
    """Instantiate the enabled release backends, keyed by URL name."""
    vac = ValueAddedCatalogs(settings.andrae_catalog, settings.zhang_catalog)
    releases: dict[str, Release] = {}
    for name in settings.releases:
        if name == "dr3":
            from bhumi.releases.dr3 import DR3Release

            releases[name] = DR3Release(settings.dr3_root, vac=vac)
        elif name == "dr4":
            from bhumi.releases.dr4 import DR4Release

            releases[name] = DR4Release(settings.dr4_root, vac=vac)
    return releases
