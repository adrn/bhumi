"""The interface every Gaia data release backend implements.

Web routes, templates, the frontend JS and ``science.py`` only ever see the
normalized dictionaries described here, so they never branch on release.

Normalized source record (``get_source``) — keys, None when unavailable:
    source_id, ra, dec, l, b                       (deg)
    parallax, parallax_error, parallax_over_error  (mas)
    pmra, pmra_error, pmdec, pmdec_error           (mas/yr)
    radial_velocity, radial_velocity_error         (km/s)
    phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
    ruwe
    has_rvs, has_xp_continuous                     (bool availability hints)
Releases may add extra keys; templates must treat unknown keys as optional.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from bhumi.vac import ValueAddedCatalogs

# Capability flags. A page section or API endpoint is enabled only when the
# release advertises the matching capability.
CAP_RVS = "rvs"  # mean RVS spectrum
CAP_XP = "xp"  # sampled XP spectrum
CAP_ASTRO_PARAMS = "astro_params"  # Gaia pipeline astrophysical parameters
CAP_VARI = "vari"  # variability classification
CAP_NSS = "nss"  # non-single-star orbits
CAP_VAC = "vac"  # Andrae / Zhang value-added catalogs
CAP_CROSSMATCH = "crossmatch"  # counterpart in another release
CAP_EPOCH_PHOT = "epoch_phot"  # time series: epoch photometry
CAP_EPOCH_RV = "epoch_rv"  # time series: epoch radial velocities
CAP_EPOCH_ASTROM = "epoch_astrom"  # time series: epoch astrometry

TIMESERIES_KINDS = (CAP_EPOCH_PHOT, CAP_EPOCH_RV, CAP_EPOCH_ASTROM)
RANDOM_KINDS = ("any", "spectra", "orbit")


def to_python(val: Any) -> Any:
    """Convert numpy scalars to JSON-friendly Python values (NaN → None)."""
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if np.isnan(f) else f
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return val


def parse_source_id(text: str | int) -> int | None:
    """Parse a user-supplied source_id; None unless it is a valid non-negative int64."""
    try:
        sid = int(str(text).strip())
    except (ValueError, OverflowError):
        return None
    return sid if 0 <= sid <= 2**63 - 1 else None


class Release(ABC):
    """A Gaia data release backend."""

    name: ClassVar[str]  # URL prefix, e.g. "dr3"
    label: ClassVar[str]  # display / SIMBAD name prefix, e.g. "Gaia DR3"
    capabilities: ClassVar[frozenset[str]]

    def __init__(self, vac: ValueAddedCatalogs | None = None) -> None:
        self.vac = vac

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    # -- required -----------------------------------------------------------

    @abstractmethod
    def get_source(self, source_id: int) -> dict[str, Any] | None:
        """Normalized source record (see module docstring), or None if not found."""

    @abstractmethod
    def get_cmd_neighbors(self, source_id: int) -> dict[str, Any] | None:
        """CMD data: ``bp_rp``, ``abs_g`` lists, ``target_bp_rp``, ``target_abs_g``, ``n_stars``."""

    @abstractmethod
    def random_source_id(self, kind: str = "any") -> int | None:
        """A random source_id; ``kind`` is one of RANDOM_KINDS."""

    # -- optional (default: not available) ----------------------------------

    def get_rvs_spectrum(
        self, source_id: int, source: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """``wavelength``, ``flux``, ``flux_error`` lists, or None."""
        return None

    def get_xp_spectrum(
        self, source_id: int, source: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """``wavelength``, ``flux``, ``flux_error`` lists, or None."""
        return None

    def get_astro_params(self, source_id: int) -> dict[str, Any] | None:
        return None

    def get_variability(self, source_id: int) -> dict[str, Any] | None:
        """``best_class_name``, ``best_class_description``, ``best_class_score``."""
        return None

    def get_nss_orbit(self, source_id: int) -> dict[str, Any] | None:
        """``nss_solution_type``, ``period``, ``eccentricity``, ``semi_amplitude_primary``."""
        return None

    def get_crossmatch(self, source_id: int) -> dict[str, Any] | None:
        """Counterpart(s) in another release: {"release": "dr3", "matches": [...]}."""
        return None

    def get_timeseries(self, kind: str, source_id: int) -> dict[str, Any] | None:
        """Time-series data for one of TIMESERIES_KINDS, or None."""
        return None

    def dr3_source_id_for(self, source_id: int) -> int | None:
        """The DR3 source_id used to look up DR3-keyed value-added catalogs."""
        return None

    def get_vac(self, source_id: int) -> dict[str, Any]:
        """Andrae / Zhang parameters, looked up via the DR3 source_id."""
        out: dict[str, Any] = {"andrae": None, "zhang": None, "dr3_source_id": None}
        if self.vac is None or not self.has(CAP_VAC):
            return out
        dr3_id = self.dr3_source_id_for(source_id)
        if dr3_id is None:
            return out
        out["dr3_source_id"] = dr3_id
        out["andrae"] = self.vac.andrae(dr3_id)
        out["zhang"] = self.vac.zhang(dr3_id)
        return out
