"""The interface every Gaia data release backend implements.

Web routes, templates, the frontend JS and ``science.py`` only ever see the
normalized dictionaries described here, so they never branch on release.

Normalized source record (``get_source``) — keys, None when unavailable:
    source_id, ra, dec, l, b                       (deg)
    parallax, parallax_error, parallax_over_error  (mas)
    pmra, pmra_error, pmdec, pmdec_error           (mas/yr)
    radial_velocity, radial_velocity_error         (km/s)
    parallax_pmra_corr, parallax_pmdec_corr, pmra_pmdec_corr
                                                   (optional; 0 if absent)
    phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
    ruwe
    has_rvs, has_xp_continuous                     (bool availability hints)
Releases may add extra keys; templates must treat unknown keys as optional.
"""

from __future__ import annotations

import functools
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, ClassVar

import numpy as np

from bhumi.vac import ValueAddedCatalogs

# Capability flags. A page section or API endpoint is enabled only when the
# release advertises the matching capability.
CAP_RVS = "rvs"  # mean RVS spectrum
CAP_XP = "xp"  # sampled XP spectrum
CAP_ASTRO_PARAMS = "astro_params"  # Gaia pipeline astrophysical parameters
CAP_RVS_PARAMS = "rvs_params"  # GSP-Spec (RVS) parameters and abundances
CAP_VARI = "vari"  # variability classification
CAP_NSS = "nss"  # non-single-star orbits
CAP_VAC = "vac"  # Andrae / Zhang value-added catalogs
CAP_CROSSMATCH = "crossmatch"  # counterpart in another release
CAP_EPOCH_PHOT = "epoch_phot"  # time series: epoch photometry
CAP_EPOCH_RV = "epoch_rv"  # time series: epoch radial velocities
CAP_EPOCH_ASTROM = "epoch_astrom"  # time series: epoch astrometry
CAP_NOTEBOOK = "notebook"  # downloadable reproduction notebook
CAP_ACTIONS = "actions"  # orbital actions from a value-added catalog
CAP_EPOCH_RVS_SPECTRA = "epoch_rvs_spectra"  # per-transit RVS spectra
CAP_DOWNLOAD = "download_hdf5"  # all source data as one HDF5 file

# Epoch-spectra kinds and the capability each needs ("xp" planned, TODO.md)
EPOCH_SPECTRA_CAPS = {"rvs": CAP_EPOCH_RVS_SPECTRA}

TIMESERIES_KINDS = (CAP_EPOCH_PHOT, CAP_EPOCH_RV, CAP_EPOCH_ASTROM)
# Random-source kinds every release supports; a release may add its own
# (e.g. DR4's "nss") via ``Release.random_kinds``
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


def cached_by_source(maxsize: int = 1024):
    """Per-instance, thread-safe LRU cache for ``method(self, source_id)``.

    A page view calls several lookups that need the same source record or
    cross-match, and the frontend then fetches API endpoints for the same
    source; this avoids re-reading files for each. Callers must not mutate
    the returned value (``get_source`` results are copied by
    ``science.compute_derived_quantities``).
    """

    def decorator(fn):
        attr = f"_cache_{fn.__name__}"

        @functools.wraps(fn)
        def wrapper(self, source_id: int):
            lock, cache = self.__dict__.setdefault(
                attr, (threading.Lock(), OrderedDict())
            )
            with lock:
                if source_id in cache:
                    cache.move_to_end(source_id)
                    return cache[source_id]
            value = fn(self, source_id)
            with lock:
                cache[source_id] = value
                while len(cache) > maxsize:
                    cache.popitem(last=False)
            return value

        return wrapper

    return decorator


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
    release_page_url: ClassVar[str | None] = None  # ESA page for the release
    random_kinds: ClassVar[tuple[str, ...]] = RANDOM_KINDS

    def __init__(self, vac: ValueAddedCatalogs | None = None) -> None:
        self.vac = vac

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    def warm_up(self) -> None:
        """Build indexes / open files ahead of the first request (optional).

        Called once at startup in a background thread; must be safe to run
        concurrently with requests.
        """
        if self.vac is not None and self.has(CAP_VAC):
            self.vac.warm_up()

    # -- required -----------------------------------------------------------

    @abstractmethod
    def get_source(self, source_id: int) -> dict[str, Any] | None:
        """Normalized source record (see module docstring), or None if not found."""

    @abstractmethod
    def get_cmd_neighbors(self, source_id: int) -> dict[str, Any] | None:
        """CMD data: ``bp_rp``, ``abs_g`` lists, ``target_bp_rp``, ``target_abs_g``, ``n_stars``."""

    @abstractmethod
    def random_source_id(self, kind: str = "any") -> int | None:
        """A random source_id; ``kind`` is one of ``self.random_kinds``."""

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

    def get_rvs_params(self, source_id: int) -> dict[str, Any] | None:
        """GSP-Spec parameters and abundances (see ``bhumi.gspspec``), or None."""
        return None

    def get_stellar_params(self, source_id: int) -> dict[str, Any] | None:
        """The Gaia pipeline's own stellar parameters for the page narrative:
        ``teff`` (K), ``logg``, ``mh`` (may be None), ``origin`` (plain text,
        e.g. "Gaia DR3 GSP-Phot"), or None."""
        return None

    def get_variability(self, source_id: int) -> dict[str, Any] | None:
        """``best_class_name``, ``best_class_description``, ``best_class_score``."""
        return None

    def get_nss(self, source_id: int) -> dict[str, Any] | None:
        """All non-single-star information (see ``bhumi.nss``), or None."""
        return None

    def get_nss_orbit(self, source_id: int) -> dict[str, Any] | None:
        """``nss_solution_type``, ``period``, ``eccentricity``, ``semi_amplitude_primary``."""
        return None

    def get_actions(self, source_id: int) -> dict[str, Any] | None:
        """Orbital actions from a precomputed catalog (``vac.ActionsCatalog``)."""
        return None

    def get_crossmatch(self, source_id: int) -> dict[str, Any] | None:
        """Counterpart(s) of this source in another release, or None.

        Returns::

            {
                "release": "dr3",          # the other release's URL name
                "matches": [               # sorted best-first
                    {"source_id": int, "angular_distance_mas": float | None,
                     "magnitude_difference": float | None, "probable_match": bool},
                ],
                "best": <first element of matches, or None>,
            }
        """
        return None

    def export_contents(self, source_id: int):
        """Everything for the HDF5 download, or None if the source is unknown.

        Returns ``(root_attrs, items)`` where ``items`` maps an HDF5 group path
        to a ``bhumi.export.ExportItem`` (a raw ``pyarrow`` table with its
        field descriptions/units, or a dict of derived quantities).
        """
        return None

    def get_epoch_spectra(self, kind: str, source_id: int) -> dict[str, Any] | None:
        """Per-epoch spectra of one kind ("rvs"), or None.

        Returns::

            {
                "kind": "rvs",
                "wavelength": [...],          # nm, common grid
                "frame": "barycentric",       # frame of "flux"
                "epochs": [                   # sorted by time
                    {"transit_id": int, "time": float,   # days since J2010.0
                     "rv": float | None, "rv_error": float | None,  # km/s
                     "contaminated": bool, "combined_ccds": int},
                ],
                "flux": [[...], ...],         # one row per epoch; NaN → None
                "mean_flux": [...] | None,    # rest-frame mean spectrum
            }

        The viewer shifts epochs to the rest frame with their epoch RV
        (λ_rest = λ / (1 + v/c)); residuals are taken against ``mean_flux``.
        """
        return None

    def get_timeseries(self, kind: str, source_id: int) -> dict[str, Any] | None:
        """Time-series data for one of TIMESERIES_KINDS, or None.

        Returns a release-agnostic plot description (see ``app.js``
        ``renderTimeseries``)::

            {
                "kind": "epoch_phot",
                "n_points": int,              # data points (not model samples)
                "panels": [
                    {
                        "title": str, "x_label": str, "y_label": str,
                        "invert_y": bool,
                        "time_axis": bool,    # x is time → can be phase-folded
                        "series": [
                            # data
                            {"name": "G", "x": [...], "y": [...],
                             "y_err": [...] | None, "flagged": [bool] | None},
                            # model curve (e.g. Keplerian RV), drawn as a line
                            {"name": str, "mode": "lines", "period_id": str,
                             "x": [...], "y": [...],
                             "phase_x": [...], "phase_y": [...]},
                        ],
                    },
                ],
                "periods": [                  # for phase-folding (optional)
                    {"id": str, "label": str, "period": float,  # days
                     "t0": float},             # days since J2010.0
                ],
                "note": str,                  # optional; may be the only content
            }
        """
        return None

    def source_id_from(self, release: str, source_id: int) -> int | None:
        """This release's source_id for ``source_id`` in another ``release``.

        Uses the cross-match (probable matches only); None if there is no
        cross-match to that release or no probable counterpart.
        """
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


def format_crossmatch(release: str, matches: list[dict]) -> dict[str, Any] | None:
    """Sort cross-match candidates best-first and wrap in the standard payload."""
    if not matches:
        return None
    matches = sorted(
        matches,
        key=lambda m: (
            not m["probable_match"],
            m["angular_distance_mas"]
            if m["angular_distance_mas"] is not None
            else np.inf,
        ),
    )
    return {"release": release, "matches": matches, "best": matches[0]}
