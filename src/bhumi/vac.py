"""Value-added catalogs keyed by Gaia DR3 source_id.

Both catalogs are single HDF5 files with a source_id dataset pre-sorted in
ascending order, so lookups are a binary search with ~28 single-element reads.
They are DR3-keyed; DR4 pages use them through the DR3 cross-match.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from bhumi.storage.sorted_hdf5 import find_in_sorted_dataset

logger = logging.getLogger(__name__)

# Zhang stellar_params_est/err column indices:
# [0]=teff (1e3 K), [1]=feh, [2]=logg, [3]=extinction, [4]=parallax
_ZHANG_PARAM_NAMES = [
    ("zhang_teff", 0),
    ("zhang_feh", 1),
    ("zhang_logg", 2),
    ("zhang_extinction", 3),
    ("zhang_parallax", 4),
]


def _clean(val: float, ndigits: int = 4) -> float | None:
    val = float(val)
    return None if np.isnan(val) else round(val, ndigits)


class _LazyH5:
    """An HDF5 file opened on first use and kept open for the process lifetime."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: h5py.File | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.path.exists()

    def get(self) -> h5py.File:
        if self._file is None:
            with self._lock:
                if self._file is None:
                    logger.info("Opening catalog: %s", self.path)
                    self._file = h5py.File(self.path, "r")
        return self._file


class ValueAddedCatalogs:
    """Andrae+2023 (XGBoost) and Zhang, Green & Rix 2023 lookups."""

    def __init__(self, andrae_path: Path, zhang_path: Path) -> None:
        self._andrae = _LazyH5(andrae_path)
        self._zhang = _LazyH5(zhang_path)

    def warm_up(self) -> None:
        """Open both catalog files (if present) ahead of the first lookup."""
        for cat in (self._andrae, self._zhang):
            if cat.available:
                cat.get()

    def andrae(self, dr3_source_id: int) -> dict[str, Any] | None:
        """Teff, log g, [M/H] from Andrae+2023, or None if not in the catalog."""
        if not self._andrae.available:
            return None
        try:
            f = self._andrae.get()
            pos = find_in_sorted_dataset(f["source_id"], dr3_source_id)
            if pos is None:
                return None

            result: dict[str, Any] = {
                col: _clean(f[col][pos])
                for col in ("teff_xgboost", "logg_xgboost", "mh_xgboost")
            }
            try:
                result["in_training_sample"] = bool(f["in_training_sample"][pos])
            except (KeyError, ValueError):
                result["in_training_sample"] = None
            return result
        except Exception as e:
            logger.error("Andrae+2023 lookup failed for %d: %s", dr3_source_id, e)
            return None

    def zhang(self, dr3_source_id: int) -> dict[str, Any] | None:
        """Stellar labels and extinction from Zhang+2023, or None."""
        if not self._zhang.available:
            return None
        try:
            f = self._zhang.get()
            pos = find_in_sorted_dataset(f["gdr3_source_id"], dr3_source_id)
            if pos is None:
                return None

            est = f["stellar_params_est"][pos]  # shape (5,)
            err = f["stellar_params_err"][pos]  # shape (5,)

            result: dict[str, Any] = {}
            for name, idx in _ZHANG_PARAM_NAMES:
                val, val_err = float(est[idx]), float(err[idx])
                if name == "zhang_teff":  # stored in units of 1e3 K
                    val *= 1000.0
                    val_err *= 1000.0
                result[name] = _clean(val)
                result[name + "_err"] = _clean(val_err)

            result["quality_flags"] = int(f["quality_flags"][pos])
            for col in ("feh_confidence", "teff_confidence", "logg_confidence"):
                result[col] = _clean(f[col][pos])

            plx = result.get("zhang_parallax")
            result["zhang_distance_kpc"] = (
                round(1.0 / plx, 4) if plx is not None and plx > 0 else None
            )
            return result
        except Exception as e:
            logger.error("Zhang+2023 lookup failed for %d: %s", dr3_source_id, e)
            return None


class ActionsCatalog:
    """Orbital actions from a precomputed value-added catalog (lookup only).

    Planned: a catalog of actions for all DR4 stars with RVs, computed once
    the data are public (see TODO.md). Until it exists the web app shows no
    actions. Expected format (adjust the class constants if it differs):

    * HDF5 file with 1-D datasets of equal length
    * ``source_id``: DR4 source_id, int64, sorted ascending
    * ``J_R``, ``J_phi``, ``J_z``: actions in kpc km/s (J_phi = L_z)
    * optional ``J_R_err``, ``J_phi_err``, ``J_z_err``

    The actions should be computed in the app's Galactocentric frame and
    potential (``bhumi.science.GALCEN_FRAME``, ``MW_POTENTIAL``) so they are
    consistent with the orbits shown on the page.
    """

    KEY = "source_id"
    # (dataset name, display label markup)
    ACTIONS = [
        ("J_R", "J<sub>R</sub>"),
        ("J_phi", "J<sub>φ</sub> = L<sub>z</sub>"),
        ("J_z", "J<sub>z</sub>"),
    ]
    UNIT = "kpc km/s"

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self._file = _LazyH5(self.path) if self.path else None

    @property
    def available(self) -> bool:
        return self._file is not None and self._file.available

    def lookup(self, source_id: int) -> dict[str, Any] | None:
        """Actions for one source as display rows, or None if absent."""
        if not self.available:
            return None
        try:
            f = self._file.get()
            pos = find_in_sorted_dataset(f[self.KEY], source_id)
            if pos is None:
                return None
            rows = []
            for name, label in self.ACTIONS:
                if name not in f:
                    continue
                value = _clean(f[name][pos])
                if value is None:
                    continue
                err = _clean(f[f"{name}_err"][pos]) if f"{name}_err" in f else None
                rows.append({"key": name, "label": label, "value": value, "error": err})
            return {"rows": rows, "unit": self.UNIT} if rows else None
        except Exception as e:
            logger.error("Actions lookup failed for %d: %s", source_id, e)
            return None
