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
    """Orbital actions and orbit parameters from the DR4 actions VAC (lookup only).

    The catalog (``GaiaSourceWithRv_actions_Price-Whelan`` on the DR4 mirror)
    covers every DR4 source with an RV. It was computed with gala's Stäckel
    fudge in ``MilkyWayPotential(version="v2")`` and the same Galactocentric
    frame as the app (``bhumi.science.GALCEN_FRAME``; the file attributes
    record both). Format of the combined HDF5 file, one row per source:

    * ``source_id``: DR4 source_id, int64, sorted ascending
    * ``actions`` (N, 3): J_R, J_φ, J_z in kpc km/s. J_φ = L_z, negative for
      prograde orbits (astropy's sign convention)
    * ``r_per``, ``r_apo``, ``z_max``, ``R_guide`` (kpc), ``ecc``
    * ``flags``: 0 = computed; any other value = not computed (NaN values).
      The meanings of the non-zero values are not documented, so they are
      shown as numbers only.
    * also ``freqs``, ``angles``, ``E``, ``L``, ``xyz``, ``vxyz`` (unused)

    The same rows also exist per DR4 ``GaiaSourceWithRv`` file under
    ``region=…/sector_…/``, used by ``scripts/precompute_densities.py``.
    """

    KEY = "source_id"
    UNIT = "kpc km/s"
    # (key, display label markup), in the order of the `actions` columns
    ACTIONS = [
        ("J_R", "J<sub>R</sub>"),
        ("J_phi", "J<sub>φ</sub> = L<sub>z</sub>"),
        ("J_z", "J<sub>z</sub>"),
    ]
    # catalog dataset → key of science.compute_orbit's params (+ rounding)
    ORBIT = [
        ("r_per", "pericenter_kpc", 3),
        ("r_apo", "apocenter_kpc", 3),
        ("ecc", "eccentricity", 4),
        ("z_max", "zmax_kpc", 3),
        ("R_guide", "rguide_kpc", 3),
    ]

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self._file = _LazyH5(self.path) if self.path else None

    @property
    def available(self) -> bool:
        return self._file is not None and self._file.available

    def lookup(self, source_id: int) -> dict[str, Any] | None:
        """Catalog entry for one source, or None if it is not in the catalog.

        Returns a dict with keys:
            'flag': catalog flag (0 = computed)
            'actions': {J_R, J_phi, J_z} (kpc km/s), or None if not computed
            'orbit': {pericenter_kpc, apocenter_kpc, eccentricity, zmax_kpc,
                rguide_kpc}, or None
            'diamond': {x: J_φ/J_tot with prograde positive (−L_z/J_tot),
                y: (J_z − J_R)/J_tot}, J_tot = J_R + |J_φ| + J_z; or None
            'rows': action display rows ({key, label, value, error})
            'unit': action unit
        """
        if not self.available:
            return None
        try:
            f = self._file.get()
            pos = find_in_sorted_dataset(f[self.KEY], source_id)
            if pos is None:
                return None
            flag = int(f["flags"][pos]) if "flags" in f else 0
            out: dict[str, Any] = {
                "flag": flag,
                "actions": None,
                "orbit": None,
                "diamond": None,
                "rows": [],
                "unit": self.UNIT,
            }
            j = np.asarray(f["actions"][pos], dtype=float)
            if flag != 0 or not np.all(np.isfinite(j)):
                return out
            j_r, j_phi, j_z = (float(v) for v in j)
            out["actions"] = {"J_R": j_r, "J_phi": j_phi, "J_z": j_z}
            out["rows"] = [
                {"key": key, "label": label, "value": round(v, 4), "error": None}
                for (key, label), v in zip(self.ACTIONS, (j_r, j_phi, j_z))
            ]
            j_tot = j_r + abs(j_phi) + j_z
            if j_tot > 0:
                out["diamond"] = {
                    "x": round(-j_phi / j_tot, 5),
                    "y": round((j_z - j_r) / j_tot, 5),
                }
            orbit = {
                key: _clean(f[name][pos], nd)
                for name, key, nd in self.ORBIT
                if name in f
            }
            if orbit and all(v is not None for v in orbit.values()):
                out["orbit"] = orbit
            return out
        except Exception as e:
            logger.error("Actions lookup failed for %d: %s", source_id, e)
            return None
