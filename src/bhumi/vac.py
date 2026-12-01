"""Value-added catalogs keyed by Gaia DR3 source_id.

Both catalogs are single HDF5 files with a source_id dataset pre-sorted in
ascending order, so lookups are a binary search with ~28 single-element reads.
They are DR3-keyed; DR4 pages use them through the DR3 cross-match.
"""

from __future__ import annotations

import json
import logging
import threading
from functools import cached_property
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow.parquet as pq

from bhumi.storage.parquet_table import ParquetTable, parse_manifest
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


class _MirrorTable(ParquetTable):
    """A catalog stored file-for-file alongside a DR4 table, without its own
    manifest: the file list comes from the parent table's ``_MD5SUM.txt``.

    ``<parent>/data/region=R/sector_S/<Name>_R_S_K.parquet`` maps to
    ``<root>/<subdir>/region=R/sector_S/<Name>_R_S_K-<subdir>.parquet``.
    """

    def __init__(self, root: Path, subdir: str, parent_dir: Path) -> None:
        super().__init__(root)
        self.name = f"{root.name}/{subdir}"
        self.subdir = subdir
        self.parent_dir = Path(parent_dir)

    @property
    def available(self) -> bool:
        return (self.parent_dir / "_MD5SUM.txt").exists() and (
            self.table_dir / self.subdir
        ).is_dir()

    @cached_property
    def manifest(self) -> dict[str, list[str]]:
        return {
            region: [self.mirror_path(rel) for rel in files]
            for region, files in parse_manifest(self.parent_dir / "_MD5SUM.txt").items()
        }

    def mirror_path(self, parent_rel: str) -> str:
        rel = parent_rel.removeprefix("data/")
        return f"{self.subdir}/" + rel.replace(".parquet", f"-{self.subdir}.parquet")


class ActionsCatalog:
    """Orbital actions and orbit parameters from the DR4 actions VAC (lookup only).

    The catalog (``GaiaSourceWithRv_actions_Price-Whelan`` on the DR4 mirror)
    covers every DR4 source with an RV. It was computed with gala's Stäckel
    fudge in ``MilkyWayPotential(version="v2")`` and the same Galactocentric
    frame as the app (``bhumi.science.GALCEN_FRAME``; the file metadata
    records both). Layout: one parquet file per ``GaiaSourceWithRv`` file,
    same rows (sorted by source_id), no manifest of its own::

        <catalog>/actions/region=R/sector_S/GaiaSourceWithRv_R_S_K-actions.parquet
        <catalog>/actions-err/...-actions-err.parquet  (12 error samples; unused)

    Columns used: ``J_R``, ``J_phi``, ``J_z`` (kpc km/s; J_φ = L_z, negative
    for prograde orbits, astropy's convention), ``r_per``, ``r_apo``,
    ``z_max``, ``R_guide`` (kpc), ``ecc``, and ``flags``: bit flags described
    in the file metadata (``flag_bits``; 0 = success, −1 = not processed).
    """

    SUBDIR = "actions"
    UNIT = "kpc km/s"
    # (key, display label markup)
    ACTIONS = [
        ("J_R", "J<sub>R</sub>"),
        ("J_phi", "J<sub>φ</sub> = L<sub>z</sub>"),
        ("J_z", "J<sub>z</sub>"),
    ]
    # catalog column → key of science.compute_orbit's params (+ rounding)
    ORBIT = [
        ("r_per", "pericenter_kpc", 3),
        ("r_apo", "apocenter_kpc", 3),
        ("ecc", "eccentricity", 4),
        ("z_max", "zmax_kpc", 3),
        ("R_guide", "rguide_kpc", 3),
    ]
    COLUMNS = ["flags"] + [k for k, _ in ACTIONS] + [name for name, *_ in ORBIT]

    def __init__(self, path: Path | None, rv_table_dir: Path | None = None) -> None:
        """``path``: the catalog directory; ``rv_table_dir``: the DR4
        ``GaiaSourceWithRv`` table directory, whose manifest lists the files."""
        self.path = Path(path) if path else None
        self._table = (
            _MirrorTable(self.path, self.SUBDIR, rv_table_dir)
            if self.path and rv_table_dir
            else None
        )

    @property
    def available(self) -> bool:
        return self._table is not None and self._table.available

    @cached_property
    def flag_bits(self) -> dict[int, str]:
        """Flag value/bit → meaning, from the catalog's file metadata."""
        try:
            first = next(f for fs in self._table.manifest.values() for f in fs)
            meta = pq.read_metadata(self._table.table_dir / first).metadata or {}
            return {
                int(k): v for k, v in json.loads(meta.get(b"flag_bits", b"{}")).items()
            }
        except Exception as e:
            logger.warning("Actions catalog flag descriptions unavailable: %s", e)
            return {}

    def describe_flag(self, flag: int) -> str:
        """Plain-text meaning of a flag value, e.g. "failed to integrate the orbit"."""
        bits = self.flag_bits
        if flag in bits:
            return bits[flag]
        if flag > 0:
            parts = [
                bits.get(b, f"bit {b}") for b in sorted(bits) if b > 0 and flag & b
            ]
            if parts:
                return "; ".join(parts)
        return f"flag {flag}"

    def lookup(self, source_id: int) -> dict[str, Any] | None:
        """Catalog entry for one source, or None if it is not in the catalog.

        Returns a dict with keys:
            'flag': catalog flag (0 = success); 'flag_text': its meaning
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
            row = self._table.read_one(source_id, self.COLUMNS)
            if row is None:
                return None
            flag = int(row["flags"]) if row["flags"] is not None else -1
            out: dict[str, Any] = {
                "flag": flag,
                "flag_text": self.describe_flag(flag) if flag else None,
                "actions": None,
                "orbit": None,
                "diamond": None,
                "rows": [],
                "unit": self.UNIT,
            }
            j = np.array([row[k] for k, _ in self.ACTIONS], dtype=float)
            if flag >= 0 and np.all(np.isfinite(j)):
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
                key: _clean(np.nan if row[name] is None else row[name], nd)
                for name, key, nd in self.ORBIT
            }
            if flag >= 0 and all(v is not None for v in orbit.values()):
                out["orbit"] = orbit
            return out
        except Exception as e:
            logger.error("Actions lookup failed for %d: %s", source_id, e)
            return None
