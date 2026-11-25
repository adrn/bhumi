"""Whole-catalog scans: iterate every file of a release's source table.

Used by offline jobs (e.g. ``scripts/precompute_densities.py``), not by the
web app. Files are listed without walking the tree: the DR3 HEALPix chunk
directory listing, or the DR4 table's ``_MD5SUM.txt`` manifest.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bhumi.config import Settings
from bhumi.storage.hdf5_chunks import FileIndex
from bhumi.storage.parquet_table import ParquetTable

# Logical source tables per release: "all" sources, and those with an RV
_DR4_TABLES = {"all": "GaiaSource", "rv": "GaiaSourceWithRv"}


def list_files(settings: Settings, release: str, subset: str = "all") -> list[Path]:
    """Absolute paths of every file in a release's source table.

    ``subset="rv"`` selects a smaller table of sources with radial velocities
    where the release has one (DR4); otherwise all sources are listed.
    """
    if release == "dr3":
        return FileIndex(settings.dr3_root / "GaiaSource", "GaiaSource").files
    if release == "dr4":
        table = ParquetTable(settings.dr4_root / _DR4_TABLES[subset])
        return [
            table.table_dir / rel for files in table.manifest.values() for rel in files
        ]
    raise ValueError(f"Unknown release {release!r}")


def read_columns(release: str, path: Path, columns: list[str]) -> dict[str, np.ndarray]:
    """Read columns of one file as float/int numpy arrays (nulls → NaN).

    For DR4, ``parallax`` is zero-point corrected (``parallax −
    tentative_parallax_bias``, uncorrected where the bias is null), matching
    the web app.
    """
    if release == "dr3":
        with h5py.File(path, "r") as f:
            return {c: f[c][:] for c in columns}

    want = list(columns)
    if "parallax" in want and "tentative_parallax_bias" not in want:
        want.append("tentative_parallax_bias")
    table = pq.read_table(path, columns=want)
    out = {}
    for c in want:
        col = table[c]
        arr = col.to_numpy(zero_copy_only=False)
        # Integers without nulls stay integers (e.g. source_id); everything
        # else becomes float so nulls are NaN
        if not (pa.types.is_integer(col.type) and col.null_count == 0):
            arr = arr.astype(float)
        out[c] = arr
    if "parallax" in columns:
        out["parallax"] = out["parallax"] - np.nan_to_num(
            out["tentative_parallax_bias"]
        )
        if "tentative_parallax_bias" not in columns:
            del out["tentative_parallax_bias"]
    return out
