"""HEALPix-chunked HDF5 files (the Gaia DR3 layout).

Each table lives in a directory of files named ``<Prefix>_NNNNNN-NNNNNN.hdf5``,
where the suffix is an inclusive range of HEALPix level-8 pixels. Every file
stores one 1-D dataset per column.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def healpix_from_source_id(source_id: int) -> int:
    """Return the HEALPix level-8 (nested) pixel encoded in a Gaia source_id."""
    return source_id >> 43


class FileIndex:
    """Index mapping HEALPix level-8 pixel ranges to HDF5 chunk files.

    Built once by listing a single directory (no recursion) and parsing the
    pixel-range suffixes of the filenames. Lookup is O(log N).
    """

    def __init__(self, directory: Path, prefix: str) -> None:
        self.directory = directory
        self.prefix = prefix

        self._ranges: list[tuple[int, int, Path]] = []
        for p in sorted(directory.glob(f"{prefix}_*.hdf5")):
            parts = p.stem.removeprefix(f"{prefix}_").split("-")
            if len(parts) != 2:
                logger.debug("Skipping unparseable file: %s", p.name)
                continue
            try:
                lo, hi = int(parts[0]), int(parts[1])
            except ValueError:
                logger.debug("Skipping non-numeric range file: %s", p.name)
                continue
            self._ranges.append((lo, hi, p))

        self._lo_bounds = np.array([r[0] for r in self._ranges], dtype=np.int64)
        logger.info("Indexed %d files in %s/%s_*", len(self._ranges), directory, prefix)

    def __len__(self) -> int:
        return len(self._ranges)

    @property
    def files(self) -> list[Path]:
        """All indexed files, in pixel order."""
        return [r[2] for r in self._ranges]

    def find_file(self, healpix_pixel: int) -> Path | None:
        """Return the file containing a HEALPix level-8 pixel, or None."""
        idx = int(np.searchsorted(self._lo_bounds, healpix_pixel, side="right")) - 1
        if idx < 0:
            return None
        lo, hi, path = self._ranges[idx]
        return path if lo <= healpix_pixel <= hi else None

    def file_for_source(self, source_id: int) -> Path | None:
        """Return the file that would contain ``source_id``, or None."""
        return self.find_file(healpix_from_source_id(source_id))


def find_row(f: h5py.File, source_id: int) -> int | None:
    """Return the row index of ``source_id`` in an open chunk file, or None.

    Chunk files are not guaranteed to be sorted, so this reads the whole
    ``source_id`` column (a few MB) and does a vectorized comparison.
    """
    matches = np.flatnonzero(f["source_id"][:] == source_id)
    return int(matches[0]) if matches.size else None
