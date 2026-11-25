"""Lookup in large HDF5 datasets that are pre-sorted by key."""

from __future__ import annotations

import h5py


def find_in_sorted_dataset(ds: h5py.Dataset, value: int) -> int | None:
    """Binary search a sorted 1-D HDF5 dataset, reading one element per step.

    Note: ``np.searchsorted(ds, value)`` would silently convert the whole
    h5py dataset to an in-memory array (~1.5 GB for the VAC source_id
    columns) on every call. This does ~log2(N) ≈ 28 single-element reads.

    Returns:
        Row index of ``value``, or None if it is not present.
    """
    lo, hi = 0, len(ds)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(ds) and int(ds[lo]) == value:
        return lo
    return None
