"""Gaia DR4 bulk-download "regions": HEALPix tiles that partition every table.

All DR4 tables share 1788 top-level partitions (``data/region=<name>/``).
Each region is a single HEALPix (nested) tile at resolution level 2–6, chosen
by local source density. The region name encodes the tile: one character per
level, the first a base-12 digit (hex notation, 0–B) for the level-0 base
pixel, the rest base-4 digits. For example:

    "021"   → tile 9   at level 2   (0*4^2 + 2*4 + 1)
    "0213"  → tile 39  at level 3
    "02130" → tile 156 at level 4

A Gaia source_id encodes its HEALPix level-12 pixel in the high bits, so the
level-8 pixel is ``source_id >> 43``, and the region follows arithmetically.
Within a region, data are split into size-limited sectors and files whose
``source_id`` ranges are sorted and disjoint in (sector, file) name order.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

SOURCE_ID_HP8_SHIFT = 43  # source_id >> 43 = HEALPix level-8 nested pixel
HP_LEVEL = 8
N_BASE_PIXELS = 12


def hp8_from_source_id(source_id: int) -> int:
    return source_id >> SOURCE_ID_HP8_SHIFT


def encode_region(level: int, tile: int) -> str:
    """Region name for HEALPix ``tile`` at resolution ``level``."""
    if not 0 <= tile < N_BASE_PIXELS * 4**level:
        raise ValueError(f"tile {tile} out of range for level {level}")
    base, rest = divmod(tile, 4**level)
    digits = [str((rest >> (2 * i)) & 3) for i in reversed(range(level))]
    return format(base, "X") + "".join(digits)


def decode_region(name: str) -> tuple[int, int]:
    """(level, tile) for a region name."""
    if not name:
        raise ValueError("empty region name")
    base = int(name[0], 16)
    if base >= N_BASE_PIXELS:
        raise ValueError(f"invalid base pixel in region {name!r}")
    tile = base
    for ch in name[1:]:
        if ch not in "0123":
            raise ValueError(f"invalid base-4 digit {ch!r} in region {name!r}")
        tile = tile * 4 + int(ch)
    return len(name) - 1, tile


def region_hp8_range(name: str) -> tuple[int, int]:
    """Inclusive range of HEALPix level-8 pixels covered by a region."""
    level, tile = decode_region(name)
    if level > HP_LEVEL:
        raise ValueError(f"region {name!r} is finer than level {HP_LEVEL}")
    scale = 4 ** (HP_LEVEL - level)
    return tile * scale, (tile + 1) * scale - 1


class RegionSet:
    """Lookup from source_id to region name, for a given set of regions.

    Regions are disjoint HEALPix tiles, so a sorted array of their level-8
    lower bounds supports an O(log N) lookup.
    """

    def __init__(self, names: Iterable[str]) -> None:
        ranges = sorted((*region_hp8_range(n), n) for n in set(names))
        for (_, hi, a), (lo, _, b) in zip(ranges, ranges[1:]):
            if lo <= hi:
                raise ValueError(f"regions {a!r} and {b!r} overlap")
        self._lo = np.array([r[0] for r in ranges], dtype=np.int64)
        self._hi = np.array([r[1] for r in ranges], dtype=np.int64)
        self._names = [r[2] for r in ranges]

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: str) -> bool:
        return name in self._names

    @property
    def names(self) -> list[str]:
        return list(self._names)

    def region_for_hp8(self, hp8: int) -> str | None:
        i = int(np.searchsorted(self._lo, hp8, side="right")) - 1
        if i < 0 or hp8 > self._hi[i]:
            return None
        return self._names[i]

    def region_for_source_id(self, source_id: int) -> str | None:
        if source_id < 0:
            return None
        return self.region_for_hp8(hp8_from_source_id(source_id))
