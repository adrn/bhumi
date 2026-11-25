"""Source lookup in a region-partitioned, source_id-sorted parquet table (DR4).

A table directory looks like::

    <table>/_MD5SUM.txt
    <table>/data/region=<name>/sector_<NNN>/<Table>_<name>_<NNN>_<KKK>.parquet

The ``_MD5SUM.txt`` manifest lists every file, so the tree is never walked.
Within a region, files are sorted and disjoint by ``source_id`` in
(sector, file) order, and each file's row groups carry min/max ``source_id``
statistics. A lookup is therefore:

    source_id → region (arithmetic, see dr4_regions)
              → file   (binary search over the region's files; footers only)
              → row group(s) whose [min, max] contains the source_id
              → projected read + filter

Footer metadata is cached per file, so repeated lookups in the same region
cost only the final row-group read.
"""

from __future__ import annotations

import html
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bhumi.storage.dr4_regions import RegionSet

logger = logging.getLogger(__name__)

_PATH_RE = re.compile(
    r"data/region=(?P<region>[0-9A-Fa-f][0-3]*)/sector_(?P<sector>\d+)/"
    r"[^/]*_(?P<file>\d+)\.parquet$"
)

FOOTER_CACHE_SIZE = 50_000

_FIELD_RE = re.compile(r"<FIELD\b([^>]*)>(.*?)</FIELD>", re.S)
_DESC_RE = re.compile(r"<DESCRIPTION>(.*?)</DESCRIPTION>", re.S)


def _ATTR_RE(name: str) -> re.Pattern:
    return re.compile(rf'\b{name}="([^"]*)"')


@dataclass(frozen=True)
class FileFooter:
    """source_id statistics of one parquet file (from its footer only)."""

    min_sid: int
    max_sid: int
    rg_min: tuple[int, ...]  # per row group
    rg_max: tuple[int, ...]
    num_rows: int

    def row_groups_for(self, source_id: int) -> list[int]:
        return [
            i
            for i, (lo, hi) in enumerate(zip(self.rg_min, self.rg_max))
            if lo <= source_id <= hi
        ]


def parse_manifest(path: Path) -> dict[str, list[str]]:
    """Map region name → parquet paths (relative to the table dir), in source_id order."""
    by_region: dict[str, list[tuple[int, int, str]]] = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or not parts[-1].endswith(".parquet"):
                continue
            rel = parts[-1].removeprefix("./")
            m = _PATH_RE.search(rel)
            if m is None:
                logger.warning("Unrecognized manifest entry: %s", rel)
                continue
            by_region.setdefault(m["region"], []).append(
                (int(m["sector"]), int(m["file"]), rel)
            )
    return {r: [p for *_, p in sorted(files)] for r, files in by_region.items()}


class ParquetTable:
    """One DR4 table: locate and read the rows for a given source_id."""

    def __init__(self, table_dir: Path, key: str = "source_id") -> None:
        self.table_dir = Path(table_dir)
        self.name = self.table_dir.name
        self.key = key
        self._lock = threading.Lock()
        self._footers: OrderedDict[str, FileFooter] = OrderedDict()

    def __repr__(self) -> str:
        return f"ParquetTable({self.table_dir})"

    @property
    def available(self) -> bool:
        return (self.table_dir / "_MD5SUM.txt").exists()

    # -- manifest & regions (built once; cached_property assigns atomically) --

    @cached_property
    def manifest(self) -> dict[str, list[str]]:
        files = parse_manifest(self.table_dir / "_MD5SUM.txt")
        logger.info(
            "%s: %d files in %d regions",
            self.name,
            sum(map(len, files.values())),
            len(files),
        )
        return files

    @cached_property
    def regions(self) -> RegionSet:
        return RegionSet(self.manifest)

    def files_for_region(self, region: str) -> list[str]:
        return self.manifest.get(region, [])

    @cached_property
    def field_info(self) -> dict[str, tuple[str, str | None]]:
        """Column name → (description, unit), from the VOTable metadata that
        VOParquet files embed in their footer (``IVOA.VOTable-Parquet.content``).

        Parsed with a tolerant regex: some DR4 footers are not well-formed XML.
        """
        if not self.available:
            return {}
        first = next((f for files in self.manifest.values() for f in files), None)
        if first is None:
            return {}
        meta = pq.read_metadata(self.table_dir / first).metadata or {}
        xml = meta.get(b"IVOA.VOTable-Parquet.content", b"").decode("utf-8", "replace")
        info = {}
        for attrs, body in _FIELD_RE.findall(xml):
            name = _ATTR_RE("name").search(attrs)
            if name is None:
                continue
            unit = _ATTR_RE("unit").search(attrs)
            desc = _DESC_RE.search(body)
            info[name.group(1)] = (
                " ".join(html.unescape(desc.group(1)).split()) if desc else "",
                html.unescape(unit.group(1)) if unit else None,
            )
        return info

    # -- footers ------------------------------------------------------------

    def footer(self, rel: str) -> FileFooter:
        """source_id statistics of one file, from its footer (cached)."""
        with self._lock:
            ft = self._footers.get(rel)
            if ft is not None:
                self._footers.move_to_end(rel)
                return ft

        md = pq.read_metadata(self.table_dir / rel)
        col = md.schema.to_arrow_schema().get_field_index(self.key)
        if col < 0:
            raise KeyError(f"{self.key!r} not in {rel}")
        rg_min, rg_max = [], []
        for i in range(md.num_row_groups):
            stats = md.row_group(i).column(col).statistics
            if stats is None or not stats.has_min_max:
                raise ValueError(f"No {self.key} statistics in {rel} row group {i}")
            rg_min.append(int(stats.min))
            rg_max.append(int(stats.max))
        ft = FileFooter(
            min(rg_min), max(rg_max), tuple(rg_min), tuple(rg_max), md.num_rows
        )

        with self._lock:
            self._footers[rel] = ft
            while len(self._footers) > FOOTER_CACHE_SIZE:
                self._footers.popitem(last=False)
        return ft

    # -- lookup -------------------------------------------------------------

    def locate(self, source_id: int) -> str | None:
        """Relative path of the file that would contain ``source_id``, or None.

        Binary search over the region's files using footer statistics only.
        """
        region = self.regions.region_for_source_id(source_id)
        if region is None:
            return None
        files = self.files_for_region(region)
        lo, hi = 0, len(files) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            ft = self.footer(files[mid])
            if source_id < ft.min_sid:
                hi = mid - 1
            elif source_id > ft.max_sid:
                lo = mid + 1
            else:
                return files[mid]
        return None

    def read(self, source_id: int, columns: list[str] | None = None) -> pa.Table | None:
        """All rows for ``source_id`` (projected to ``columns``), or None if absent."""
        rel = self.locate(source_id)
        if rel is None:
            return None
        rgs = self.footer(rel).row_groups_for(source_id)
        if not rgs:
            return None
        cols = _with_key(columns, self.key)
        table = pq.ParquetFile(self.table_dir / rel).read_row_groups(rgs, columns=cols)
        table = table.filter(pc.equal(table[self.key], source_id))
        return table if table.num_rows else None

    def read_one(self, source_id: int, columns: list[str] | None = None) -> dict | None:
        """The first row for ``source_id`` as a dict of Python values, or None."""
        table = self.read(source_id, columns)
        if table is None:
            return None
        return {k: v[0] for k, v in table.slice(0, 1).to_pydict().items()}

    def read_neighborhood(
        self, source_id: int, columns: list[str]
    ) -> tuple[pa.Table, int] | None:
        """The whole row group containing ``source_id`` (a patch of nearby sky).

        Returns (table, row index of the source in it), or None.
        """
        rel = self.locate(source_id)
        if rel is None:
            return None
        rgs = self.footer(rel).row_groups_for(source_id)
        if not rgs:
            return None
        cols = _with_key(columns, self.key)
        table = pq.ParquetFile(self.table_dir / rel).read_row_group(
            rgs[0], columns=cols
        )
        idx = np.flatnonzero(table[self.key].to_numpy() == source_id)
        if idx.size == 0:
            return None
        return table, int(idx[0])

    def read_region_where(
        self,
        region: str,
        column: str,
        value: int,
        columns: list[str] | None = None,
    ) -> pa.Table | None:
        """Rows in a region where a non-key ``column == value`` (full region scan).

        Intended for single-file-per-region tables (e.g. reverse cross-match
        lookups); cost grows with the region's size.
        """
        files = self.files_for_region(region)
        if not files:
            return None
        parts = [
            pq.read_table(
                self.table_dir / rel, columns=columns, filters=[(column, "==", value)]
            )
            for rel in files
        ]
        table = pa.concat_tables(parts)
        return table if table.num_rows else None

    def random_source_id(self, rng: np.random.Generator | None = None) -> int | None:
        """A random source_id: random region file, row group, and row."""
        rng = rng or np.random.default_rng()
        if not self.manifest:
            return None
        regions = list(self.manifest)
        files = self.manifest[regions[rng.integers(len(regions))]]
        rel = files[rng.integers(len(files))]
        pf = pq.ParquetFile(self.table_dir / rel)
        rg = int(rng.integers(pf.metadata.num_row_groups))
        ids = pf.read_row_group(rg, columns=[self.key])[self.key]
        return int(ids[int(rng.integers(len(ids)))].as_py())


def _with_key(columns: list[str] | None, key: str) -> list[str] | None:
    if columns is None:
        return None
    return columns if key in columns else [key, *columns]
