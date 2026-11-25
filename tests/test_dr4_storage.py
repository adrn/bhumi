import numpy as np
import pytest

from bhumi.storage.dr4_regions import (
    RegionSet,
    decode_region,
    encode_region,
    region_hp8_range,
)
from bhumi.storage.parquet_table import ParquetTable, parse_manifest
from conftest import dr4_sid, write_dr4_table


@pytest.mark.parametrize(
    "name, level, tile",
    [
        ("0", 0, 0),
        ("02", 1, 2),
        ("021", 2, 9),  # examples from the DR4 documentation
        ("0213", 3, 39),
        ("02130", 4, 156),
        ("B333", 3, 767),  # last level-3 tile
        ("7020101", 6, 29201),
    ],
)
def test_region_encode_decode(name, level, tile):
    assert decode_region(name) == (level, tile)
    assert encode_region(level, tile) == name


@pytest.mark.parametrize(
    "name, expected",
    [
        # verified against footer statistics of the real DR4 files
        ("000", (0, 4095)),
        ("0010", (4096, 5119)),
        ("7020101", (467216, 467231)),
        ("B333", (785408, 786431)),  # ends at 12 * 4**8 - 1
    ],
)
def test_region_hp8_range(name, expected):
    assert region_hp8_range(name) == expected


@pytest.mark.parametrize("bad", ["", "C00", "0124", "x"])
def test_decode_region_invalid(bad):
    with pytest.raises(ValueError):
        decode_region(bad)


def _full_tiling():
    """A valid tiling: base pixels 1-11 at level 2, base 0 split down to level 6."""
    names = [encode_region(2, t) for t in range(16, 12 * 16)]
    names += ["001", "002", "003", "0001", "0002", "0003", "00001", "00002"]
    names += ["00003", "000001", "000002", "000003", "000000"]
    return names


def test_region_set_lookup():
    regions = RegionSet(_full_tiling())
    assert regions.region_for_hp8(0) == "000000"
    assert regions.region_for_hp8(region_hp8_range("0003")[0]) == "0003"
    assert regions.region_for_hp8(786431) == "B33"
    assert regions.region_for_source_id(dr4_sid(5000, 1)) == "001"
    assert regions.region_for_hp8(786432) is None
    assert regions.region_for_source_id(-1) is None


def test_region_set_gap_and_overlap():
    regions = RegionSet(["000", "002"])  # gap at "001"
    assert regions.region_for_hp8(region_hp8_range("001")[0]) is None
    with pytest.raises(ValueError, match="overlap"):
        RegionSet(["00", "001"])


# -- ParquetTable -------------------------------------------------------------


@pytest.fixture(scope="module")
def epoch_table(tmp_path_factory):
    """Long-format table (3 rows per source) in two regions.

    Region "000": 4 files over 2 sectors, row groups of 4 rows, so some
    sources straddle row-group boundaries. Region "0010": one file.
    """
    table_dir = tmp_path_factory.mktemp("dr4") / "EpochThing"
    files = {"000": [], "0010": []}
    sids = {"000": [], "0010": []}
    for region, hp_lo, n_files in [("000", 0, 4), ("0010", 4096, 1)]:
        for f in range(n_files):
            ids = [dr4_sid(hp_lo + 100 * f + j, j) for j in range(5)]
            sids[region] += ids
            rows = np.repeat(ids, 3)
            files[region].append(
                {
                    "source_id": rows,
                    "obs_time": np.arange(len(rows), dtype=float),
                    "mag": np.full(len(rows), 15.0),
                }
            )
    write_dr4_table(table_dir, files, row_group_size=4)
    return ParquetTable(table_dir), sids


def test_parse_manifest_orders_files(epoch_table):
    table, _ = epoch_table
    m = parse_manifest(table.table_dir / "_MD5SUM.txt")
    assert set(m) == {"000", "0010"}
    assert [p.rsplit("_", 1)[-1] for p in m["000"]] == [
        "001.parquet", "002.parquet", "003.parquet", "004.parquet"
    ]  # fmt: skip
    assert "sector_002" in m["000"][2]


def test_locate_and_read_all_sources(epoch_table):
    table, sids = epoch_table
    for region, ids in sids.items():
        for sid in ids:
            t = table.read(sid, columns=["obs_time"])
            assert t is not None and t.num_rows == 3, sid
            assert set(t.column_names) == {"source_id", "obs_time"}
            assert set(t["source_id"].to_pylist()) == {sid}


def test_read_missing(epoch_table):
    table, sids = epoch_table
    assert table.read(sids["000"][0] + 1) is None  # between sources
    assert table.read(dr4_sid(4090, 0)) is None  # in region, past last file
    assert table.read(dr4_sid(5500, 0)) is None  # region not present
    assert table.locate(-5) is None


def test_read_one_and_neighborhood(epoch_table):
    table, sids = epoch_table
    sid = sids["000"][7]
    row = table.read_one(sid, ["mag"])
    assert row == {"source_id": sid, "mag": 15.0}
    nb, idx = table.read_neighborhood(sid, ["mag"])
    assert nb["source_id"][idx].as_py() == sid
    assert nb.num_rows <= 4  # one row group


def test_footers_cached(epoch_table, monkeypatch):
    table, sids = epoch_table
    table.read(sids["000"][-1])
    import bhumi.storage.parquet_table as mod

    monkeypatch.setattr(mod.pq, "read_metadata", lambda p: pytest.fail("footer reread"))
    table.locate(sids["000"][-1])


def test_read_region_where_and_random(epoch_table):
    table, sids = epoch_table
    t = table.read_region_where("0010", "obs_time", 4.0, columns=["source_id"])
    assert t["source_id"].to_pylist() == [sids["0010"][1]]
    assert table.read_region_where("0010", "obs_time", -1.0) is None
    all_ids = set(sids["000"] + sids["0010"])
    rng = np.random.default_rng(0)
    assert all(table.random_source_id(rng) in all_ids for _ in range(10))
