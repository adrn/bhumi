from pathlib import Path

import h5py
import numpy as np
import pytest

from bhumi.config import Settings
from bhumi.releases.base import parse_source_id
from bhumi.storage.hdf5_chunks import FileIndex, healpix_from_source_id
from bhumi.storage.sorted_hdf5 import find_in_sorted_dataset


def test_settings_defaults_and_env():
    s = Settings.from_env({})
    assert s.releases == ("dr3", "dr4") and s.default_release == "dr4"

    s = Settings.from_env({"BHUMI_RELEASES": "dr3"})
    assert s.releases == ("dr3",) and s.default_release == "dr3"

    s = Settings.from_env({"BHUMI_RELEASES": "dr3, DR4"})
    assert s.releases == ("dr3", "dr4")
    assert s.default_release == "dr4"  # latest enabled by default

    s = Settings.from_env({"BHUMI_RELEASES": "dr3,dr4", "BHUMI_DEFAULT_RELEASE": "dr3"})
    assert s.default_release == "dr3"

    s = Settings.from_env({"BHUMI_GAIA_DATA_ROOT": "/x"})  # legacy alias
    assert s.dr3_root == Path("/x")


@pytest.mark.parametrize(
    "env",
    [
        {"BHUMI_RELEASES": "dr5"},
        {"BHUMI_RELEASES": "dr3", "BHUMI_DEFAULT_RELEASE": "dr4"},
        {"BHUMI_RELEASES": " , "},
    ],
)
def test_settings_invalid(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("123", 123),
        (" 42 ", 42),
        ("-1", None),
        ("abc", None),
        (str(2**63), None),
        ("", None),
    ],
)
def test_parse_source_id(text, expected):
    assert parse_source_id(text) == expected


def test_file_index(dr3_root, dr3_ids):
    idx = FileIndex(dr3_root / "GaiaSource", "GaiaSource")
    assert len(idx) == 2
    assert idx.find_file(0).name == "GaiaSource_000000-000099.hdf5"
    assert idx.find_file(99).name == "GaiaSource_000000-000099.hdf5"
    assert idx.find_file(100).name == "GaiaSource_000100-000199.hdf5"
    assert idx.find_file(200) is None
    assert idx.find_file(-1) is None
    sid = int(dr3_ids[-1])
    assert idx.file_for_source(sid) == idx.find_file(healpix_from_source_id(sid))


def test_find_in_sorted_dataset(tmp_path):
    vals = np.array([3, 5, 5, 9, 100], dtype=np.int64)
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f["x"] = vals
        ds = f["x"]
        assert find_in_sorted_dataset(ds, 3) == 0
        assert find_in_sorted_dataset(ds, 5) == 1  # first occurrence
        assert find_in_sorted_dataset(ds, 100) == 4
        for missing in (0, 4, 10, 101):
            assert find_in_sorted_dataset(ds, missing) is None
        f["empty"] = np.array([], dtype=np.int64)
        assert find_in_sorted_dataset(f["empty"], 1) is None
