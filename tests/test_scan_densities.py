import importlib.util
from pathlib import Path

import numpy as np
import pytest

from bhumi import science
from bhumi.config import Settings
from bhumi.scan import list_files, read_columns

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "precompute_densities.py"
spec = importlib.util.spec_from_file_location("precompute_densities", _SCRIPT)
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)


@pytest.fixture(scope="module")
def settings(dr3_root, dr4_root):
    return Settings(releases=("dr3", "dr4"), default_release="dr4",
                    dr3_root=dr3_root, dr4_root=dr4_root)  # fmt: skip


def test_list_files(settings):
    assert len(list_files(settings, "dr3")) == 2
    assert len(list_files(settings, "dr4")) == 2  # two GaiaSource files
    assert len(list_files(settings, "dr4", "rv")) == 1
    assert len(list_files(settings, "dr3", "rv")) == 2  # DR3 has no RV subset


def test_read_columns_dr4_corrects_parallax(settings, dr4_ids):
    path = list_files(settings, "dr4")[0]
    d = read_columns("dr4", path, ["source_id", "parallax"])
    assert set(d) == {"source_id", "parallax"}
    assert d["source_id"].dtype.kind == "i"
    import pyarrow.parquet as pq

    raw = pq.read_table(path, columns=["parallax"])["parallax"].to_numpy()
    assert d["parallax"] == pytest.approx(raw + 0.03)  # bias −0.03 subtracted


@pytest.mark.parametrize("release", ["dr3", "dr4"])
def test_kinematics_histogram_matches_web_app(settings, release):
    """Vectorized velocities must land stars in the same bins as science.py."""
    path = list_files(settings, release, "rv")[0]
    hists, n, k = pd.kinematics_file(release, path)
    assert k > 0
    # Recompute each selected star with the web-app code path
    d = read_columns(release, path, ["ra", "dec", "parallax", "parallax_error",
                                     "pmra", "pmdec", "radial_velocity"])  # fmt: skip
    toomre, sausage = pd.empty_hist("toomre"), pd.empty_hist("sausage")
    for i in np.flatnonzero(
        pd._good_parallax(d, 5.0) & np.isfinite(d["radial_velocity"])
    ):
        src = {c: float(d[c][i]) for c in d}
        src["has_6d"] = True
        g = science.compute_galactocentric(src)
        neg_vphi = -g["cylindrical"]["v_phi_km_s"]
        vperp = np.hypot(g["cylindrical"]["v_R_km_s"], g["cylindrical"]["v_z_km_s"])
        xe, ye = pd.edges("toomre")
        toomre += np.histogram2d([vperp], [neg_vphi], bins=[ye, xe])[0]
        xe, ye = pd.edges("sausage")
        sausage += np.histogram2d(
            [neg_vphi], [g["spherical"]["v_r_km_s"]], bins=[ye, xe]
        )[0]
    assert hists["toomre"].sum() == k
    np.testing.assert_array_equal(hists["toomre"], toomre)
    np.testing.assert_array_equal(hists["sausage"], sausage)


def test_cmd_file_and_output(settings, tmp_path):
    path = list_files(settings, "dr3")[0]
    hists, n, k = pd.cmd_file("dr3", path)
    assert n == 50 and 0 < k < 50 and hists["cmd"].sum() <= k
    out = tmp_path / "cmd_density.json"
    pd.write_density(out, "cmd", hists["cmd"])
    import json

    payload = json.loads(out.read_text())
    assert len(payload["x"]) == 350 and len(payload["y"]) == 440
    assert len(payload["z"]) == 440 and len(payload["z"][0]) == 350


def test_action_diamond_map(settings, tmp_path):
    """Per-file actions HDF5 → diamond histogram of good rows with flag 0."""
    from test_actions import write_actions

    path = list_files(settings, "dr4", "rv")[0]
    d = read_columns("dr4", path, ["source_id"])
    ids = d["source_id"]
    flags = np.zeros(len(ids), dtype=np.int32)
    flags[0] = 4
    actions_dir = tmp_path / "actions"
    target = pd.actions_file_for(path, actions_dir)
    assert target.name == path.name.replace(".parquet", "-actions.hdf5")
    assert target.parent.name == path.parent.name  # same region/sector layout
    target.parent.mkdir(parents=True)
    write_actions(target, ids, flags)

    hists, n, k = pd.kinematics_file("dr4", path, actions_dir=actions_dir)
    good, _, k_all = pd.kinematics_file("dr4", path)
    assert k == k_all and set(hists) == {"toomre", "sausage", "actions"}
    # Every star has the same actions → one bin; flag-4 row excluded if selected
    assert 0 < hists["actions"].sum() <= k
    iy, ix = np.unravel_index(np.argmax(hists["actions"]), hists["actions"].shape)
    xe, ye = pd.edges("actions")
    assert xe[ix] < 1800 / 1852.5 <= xe[ix + 1]  # prograde: right-hand side
    assert ye[iy] < -47.5 / 1852.5 <= ye[iy + 1]

    # Rows that don't match the parquet file are never mixed up: that file is
    # left out of the actions map only (velocity maps unaffected)
    write_actions(target, ids[::-1], flags)
    with pytest.raises(ValueError, match="do not match"):
        pd.action_diamond(target, ids, np.ones(len(ids), bool))
    bad, _, k_bad = pd.kinematics_file("dr4", path, actions_dir=actions_dir)
    assert bad["actions"].sum() == 0 and k_bad == k
    np.testing.assert_array_equal(bad["toomre"], hists["toomre"])
