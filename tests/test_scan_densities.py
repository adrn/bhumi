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
