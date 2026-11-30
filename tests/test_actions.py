import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release
from bhumi.vac import ActionsCatalog
from bhumi.web import apply_catalog_orbit

J = (50.0, -1800.0, 2.5)  # J_R, J_phi (prograde: L_z < 0), J_z


def write_actions(path, ids, flags=None):
    """An actions file in the catalog's format; flag != 0 rows are NaN."""
    n = len(ids)
    flags = np.zeros(n, dtype=np.int32) if flags is None else flags
    bad = flags != 0
    actions = np.tile(J, (n, 1))
    actions[bad] = np.nan
    with h5py.File(path, "w") as f:
        f["source_id"] = np.asarray(ids, dtype=np.int64)
        f["actions"] = actions
        for name, value in [("r_per", 6.5), ("r_apo", 9.25), ("z_max", 0.75),
                            ("R_guide", 7.8), ("ecc", 0.1745)]:  # fmt: skip
            col = np.full(n, value)
            col[bad] = np.nan
            f[name] = col
        f["flags"] = flags
        f["E"] = np.zeros(n)  # extra, unused columns
    return path


@pytest.fixture(scope="module")
def actions_path(tmp_path_factory, dr4_ids):
    """Every other DR4 source; the second is flag 1, the third flag 4."""
    ids = np.sort(dr4_ids[::2])
    flags = np.zeros(len(ids), dtype=np.int32)
    flags[1], flags[2] = 1, 4
    return write_actions(tmp_path_factory.mktemp("vac") / "actions.hdf5", ids, flags)


def test_lookup(actions_path, dr4_ids):
    cat = ActionsCatalog(actions_path)
    ids = np.sort(dr4_ids[::2])
    out = cat.lookup(int(ids[0]))
    assert out["flag"] == 0
    assert out["actions"] == {"J_R": 50.0, "J_phi": -1800.0, "J_z": 2.5}
    assert [r["key"] for r in out["rows"]] == ["J_R", "J_phi", "J_z"]
    assert out["orbit"] == {"pericenter_kpc": 6.5, "apocenter_kpc": 9.25,
                            "eccentricity": 0.1745, "zmax_kpc": 0.75,
                            "rguide_kpc": 7.8}  # fmt: skip
    j_tot = 50.0 + 1800.0 + 2.5
    assert out["diamond"]["x"] == pytest.approx(
        1800.0 / j_tot, abs=1e-5
    )  # prograde > 0
    assert out["diamond"]["y"] == pytest.approx((2.5 - 50.0) / j_tot, abs=1e-5)
    for i, flag in [(1, 1), (2, 4)]:
        out = cat.lookup(int(ids[i]))
        assert out["flag"] == flag and out["actions"] is None and out["rows"] == []
        assert out["orbit"] is None and out["diamond"] is None
    assert cat.lookup(int(ids[0]) + 1) is None  # not in catalog


def test_unconfigured_or_missing_catalog(tmp_path, dr4_ids):
    assert ActionsCatalog(None).lookup(int(dr4_ids[0])) is None
    assert ActionsCatalog(tmp_path / "nope.h5").lookup(int(dr4_ids[0])) is None


def test_capability_follows_configuration(dr4_root, actions_path, tmp_path):
    assert not DR4Release(dr4_root).has("actions")
    assert not DR4Release(dr4_root, actions=ActionsCatalog(None)).has("actions")
    missing = ActionsCatalog(tmp_path / "nope.h5")
    assert not DR4Release(dr4_root, actions=missing).has("actions")
    assert DR4Release(dr4_root, actions=ActionsCatalog(actions_path)).has("actions")
    env = {"BHUMI_RELEASES": "dr4", "BHUMI_DR4_ACTIONS_CATALOG": str(actions_path)}
    assert Settings.from_env(env).dr4_actions_catalog == actions_path
    default = Settings.from_env({"BHUMI_RELEASES": "dr4"}).dr4_actions_catalog
    assert default.name == "GaiaSourceWithRv-actions.hdf5"  # the VAC on the mirror
    env["BHUMI_DR4_ACTIONS_CATALOG"] = ""  # explicitly off
    assert Settings.from_env(env).dr4_actions_catalog is None


def test_apply_catalog_orbit():
    params = {"pericenter_kpc": 1.0, "apocenter_kpc": 2.0, "eccentricity": 0.3,
              "zmax_kpc": 0.1}  # fmt: skip
    assert apply_catalog_orbit(params, None)["source"] == "integrated"
    assert apply_catalog_orbit(params, {"flag": 1, "orbit": None}) == {
        **params,
        "source": "integrated",
    }
    orbit = {"pericenter_kpc": 6.5, "apocenter_kpc": 9.25, "eccentricity": 0.17,
             "zmax_kpc": 0.75, "rguide_kpc": 7.8}  # fmt: skip
    out = apply_catalog_orbit(params, {"flag": 0, "orbit": orbit})
    assert out == {**orbit, "source": "catalog"}
    assert params["pericenter_kpc"] == 1.0  # input not modified
    assert apply_catalog_orbit(None, {"orbit": orbit}) is None


def test_orbit_api_uses_catalog(dr4_root, dr4_ids, actions_path):
    settings = Settings(releases=("dr4",), default_release="dr4", dr4_root=dr4_root,
                        dr4_actions_catalog=actions_path)  # fmt: skip
    releases = build_releases(settings)
    client = TestClient(create_app(settings, releases=releases, warm_up=False))
    dr4 = releases["dr4"]
    ids = np.sort(dr4_ids[::2])
    flag0 = {int(s) for s in ids[3:]} | {int(ids[0])}
    with_6d = [int(s) for s in dr4_ids if dr4.get_source(int(s))["radial_velocity"]]
    sid = next(s for s in with_6d if s in flag0)
    data = client.get(f"/dr4/api/orbit/{sid}").json()
    assert data["actions"]["unit"] == "kpc km/s" and data["actions"]["diamond"]
    params = data["orbit"]["params"]
    assert params["source"] == "catalog"
    assert params["pericenter_kpc"] == 6.5 and params["rguide_kpc"] == 7.8
    html = client.get(f"/dr4/?source_id={sid}").text
    assert 'id="action-diamond-plot"' in html
    other = next((s for s in with_6d if s not in set(ids.tolist())), None)
    if other is not None:
        data = client.get(f"/dr4/api/orbit/{other}").json()
        assert data["actions"] is None
        assert data["orbit"]["params"]["source"] == "integrated"
