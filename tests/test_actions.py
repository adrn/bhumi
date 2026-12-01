import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release
from bhumi.vac import ActionsCatalog
from bhumi.web import apply_catalog_orbit

J = (50.0, -1800.0, 2.5)  # J_R, J_phi (prograde: L_z < 0), J_z
ORBIT = [("r_per", 6.5), ("r_apo", 9.25), ("z_max", 0.75), ("R_guide", 7.8),
         ("ecc", 0.1745)]  # fmt: skip
FLAG_BITS = {"-1": "not processed", "0": "success",
             "2": "failed to compute actions/angles/freqs",
             "8": "failed to compute z_max, r_per, r_apo, ecc"}  # fmt: skip


def write_actions(catalog, rv_table_dir, flags_by_id):
    """An actions catalog mirroring the GaiaSourceWithRv files of a DR4 root.

    Flag bit 2 → NaN actions; bit 8 → NaN orbit parameters.
    """
    for line in (rv_table_dir / "_MD5SUM.txt").read_text().splitlines():
        rel = line.split()[-1].removeprefix("./data/")
        ids = pq.read_table(rv_table_dir / "data" / rel, columns=["source_id"])
        ids = ids["source_id"].to_numpy()
        flags = np.array([flags_by_id.get(int(s), 0) for s in ids], dtype=np.int32)
        cols = {"source_id": ids}
        for k, v in zip(("J_R", "J_phi", "J_z"), J):
            cols[k] = np.where(flags & 2, np.nan, v)
        for k, v in ORBIT:
            cols[k] = np.where(flags & 10, np.nan, v)
        cols["E"] = np.zeros(len(ids))  # extra, unused column
        cols["flags"] = flags
        table = pa.table(cols).replace_schema_metadata(
            {"flag_bits": json.dumps(FLAG_BITS)}
        )
        out = catalog / "actions" / rel.replace(".parquet", "-actions.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
    return catalog


@pytest.fixture(scope="module")
def rv_ids(dr4_root):
    t = pq.read_table(next((dr4_root / "GaiaSourceWithRv").rglob("*.parquet")))
    return np.sort(t["source_id"].to_numpy())


@pytest.fixture(scope="module")
def actions_path(tmp_path_factory, dr4_root, rv_ids):
    """Every DR4 source with an RV; the second has flag 2, the third flag 8."""
    flags = {int(rv_ids[1]): 2, int(rv_ids[2]): 8}
    catalog = tmp_path_factory.mktemp("vac") / "GaiaSourceWithRv_actions"
    return write_actions(catalog, dr4_root / "GaiaSourceWithRv", flags)


def catalog_for(path, dr4_root):
    return ActionsCatalog(path, dr4_root / "GaiaSourceWithRv")


def test_lookup(actions_path, dr4_root, rv_ids):
    cat = catalog_for(actions_path, dr4_root)
    out = cat.lookup(int(rv_ids[0]))
    assert out["flag"] == 0 and out["flag_text"] is None
    assert out["actions"] == {"J_R": 50.0, "J_phi": -1800.0, "J_z": 2.5}
    assert [r["key"] for r in out["rows"]] == ["J_R", "J_phi", "J_z"]
    assert out["orbit"] == {"pericenter_kpc": 6.5, "apocenter_kpc": 9.25,
                            "eccentricity": 0.1745, "zmax_kpc": 0.75,
                            "rguide_kpc": 7.8}  # fmt: skip
    j_tot = 50.0 + 1800.0 + 2.5
    assert out["diamond"]["x"] == pytest.approx(1800.0 / j_tot, abs=1e-5)
    assert out["diamond"]["y"] == pytest.approx((2.5 - 50.0) / j_tot, abs=1e-5)

    out = cat.lookup(int(rv_ids[1]))  # actions failed
    assert out["flag"] == 2 and out["actions"] is None and out["rows"] == []
    assert out["flag_text"] == "failed to compute actions/angles/freqs"
    assert out["orbit"] is None and out["diamond"] is None

    out = cat.lookup(int(rv_ids[2]))  # actions fine, orbit parameters failed
    assert out["flag"] == 8 and out["actions"] and out["diamond"]
    assert out["orbit"] is None

    assert cat.lookup(int(rv_ids[0]) + 1) is None  # not in catalog
    assert cat.describe_flag(10) == (
        "failed to compute actions/angles/freqs; "
        "failed to compute z_max, r_per, r_apo, ecc"
    )


def test_unconfigured_or_missing_catalog(tmp_path, dr4_root, dr4_ids):
    assert ActionsCatalog(None).lookup(int(dr4_ids[0])) is None
    assert catalog_for(tmp_path / "nope", dr4_root).lookup(int(dr4_ids[0])) is None


def test_capability_follows_configuration(dr4_root, actions_path, tmp_path):
    assert not DR4Release(dr4_root).has("actions")
    assert not DR4Release(dr4_root, actions=ActionsCatalog(None)).has("actions")
    missing = catalog_for(tmp_path / "nope", dr4_root)
    assert not DR4Release(dr4_root, actions=missing).has("actions")
    cat = catalog_for(actions_path, dr4_root)
    assert DR4Release(dr4_root, actions=cat).has("actions")
    env = {"BHUMI_RELEASES": "dr4", "BHUMI_DR4_ACTIONS_CATALOG": str(actions_path)}
    assert Settings.from_env(env).dr4_actions_catalog == actions_path
    default = Settings.from_env({"BHUMI_RELEASES": "dr4"}).dr4_actions_catalog
    assert default.name == "GaiaSourceWithRv_actions_Price-Whelan"  # on the mirror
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


def test_orbit_api_uses_catalog(dr4_root, dr4_ids, rv_ids, actions_path):
    settings = Settings(releases=("dr4",), default_release="dr4", dr4_root=dr4_root,
                        dr4_actions_catalog=actions_path)  # fmt: skip
    releases = build_releases(settings)
    client = TestClient(create_app(settings, releases=releases, warm_up=False))
    dr4 = releases["dr4"]
    ids = rv_ids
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
