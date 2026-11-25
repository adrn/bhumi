import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release
from bhumi.vac import ActionsCatalog


@pytest.fixture(scope="module")
def actions_path(tmp_path_factory, dr4_ids):
    """Actions for every other DR4 source; J_z NaN for the first, no J_phi_err."""
    path = tmp_path_factory.mktemp("vac") / "dr4_actions.h5"
    ids = np.sort(dr4_ids[::2])
    n = len(ids)
    jz = np.full(n, 2.5)
    jz[0] = np.nan
    with h5py.File(path, "w") as f:
        f["source_id"] = ids
        f["J_R"] = np.full(n, 50.0)
        f["J_R_err"] = np.full(n, 5.0)
        f["J_phi"] = np.full(n, -1800.0)
        f["J_z"] = jz
    return path


def test_lookup(actions_path, dr4_ids):
    cat = ActionsCatalog(actions_path)
    ids = np.sort(dr4_ids[::2])
    rows = {r["key"]: r for r in cat.lookup(int(ids[1]))["rows"]}
    assert rows["J_R"]["value"] == 50.0 and rows["J_R"]["error"] == 5.0
    assert rows["J_phi"]["error"] is None and rows["J_z"]["value"] == 2.5
    assert "J_z" not in {
        r["key"] for r in cat.lookup(int(ids[0]))["rows"]
    }  # NaN dropped
    assert cat.lookup(int(ids[0]) + 1) is None  # not in catalog


def test_unconfigured_or_missing_catalog(tmp_path, dr4_ids):
    assert ActionsCatalog(None).lookup(int(dr4_ids[0])) is None
    assert ActionsCatalog(tmp_path / "nope.h5").lookup(int(dr4_ids[0])) is None


def test_capability_follows_configuration(dr4_root, actions_path):
    assert not DR4Release(dr4_root).has("actions")
    assert not DR4Release(dr4_root, actions=ActionsCatalog(None)).has("actions")
    assert DR4Release(dr4_root, actions=ActionsCatalog(actions_path)).has("actions")
    s = Settings.from_env(
        {"BHUMI_RELEASES": "dr4", "BHUMI_DR4_ACTIONS_CATALOG": str(actions_path)}
    )
    assert s.dr4_actions_catalog == actions_path
    assert Settings.from_env({"BHUMI_RELEASES": "dr4"}).dr4_actions_catalog is None


def test_orbit_api_includes_actions(dr4_root, dr4_ids, actions_path):
    settings = Settings(releases=("dr4",), default_release="dr4", dr4_root=dr4_root,
                        dr4_actions_catalog=actions_path)  # fmt: skip
    releases = build_releases(settings)
    client = TestClient(create_app(settings, releases=releases, warm_up=False))
    dr4 = releases["dr4"]
    in_catalog = set(np.sort(dr4_ids[::2]).tolist())
    with_6d = [int(s) for s in dr4_ids if dr4.get_source(int(s))["radial_velocity"]]
    sid = next(s for s in with_6d if s in in_catalog)
    data = client.get(f"/dr4/api/orbit/{sid}").json()
    assert data["actions"]["unit"] == "kpc km/s"
    assert [r["key"] for r in data["actions"]["rows"]][:2] == ["J_R", "J_phi"]
    other = next((s for s in with_6d if s not in in_catalog), None)
    if other is not None:
        assert client.get(f"/dr4/api/orbit/{other}").json()["actions"] is None
