import pytest
from fastapi.testclient import TestClient

from bhumi import simbad
from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.base import CAP_EPOCH_PHOT, Release


class FakeDR4(Release):
    """Minimal second release, to test multi-release routing."""

    name = "dr4"
    label = "Gaia DR4"
    capabilities = frozenset({CAP_EPOCH_PHOT})

    def get_source(self, source_id):
        return None

    def get_cmd_neighbors(self, source_id):
        return None

    def random_source_id(self, kind="any"):
        return 7

    def get_timeseries(self, kind, source_id):
        return {"kind": kind, "time": [1.0, 2.0]}


@pytest.fixture(scope="module")
def client(dr3_root, vac_paths):
    dr3_only = Settings(
        dr3_root=dr3_root, andrae_catalog=vac_paths[0], zhang_catalog=vac_paths[1]
    )
    settings = Settings(
        releases=("dr3", "dr4"),
        default_release="dr3",
        dr3_root=dr3_root,
        andrae_catalog=vac_paths[0],
        zhang_catalog=vac_paths[1],
    )
    releases = {**build_releases(dr3_only), "dr4": FakeDR4()}
    return TestClient(create_app(settings, releases=releases))


def test_root_redirects_to_default(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/dr3/"


def test_legacy_source_link_redirects(client, dr3_ids):
    r = client.get(f"/?source_id={dr3_ids[2]}", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == f"/dr3/?source_id={dr3_ids[2]}"


def test_legacy_api_redirects(client, dr3_ids):
    r = client.get(f"/api/source/{dr3_ids[2]}", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == f"/dr3/api/source/{dr3_ids[2]}"
    assert client.get(f"/api/source/{dr3_ids[2]}").json()["source_id"] == int(
        dr3_ids[2]
    )


def test_default_release_setting(dr3_root):
    settings = Settings(releases=("dr4",), default_release="dr4", dr3_root=dr3_root)
    app = create_app(settings, releases={"dr4": FakeDR4()})
    r = TestClient(app).get("/?source_id=5", follow_redirects=False)
    assert r.headers["location"] == "/dr4/?source_id=5"


def test_landing_pages(client):
    for rel, label in [("dr3", "Gaia DR3"), ("dr4", "Gaia DR4")]:
        r = client.get(f"/{rel}/")
        assert r.status_code == 200
        assert f"Enter {label} source_id" in r.text
        assert f"/{rel}/api/random" in r.text
    assert client.get("/dr3").status_code == 200  # no trailing slash


def test_source_page(client, dr3_ids, monkeypatch):
    monkeypatch.setattr(simbad, "_query", lambda name: pytest.fail("SIMBAD called"))
    sid = int(dr3_ids[2])
    r = client.get(f"/dr3/?source_id={sid}")
    assert r.status_code == 200
    assert 'const API_BASE = "/dr3/api"' in r.text
    assert f"/dr3/api/notebook/{sid}" in r.text
    assert "Andrae+2023" in r.text  # VAC section rendered


def test_source_page_errors(client):
    assert "Invalid source ID" in client.get("/dr3/?source_id=abc").text
    assert "not found in the Gaia DR3 data" in client.get("/dr3/?source_id=12345").text
    assert "not found in the Gaia DR4 data" in client.get("/dr4/?source_id=12345").text


def test_api_endpoints(client, dr3_ids):
    sid = int(dr3_ids[2])
    for ep in ["source", "cmd", "rvs", "xp", "notebook"]:
        assert client.get(f"/dr3/api/{ep}/{sid}").status_code == 200, ep
    assert client.get(f"/dr3/api/rvs/{dr3_ids[3]}").status_code == 404  # no RVS
    assert client.get("/dr3/api/source/12345").status_code == 404
    assert client.get("/dr3/api/random").json()["source_id"]
    assert client.get("/dr3/api/random/bogus").status_code == 404


def test_orbit_endpoints(client, dr3_ids):
    sid = int(dr3_ids[2])  # positive parallax, has RV
    orbit = client.get(f"/dr3/api/orbit/{sid}").json()
    assert set(orbit["orbit"]["params"]) == {
        "pericenter_kpc", "apocenter_kpc", "eccentricity", "zmax_kpc"
    }  # fmt: skip
    assert client.get(f"/dr3/api/kinematics/{sid}").status_code == 200
    assert client.get(f"/dr3/api/orbit/{dr3_ids[3]}").status_code == 404  # no RV


def test_timeseries_capability_gating(client, dr3_ids):
    assert client.get(f"/dr3/api/timeseries/epoch_phot/{dr3_ids[2]}").status_code == 404
    assert client.get("/dr4/api/timeseries/epoch_phot/5").json()["kind"] == "epoch_phot"
    assert (
        client.get("/dr4/api/timeseries/epoch_rv/5").status_code == 404
    )  # not a capability
    assert client.get("/dr4/api/timeseries/bogus/5").status_code == 404


def test_simbad_endpoint_uses_release_label(client, monkeypatch):
    seen = []

    def fake_query(name):
        seen.append(name)
        return {"names": ["HD 1"], "error": False, "url": "u"}

    monkeypatch.setattr(simbad, "_query", fake_query)
    monkeypatch.setattr(simbad, "_down_until", 0.0)
    assert client.get("/dr4/api/simbad/99").json()["names"] == ["HD 1"]
    assert seen == ["Gaia DR4 99"]
    client.get("/dr4/api/simbad/99")  # cached: not queried again
    assert seen == ["Gaia DR4 99"]


def test_simbad_failure_backs_off(monkeypatch):
    calls = []

    def boom(name):
        calls.append(name)
        raise RuntimeError("SIMBAD down")

    monkeypatch.setattr(simbad, "_query", boom)
    monkeypatch.setattr(simbad, "_down_until", 0.0)
    assert simbad.get_simbad_names("Gaia DR3", 1)["error"] is True
    assert simbad.get_simbad_names("Gaia DR3", 2)["error"] is True
    assert calls == ["Gaia DR3 1"]  # second call skipped during backoff
