import pytest
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release


@pytest.fixture(scope="module")
def dr4(dr4_root):
    return DR4Release(dr4_root)


def test_get_epoch_spectra(dr4, dr4_ids):
    d = dr4.get_epoch_spectra("rvs", int(dr4_ids[0]))
    assert d["kind"] == "rvs" and d["frame"] == "barycentric"
    assert len(d["wavelength"]) == 961 and d["wavelength"][0] == 846.0
    times = [e["time"] for e in d["epochs"]]
    assert times == [1800.0, 2225.0, 3000.0]  # sorted by time
    assert [e["transit_id"] for e in d["epochs"]] == [1000, 1001, 9999]
    # RV joined on transit_id; none for the transit without an RV row
    assert [e["rv"] for e in d["epochs"]] == [10.0, 10.0, None]
    assert [e["contaminated"] for e in d["epochs"]] == [False, True, False]
    # Rows follow the sorted epochs; NaN → None; rounded
    assert d["flux"][0][0] == 1.0 and d["flux"][1][0] == pytest.approx(1.1)
    assert d["flux"][1][5] is None and len(d["flux"][2]) == 961
    assert d["mean_flux"] is not None and len(d["mean_flux"]) == 961
    assert dr4.get_epoch_spectra("rvs", int(dr4_ids[1])) is None
    assert dr4.get_epoch_spectra("xp", int(dr4_ids[0])) is None


def test_epoch_spectra_api_and_button(dr3_root, dr4_root, dr3_ids, dr4_ids):
    settings = Settings(releases=("dr3", "dr4"), default_release="dr4",
                        dr3_root=dr3_root, dr4_root=dr4_root)  # fmt: skip
    client = TestClient(
        create_app(settings, releases=build_releases(settings), warm_up=False)
    )
    r = client.get(f"/dr4/api/epoch_spectra/rvs/{dr4_ids[0]}")
    assert r.status_code == 200 and len(r.json()["epochs"]) == 3
    assert client.get(f"/dr4/api/epoch_spectra/rvs/{dr4_ids[1]}").status_code == 404
    assert client.get(f"/dr4/api/epoch_spectra/xp/{dr4_ids[0]}").status_code == 404
    assert client.get(f"/dr3/api/epoch_spectra/rvs/{dr3_ids[2]}").status_code == 404
    assert 'id="rvs-epochs"' in client.get(f"/dr4/?source_id={dr4_ids[0]}").text
    assert 'id="rvs-epochs"' not in client.get(f"/dr3/?source_id={dr3_ids[2]}").text
