import pytest
from fastapi.testclient import TestClient

from bhumi import simbad
from bhumi import science
from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.base import CAP_CROSSMATCH, CAP_EPOCH_PHOT, Release


FAKE_DR4_SID = 5


class FakeDR4(Release):
    """Minimal second release, to test multi-release routing.

    Has one source (FAKE_DR4_SID), cross-matched to ``dr3_match`` in DR3.
    """

    name = "dr4"
    label = "Gaia DR4"
    capabilities = frozenset({CAP_EPOCH_PHOT, CAP_CROSSMATCH})

    def __init__(self, dr3_match: int | None = None):
        super().__init__()
        self.dr3_match = dr3_match

    def get_source(self, source_id):
        if source_id != FAKE_DR4_SID:
            return None
        return {
            "source_id": source_id, "ra": 10.0, "dec": -5.0, "l": 120.0, "b": 30.0,
            "parallax": 2.0, "parallax_error": 0.1, "parallax_over_error": 20.0,
            "pmra": 1.0, "pmra_error": 0.1, "pmdec": -1.0, "pmdec_error": 0.1,
            "radial_velocity": None, "radial_velocity_error": None,
            "phot_g_mean_mag": 12.0, "phot_bp_mean_mag": 12.4,
            "phot_rp_mean_mag": 11.5, "ruwe": 1.0,
            "has_rvs": False, "has_xp_continuous": False,
        }  # fmt: skip

    def get_cmd_neighbors(self, source_id):
        return None

    def random_source_id(self, kind="any"):
        return FAKE_DR4_SID

    def get_crossmatch(self, source_id):
        if self.dr3_match is None or source_id != FAKE_DR4_SID:
            return None
        best = {
            "source_id": self.dr3_match,
            "angular_distance_mas": 12.5,
            "magnitude_difference": 0.01,
            "probable_match": True,
        }
        return {"release": "dr3", "matches": [best], "best": best}

    def get_timeseries(self, kind, source_id):
        return {"kind": kind, "n_points": 2, "panels": []}


@pytest.fixture(scope="module")
def client(dr3_root, dr3_ids, vac_paths):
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
    releases = {**build_releases(dr3_only), "dr4": FakeDR4(dr3_match=int(dr3_ids[2]))}
    return TestClient(create_app(settings, releases=releases, warm_up=False))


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
        assert f"{label} source_id, Gaia designation, or name" in r.text
        assert f"/{rel}/api/random" in r.text
    assert client.get("/dr3").status_code == 200  # no trailing slash


def test_source_page(client, dr3_ids, monkeypatch):
    # The name service must never be called while rendering a page
    monkeypatch.setattr(simbad, "_query", lambda name: pytest.fail("SIMBAD called"))
    sid = int(dr3_ids[2])
    r = client.get(f"/dr3/?source_id={sid}")
    assert r.status_code == 200
    assert 'const API_BASE = "/dr3/api"' in r.text
    assert f"/dr3/api/notebook/{sid}" in r.text
    assert "Andrae+2023" in r.text  # VAC section rendered


def test_source_page_errors(client, monkeypatch):
    monkeypatch.setattr(simbad, "_query", lambda name: None)  # unknown name
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    assert (
        "was not found by the name resolver" in client.get("/dr3/?source_id=abc").text
    )
    assert "not found in the Gaia DR3 data" in client.get("/dr3/?source_id=12345").text
    assert "not found in the Gaia DR4 data" in client.get("/dr4/?source_id=12345").text
    # Error pages still offer the release switcher
    assert 'class="release-switcher"' in client.get("/dr3/?source_id=abc").text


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
        "pericenter_kpc", "apocenter_kpc", "eccentricity", "zmax_kpc", "source"
    }  # fmt: skip
    assert orbit["orbit"]["params"]["source"] == "integrated"  # no DR3 catalog
    assert orbit["orbit"]["binding"]["status"] == "bound"
    kin = client.get(f"/dr3/api/kinematics/{sid}").json()
    lo, hi = kin["uncertainty"]["cylindrical"]["v_phi_km_s"]
    assert lo <= kin["cylindrical"]["v_phi_km_s"] <= hi
    assert len(kin["samples"]["v_r_km_s"]) == science.N_PLOT_SAMPLES
    assert client.get(f"/dr3/api/orbit/{dr3_ids[3]}").status_code == 404  # no RV

    unc = client.get(f"/dr3/api/orbit_uncertainty/{sid}").json()
    assert unc["n_samples"] > 0 and unc["unbound_fraction"] == 0
    for key, (p16, p50, p84) in unc["params"].items():
        assert p16 <= p50 <= p84, key
    assert client.get(f"/dr3/api/orbit_uncertainty/{dr3_ids[3]}").status_code == 404


def test_timeseries_capability_gating(client, dr3_ids):
    assert client.get(f"/dr3/api/timeseries/epoch_phot/{dr3_ids[2]}").status_code == 404
    assert client.get("/dr4/api/timeseries/epoch_phot/5").json()["kind"] == "epoch_phot"
    assert (
        client.get("/dr4/api/notebook/5").status_code == 404
    )  # no notebook capability
    assert (
        client.get("/dr4/api/timeseries/epoch_rv/5").status_code == 404
    )  # not a capability
    assert client.get("/dr4/api/timeseries/bogus/5").status_code == 404


def test_simbad_endpoint_uses_release_label(client, monkeypatch):
    seen = []

    def fake_query(name):
        seen.append(name)
        return [name, "HD 1"]

    monkeypatch.setattr(simbad, "_query", fake_query)
    monkeypatch.setattr(simbad, "_down_until", 0.0)
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    data = client.get("/dr4/api/simbad/99").json()
    assert data["names"] == ["HD 1"] and data["url"].endswith("Gaia+DR4+99")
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
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    assert simbad.get_simbad_names("Gaia DR3", 1)["error"] is True
    assert simbad.get_simbad_names("Gaia DR3", 2)["error"] is True
    assert calls == ["Gaia DR3 1"]  # second call skipped during backoff


def test_simbad_names_fall_back_to_dr3(monkeypatch):
    table = {"Gaia DR3 7": ["Gaia DR3 7", "HD 7"]}  # SIMBAD has no DR4 ids
    monkeypatch.setattr(simbad, "_query", lambda name: table.get(name))
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    out = simbad.get_simbad_names("Gaia DR4", 9, fallback=("Gaia DR3", 7))
    assert out["names"] == ["Gaia DR3 7", "HD 7"]
    assert out["url"].startswith(simbad.SIMBAD_WEB) and out["url"].endswith(
        "Gaia+DR3+7"
    )
    assert simbad.get_simbad_names("Gaia DR4", 9)["url"] is None


@pytest.mark.parametrize(
    "answers, expected",
    [
        ({"a": None, "b": ["HD 1"], "c": None}, ["HD 1"]),  # cache-only miss elsewhere
        ({"a": RuntimeError, "b": ["HD 1"], "c": RuntimeError}, ["HD 1"]),
        ({"a": None, "b": None, "c": None}, None),  # nobody knows it
        ({"a": RuntimeError, "b": None, "c": RuntimeError}, None),
        ({"a": RuntimeError, "b": RuntimeError, "c": RuntimeError}, RuntimeError),
    ],
)
def test_sesame_mirrors_combined(monkeypatch, answers, expected):
    def fake_mirror(url, name):
        if answers[url] is RuntimeError:
            raise RuntimeError(f"{url} down")
        return answers[url]

    monkeypatch.setattr(simbad, "SESAME_MIRRORS", {k: k for k in answers})
    monkeypatch.setattr(simbad, "_query_mirror", fake_mirror)
    if expected is RuntimeError:
        with pytest.raises(RuntimeError, match="all Sesame mirrors failed"):
            simbad._query("HIP 8102")
    else:
        assert simbad._query("HIP 8102") == expected


def test_landing_release_switcher(client):
    html = client.get("/dr4/").text
    assert (
        '<span class="release-tab active" aria-current="true">Gaia DR4</span>' in html
    )
    assert 'href="/dr3/"' in html
    assert "Random star with spectra" not in html  # DR4 fake has no RVS
    assert "Random star with spectra" in client.get("/dr3/").text


def test_dr4_page_capability_gating_and_crossmatch(client, dr3_ids):
    html = client.get(f"/dr4/?source_id={FAKE_DR4_SID}").text
    # Sections for capabilities the release lacks are not rendered
    assert 'id="rvs-section"' not in html and 'id="xp-section"' not in html
    assert 'id="section-variability"' not in html
    assert "Download Notebook" not in html
    # Time-series card with only the advertised kinds
    assert 'id="ts-epoch_phot"' in html and 'id="ts-epoch_rv"' not in html
    assert 'const CAPABILITIES = ["crossmatch", "epoch_phot"]' in html
    # Cross-match line and switcher link straight to the DR3 counterpart
    dr3_url = f"/dr3/?source_id={dr3_ids[2]}"
    assert "Gaia DR3 counterpart:" in html and "12.5 mas" in html
    assert html.count(f'href="{dr3_url}"') == 2  # narrative link + switcher tab
    assert "Value-added catalog values are for the matched Gaia DR3 source" not in html


def test_dr3_page_sections(client, dr3_ids):
    html = client.get(f"/dr3/?source_id={dr3_ids[2]}").text
    assert 'id="rvs-section"' in html and 'id="xp-section"' in html
    assert 'id="section-variability"' in html and "Download Notebook" in html
    assert 'id="section-timeseries"' not in html
    assert 'const DR3_URL_BASE = "/dr3"' in html
    assert 'href="/dr4/"' in html  # no cross-match from DR3 yet → DR4 landing page


def test_density_files_served_per_release(client):
    assert client.get("/static/dr3/cmd_density.json").status_code == 200
    assert client.get("/static/cmd_density.json").status_code == 404


def test_acknowledgement_in_footer(client, dr3_ids):
    """The paper acknowledgement appears on landing and source pages."""
    for path in ("/dr3/", "/dr4/", f"/dr3/?source_id={dr3_ids[2]}"):
        html = client.get(path).text
        assert 'id="ack-text"' in html, path
        assert "made use of Bhumi (https://bhumi.flatironinstitute.org)" in html
        assert "https://www.cosmos.esa.int/web/gaia-users/credits" in html


def test_landing_credits_gaia(client):
    from bhumi import GAIA_LINKS
    from bhumi.releases.dr4 import DR4Release

    for rel, label in [("dr3", "Gaia DR3"), ("dr4", "Gaia DR4")]:
        html = client.get(f"/{rel}/").text
        assert f"An interactive viewer for {label} data" in html
        assert "European Space Agency mission" in html and "(DPAC)" in html
        assert "official ESA or DPAC product" in html
        for url in GAIA_LINKS.values():
            assert f'href="{url}"' in html, url
    dr3_html = client.get("/dr3/").text
    assert "(astrometry, photometry, spectra, and binary-star solutions)" in " ".join(
        dr3_html.split()
    )
    # Release-specific ESA page (the DR4 here is a test fake without one)
    assert 'href="https://www.cosmos.esa.int/web/gaia/dr3"' in client.get("/dr3/").text
    assert DR4Release.release_page_url == "https://www.cosmos.esa.int/web/gaia/dr4"


def test_source_footer_credits_gaia(client, dr3_ids):
    from bhumi import GAIA_LINKS

    html = client.get(f"/dr3/?source_id={dr3_ids[2]}").text
    assert f'<a href="{GAIA_LINKS["mission"]}"' in html and "ESA/Gaia/DPAC" in html
    assert f'href="{GAIA_LINKS["credits"]}"' in html


def test_source_list_hooks(client, dr3_ids):
    """Pages carry the list form / bar; stepping itself is in source_list.js."""
    from bhumi.app import MAX_LIST_IDS

    html = client.get("/dr3/").text
    assert 'id="source-list-form"' in html and "/static/source_list.js" in html
    assert f"const LIST_MAX_IDS = {MAX_LIST_IDS};" in html
    assert "const LIST_CURRENT_ID = null;" in html
    assert 'id="source-list-bar"' not in html  # landing page: no bar

    sid = int(dr3_ids[2])
    html = client.get(f"/dr3/?source_id={sid}").text
    assert 'id="source-list-bar"' in html
    assert f'const LIST_CURRENT_ID = "{sid}";' in html  # string: ids exceed 2^53

    # Not-found pages keep the bar so the visitor can move on
    html = client.get("/dr3/?source_id=12345").text
    assert "not found" in html and 'id="source-list-bar"' in html
    assert 'const LIST_CURRENT_ID = "12345";' in html
    assert client.get("/static/source_list.js").status_code == 200
