import pytest
from conftest import dr4_crossmatch_ids
from fastapi.testclient import TestClient

from bhumi import simbad
from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.resolve import parse_designation, resolve


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Gaia DR3 123", ("dr3", 123)),
        ("gaia dr3 123", ("dr3", 123)),
        ("GaiaDR3123", ("dr3", 123)),
        ("Gaia EDR3 123", ("dr3", 123)),  # EDR3 ids are DR3 ids
        ("DR4 55", ("dr4", 55)),
        ("gaia_dr4:55", ("dr4", 55)),
        ("Gaia DR2 9", ("dr2", 9)),
        ("HD 4925", None),
        ("123", None),
        ("Gaia DR3 -1", None),
    ],
)
def test_parse_designation(text, expected):
    assert parse_designation(text) == expected


@pytest.fixture(scope="module")
def both(dr3_root, dr4_root, vac_paths):
    settings = Settings(
        releases=("dr3", "dr4"), default_release="dr4",
        dr3_root=dr3_root, dr4_root=dr4_root,
        andrae_catalog=vac_paths[0], zhang_catalog=vac_paths[1],
    )  # fmt: skip
    return build_releases(settings), settings


@pytest.fixture
def sesame(monkeypatch):
    """Fake name service: {name: identifiers}; unknown names → None."""
    table = {}
    monkeypatch.setattr(simbad, "_query", lambda name: table.get(name))
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    monkeypatch.setattr(simbad, "_down_until", 0.0)
    return table


def test_local_resolution(both, dr3_ids, dr4_ids, sesame):
    rels, _ = both
    dr3, dr4 = rels["dr3"], rels["dr4"]
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    assert resolve(" 12345 ", dr4, rels).source_id == 12345
    assert resolve(f"Gaia DR4 {other}", dr4, rels).source_id == other
    assert resolve(f"Gaia EDR3 {dr3_ids[4]}", dr3, rels).source_id == int(dr3_ids[4])
    # Cross-release: DR3 designation with DR4 as the target, and vice versa
    r = resolve(f"Gaia DR3 {dr3_ids[4]}", dr4, rels)
    assert r.source_id == other and "cross-match" in r.steps[0]
    assert resolve(f"Gaia DR4 {other}", dr3, rels).source_id == int(dr3_ids[4])
    assert resolve(f"Gaia DR3 {same}", dr4, rels).source_id == same
    # No probable counterpart: dr3_ids[0] is only a non-probable neighbour
    r = resolve(f"Gaia DR3 {dr3_ids[0]}", dr4, rels)
    assert not r.ok and "no probable-match counterpart in Gaia DR4" in r.error


def test_name_resolution(both, dr3_ids, dr4_ids, sesame):
    rels, _ = both
    dr3, dr4 = rels["dr3"], rels["dr4"]
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    sesame["HD 1"] = ["HD 1", f"Gaia DR2 {dr3_ids[4]}", f"Gaia DR3 {dr3_ids[4]}"]
    sesame["HD 2"] = ["HD 2", f"Gaia DR3 {dr3_ids[0]}", f"Gaia DR4 {same}"]
    sesame["NGC 1"] = ["NGC 1", "2MASX J000"]
    r = resolve("HD   1", dr4, rels)  # whitespace normalized
    assert r.source_id == other and len(r.steps) == 2
    assert resolve("HD 1", dr3, rels).source_id == int(dr3_ids[4])
    # SIMBAD's DR4 id is preferred over mapping its DR3 id
    assert resolve("HD 2", dr4, rels).source_id == same
    assert "no Gaia DR3 identifier" in resolve("NGC 1", dr4, rels).error
    assert "was not found" in resolve("nonexistent", dr4, rels).error
    # Gaia DR2 designations go to the name service
    sesame[f"Gaia DR2 {dr3_ids[4]}"] = sesame["HD 1"]
    assert resolve(f"Gaia DR2 {dr3_ids[4]}", dr3, rels).source_id == int(dr3_ids[4])


def test_name_service_unavailable(both, monkeypatch):
    rels, _ = both

    def down(name):
        raise OSError("connection refused")

    monkeypatch.setattr(simbad, "_query", down)
    monkeypatch.setattr(simbad, "_cache", simbad.OrderedDict())
    monkeypatch.setattr(simbad, "_down_until", 0.0)
    r = resolve("HD 4925", rels["dr4"], rels)
    assert not r.ok and "name resolver (CDS Sesame/SIMBAD) is unavailable" in r.error
    assert "Enter a Gaia DR4 source_id" in r.error
    # Local designations still work while the service is down
    assert resolve("Gaia DR4 7", rels["dr4"], rels).source_id == 7


def test_search_flow(both, dr3_ids, dr4_ids, sesame):
    rels, settings = both
    client = TestClient(create_app(settings, releases=rels, warm_up=False))
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    sesame["HD 1"] = ["HD 1", f"Gaia DR3 {dr3_ids[4]}"]

    r = client.get("/dr4/?q=HD 1", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == f"/dr4/?source_id={other}&from=HD+1"
    html = client.get(r.headers["location"]).text
    assert "Resolved from “HD 1”." in html

    # Numeric query → canonical URL without "from"
    r = client.get(f"/dr4/?q={other}", follow_redirects=False)
    assert r.headers["location"] == f"/dr4/?source_id={other}"
    # Root and legacy links pass the query through to the default release
    r = client.get("/?q=HD 1", follow_redirects=False)
    assert r.headers["location"] == "/dr4/?q=HD+1"

    # Errors: shown on the landing page, with the query kept in the box
    html = client.get("/dr4/?q=nonexistent").text
    assert (
        "was not found by the name resolver" in html and 'value="nonexistent"' in html
    )

    data = client.get("/dr4/api/resolve", params={"q": f"Gaia DR3 {dr3_ids[4]}"}).json()
    assert data["source_id"] == str(other) and data["error"] is None
    assert (
        client.get("/dr4/api/resolve", params={"q": "nonexistent"}).json()["source_id"]
        is None
    )
