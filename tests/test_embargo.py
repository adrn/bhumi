"""DR4 embargo: hidden until BHUMI_DR4_PUBLIC_AT, then public with no restart."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from conftest import dr4_crossmatch_ids
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases

GO_LIVE = datetime(2026, 12, 2, 6, 0, tzinfo=timezone(timedelta(hours=-5)))


class FakeClock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture(scope="module")
def embargoed(dr3_root, dr4_root, vac_paths):
    settings = Settings(
        releases=("dr3", "dr4"), default_release="dr4",
        dr3_root=dr3_root, dr4_root=dr4_root,
        andrae_catalog=vac_paths[0], zhang_catalog=vac_paths[1],
        public_at={"dr4": GO_LIVE},
    )  # fmt: skip
    return settings, build_releases(settings)


def test_embargo_lifts_on_time(embargoed, dr3_ids, dr4_ids):
    settings, releases = embargoed
    clock = FakeClock(GO_LIVE - timedelta(seconds=1))
    client = TestClient(
        create_app(settings, releases=releases, warm_up=False, clock=clock)
    )
    _, dr4_id = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    dr3_id = int(dr3_ids[4])  # has a probable DR4 counterpart (dr4_id)

    hidden = [
        "/dr4",
        "/dr4/",
        f"/dr4/?source_id={dr4_id}",
        f"/dr4/api/source/{dr4_id}",
        f"/dr4/api/download/{dr4_id}",
        f"/dr4/api/notebook/{dr4_id}",
        "/static/dr4/cmd_density.json",
        "/static/dr3/../dr4/cmd_density.json",
    ]
    for path in hidden:
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 404, path
        assert r.headers["cache-control"] == "no-store"

    # Redirects go to DR3 and must not be cached past the go-live time
    r = client.get("/", follow_redirects=False)
    assert r.headers["location"] == "/dr3/"
    assert r.headers["cache-control"] == "no-store"
    r = client.get("/api/source/1", follow_redirects=False)
    assert r.headers["location"] == "/dr3/api/source/1"

    # DR3 pages: no DR4 tab, counterpart or link
    for path in ("/dr3/", f"/dr3/?source_id={dr3_id}"):
        html = client.get(path).text
        assert "DR4" not in html and "/dr4" not in html, path
        assert str(dr4_id) not in html
    assert client.get("/static/dr3/cmd_density.json").status_code == 200

    # DR3 search: DR4 designations are not mapped
    data = client.get("/dr3/api/resolve", params={"q": f"Gaia DR4 {dr4_id}"}).json()
    assert data["source_id"] is None and "not available" in data["error"]

    # Go-live: same app, no restart
    clock.now = GO_LIVE
    assert client.get("/", follow_redirects=False).headers["location"] == "/dr4/"
    assert client.get(f"/dr4/?source_id={dr4_id}").status_code == 200
    assert client.get(f"/dr4/api/source/{dr4_id}").status_code == 200
    assert client.get("/static/dr4/cmd_density.json").status_code == 200
    html = client.get(f"/dr3/?source_id={dr3_id}").text
    assert f"/dr4/?source_id={dr4_id}" in html
    data = client.get("/dr3/api/resolve", params={"q": f"Gaia DR4 {dr4_id}"}).json()
    assert data["source_id"] == str(dr3_id)


def test_no_embargo_by_default(embargoed):
    settings, releases = embargoed
    client = TestClient(
        create_app(replace(settings, public_at={}), releases=releases, warm_up=False)
    )
    assert client.get("/", follow_redirects=False).headers["location"] == "/dr4/"
    assert client.get("/static/dr4/cmd_density.json").status_code == 200


def test_public_at_from_env():
    env = {"BHUMI_RELEASES": "dr3,dr4", "BHUMI_DR4_PUBLIC_AT": "2026-12-02T06:00-05:00"}
    settings = Settings.from_env(env)
    assert settings.public_at["dr4"] == GO_LIVE
    assert settings.public_at["dr4"].astimezone(timezone.utc).hour == 11
    # Unset → the built-in DR4 go-live time; empty → public now
    assert Settings.from_env({}).public_at == {"dr4": GO_LIVE}
    assert Settings.from_env({"BHUMI_DR4_PUBLIC_AT": ""}).public_at == {}


@pytest.mark.parametrize(
    "value", ["2026-12-02T06:00:00", "Wednesday 6am", "2026-13-02"]
)
def test_public_at_rejects_ambiguous_times(value):
    with pytest.raises(ValueError, match="BHUMI_DR4_PUBLIC_AT"):
        Settings.from_env({"BHUMI_RELEASES": "dr3,dr4", "BHUMI_DR4_PUBLIC_AT": value})
