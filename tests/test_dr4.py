import numpy as np
import pytest
from conftest import AL_NOISE_MAS, DR4_PLX_BIAS, dr4_crossmatch_ids
from fastapi.testclient import TestClient

from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release
from bhumi.vac import ValueAddedCatalogs
from test_dr3 import NORMALIZED_SOURCE_KEYS


@pytest.fixture(scope="module")
def dr4(dr4_root, vac_paths):
    return DR4Release(dr4_root, vac=ValueAddedCatalogs(*vac_paths))


@pytest.fixture(scope="module")
def both(dr3_root, dr4_root, vac_paths):
    settings = Settings(
        releases=("dr3", "dr4"),
        default_release="dr4",
        dr3_root=dr3_root,
        dr4_root=dr4_root,
        andrae_catalog=vac_paths[0],
        zhang_catalog=vac_paths[1],
    )
    return build_releases(settings), settings


def test_get_source_normalized(dr4, dr4_ids):
    for sid in dr4_ids:  # both GaiaSource files / sectors
        src = dr4.get_source(int(sid))
        assert set(src) >= NORMALIZED_SOURCE_KEYS
        assert src["source_id"] == sid and src["ref_epoch"] == 2017.5
        assert src["has_xp_continuous"] is False
    assert dr4.get_source(int(dr4_ids[0]) + 1) is None
    assert dr4.get_source(5000 << 43) is None  # region not in the mirror


def test_cmd_and_rvs(dr4, dr4_ids):
    cmd = dr4.get_cmd_neighbors(int(dr4_ids[1]))
    assert cmd is not None and 1 <= cmd["n_stars"] <= 4  # one row group
    rvs = dr4.get_rvs_spectrum(int(dr4_ids[0]))
    assert len(rvs["wavelength"]) == len(rvs["flux"]) == 961
    assert rvs["wavelength"][0] == 846.0 and rvs["wavelength"][-1] == 870.0
    assert dr4.get_rvs_spectrum(int(dr4_ids[1])) is None


def test_astro_params_rows_escape_origin(dr4, dr4_ids):
    ap = dr4.get_astro_params(int(dr4_ids[0]))
    labels = [str(r["label"]) for r in ap["rows"]]
    assert labels[0] == "T<sub>eff</sub> (&lt;b&gt;Aeneas&lt;/b&gt;)"
    assert not any("[M/H]" in lbl for lbl in labels)  # NaN omitted


def test_variability_and_nss_pick_best(dr4, dr4_ids):
    v = dr4.get_variability(int(dr4_ids[3]))
    assert v["best_class_name"] == "ECL" and v["best_class_score"] == pytest.approx(0.9)
    nss = dr4.get_nss_orbit(int(dr4_ids[4]))
    assert nss["nss_solution_type"] == "Orbital" and nss["n_solutions"] == 2
    assert dr4.get_nss_orbit(int(dr4_ids[0]))["nss_solution_type"] == "SB1"
    assert nss["semi_amplitude_primary"] is None
    assert dr4.get_variability(int(dr4_ids[0])) is None


def test_crossmatch_and_vac(dr4, dr4_ids, dr3_ids):
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    xm = dr4.get_crossmatch(other)
    assert xm["release"] == "dr3" and len(xm["matches"]) == 2
    assert xm["best"]["source_id"] == int(
        dr3_ids[4]
    )  # the probable match is ranked first
    assert xm["best"]["angular_distance_mas"] == pytest.approx(1.2)
    assert dr4.dr3_source_id_for(other) == int(dr3_ids[4])
    assert dr4.dr3_source_id_for(same) == same
    vac = dr4.get_vac(same)  # VAC lookup goes through the matched DR3 id
    assert vac["dr3_source_id"] == same
    no_match = next(int(s) for s in dr4_ids if int(s) not in (same, other))
    assert dr4.get_crossmatch(no_match) is None
    assert dr4.get_vac(no_match)["andrae"] is None


def test_dr3_links_forward_to_dr4(both, dr4_ids, dr3_ids):
    releases, _ = both
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)
    dr3 = releases["dr3"]
    assert dr3.has("crossmatch")
    xm = dr3.get_crossmatch(int(dr3_ids[4]))
    assert xm["release"] == "dr4" and xm["best"]["source_id"] == other
    assert dr3.get_crossmatch(int(dr3_ids[2]))["best"]["source_id"] == same
    assert dr3.get_crossmatch(int(dr3_ids[1])) is None
    # DR3 alone has no cross-match capability
    alone = build_releases(Settings(dr3_root=dr3.root))["dr3"]
    assert not alone.has("crossmatch")


def test_epoch_photometry(dr4, dr4_ids):
    ts = dr4.get_timeseries("epoch_phot", int(dr4_ids[2]))
    (panel,) = ts["panels"]
    names = [s["name"] for s in panel["series"]]
    assert names == ["G", "BP", "RP"] and panel["invert_y"]
    g, bp = panel["series"][0], panel["series"][1]
    assert len(g["x"]) == 20 and len(bp["x"]) == 19  # NaN BP dropped
    assert g["y_err"][0] == pytest.approx(2.5 / np.log(10) / 100, abs=1e-4)
    assert dr4.get_timeseries("epoch_phot", int(dr4_ids[8])) is None


def test_epoch_rv(dr4, dr4_ids):
    ts = dr4.get_timeseries("epoch_rv", int(dr4_ids[0]))
    s = ts["panels"][0]["series"][0]
    assert len(s["x"]) == 5 and s["flagged"] == [False, True, False, False, False]
    # transits exist but none valid → explanatory note, no panels
    ts = dr4.get_timeseries("epoch_rv", int(dr4_ids[2]))
    assert ts["panels"] == [] and ts["n_points"] == 0
    assert ts["note"] == "5 RVS transit(s), none with a valid radial velocity."
    # no RVS transits at all → None (block hidden)
    assert dr4.get_timeseries("epoch_rv", int(dr4_ids[8])) is None


def test_epoch_rv_sb2(dr4, dr4_ids):
    ts = dr4.get_timeseries("epoch_rv", int(dr4_ids[3]))
    series = {s["name"]: s for s in ts["panels"][0]["series"]}
    assert set(series) == {"Primary", "Secondary"}
    assert series["Primary"]["y"] == [20.0, -20.0, 15.0, -15.0]
    assert series["Secondary"]["flagged"] == [False, False, True]  # NaN RV dropped


def test_rvs_params(dr4, dr4_ids):
    gsp = dr4.get_rvs_params(int(dr4_ids[0]))
    params = {str(p["label"]): p for p in gsp["parameters"]}
    assert (
        params["T<sub>eff</sub>"]["value"] == "5100"
        and params["T<sub>eff</sub>"]["calibrated"]
    )
    assert params["log g"]["value"] == "2.50" and not params["log g"]["calibrated"]
    assert "[M/H]" not in params  # NaN omitted
    assert gsp["flame"][0]["label"] == "Mass" and gsp["flame"][0]["value"] == "1.20"
    ab = {a["label"]: a for a in gsp["abundances"]}
    assert list(ab) == [
        "[Fe/M]",
        "[Mg/Fe]",
        "[Ce/Fe]",
    ]  # display order; Zr all-NaN dropped
    assert ab["[Mg/Fe]"]["value"] == pytest.approx(0.28) and ab["[Mg/Fe]"]["calibrated"]
    assert ab["[Mg/Fe]"]["nlines"] == 4
    assert ab["[Ce/Fe]"]["value"] is None and ab["[Ce/Fe]"][
        "upper_limit"
    ] == pytest.approx(0.8)
    assert len(gsp["flags"]) == 59 and gsp["flags_decoded"]["documented"]
    notable = [
        f["name"] for f in gsp["flags_decoded"]["parameters"] if f["level"] != "ok"
    ]
    assert notable == ["fluxNoise", "loggCalibFlag"]
    assert (
        ab["[Mg/Fe]"]["quality"]["uplim"] == "1"
        and ab["[Mg/Fe]"]["quality"]["level"] == "caution"
    )
    assert ab["[Ce/Fe]"]["quality"]["level"] == "filter"
    assert gsp["flame_flags"]["raw"] == "1010"
    assert dr4.get_rvs_params(int(dr4_ids[1])) is None


def test_epoch_astrometry_residuals_match_noise(dr4, dr4_ids):
    """Fixture abscissae = catalog model + N(0, 0.2 mas): residuals recover the noise."""
    ts = dr4.get_timeseries("epoch_astrom", int(dr4_ids[1]))
    assert len(ts["panels"]) == 2
    s = ts["panels"][0]["series"][0]
    y = np.array(s["y"], dtype=float)
    flagged = np.array(s["flagged"])
    assert len(y) == 150 and flagged.sum() == 15  # sky-mapper CCDs
    assert np.std(y[~flagged]) == pytest.approx(AL_NOISE_MAS, rel=0.25)
    assert abs(np.mean(y[~flagged])) < 0.1
    assert np.all(np.abs(y[flagged] - 50) < 2)  # off-model SM points kept, flagged
    # x axis is barycentric time in days since J2010
    assert min(s["x"]) == pytest.approx(1700 + 1.5e11 / 86400e9, abs=1e-3)


def test_random(dr4, dr4_ids):
    ids = set(dr4_ids.tolist())
    for kind in ("any", "spectra", "orbit"):
        assert dr4.random_source_id(kind) in ids


def test_dr4_pages(both, dr4_ids, dr3_ids):
    releases, settings = both
    client = TestClient(create_app(settings, releases=releases, warm_up=False))
    assert client.get("/", follow_redirects=False).headers["location"] == "/dr4/"
    same, other = dr4_crossmatch_ids(dr4_ids, dr3_ids)

    html = client.get(f"/dr4/?source_id={other}").text
    assert "Gaia DR3 counterpart:" in html
    assert f'href="/dr3/?source_id={dr3_ids[4]}"' in html
    assert "Value-added catalog values are for the matched Gaia DR3 source" in html
    assert "(&lt;b&gt;Aeneas&lt;/b&gt;)" in html  # escaped, not rendered as markup
    narrative = html.split('<div class="narrative">')[1].split("</div>")[0]
    assert "T<sub>eff</sub> ≈" in narrative and "<b>Aeneas" not in narrative
    assert 'id="ts-epoch_astrom"' in html and 'id="xp-section"' not in html

    html = client.get(f"/dr4/?source_id={dr4_ids[0]}").text
    assert "RVS Spectroscopy (GSP-Spec)" in html and 'id="abundance-data"' in html
    assert "&lt; +0.80" in html  # Ce upper limit
    assert "GSP-Spec quality flags" in html and "fluxNoise = 1" in html
    assert "UL 1 · σ 0" in html  # Mg abundance flags column
    assert "character 59 = 9 is not defined" in html
    assert "FLAME flags" in html
    assert "Zero-point corrected (bias -0.0300 mas" in html

    html = client.get(f"/dr3/?source_id={dr3_ids[4]}").text
    assert "Gaia DR4 counterpart:" in html
    assert f'href="/dr4/?source_id={other}"' in html

    for ep in ["source", "cmd"]:
        assert client.get(f"/dr4/api/{ep}/{other}").status_code == 200, ep
    dr4 = releases["dr4"]
    with_rv = next(int(s) for s in dr4_ids if dr4.get_source(int(s))["radial_velocity"])
    without_rv = next(
        int(s) for s in dr4_ids if dr4.get_source(int(s))["radial_velocity"] is None
    )
    for ep in ["kinematics", "orbit"]:
        assert client.get(f"/dr4/api/{ep}/{with_rv}").status_code == 200, ep
        assert client.get(f"/dr4/api/{ep}/{without_rv}").status_code == 404, ep
    assert client.get(f"/dr4/api/xp/{other}").status_code == 404
    r = client.get(f"/dr4/api/timeseries/epoch_phot/{dr4_ids[0]}")
    assert r.status_code == 200 and r.json()["kind"] == "epoch_phot"


def test_parallax_zero_point_correction(dr4, dr4_ids):
    src = dr4.get_source(int(dr4_ids[0]))
    assert src["parallax_corrected"] and src["parallax_bias"] == pytest.approx(
        DR4_PLX_BIAS
    )
    assert src["parallax"] == pytest.approx(src["parallax_catalog"] - DR4_PLX_BIAS)
    assert src["parallax_over_error"] == pytest.approx(src["parallax"] / 0.05)
    # Distances use the corrected parallax
    from bhumi import science

    d = science.compute_derived_quantities(src)
    assert d["distance_kpc"] == pytest.approx(1 / src["parallax"], rel=1e-3)
    # Null bias → uncorrected
    last = dr4.get_source(int(dr4_ids[-1]))
    assert (
        not last["parallax_corrected"] and last["parallax"] == last["parallax_catalog"]
    )


def test_periods(dr4, dr4_ids):
    periods = {p["label"]: p for p in dr4.get_periods(int(dr4_ids[0]))}
    assert set(periods) == {"NSS SB1 orbit", "Eclipsing binary"}
    sb1 = periods["NSS SB1 orbit"]
    assert sb1["period"] == 30.0
    assert sb1["t0"] == pytest.approx(5.0 + 7.5 * 365.25)  # J2017.5 → J2010 days
    assert sb1["model"]["K1"] == 20.0 and sb1["model"]["K2"] is None
    assert periods["Eclipsing binary"]["period"] == 2.0
    # Incomplete elements: period usable for folding, but no RV model
    p4 = {p["label"]: p for p in dr4.get_periods(int(dr4_ids[4]))}
    assert p4["NSS SB1 orbit"]["model"] is None and "NSS Orbital orbit" in p4
    assert dr4.get_periods(int(dr4_ids[1])) == []


def test_rv_model_overlay_and_folding_metadata(dr4, dr4_ids):
    from bhumi import science

    ts = dr4.get_timeseries("epoch_rv", int(dr4_ids[0]))
    assert ts["n_points"] == 5  # data only
    assert [p["label"] for p in ts["periods"]] == ["NSS SB1 orbit", "Eclipsing binary"]
    assert "model" not in ts["periods"][0]  # elements stay server-side
    (panel,) = ts["panels"]
    assert panel["time_axis"]
    (model,) = [s for s in panel["series"] if s.get("mode") == "lines"]
    assert model["period_id"] == ts["periods"][0]["id"]
    # phase 0 is periastron (t = t0): compare with the model evaluated there
    expected = science.kepler_rv([0.0], 30.0, 0.0, 0.3, 45.0, 20.0, 10.0)[0]
    assert model["phase_y"][0] == pytest.approx(expected, abs=1e-3)
    assert min(model["x"]) < min(panel["series"][0]["x"])  # spans the data

    astrom = dr4.get_timeseries("epoch_astrom", int(dr4_ids[0]))
    assert [p["time_axis"] for p in astrom["panels"]] == [True, False]
    assert dr4.get_timeseries("epoch_phot", int(dr4_ids[1]))["periods"] == []
