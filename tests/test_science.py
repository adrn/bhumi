import numpy as np
import pytest

from bhumi import science
from bhumi.gspspec import abundance_keys, abundance_label


def _src(**kw):
    base = dict(
        source_id=1, ra=10.0, dec=20.0, parallax=2.0, parallax_error=0.1,
        pmra=5.0, pmra_error=0.1, pmdec=-3.0, pmdec_error=0.1,
        radial_velocity=12.0, radial_velocity_error=1.0,
    )  # fmt: skip
    base.update(kw)
    return base


def test_galcen_frame():
    f = science.GALCEN_FRAME
    assert f.galcen_distance.to_value("kpc") == pytest.approx(8.275)
    assert f.galcen_v_sun.d_xyz.to_value("km/s") == pytest.approx([8.4, 251.8, 8.4])


@pytest.mark.parametrize(
    "plx, err, has_6d, reason",
    [
        (2.0, 0.1, True, None),  # S/N 20
        (2.0, 0.5, False, "S/N = 4.0"),  # S/N 4
        (-1.0, 0.1, False, "missing or non-positive"),
    ],
)
def test_has_6d_requires_parallax_snr(plx, err, has_6d, reason):
    d = science.compute_derived_quantities(_src(parallax=plx, parallax_error=err))
    assert d["has_6d"] is has_6d
    if reason is None:
        assert d["orbit_skipped_reason"] is None
    else:
        assert reason in d["orbit_skipped_reason"]
        assert (
            science.compute_orbit(d) is None
            and science.compute_galactocentric(d) is None
        )


def test_no_rv_no_orbit_message():
    d = science.compute_derived_quantities(_src(radial_velocity=None))
    assert not d["has_6d"] and d["orbit_skipped_reason"] is None


def test_cmd_background_parallax_snr_cut():
    ids = np.arange(6)
    plx = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    snr = np.array([2.0, 10.0, 3.0, 20.0, np.nan, 6.0])  # target (id 0) has low S/N
    mags = np.full(6, 15.0)
    cmd = science.cmd_from_arrays(
        0, ids, plx, mags, mags + 0.5, mags - 0.5, parallax_snr=snr
    )
    assert cmd["n_stars"] == 4  # target + ids 1, 3, 5
    # Without S/N info every positive-parallax star is kept
    assert (
        science.cmd_from_arrays(0, ids, plx, mags, mags + 0.5, mags - 0.5)["n_stars"]
        == 6
    )


def test_abundance_labels_and_order():
    cols = ["zrfe_gspspec", "fem_gspspec", "mgfe_gspspec", "teff_gspspec",
            "feiim_gspspec", "kfe_gspspec", "xyzfe_gspspec_lower",
            "flags_gspspec", "logchisq_gspspec", "cn0ew_gspspec", "dibew_gspspec"]  # fmt: skip
    assert abundance_keys(cols) == ["fem", "feiim", "mgfe", "kfe", "zrfe"]
    assert [abundance_label(k) for k in ("fem", "feiim", "mgfe", "kfe")] == [
        "[Fe/M]", "[Fe II/M]", "[Mg/Fe]", "[K/Fe]"
    ]  # fmt: skip


def test_kepler_rv_circular_and_mean():
    t = np.linspace(0, 10, 7)
    v = science.kepler_rv(t, 10.0, 0.0, 0.0, 0.0, 5.0, 3.0)
    assert v == pytest.approx(3.0 + 5.0 * np.cos(2 * np.pi * t / 10.0))
    # The time-average of any Keplerian RV curve is the systemic velocity
    tt = np.linspace(0, 30, 300_001)
    for e, w in [(0.3, 45.0), (0.8, 200.0)]:
        v = science.kepler_rv(tt, 30.0, 5.0, e, w, 20.0, -7.0)
        assert v.mean() == pytest.approx(-7.0, abs=0.01)
        # extremes are gamma + K (1 + e cos w) and gamma - K (1 - e cos w)
        ecw = e * np.cos(np.deg2rad(w))
        assert v.max() == pytest.approx(-7.0 + 20.0 * (1 + ecw), abs=0.01)
        assert v.min() == pytest.approx(-7.0 - 20.0 * (1 - ecw), abs=0.01)


def _star(**kw):
    """A disk-like star near the Sun with 6D data (bhumi normalized record)."""
    src = {
        "source_id": 42, "ra": 120.0, "dec": -20.0,
        "parallax": 2.0, "parallax_error": 0.02,
        "pmra": -10.0, "pmra_error": 0.02, "pmdec": 5.0, "pmdec_error": 0.02,
        "radial_velocity": 20.0, "radial_velocity_error": 0.5,
    }  # fmt: skip
    src.update(kw)
    return science.compute_derived_quantities(src)


def test_measurement_samples_reproducible_and_correlated():
    src = _star(parallax_error=0.2, pmra_error=0.2, parallax_pmra_corr=0.9)
    a = science.sample_measurements(src, 2000)
    b = science.sample_measurements(src, 2000)
    np.testing.assert_array_equal(a["pmra"], b["pmra"])
    assert np.corrcoef(a["parallax"], a["pmra"])[0, 1] > 0.8
    # missing correlations → independent
    c = science.sample_measurements(_star(parallax_error=0.2, pmra_error=0.2), 2000)
    assert abs(np.corrcoef(c["parallax"], c["pmra"])[0, 1]) < 0.1


def test_galactocentric_ranges_bracket_values():
    gc = science.compute_galactocentric(_star())
    for group in ("cartesian", "cylindrical", "spherical"):
        for key, value in gc[group].items():
            lo, hi = gc["uncertainty"][group][key]
            assert lo <= value <= hi or abs(value - lo) < 0.05, (group, key)


def test_bound_orbit_and_uncertainty():
    src = _star()
    orbit = science.compute_orbit(src)
    assert orbit["binding"]["status"] == "bound"
    assert orbit["binding"]["v_tot_km_s"] < orbit["binding"]["v_esc_km_s"]
    unc = science.compute_orbit_uncertainty(src, n=20)
    assert unc["unbound_fraction"] == 0 and unc["no_turnaround_fraction"] == 0
    p16, p50, p84 = unc["params"]["eccentricity"]
    assert p16 <= orbit["params"]["eccentricity"] + 0.01 and p84 >= p16


def test_unbound_orbit_is_flagged_and_json_safe():
    src = _star(radial_velocity=1000.0)
    orbit = science.compute_orbit(src)
    assert orbit["binding"]["status"] == "unbound"
    assert orbit["binding"]["energy_km2_s2"] > 0
    assert all(v is None for v in orbit["params"].values())
    unc = science.compute_orbit_uncertainty(src, n=20)
    assert unc["unbound_fraction"] == 1.0
    assert all(v is None for v in unc["params"].values())
    text = science.generate_narrative(None, None, orbit["params"], "unbound")
    assert "unbound orbit" in text
