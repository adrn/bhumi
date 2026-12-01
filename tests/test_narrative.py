"""Source description at the top of the page (bhumi.narrative)."""

import pytest

from bhumi import narrative as nar


@pytest.mark.parametrize(
    "teff, logg, expected",
    [
        (4600, 2.0, "K giant"),
        (4800, 2.5, "red-clump giant"),
        (5700, 4.4, "G dwarf"),
        (8500, 4.1, "A-type main-sequence star"),
        (3400, 4.8, "M dwarf"),
        (5000, 3.5, "K subgiant"),
        (12000, 8.0, "white dwarf"),
        (15000, 3.2, "B-type giant"),
    ],
)
def test_stellar_type(teff, logg, expected):
    assert nar.stellar_type(teff, logg) == expected


@pytest.mark.parametrize(
    "phrase, art",
    [("M dwarf", "an"), ("F dwarf", "an"), ("K giant", "a"), ("A-type giant", "an"),
     ("metal-poor K giant", "a"), ("red-clump giant", "a"), ("eclipsing", "an")],
)  # fmt: skip
def test_article(phrase, art):
    assert nar.article(phrase) == art


def test_metallicity_words():
    assert nar.metallicity_word(0.0) is None
    assert nar.metallicity_word(-0.7) == "mildly metal-poor"
    assert nar.metallicity_word(-1.5) == "metal-poor"
    assert nar.metallicity_word(-2.5) == "very metal-poor"
    assert nar.metallicity_word(0.3) == "metal-rich"


ZHANG = {"zhang_teff": 4571.3, "zhang_logg": 2.05, "zhang_feh": -0.42,
         "zhang_distance_kpc": 1.207, "quality_flags": 0}  # fmt: skip
ANDRAE = {"teff_xgboost": 5000.0, "logg_xgboost": 3.0, "mh_xgboost": -0.1}
PIPE = {"teff": 5800.0, "logg": 4.4, "mh": 0.0, "origin": "Gaia DR4 pipeline, <b>x</b>"}
GSPSPEC = {"parameters": [{"key": "teff", "number": 4555.0},
                          {"key": "logg", "number": 2.07},
                          {"key": "mh", "number": -0.49}]}  # fmt: skip


def test_parameter_priority():
    assert "RVS" in nar.pick_stellar_params(GSPSPEC, ZHANG, ANDRAE, PIPE)["origin"]
    assert "Zhang" in nar.pick_stellar_params(None, ZHANG, ANDRAE, PIPE)["origin"]
    bad = {**ZHANG, "quality_flags": 8}
    assert "Andrae" in nar.pick_stellar_params(None, bad, ANDRAE, PIPE)["origin"]
    assert "pipeline" in nar.pick_stellar_params(None, None, None, PIPE)["origin"]
    assert nar.pick_stellar_params(None, None, None, {"teff": None}) is None


def test_what_sentence_and_distances():
    stellar = nar.pick_stellar_params(None, ZHANG, None, None)
    text = nar.describe_source(
        {"distance_kpc": 1.21, "phot_g_mean_mag": 11.27}, stellar
    )
    assert text.startswith(
        "A K giant (T<sub>eff</sub> ≈ 4571 K, log g ≈ 2.05, [Fe/H] ≈ −0.42;"
    )
    assert "about 1.21 kpc away, G = 11.3." in text
    # no parallax distance → Zhang's spectrophotometric one
    text = nar.describe_source({"distance_kpc": None}, stellar)
    assert "1.21 kpc away (spectrophotometric distance)" in text
    text = nar.describe_source({"distance_kpc": 0.0123, "phot_g_mean_mag": 3.5})
    assert text == "A source about 12 pc away, G = 3.5."
    assert nar.describe_source({"distance_kpc": None, "phot_g_mean_mag": 18.0}) is None


def test_values_are_escaped():
    stellar = nar.pick_stellar_params(None, None, None, PIPE)
    text = nar.describe_source({"distance_kpc": None}, stellar)
    assert "&lt;b&gt;x&lt;/b&gt;" in text and "<b>" not in text


def _orbit(vphi, ecc, zmax):
    return {"cylindrical": {"v_phi_km_s": vphi}}, {
        "eccentricity": ecc,
        "zmax_kpc": zmax,
    }


def test_orbit_sentences():
    g, p = _orbit(-230, 0.08, 0.3)
    text = nar.describe_source(
        {}, galcen=g, orbit_params=p, binding={"status": "bound"}
    )
    assert text == (
        "Its orbit is nearly circular (e ≈ 0.08) and stays within 0.3 kpc of the "
        "Galactic plane, typical of the thin disk."
    )
    g, p = _orbit(50, 0.85, 12.0)
    text = nar.describe_source({}, galcen=g, orbit_params=p)
    assert "retrograde, highly eccentric (e ≈ 0.85) and reaches 12.0 kpc" in text
    assert "stellar halo" in text
    g, p = _orbit(-200, 0.35, 1.8)
    assert "thick disk" in nar.describe_source({}, galcen=g, orbit_params=p)

    binding = {"status": "marginal", "v_tot_km_s": 561.3, "v_esc_km_s": 573.0}
    text = nar.describe_source({}, galcen=g, orbit_params=p, binding=binding)
    assert "(561 km/s) is close to the escape speed here (573 km/s)" in text
    binding["status"] = "unbound"
    assert "would be unbound" in nar.describe_source({}, binding=binding)


def test_binary_and_variability():
    nss = {"nss_solution_type": "EclipsingBinary", "period": 3.2149}
    vari = {"best_class_name": "ECL", "best_class_score": 0.9}
    text = nar.describe_source({}, nss_orbit=nss, variability=vari)
    assert text == "Gaia finds it to be an eclipsing binary with a period of 3.21 days."
    text = nar.describe_source(
        {}, nss_orbit={"nss_solution_type": "SB1", "period": 412.6}
    )
    assert "single-lined spectroscopic binary with a period of 413 days" in text
    assert nar.describe_source({}, nss_orbit={"nss_solution_type": "Pulsation"}) is None
    text = nar.describe_source(
        {}, variability={"best_class_name": "RR", "best_class_score": 0.71}
    )
    assert text == "Gaia classifies it as an RR Lyrae star (score 0.71)."
    low = {"best_class_name": "RR", "best_class_score": 0.3}
    assert nar.describe_source({}, variability=low) is None
    unknown = {"best_class_name": "None", "best_class_score": 0.9}
    assert nar.describe_source({}, variability=unknown) is None
