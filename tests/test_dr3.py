import numpy as np
import pytest

from bhumi.releases.dr3 import DR3Release
from bhumi.vac import ValueAddedCatalogs

# Keys every release must return from get_source (see releases/base.py)
NORMALIZED_SOURCE_KEYS = {
    "source_id", "ra", "dec", "l", "b", "parallax", "parallax_error",
    "parallax_over_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
    "radial_velocity", "radial_velocity_error", "phot_g_mean_mag",
    "phot_bp_mean_mag", "phot_rp_mean_mag", "ruwe", "has_rvs", "has_xp_continuous",
}  # fmt: skip


@pytest.fixture(scope="module")
def dr3(dr3_root, vac_paths):
    return DR3Release(dr3_root, vac=ValueAddedCatalogs(*vac_paths))


def test_get_source(dr3, dr3_ids):
    sid = int(dr3_ids[2])
    src = dr3.get_source(sid)
    assert set(src) >= NORMALIZED_SOURCE_KEYS
    assert src["source_id"] == sid
    assert isinstance(src["has_rvs"], bool)
    assert src["radial_velocity"] is not None
    # NaN → None
    assert dr3.get_source(int(dr3_ids[3]))["radial_velocity"] is None


def test_get_source_missing(dr3, dr3_ids):
    assert dr3.get_source(int(dr3_ids[0]) + 1) is None  # right file, absent id
    assert dr3.get_source(500 << 43) is None  # no file for pixel


def test_cmd_neighbors(dr3, dr3_ids):
    cmd = dr3.get_cmd_neighbors(int(dr3_ids[5]))
    assert cmd["n_stars"] == len(cmd["bp_rp"]) == len(cmd["abs_g"])
    assert cmd["n_stars"] < 50  # negative parallax star excluded
    # target with negative parallax has no CMD point
    assert dr3.get_cmd_neighbors(int(dr3_ids[0])) is None


def test_spectra(dr3, dr3_ids):
    sid_rvs = int(dr3_ids[2])  # even row: has RVS
    rvs = dr3.get_rvs_spectrum(sid_rvs)
    assert len(rvs["wavelength"]) == len(rvs["flux"]) == 2401
    src = dr3.get_source(int(dr3_ids[3]))
    assert dr3.get_rvs_spectrum(int(dr3_ids[3]), src) is None  # has_rvs False
    xp = dr3.get_xp_spectrum(int(dr3_ids[3]))
    assert len(xp["flux"]) == 343


def test_variability_reads_enum(dr3, dr3_ids):
    v = dr3.get_variability(int(dr3_ids[0]))
    assert v["best_class_name"] == "GALAXY"  # code 24, missing from the old table
    assert v["best_class_description"] == "Galaxy"
    assert v["best_class_score"] == pytest.approx(0.9)
    assert dr3.get_variability(int(dr3_ids[2]))["best_class_score"] is None
    assert dr3.get_variability(int(dr3_ids[10])) is None


def test_nss(dr3, dr3_ids):
    nss = dr3.get_nss_orbit(int(dr3_ids[3]))
    assert nss["period"] == 20.0 and nss["nss_solution_type"] == "Orbital"
    assert nss["semi_amplitude_primary"] is None
    assert dr3.get_nss_orbit(int(dr3_ids[4])) is None


def test_astro_params(dr3, dr3_ids):
    ap = dr3.get_astro_params(int(dr3_ids[1]))
    assert ap["teff_gspphot"] == 5000.0
    assert ap["logg_gspphot"] is None and ap["mass_flame"] is None


def test_vac(dr3, dr3_ids):
    sorted_ids = np.sort(dr3_ids[::2])
    vac = dr3.get_vac(int(sorted_ids[3]))
    assert vac["dr3_source_id"] == int(sorted_ids[3])
    assert vac["andrae"]["teff_xgboost"] == 5500.0
    assert vac["zhang"]["zhang_teff"] == pytest.approx(5600.0)
    assert vac["zhang"]["zhang_distance_kpc"] == pytest.approx(0.5)
    missing = sorted(set(dr3_ids.tolist()) - set(sorted_ids.tolist()))[0]
    vac = dr3.get_vac(missing)
    assert vac["andrae"] is None and vac["zhang"] is None


def test_random(dr3, dr3_ids):
    ids = set(dr3_ids.tolist())
    assert dr3.random_source_id("any") in ids
    assert dr3.random_source_id("spectra") in ids
    sid = dr3.random_source_id("orbit")
    assert sid in ids and dr3.get_source(sid)["parallax"] > 0


def test_warm_up_builds_indexes(dr3_root, vac_paths):
    rel = DR3Release(dr3_root, vac=ValueAddedCatalogs(*vac_paths))
    rel.warm_up()
    assert "_source_index" in rel.__dict__ and "_nss_index" in rel.__dict__
    assert rel.vac._andrae._file is not None


def test_rvs_params(dr3, dr3_ids):
    gsp = dr3.get_rvs_params(int(dr3_ids[0]))  # first source of a chunk
    assert gsp["parameters"][0]["value"] == "4800"
    assert gsp["parameters"][0]["lower"] == "4750"
    assert not gsp["parameters"][0]["calibrated"]  # DR3 has no calibrated columns
    (mg,) = gsp["abundances"]
    assert mg["label"] == "[Mg/Fe]" and mg["value"] == pytest.approx(0.25)
    assert mg["nlines"] == 3 and gsp["flame"] == []
    # DR3 flag definitions are not loaded: raw string only, no per-row quality
    assert gsp["flags_decoded"]["documented"] is False and "quality" not in mg
    assert dr3.get_rvs_params(int(dr3_ids[1])) is None  # no GSP-Spec solution
