import io

import h5py
import numpy as np
import pyarrow as pa
import pytest
from conftest import AL_NOISE_MAS
from fastapi.testclient import TestClient

from bhumi import ACKNOWLEDGEMENT, export
from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release


def _write(table, info=None):
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        export.write_table(f.create_group("t"), table, info)
    return h5py.File(io.BytesIO(buf.getvalue()), "r")["t"]


def test_write_table_dtypes():
    big = 150_000_000_000_000_000  # ns timestamps exceed float64 precision
    table = pa.table({
        "id": pa.array([big, big + 1], pa.int64()),
        "x": pa.array([1.5, None], pa.float64()),
        "n": pa.array([3, None], pa.int32()),
        "flag": pa.array([True, False]),
        "s": pa.array(["SB1", None]),
        "fixed": pa.array([[1.0, 2.0], [3.0, None]], pa.list_(pa.float64())),
        "ints": pa.array([[big, 1], [2, 3]], pa.list_(pa.int64())),
        "ragged": pa.array([[1.0], [2.0, 3.0]], pa.list_(pa.float64())),
        "names": pa.array([["a", "b"], ["c"]], pa.list_(pa.string())),
    })  # fmt: skip
    g = _write(table, {"x": ("An x value", "mas")})
    assert g["id"].dtype == np.int64 and g["id"][1] - g["id"][0] == 1  # exact
    assert np.isnan(g["x"][1]) and g["x"].attrs["description"] == "An x value"
    assert g["x"].attrs["unit"] == "mas"
    f32 = _write(pa.table({"f": pa.array([1.5, None], pa.float32())}))
    assert f32["f"].dtype == np.float32  # native precision kept
    assert (
        g["n"].dtype == float and np.isnan(g["n"][1]) and g["n"].attrs["nulls_as_nan"]
    )
    assert g["flag"].dtype == bool
    assert [v.decode() for v in g["s"][:]] == ["SB1", ""]
    assert g["fixed"].shape == (2, 2) and np.isnan(g["fixed"][1, 1])
    assert g["ints"].dtype == np.int64 and g["ints"][0, 0] == big  # exact in 2D too
    assert [list(r) for r in g["ragged"][:]] == [[1.0], [2.0, 3.0]]
    assert g["names"][0].decode() == '["a", "b"]'
    assert g.attrs["n_rows"] == 2


def test_write_mapping():
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        export.write_mapping(f.create_group("d"), {
            "a": 1.5, "b": None, "c": "text", "flag": True,
            "nested": {"x": 2}, "arr": [1.0, 2.0],
            "records": [{"label": "P", "period": 3.0}, {"label": "Q", "period": 4.0}],
        })  # fmt: skip
    d = h5py.File(io.BytesIO(buf.getvalue()), "r")["d"]
    assert d["a"][()] == 1.5 and "b" not in d and d["c"][()].decode() == "text"
    assert d["nested/x"][()] == 2 and list(d["arr"][:]) == [1.0, 2.0]
    assert list(d["records/period"][:]) == [3.0, 4.0]


@pytest.fixture(scope="module")
def dr4_file(dr4_root, dr4_ids):
    rel = DR4Release(dr4_root)
    data = export.build_hdf5(*rel.export_contents(int(dr4_ids[0])))
    return h5py.File(io.BytesIO(data), "r")


def test_export_contents(dr4_file, dr4_ids):
    f = dr4_file
    assert f.attrs["source_id"] == dr4_ids[0] and f.attrs["release"] == "Gaia DR4"
    assert f.attrs["acknowledgement"] == ACKNOWLEDGEMENT
    for path in [
        "gaia_source", "derived", "derived/galactocentric", "derived/orbit",
        "derived/periods", "derived/gspspec_flags", "spectra/rvs_mean",
        "spectra/rvs_epoch", "timeseries/epoch_photometry",
        "timeseries/epoch_rv_single", "timeseries/epoch_astrometry",
        "timeseries/epoch_astrometry_residuals", "astrophysical_parameters/ap_rvs",
        "astrophysical_parameters/ap_chem", "nss/two_body_orbit", "nss/masses",
        "variability/vari_eclipsing_binary", "crossmatch/dr3_neighbourhood",
    ]:  # fmt: skip
        assert path in f, path
    assert "vac" not in f and "actions" not in f  # no value-added catalogs
    assert f["gaia_source"].attrs["source_table"] == "GaiaSource"
    assert f["gaia_source/source_id"][0] == dr4_ids[0]

    # Epoch spectra: time order, 2D flux, joined RVs, wavelength grid
    ep = f["spectra/rvs_epoch"]
    assert list(ep["obs_time_rv"][:]) == [1800.0, 2225.0, 3000.0]
    assert ep["flux"].shape == (3, 961)
    rv = ep["epoch_radial_velocity"][:]
    assert list(rv[:2]) == [10.0, 10.0] and np.isnan(rv[2])
    assert len(f["spectra/rvs_epoch_wavelength/wavelength"]) == 961

    # Derived: corrected parallax, periods, decoded flags, AL residuals
    assert f["derived/parallax_corrected"][()]
    assert set(f["derived/periods/label"].asstr()[:]) == {
        "NSS SB1 orbit",
        "Eclipsing binary",
    }
    names = f["derived/gspspec_flags/parameters/name"].asstr()[:]
    assert list(names[:3]) == ["vbroadT", "vbroadG", "vbroadM"]
    res = f["timeseries/epoch_astrometry_residuals"]
    used = res["used_by_agis"][:]
    assert np.std(res["al_residual_mas"][:][used]) == pytest.approx(
        AL_NOISE_MAS, rel=0.3
    )
    assert f["timeseries/epoch_astrometry/centroid_pos_al"].shape[1] == 10


def test_export_minimal_and_unknown(dr4_root, dr4_ids):
    rel = DR4Release(dr4_root)
    root, items = rel.export_contents(int(dr4_ids[9]))  # no optional data
    assert set(items) == {"gaia_source", "derived"}
    assert rel.export_contents(int(dr4_ids[0]) + 1) is None


def test_download_endpoint(dr3_root, dr4_root, dr3_ids, dr4_ids):
    settings = Settings(releases=("dr3", "dr4"), default_release="dr4",
                        dr3_root=dr3_root, dr4_root=dr4_root)  # fmt: skip
    client = TestClient(
        create_app(settings, releases=build_releases(settings), warm_up=False)
    )
    r = client.get(f"/dr4/api/download/{dr4_ids[0]}")
    assert r.status_code == 200 and r.headers["content-type"] == "application/x-hdf5"
    assert f'filename="gaia_dr4_{dr4_ids[0]}.h5"' in r.headers["content-disposition"]
    assert "gaia_source" in h5py.File(io.BytesIO(r.content), "r")
    assert client.get(f"/dr4/api/download/{dr4_ids[0] + 1}").status_code == 404
    assert client.get(f"/dr3/api/download/{dr3_ids[2]}").status_code == 404
    assert "Download data (HDF5)" in client.get(f"/dr4/?source_id={dr4_ids[0]}").text
    assert (
        "Download data (HDF5)" not in client.get(f"/dr3/?source_id={dr3_ids[2]}").text
    )
