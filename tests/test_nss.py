import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from bhumi import nss
from bhumi.app import create_app
from bhumi.config import Settings
from bhumi.releases import build_releases
from bhumi.releases.dr4 import DR4Release
from bhumi.storage.parquet_table import ParquetTable


@pytest.fixture(scope="module")
def dr4(dr4_root):
    return DR4Release(dr4_root)


def test_format_helpers():
    assert nss.format_value(None) is None and nss.format_value(math.nan) is None
    assert nss.format_value(True) == "yes" and nss.format_value(3) == "3"
    assert nss.format_value(1234567.891) == "1.23457e+06"
    assert (
        nss.format_value([1.0, 2.0]) == "1, 2"
        and nss.format_value(list(range(9))) == "[9 values]"
    )
    assert nss.pretty_unit("km.s**-1") == "km/s" and nss.pretty_unit("solMass") == "M☉"
    assert nss.pretty_unit("'dex'") == "dex" and nss.pretty_unit(None) == ""
    row = {
        "period": 10.0,
        "period_error": 0.5,
        "m1": 1.0,
        "m1_lower": 0.9,
        "m1_upper": 1.1,
    }
    assert nss._with_uncertainty(row, "period") == "10.00 ± 0.50"
    assert nss._with_uncertainty(row, "m1") == "1.00 (0.90, 1.10)"
    # Rounded to the uncertainty: error to 2 significant figures
    real = {"p": 74.6635, "p_error": 0.0679789, "q": 3483.38, "q_error": 1146.2,
            "m": 1.88696, "m_lower": 1.82274, "m_upper": 1.95011}  # fmt: skip
    assert (
        nss._with_uncertainty(real, "p") == "74.663 ± 0.068"
    )  # 74.6635 is 74.66349… in binary
    assert nss._with_uncertainty(real, "q") == "3483 ± 1146"
    assert nss._with_uncertainty(real, "m") == "1.887 (1.823, 1.950)"
    rows = nss.field_rows({**row, "solution_id": 1, "corr_vec": [1.0], "x": None}, {})
    assert [r["name"] for r in rows] == ["period", "m1"]  # errors folded, skips applied


def test_get_nss_solutions_and_masses(dr4, dr4_ids):
    out = dr4.get_nss(int(dr4_ids[0]))
    (sol,) = out["solutions"]
    assert sol["solution_type"] == "SB1"
    assert sol["description"] == "Single Lined Spectroscopic binary model"
    assert {r["name"] for r in sol["key"]} >= {
        "period",
        "eccentricity",
        "semi_amplitude_primary",
    }
    (m,) = out["masses"]
    assert m["key"][0] == {
        "name": "m1",
        "label": "Primary mass",
        "value": "1.10 (1.00, 1.20)",
        "unit": "",
    }
    assert "m2" not in {r["name"] for r in m["key"]}  # NaN omitted
    assert len(dr4.get_nss(int(dr4_ids[4]))["solutions"]) == 2
    assert dr4.get_nss(int(dr4_ids[1])) is None


def test_get_nss_pairs_both_roles(dr4, dr4_ids):
    a, b = int(dr4_ids[5]), int(dr4_ids[6])
    (p,) = dr4.get_nss(a)["pairs"]
    assert (p["kind"], p["role"], p["companion"]) == ("resolved", "primary", b)
    assert p["description"].startswith("A resolved pair with common parallax")
    assert p["key"][0]["value"] == "517.70 ± 0.50"
    assert dr4.get_nss(a)["multiplicity"] == {
        "number_of_pairs": 1,
        "related_sources": [b],
    }
    (q,) = dr4.get_nss(b)["pairs"]  # found by scanning source_id_secondary
    assert (q["role"], q["companion"]) == ("secondary", a)
    (o,) = dr4.get_nss(int(dr4_ids[7]))["pairs"]
    assert (o["kind"], o["companion"], o["solution_type"]) == (
        "optical",
        int(dr4_ids[8]),
        None,
    )


def test_field_info_tolerates_malformed_votable(tmp_path):
    """Real DR4 footers are sometimes not well-formed XML."""
    votable = (
        '<VOTABLE><TABLE><FIELD name="period" unit="d" datatype="double">'
        "<DESCRIPTION>Orbital Period</DESCRIPTION></FIELD>"
        '<FIELD name="flag" datatype="int"><DESCRIPTION>A &amp; B</DESCRIPTION></FIELD>'
        "<GROUP><unclosed></TABLE></VOTABLE>"
    )
    table = pa.table({"source_id": [1], "period": [2.0], "flag": [0]})
    table = table.replace_schema_metadata({"IVOA.VOTable-Parquet.content": votable})
    d = tmp_path / "T" / "data" / "region=000" / "sector_001"
    d.mkdir(parents=True)
    pq.write_table(table, d / "T_000_001_001.parquet")
    (tmp_path / "T" / "_MD5SUM.txt").write_text(
        "x  ./data/region=000/sector_001/T_000_001_001.parquet\n"
    )
    info = ParquetTable(tmp_path / "T").field_info
    assert info == {"period": ("Orbital Period", "d"), "flag": ("A & B", None)}


def test_nss_card_on_page(dr3_root, dr4_root, dr4_ids, vac_paths):
    settings = Settings(releases=("dr3", "dr4"), default_release="dr4",
                        dr3_root=dr3_root, dr4_root=dr4_root)  # fmt: skip
    client = TestClient(
        create_app(settings, releases=build_releases(settings), warm_up=False)
    )
    html = client.get(f"/dr4/?source_id={dr4_ids[0]}").text
    assert 'id="section-nss"' in html and "Two-body orbit: SB1" in html
    assert "Single Lined Spectroscopic binary model." in html and "Masses" in html
    assert 'href="#section-nss"' in html  # variability card points to it
    html = client.get(f"/dr4/?source_id={dr4_ids[6]}").text
    assert "This source is the secondary component" in html
    assert f'href="/dr4/?source_id={dr4_ids[5]}"' in html
    html = client.get(f"/dr4/?source_id={dr4_ids[1]}").text
    assert 'id="section-nss"' not in html


def test_random_nss(dr3_root, dr4_root, dr4_ids):
    settings = Settings(releases=("dr3", "dr4"), default_release="dr4",
                        dr3_root=dr3_root, dr4_root=dr4_root)  # fmt: skip
    releases = build_releases(settings)
    client = TestClient(create_app(settings, releases=releases, warm_up=False))
    assert "Random non-single star" in client.get("/dr4/").text
    assert "Random non-single star" not in client.get("/dr3/").text  # DR4-only feature
    assert client.get("/dr3/api/random/nss").status_code == 404
    for _ in range(10):
        sid = int(client.get("/dr4/api/random/nss").json()["source_id"])
        assert releases["dr4"].get_nss(sid) is not None  # always has NSS results
