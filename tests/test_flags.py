import pytest

from bhumi.flags import (
    GSPSPEC_DR4_ELEMENTS,
    GSPSPEC_DR4_LENGTH,
    GSPSPEC_DR4_PARAMETERS,
    decode_flame,
    decode_gspspec,
)

EXAMPLE = "99900030000090119999999999999999999999999999999999999999999"


def test_definitions_cover_documented_layout():
    assert [d.position for d in GSPSPEC_DR4_PARAMETERS] == list(range(1, 17))
    assert len(GSPSPEC_DR4_ELEMENTS) == 21  # characters 17-58 in pairs
    assert 16 + 2 * len(GSPSPEC_DR4_ELEMENTS) == GSPSPEC_DR4_LENGTH - 1


def test_decode_user_example():
    d = decode_gspspec(EXAMPLE, "dr4")
    assert d["documented"] and d["raw"] == EXAMPLE
    p = {f["name"]: f for f in d["parameters"]}
    assert (
        p["vbroadT"]["level"] == "filter"
        and p["vbroadT"]["meaning"] == "ΔTeff > 2000 K"
    )
    assert p["vbroadT"]["filter"] == "filter all parameters"
    assert p["vbroadM"]["filter"] == "filter [M/H] and [X/Fe]"
    assert p["vradT"]["level"] == "ok"
    assert p["fluxNoise"]["level"] == "caution" and p["fluxNoise"][
        "meaning"
    ].startswith("σTeff 500–2000 K")
    assert p["validVbroad"]["meaning"] == "vbroad is NaN"
    assert p["variabilityFlag"]["level"] == "ok"
    assert (
        p["Mflag"]["meaning"] == "1.2 ≤ Flux_max < 1.4"
        and p["Mflag"]["level"] == "caution"
    )
    assert p["loggCalibFlag"]["level"] == "info"
    assert p["loggCalibFlag"]["meaning"] == "astrometric log g calibration"
    assert all(a["level"] == "filter" for a in d["abundances"].values())
    assert d["undocumented"] == [{"position": 59, "value": "9"}]


def test_abundance_pairs_map_to_elements():
    flags = list("0" * 16 + "9" * 42 + "9")
    flags[18], flags[19] = "1", "0"  # characters 19-20 → Mg
    flags[24], flags[25] = "2", "1"  # characters 25-26 → Ca
    d = decode_gspspec("".join(flags), "dr4")
    mg, ca = d["abundances"]["mgfe"], d["abundances"]["cafe"]
    assert (mg["element"], mg["uplim"], mg["uncer"], mg["level"]) == (
        "Mg",
        "1",
        "0",
        "caution",
    )
    assert "1.5–2.5 MAD" in mg["meaning"] and "best uncertainty" in mg["meaning"]
    assert (ca["element"], ca["level"]) == ("Ca", "caution")
    assert d["abundances"]["nfe"]["level"] == "filter"
    assert set(d["abundances"]) >= {"fem", "feiim", "smfe", "hffe"}


def test_undocumented_values_are_not_guessed():
    flags = list("0" * 58 + "4")
    flags[15] = "9"  # loggCalibFlag documents only 0-4
    d = decode_gspspec("".join(flags), "dr4")
    logg = d["parameters"][15]
    assert logg["level"] == "unknown" and logg["meaning"] == "value 9 is not documented"
    assert d["undocumented"] == [{"position": 59, "value": "4"}]


@pytest.mark.parametrize(
    "flags, release", [("0" * 41, "dr3"), ("0" * 41, "dr4"), (EXAMPLE, "dr3")]
)
def test_undecodable_strings_stay_raw(flags, release):
    d = decode_gspspec(flags, release)
    assert not d["documented"] and d["raw"] == flags and d["parameters"] == []


def test_decode_flame():
    f = decode_flame("1010")
    assert [x["nonzero"] for x in f["digits"]] == [True, False, True, False]
    assert f["digits"][2]["role"] == "warning on some FLAME parameters"
    assert decode_flame("12")["digits"] == [] and decode_flame(None) is None
