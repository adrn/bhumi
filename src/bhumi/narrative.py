"""The short description of a source at the top of its page.

Up to four plain sentences, each with the numbers it rests on, and skipped
when its data is missing:

1. what the star is and how far away (stellar parameters + their origin),
2. its Galactic orbit,
3. a Gaia non-single-star orbit,
4. a Gaia variability class.

Everything here sees normalized dicts only (no release names). The result is
``Markup``; data values are escaped by ``Markup.format``.
"""

from __future__ import annotations

from typing import Any

from markupsafe import Markup

# Zhang, Green & Rix (2023): quality_flags >= 8 marks unreliable labels
ZHANG_MAX_QUALITY_FLAGS = 8

# Minimum variability classification score to mention the class
VARIABILITY_MIN_SCORE = 0.5

# Plain names for Gaia variability classes: DR4 codes (data model,
# vari_classifier_result.classifier_best_class_name) and DR3 composite codes.
# Unknown codes are not mentioned.
VARIABILITY_NAMES: dict[str, str] = {
    "ACV": "an α² Canum Venaticorum variable",
    "ACV|CP|MCP|ROAM|ROAP|SXARI": "a magnetic or chemically peculiar variable",
    "ACYG": "an α Cygni variable",
    "AGN": "an active galactic nucleus",
    "BCEP": "a β Cephei variable",
    "BE|GCAS": "a Be / γ Cassiopeiae variable",
    "BE|GCAS|SDOR|WR": "an eruptive variable (Be, γ Cas, S Dor or Wolf-Rayet type)",
    "BLAP": "a blue large-amplitude pulsator",
    "BLAZAR": "a blazar",
    "CEP": "a Cepheid",
    "CP": "a chemically peculiar variable",
    "CV": "a cataclysmic variable",
    "DSCT|GDOR|SXPHE": "a δ Scuti, γ Doradus or SX Phoenicis variable",
    "DSCT|SXPHE": "a δ Scuti or SX Phoenicis variable",
    "ECL": "an eclipsing binary",
    "ELL": "an ellipsoidal variable",
    "EP": "a star with an exoplanet transit",
    "GALAXY": "a galaxy",
    "GDOR": "a γ Doradus variable",
    "HB": "a variable horizontal-branch star",
    "LPV": "a long-period variable",
    "MICROLENSING": "a microlensing event",
    "RCB": "an R Coronae Borealis variable",
    "RR": "an RR Lyrae star",
    "RS": "an RS Canum Venaticorum variable",
    "S": "a variable on short timescales",
    "SDB": "a variable hot subdwarf",
    "SDOR": "an S Doradus variable",
    "SN": "a supernova",
    "SOLARLIKE": "a star with solar-like variability (spots, flares, rotation)",
    "SOLAR_LIKE": "a star with solar-like variability (spots, flares, rotation)",
    "SPB": "a slowly pulsating B star",
    "SXARI": "an SX Arietis variable",
    "SYST": "a symbiotic star",
    "WD": "a pulsating white dwarf",
    "WR": "a Wolf-Rayet star",
    "YSO": "a young stellar object",
    "ZZLEP": "a ZZ Leporis variable",
}


# ---------------------------------------------------------------------------
# Stellar parameters: pick a source
# ---------------------------------------------------------------------------


def pick_stellar_params(
    rvs_params: dict[str, Any] | None,
    zhang: dict[str, Any] | None,
    andrae: dict[str, Any] | None,
    pipeline: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """First of GSP-Spec, Zhang+2023, Andrae+2023, Gaia pipeline with T_eff
    and log g.

    Returns ``{teff, logg, metal, metal_label, origin, distance_kpc}``
    (``metal``/``distance_kpc`` may be None).
    """
    if rvs_params:
        nums = {p.get("key"): p.get("number") for p in rvs_params.get("parameters", [])}
        metal_key = "mh" if nums.get("mh") is not None else "feh"
        if nums.get("teff") is not None and nums.get("logg") is not None:
            return {
                "teff": nums["teff"],
                "logg": nums["logg"],
                "metal": nums.get(metal_key),
                "metal_label": "[M/H]" if metal_key == "mh" else "[Fe/H]",
                "origin": "RVS spectrum, GSP-Spec",
                "distance_kpc": None,
            }
    if (
        zhang
        and zhang.get("zhang_teff") is not None
        and zhang.get("zhang_logg") is not None
        and (zhang.get("quality_flags") or 0) < ZHANG_MAX_QUALITY_FLAGS
    ):
        return {
            "teff": zhang["zhang_teff"],
            "logg": zhang["zhang_logg"],
            "metal": zhang.get("zhang_feh"),
            "metal_label": "[Fe/H]",
            "origin": "XP spectrum, Zhang et al. 2023",
            "distance_kpc": zhang.get("zhang_distance_kpc"),
        }
    if (
        andrae
        and andrae.get("teff_xgboost") is not None
        and andrae.get("logg_xgboost") is not None
    ):
        return {
            "teff": andrae["teff_xgboost"],
            "logg": andrae["logg_xgboost"],
            "metal": andrae.get("mh_xgboost"),
            "metal_label": "[M/H]",
            "origin": "XP spectrum, Andrae et al. 2023",
            "distance_kpc": None,
        }
    if (
        pipeline
        and pipeline.get("teff") is not None
        and pipeline.get("logg") is not None
    ):
        return {
            "teff": pipeline["teff"],
            "logg": pipeline["logg"],
            "metal": pipeline.get("mh"),
            "metal_label": "[M/H]",
            "origin": pipeline.get("origin") or "Gaia pipeline",
            "distance_kpc": None,
        }
    return None


# ---------------------------------------------------------------------------
# Sentence pieces
# ---------------------------------------------------------------------------


def spectral_letter(teff: float) -> str:
    for limit, letter in ((30000, "O"), (10000, "B"), (7500, "A"),
                          (6000, "F"), (5200, "G"), (3700, "K")):  # fmt: skip
        if teff >= limit:
            return letter
    return "M"


def stellar_type(teff: float, logg: float) -> str:
    """e.g. "K giant", "red-clump giant", "G dwarf", "A-type main-sequence star"."""
    if logg >= 6.0:
        return "white dwarf"
    letter = spectral_letter(teff)
    hot = teff >= 7000
    if 4300 <= teff <= 5200 and 2.2 <= logg <= 2.8:
        return "red-clump giant"
    if logg < 3.0 or (hot and logg < 3.5):
        return f"{letter}-type giant" if hot else f"{letter} giant"
    if logg < 3.9 and not hot:
        return f"{letter} subgiant"
    if letter in "GKM":
        return f"{letter} dwarf"
    return f"{letter}-type main-sequence star"


def metallicity_word(metal: float | None) -> str | None:
    if metal is None:
        return None
    if metal < -2.0:
        return "very metal-poor"
    if metal < -1.0:
        return "metal-poor"
    if metal < -0.5:
        return "mildly metal-poor"
    if metal > 0.2:
        return "metal-rich"
    return None


def article(phrase: str) -> str:
    """ "a" or "an" for a phrase (letters F, M, ... are read as "eff", "em")."""
    first = phrase.split()[0].split("-")[0]
    if len(first) == 1:
        vowel = first.upper() in "AEFHILMNORSX"
    else:
        vowel = first[0].lower() in "aeiou"
    return "an" if vowel else "a"


def format_distance(kpc: float) -> str:
    if kpc < 1.0:
        return f"{kpc * 1000:.0f} pc"
    if kpc < 10.0:
        return f"{kpc:.2f} kpc"
    return f"{kpc:.1f} kpc"


def format_period(days: float) -> str:
    if days < 10:
        return f"{days:.2f}"
    if days < 100:
        return f"{days:.1f}"
    return f"{days:.0f}"


def _sentence_what(
    source: dict[str, Any], stellar: dict[str, Any] | None
) -> Markup | None:
    distance = source.get("distance_kpc")
    spectrophot = False
    if distance is None and stellar and stellar.get("distance_kpc"):
        distance, spectrophot = stellar["distance_kpc"], True
    gmag = source.get("phot_g_mean_mag")

    if stellar:
        words = [metallicity_word(stellar.get("metal")),
                 stellar_type(stellar["teff"], stellar["logg"])]  # fmt: skip
        noun = " ".join(w for w in words if w)
        params = Markup("T<sub>eff</sub> ≈ {:.0f} K, log g ≈ {:.2f}").format(
            stellar["teff"], stellar["logg"]
        )
        if stellar.get("metal") is not None:
            params += Markup(", {} ≈ {}").format(
                stellar["metal_label"], f"{stellar['metal']:.2f}".replace("-", "−")
            )
        text = Markup("{} {} ({}; {})").format(
            article(noun).capitalize(), noun, params, stellar["origin"]
        )
    elif distance is not None:
        text = Markup("A source")
    else:
        return None

    if distance is not None:
        text += Markup(" about {} away{}").format(
            format_distance(distance),
            " (spectrophotometric distance)" if spectrophot else "",
        )
    if gmag is not None:
        text += Markup(", G = {:.1f}").format(gmag)
    return text + "."


def _sentence_orbit(
    galcen: dict[str, Any] | None,
    orbit_params: dict[str, Any] | None,
    binding: dict[str, Any] | None,
) -> Markup | None:
    status = (binding or {}).get("status")
    if status in ("unbound", "marginal"):
        v, vesc = binding.get("v_tot_km_s"), binding.get("v_esc_km_s")
        if status == "unbound":
            return Markup(
                "Its Galactocentric speed ({:.0f} km/s) exceeds the escape speed "
                "here ({:.0f} km/s), so its orbit would be unbound — or its radial "
                "velocity or parallax is off."
            ).format(v, vesc)
        return Markup(
            "Its Galactocentric speed ({:.0f} km/s) is close to the escape speed "
            "here ({:.0f} km/s), so it is at most barely bound — or its radial "
            "velocity or parallax is off."
        ).format(v, vesc)

    if not orbit_params or galcen is None:
        return None
    ecc = orbit_params.get("eccentricity")
    zmax = orbit_params.get("zmax_kpc")
    vphi = galcen.get("cylindrical", {}).get("v_phi_km_s")
    if ecc is None or vphi is None:
        return None

    if ecc < 0.1:
        shape = "nearly circular"
    elif ecc < 0.3:
        shape = "mildly eccentric"
    elif ecc < 0.6:
        shape = "eccentric"
    else:
        shape = "highly eccentric"
    prograde_speed = -vphi  # v_phi < 0 is prograde in astropy's frame
    retrograde = prograde_speed < 0

    if retrograde or ecc > 0.5 or (zmax is not None and zmax > 5.0):
        population = "the stellar halo"
    elif prograde_speed > 180 and ecc < 0.25 and (zmax is None or zmax < 1.0):
        population = "the thin disk"
    else:
        population = "the thick disk"

    # "retrograde, highly eccentric (e ≈ 0.85) and reaches ..." reads as a list
    lead = "retrograde, " if retrograde else ""
    text = Markup("Its orbit is {}{} (e ≈ {:.2f})").format(lead, shape, ecc)
    if zmax is not None:
        z = f"{zmax:.2f}" if zmax < 0.1 else f"{zmax:.1f}"
        verb = "stays within {} kpc of" if zmax < 1.0 else "reaches {} kpc from"
        text += Markup(" and " + verb + " the Galactic plane").format(z)
    elif retrograde:
        text = Markup("Its orbit is retrograde and {} (e ≈ {:.2f})").format(shape, ecc)
    return text + Markup(", typical of {}.").format(population)


def binary_phrase(solution_type: str | None) -> str | None:
    t = solution_type or ""
    if not t or t.startswith("Pulsation"):
        return None
    if t.startswith("Eclipsing"):
        return "an eclipsing binary"
    if "SB2" in t:
        return "a double-lined spectroscopic binary"
    if t.startswith("AstroSpectroSB1"):
        return "an astrometric and spectroscopic binary"
    if t.startswith("SB1"):
        return "a single-lined spectroscopic binary"
    if t.startswith("Orbital"):
        return "an astrometric binary"
    return "a binary"


def _sentence_binary(nss_orbit: dict[str, Any] | None) -> Markup | None:
    if not nss_orbit:
        return None
    phrase = binary_phrase(nss_orbit.get("nss_solution_type"))
    if phrase is None:
        return None
    period = nss_orbit.get("period")
    if period is None:
        return Markup("Gaia finds it to be {}.").format(phrase)
    return Markup("Gaia finds it to be {} with a period of {} days.").format(
        phrase, format_period(period)
    )


def _sentence_variability(
    variability: dict[str, Any] | None, nss_orbit: dict[str, Any] | None
) -> Markup | None:
    if not variability:
        return None
    code = variability.get("best_class_name")
    score = variability.get("best_class_score")
    name = VARIABILITY_NAMES.get(code or "")
    if name is None or score is None or score < VARIABILITY_MIN_SCORE:
        return None
    if (
        code == "ECL"
        and binary_phrase((nss_orbit or {}).get("nss_solution_type"))
        == "an eclipsing binary"
    ):
        return None  # already said
    return Markup("Gaia classifies it as {} (score {:.2f}).").format(name, score)


def describe_source(
    source: dict[str, Any],
    stellar: dict[str, Any] | None = None,
    galcen: dict[str, Any] | None = None,
    orbit_params: dict[str, Any] | None = None,
    binding: dict[str, Any] | None = None,
    nss_orbit: dict[str, Any] | None = None,
    variability: dict[str, Any] | None = None,
) -> Markup | None:
    """The page's source description, or None when there is nothing to say.

    Args:
        source: enriched source record (``science.compute_derived_quantities``).
        stellar: from ``pick_stellar_params``.
        galcen: ``science.compute_galactocentric``.
        orbit_params: displayed orbital parameters (catalog or integrated).
        binding: ``science.compute_orbit(...)["binding"]``.
        nss_orbit: ``Release.get_nss_orbit``.
        variability: ``Release.get_variability``.
    """
    sentences = [
        _sentence_what(source, stellar),
        _sentence_orbit(galcen, orbit_params, binding),
        _sentence_binary(nss_orbit),
        _sentence_variability(variability, nss_orbit),
    ]
    sentences = [s for s in sentences if s]
    if not sentences:
        return None
    return Markup(" ").join(sentences)
