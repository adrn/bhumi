"""Human-readable decoding of Gaia quality-flag strings.

Definitions are transcribed from the Gaia DR4 data model (Astrophysical
parameters, table ``ap_rvs``, fields ``flags_gspspec`` and
``flags_flame_spec``). Only documented meanings are used: characters or
values the data model does not define are reported as undocumented, never
guessed.

DR3 uses a different, 41-character GSP-Spec layout; its definitions are not
loaded yet (see TODO.md), so DR3 strings are shown raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Severity levels for display
OK = "ok"  # best value / nothing to report
CAUTION = "caution"  # degraded but usable
FILTER = "filter"  # documented recommendation to filter values
INFO = "info"  # informational (e.g. which calibration was used)
UNKNOWN = "unknown"  # value or position not documented


@dataclass(frozen=True)
class FlagDef:
    position: int  # 1-based character position
    name: str
    aspect: str  # "considered quality aspect" from the data model
    meanings: dict[str, str]  # value → condition, as documented
    filters: dict[str, str] = field(default_factory=dict)  # value → filter advice
    informational: bool = False  # values describe a method, not a quality


def _broadening(
    pos: int, name: str, param: str, cause: str, steps: list[str], filt: str
):
    return FlagDef(
        pos,
        name,
        f"{param} bias induced by {cause}",
        {
            "0": f"Δ{param} ≤ {steps[0]}",
            "1": f"{steps[0]} < Δ{param} ≤ {steps[1]}",
            "2": f"{steps[1]} < Δ{param} ≤ {steps[2]}",
            "9": f"Δ{param} > {steps[2]}",
        },  # fmt: skip
        {"9": filt},
    )


_TEFF = ["250 K", "500 K", "2000 K"]
_LOGG = ["0.5 dex", "1 dex", "2 dex"]
_MH = ["0.25 dex", "0.5 dex", "2 dex"]
_FILTER_ALL = "filter all parameters"
# Wording follows the data model's tables ("Filter all" / "Filter all except
# Teff", qualified by "if Teff > 7000 K"), without further interpretation.
_FILTER_ALL_HOT = "filter all parameters (if Teff > 7000 K)"
_FILTER_LOGG = "filter all parameters except Teff (if Teff > 7000 K)"
_FILTER_MH = "filter [M/H] and [X/Fe]"

# DR4 GSP-Spec MatisseGauguin parameter flags (characters 1-16)
GSPSPEC_DR4_PARAMETERS = [
    _broadening(1, "vbroadT", "Teff", "line broadening (vbroad)", _TEFF, _FILTER_ALL),
    _broadening(2, "vbroadG", "log g", "line broadening (vbroad)", _LOGG, _FILTER_LOGG),
    _broadening(3, "vbroadM", "[M/H]", "line broadening (vbroad)", _MH, _FILTER_MH),
    _broadening(4, "vradT", "Teff", "radial-velocity error", _TEFF, _FILTER_ALL),
    _broadening(5, "vradG", "log g", "radial-velocity error", _LOGG, _FILTER_LOGG),
    _broadening(6, "vradM", "[M/H]", "radial-velocity error", _MH, _FILTER_MH),
    FlagDef(
        7,
        "fluxNoise",
        "parameter uncertainties from RVS flux noise",
        {
            "0": "σTeff ≤ 100 K, σlog g ≤ 0.2, σ[M/H] ≤ 0.1, σ[α/Fe] ≤ 0.05 dex",
            "1": "σTeff 100–250 K, σlog g 0.2–0.5, σ[M/H] 0.1–0.25, σ[α/Fe] 0.05–0.1 dex",
            "2": "σTeff 250–500 K, σlog g 0.5–1, σ[M/H] 0.25–0.5, σ[α/Fe] 0.1–0.2 dex",
            "3": "σTeff 500–2000 K, σlog g 1–2, σ[M/H] 0.5–2, σ[α/Fe] 0.2–0.8 dex",
            "4": "σ[α/Fe] > 0.8 dex",
            "5": "σ[M/H] > 2 dex",
            "9": "σTeff > 2000 K or σlog g > 2 dex",
        },
        {"4": "filter [α/Fe] and [X/Fe]", "5": _FILTER_MH, "9": _FILTER_ALL},
    ),
    FlagDef(
        8,
        "extrapol",
        "extrapolation beyond the reference grid",
        {
            "0": "parameters well inside the grid (3500 < Teff < 7625 K, 0.25 < log g < 4.75, "
            "−3 < [M/H] < 0.75, [α/Fe] within ±0.35 of standard)",
            "1": "parameters near the grid edges",
            "2": "goodness-of-fit undefined (NaN); parameters within range",
            "3": "goodness-of-fit undefined; [α/Fe] more than ±0.8 from standard",
            "4": "goodness-of-fit undefined; [M/H] < −6 or > 1.5 dex",
            "9": "goodness-of-fit undefined; Teff or log g outside the valid range",
        },
        {"3": "filter [X/Fe]", "4": _FILTER_MH, "9": _FILTER_ALL_HOT},
    ),
    FlagDef(
        9,
        "neg_flux",
        "negative flux pixels",
        {
            "0": "no negative-flux pixels",
            "1": "1 or 2 pixels with negative flux",
            "9": "more than 2 pixels with negative flux",
        },  # fmt: skip
        {"9": _FILTER_ALL_HOT},
    ),
    FlagDef(
        10,
        "nanFlux",
        "NaN flux pixels",
        {"0": "no NaN fluxes", "9": "NaN flux values in the spectrum"},
        {"9": _FILTER_ALL_HOT},
    ),  # fmt: skip
    FlagDef(
        11,
        "emission",
        "emission line",
        {"0": "no emission line detected", "9": "emission line detected (CU6)"},
        {"9": _FILTER_ALL_HOT},
    ),  # fmt: skip
    FlagDef(
        12,
        "nullFluxErr",
        "null uncertainties",
        {
            "0": "no null uncertainties",
            "9": "a parameter has a null (zero) uncertainty",
        },
        {"9": _FILTER_ALL},
    ),  # fmt: skip
    FlagDef(
        13,
        "validVbroad",
        "valid broadening",
        {"0": "Teff ≤ 8000 K", "1": "Teff > 8000 K", "9": "vbroad is NaN"},
    ),  # fmt: skip
    FlagDef(
        14,
        "variabilityFlag",
        "variability of the source",
        {"0": "no sign of variability", "1": "sign of variability"},
    ),  # fmt: skip
    FlagDef(
        15,
        "Mflag",
        "maximum flux of the input spectrum",
        {
            "0": "Flux_max < 1.2",
            "1": "1.2 ≤ Flux_max < 1.4",
            "2": "1.4 ≤ Flux_max < 1.6",
            "3": "Flux_max ≥ 1.6",
            "9": "Flux_max cannot be computed",
        },  # fmt: skip
    ),
    FlagDef(
        16,
        "loggCalibFlag",
        "calibration method used for log g",
        {
            "0": "polynomial correction",
            "1": "astrometric log g calibration",
            "2": "asteroseismology-based correction (D < 5.13)",
            "3": "asteroseismology-based correction (5.13 ≤ D < 7.13)",
            "4": "asteroseismology-based correction (D ≥ 7.13)",
        },  # fmt: skip
        informational=True,
    ),
]

# DR4 chemical-abundance flags (characters 17-58): (upper limit, uncertainty)
# pairs, in this element order. Keys match bhumi.gspspec abundance keys.
GSPSPEC_DR4_ELEMENTS = [
    ("N", "nfe"), ("Mg", "mgfe"), ("Si", "sife"), ("S", "sfe"), ("Ca", "cafe"),
    ("Ti", "tife"), ("Cr", "crfe"), ("Fe", "fem"), ("FeII", "feiim"), ("Ni", "nife"),
    ("Zr", "zrfe"), ("Ce", "cefe"), ("Nd", "ndfe"), ("Al", "alfe"), ("Cl", "clfe"),
    ("Hf", "hffe"), ("K", "kfe"), ("Na", "nafe"), ("P", "pfe"), ("Sr", "srfe"),
    ("Sm", "smfe"),
]  # fmt: skip
_UPLIM = {
    "0": "abundance well above the detection upper limit (≥ 2.5 MAD)",
    "1": "abundance 1.5–2.5 MAD above the upper limit",
    "2": "abundance within 1.5 MAD of the upper limit",
    "9": "unreliable",
}
_UNCER = {
    "0": "best uncertainty quality",
    "1": "intermediate uncertainty quality",
    "2": "lowest accepted uncertainty quality",
    "9": "unreliable",
}
GSPSPEC_DR4_LENGTH = 59  # 58 documented characters + 1 undocumented


def _level(defn: FlagDef, value: str) -> str:
    if value not in defn.meanings:
        return UNKNOWN
    if defn.informational:
        return INFO
    if value in defn.filters:
        return FILTER
    return OK if value == "0" else CAUTION


def decode_gspspec(flags: str | None, release: str) -> dict[str, Any] | None:
    """Decode a ``flags_gspspec`` string.

    Returns ``{"documented": bool, "raw": str, "parameters": [...],
    "abundances": {key: {...}}, "undocumented": [...]}`` — ``documented`` is
    False (and nothing is decoded) when no definitions exist for the release
    or the string has an unexpected length.
    """
    if not flags:
        return None
    flags = flags.strip()
    out: dict[str, Any] = {
        "documented": False,
        "raw": flags,
        "parameters": [],
        "abundances": {},
        "undocumented": [],
    }
    if release != "dr4" or len(flags) != GSPSPEC_DR4_LENGTH:
        return out
    out["documented"] = True

    for d in GSPSPEC_DR4_PARAMETERS:
        v = flags[d.position - 1]
        out["parameters"].append(
            {
                "position": d.position,
                "name": d.name,
                "aspect": d.aspect,
                "value": v,
                "meaning": d.meanings.get(v, f"value {v} is not documented"),
                "filter": d.filters.get(v),
                "level": _level(d, v),
            }
        )

    for i, (element, key) in enumerate(GSPSPEC_DR4_ELEMENTS):
        up, unc = flags[16 + 2 * i], flags[17 + 2 * i]
        levels = [
            UNKNOWN
            if v not in table
            else FILTER
            if v == "9"
            else OK
            if v == "0"
            else CAUTION
            for v, table in ((up, _UPLIM), (unc, _UNCER))
        ]
        level = (
            FILTER
            if FILTER in levels
            else UNKNOWN
            if UNKNOWN in levels
            else CAUTION
            if CAUTION in levels
            else OK
        )
        out["abundances"][key] = {
            "element": element,
            "uplim": up,
            "uncer": unc,
            "level": level,
            "meaning": (
                f"upper limit: {_UPLIM.get(up, f'value {up} not documented')}; "
                f"uncertainty: {_UNCER.get(unc, f'value {unc} not documented')}"
            ),
            "filter": "filter this abundance" if FILTER in levels else None,
        }

    out["undocumented"] = [
        {"position": GSPSPEC_DR4_LENGTH, "value": flags[GSPSPEC_DR4_LENGTH - 1]}
    ]
    return out


# FLAME flags (DR4 data model, ap_rvs.flags_flame_spec): four digits 'ABCD'.
# The data model gives each digit's role and value range; per-value meanings
# are in the online documentation section it references, not reproduced here.
FLAME_DIGITS = [
    ("A", "quality of the non-Apsis input data", "0–3"),
    ("B", "warning on the Apsis input data", "0–1"),
    ("C", "warning on some FLAME parameters", "0–3"),
    ("D", "additional processing information, e.g. a missing parameter", "0–6"),
]


def decode_flame(flags: str | None) -> dict[str, Any] | None:
    """Per-digit roles of a FLAME flag string ('0' generally = nothing to report)."""
    if not flags:
        return None
    flags = flags.strip()
    if len(flags) != len(FLAME_DIGITS):
        return {"raw": flags, "digits": []}
    return {
        "raw": flags,
        "digits": [
            {
                "digit": letter,
                "role": role,
                "range": rng,
                "value": v,
                "nonzero": v != "0",
            }
            for (letter, role, rng), v in zip(FLAME_DIGITS, flags)
        ],
    }
