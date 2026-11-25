"""Non-single-star (NSS) information for a source (DR4).

Collects every NSS table a source appears in into one display payload:

    {
        "solutions": [   # orbit / acceleration / trend / VIM solutions
            {"table", "title", "solution_type", "description", "subtype",
             "key": [row, ...], "fields": [row, ...]},
        ],
        "pairs": [       # resolved (physical) pairs and optical (chance) pairs
            {"kind": "resolved" | "optical", "role": "primary" | "secondary",
             "companion": int, "solution_type", "description",
             "key": [row, ...], "fields": [row, ...]},
        ],
        "masses": {"key": [row, ...], "fields": [row, ...]} | None,
        "multiplicity": {"number_of_pairs": int, "related_sources": [int]} | None,
    }

where ``row = {"name", "label", "value", "unit"}`` with ``value`` already
formatted (including "± error" or "(16th, 84th)" intervals).

Solution-type descriptions are transcribed from the Gaia DR4 data model
(Non-single stars chapter); key-parameter labels are short names chosen
here, and the "fields" view uses each file's own field descriptions and
units, so nothing is guessed.
"""

from __future__ import annotations

import math
from typing import Any

# ``solution_type`` descriptions, per the DR4 data model
SOLUTION_TYPES = {
    # nss_two_body_orbit
    "AstroSpectroSB1": "Combined astrometric + single lined spectroscopic orbital model",
    "AstroSpectroSB2": "Combined astrometric + double lined spectroscopic orbital model",
    "EclipsingBinary": "Eclipsing binary orbital model",
    "EclipsingSpectroSB1": "Combined eclipsing binary + single lined spectroscopic orbital model",
    "EclipsingSpectroSB2": "Combined eclipsing binary + double lined spectroscopic orbital model",
    "Orbital": "Orbital model for an astrometric binary",
    "OrbitalPoorlyConstrained": "Orbital model for an astrometric binary but with low significance (< 5)",
    "OrbitalAlternative": "Alternative orbital model mainly for low S/N systems",
    "Pulsation": "Pulsation modelled as an SB1",
    "PulsationScanAngleK1": "Pulsation modelled as an SB1 plus first harmonics of a scan angle model",
    "PulsationScanAngleK12": "Pulsation modelled as an SB1 plus first two harmonics of a scan angle model",
    "SB1": "Single Lined Spectroscopic binary model",
    "SB1ScanAngleK1": "Single Lined Spectroscopic binary model plus first harmonics of a scan angle model",
    "SB1ScanAngleK12": "Single Lined Spectroscopic binary model plus first two harmonics of a scan angle model",
    "SB2": "Double Lined Spectroscopic binary model",
    "SB2ScanAngleK1": "Double Lined Spectroscopic binary model plus first harmonics of a scan angle model",
    "SB2ScanAngleK12": "Double Lined Spectroscopic binary model plus first two harmonics of a scan angle model",
    "VIMO": "Variability-Induced Movers with astrometric orbital model",
    # nss_acceleration_astro
    "Jerk": "Jerk model with 10 parameters",
    "VIMA2": "Variability-Induced Mover with a 2-term acceleration",
    "VIMA4": "Variability-Induced Mover with a 4-term acceleration",
    # nss_non_linear_spectro
    "TrendSB1": "Single Lined trend",
    "TrendSB1ScanAngleK1": "Single Lined trend plus first harmonics of scan angle model",
    "TrendSB1ScanAngleK12": "Single Lined trend plus two first harmonics of scan angle model",
    "TrendSB2": "Double Lined trend",
    # nss_resolved_pair
    "ResolvedPairFixed": "A resolved pair with common proper motion and parallax",
    "ResolvedPairLinear": "A resolved pair with common parallax but different proper motions",
    "ResolvedPairAcceleration": "A resolved pair with common parallax but different proper "
    "motions and an acceleration term",
    "DiverseAcceleration": "A resolved pair with common parallax but different proper motions "
    "and a significant acceleration term not associated with the visible-pair motion for at "
    "least one of the components. Likely a hierarchical triple or quadruple system",
    "ResolvedPairJerk": "A resolved pair with common parallax but different proper motions "
    "and both an acceleration and a jerk term",
    "DiverseJerk": "A resolved pair with common parallax but different proper motions and a "
    "significant acceleration and/or jerk term not associated with the visible-pair motion for "
    "at least one of the components. Likely a hierarchical triple or quadruple system",
    # nss_multiple_orbits
    "OrbitalAlternativeAcceleration": "Alternative orbital model mainly for low S/N systems, "
    "plus acceleration",
    "OrbitalAlternativeJerk": "Alternative orbital model mainly for low S/N systems, plus jerk",
    "OrbitalAlternativeMultiple": "Alternative orbital model mainly for low S/N systems, two "
    "companions with astrometric orbits",
    "PulsationSB1": "Pulsation model plus single lined orbit",
    "PulsationTrendSB1": "Pulsation model plus single lined trend",
    "SB1SB1": "Multiple single lined orbit",
    "SB1TrendSB1": "Single lined orbit plus single lined trend",
    "SB2SB1": "Inner double lined orbit, outer single lined orbit",
    "SB2TrendSB1": "Double lined orbit plus single lined trend",
    # nss_vim_fl
    "VIMF": "Variability-Induced Mover with fixed configuration",
    "VIML": "Variability-Induced Mover with linear motion of the constant star",
}

_SIGNIFICANCE = [("significance", "Significance"), ("gof", "Goodness of fit")]

# Solution tables: (table, title, key columns as (column, short label))
SOLUTION_TABLES = [
    ("NssTwoBodyOrbit", "Two-body orbit", [
        ("period", "Period"), ("eccentricity", "Eccentricity"),
        ("t_periastron", "Periastron epoch (from J2017.5)"),
        ("arg_periastron", "Argument of periastron"),
        ("inclination", "Inclination"), ("pos_ascending_node", "Ascending node"),
        ("semi_major_axis", "Semi-major axis"), ("semi_amplitude_primary", "K₁"),
        ("semi_amplitude_secondary", "K₂"), ("center_of_mass_velocity", "Systemic velocity"),
        ("mass_ratio", "Mass ratio"), ("mass_function", "Mass function"),
        ("parallax", "Parallax"), *_SIGNIFICANCE,
    ]),
    ("NssMultipleOrbits", "Multiple orbits", [
        ("period", "Period (1)"), ("eccentricity", "Eccentricity (1)"),
        ("semi_amplitude_primary", "K₁ (1)"), ("semi_major_axis", "Semi-major axis (1)"),
        ("period2", "Period (2)"), ("eccentricity2", "Eccentricity (2)"),
        ("semi_amplitude_primary2", "K₁ (2)"), ("semi_major_axis2", "Semi-major axis (2)"),
        ("center_of_mass_velocity", "Systemic velocity"), ("parallax", "Parallax"),
        *_SIGNIFICANCE,
    ]),
    ("NssAccelerationAstro", "Astrometric acceleration", [
        ("acceleration_ra", "Acceleration (RA)"), ("acceleration_dec", "Acceleration (Dec)"),
        ("derivative_acceleration_ra", "Jerk (RA)"), ("derivative_acceleration_dec", "Jerk (Dec)"),
        ("parallax", "Parallax"), ("pmra", "μα*"), ("pmdec", "μδ"), *_SIGNIFICANCE,
    ]),
    ("NssNonLinearSpectro", "Radial-velocity trend", [
        ("mean_velocity", "Mean velocity"), ("first_derivative_velocity", "dv/dt"),
        ("second_derivative_velocity", "d²v/dt²"), ("degree_of_trend", "Degree of trend"),
        ("gof", "Goodness of fit"),
    ]),
    ("NssVimFl", "Variability-induced mover", [
        ("vim_d_ra", "VIM offset (RA)"), ("vim_d_dec", "VIM offset (Dec)"),
        ("derivative_vim_d_ra", "VIM drift (RA)"), ("derivative_vim_d_dec", "VIM drift (Dec)"),
        *_SIGNIFICANCE,
    ]),
]  # fmt: skip

PAIR_TABLES = [
    ("NssResolvedPair", "resolved", [
        ("separation", "Separation"), ("separation_au", "Projected separation"),
        ("position_angle", "Position angle"), ("parallax", "Parallax"),
        ("pmra_diff", "Δμα* (secondary − primary)"), ("pmdec_diff", "Δμδ (secondary − primary)"),
        ("total_mass_from_separation_au", "Total mass from separation"),
    ]),
    ("OpticalPair", "optical", [
        ("separation", "Separation"), ("acceleration_flag", "Acceleration flag"),
    ]),
]  # fmt: skip

MASS_KEYS = [
    ("m1", "Primary mass"), ("m2", "Secondary mass"), ("fluxratio", "Flux ratio"),
    ("combination_method", "Combination of solutions"), ("m1_ref", "Primary mass reference"),
    ("exoplanet_candidate_hrd_proba", "Exoplanet candidate probability"),
    ("lowmass_candidate_hrd_proba", "Low-mass candidate probability"),
]  # fmt: skip

# Columns never shown in the field listings
_SKIP = {"solution_id", "source_id", "bit_index"}

_UNITS = {
    "km.s**-1": "km/s", "mas.yr**-1": "mas/yr", "mas.yr**-2": "mas/yr²",
    "mas.yr**-3": "mas/yr³", "km.s**-1.yr**-1": "km/s/yr", "km.s**-1.yr**-2": "km/s/yr²",
    "solMass": "M☉", "d": "d", "deg": "deg", "mas": "mas", "AU": "au", "au": "au",
}  # fmt: skip


def pretty_unit(unit: str | None) -> str:
    if not unit:
        return ""
    unit = unit.strip("'")
    return _UNITS.get(unit, unit)


def format_value(value: Any) -> str | None:
    """Compact display string; None for missing values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        items = [format_value(v) for v in value]
        items = [v for v in items if v is not None]
        if not items:
            return None
        return ", ".join(items) if len(items) <= 6 else f"[{len(items)} values]"
    return str(value)


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _decimals_for(uncertainty: float) -> int:
    """Decimal places that show ``uncertainty`` to 2 significant figures."""
    # Small tolerance so e.g. 1.1 - 1.0 = 0.0999…9 counts as 0.1
    return min(10, max(0, 1 - math.floor(math.log10(uncertainty) + 1e-9)))


def _with_uncertainty(row: dict[str, Any], col: str) -> str | None:
    """Value of ``col`` with its ``_error`` or ``_lower``/``_upper`` if present.

    Numbers with an uncertainty are rounded to it: the error (or the smaller
    side of the 16th–84th interval) to 2 significant figures, and the value
    to the same decimal place.
    """
    value = row.get(col)
    text = format_value(value)
    if text is None:
        return None
    err = row.get(f"{col}_error")
    if _finite(value) and _finite(err) and err > 0:
        d = _decimals_for(err)
        return f"{value:.{d}f} ± {err:.{d}f}"
    if format_value(err) is not None:
        return f"{text} ± {format_value(err)}"
    lo, hi = row.get(f"{col}_lower"), row.get(f"{col}_upper")
    if _finite(value) and _finite(lo) and _finite(hi):
        spread = min(abs(value - lo), abs(hi - value))
        if spread > 0:
            d = _decimals_for(spread)
            return f"{value:.{d}f} ({lo:.{d}f}, {hi:.{d}f})"
        return f"{text} ({format_value(lo)}, {format_value(hi)})"
    return text


def key_rows(row: dict[str, Any], keys, field_info: dict) -> list[dict[str, str]]:
    out = []
    for col, label in keys:
        value = _with_uncertainty(row, col)
        if value is None:
            continue
        unit = pretty_unit(field_info.get(col, ("", None))[1])
        out.append({"name": col, "label": label, "value": value, "unit": unit})
    return out


def field_rows(row: dict[str, Any], field_info: dict) -> list[dict[str, str]]:
    """Every non-null column (errors/intervals folded into their value)."""
    out = []
    for col in row:
        if col in _SKIP or "corr" in col:
            continue
        if (
            col.endswith(("_error", "_lower", "_upper"))
            and col.rsplit("_", 1)[0] in row
        ):
            continue
        value = _with_uncertainty(row, col)
        if value is None:
            continue
        desc, unit = field_info.get(col, ("", None))
        out.append(
            {
                "name": col,
                "label": desc or col,
                "value": value,
                "unit": pretty_unit(unit),
            }
        )
    return out


def solution_entry(table: str, title: str, keys, row: dict, field_info: dict) -> dict:
    stype = row.get("solution_type")
    return {
        "table": table,
        "title": title,
        "solution_type": stype,
        "description": SOLUTION_TYPES.get(stype),
        "subtype": row.get("subtype"),
        "key": key_rows(row, keys, field_info),
        "fields": field_rows(row, field_info),
    }
