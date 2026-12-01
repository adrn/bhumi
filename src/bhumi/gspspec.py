"""RVS-derived (GSP-Spec) stellar parameters and chemical abundances.

Both releases name these columns the same way (``teff_gspspec``,
``mgfe_gspspec``, ``mgfe_gspspec_lower`` …), so one builder turns a row's
columns into a release-agnostic display payload:

    {
        "parameters": [ {label, value, lower, upper, unit, calibrated}, ... ],
        "flame":      [ {label, value, lower, upper, unit}, ... ],   # DR4 only
        "abundances": [ {key, label, value, lower, upper, nlines,
                         linescatter, upper_limit, calibrated}, ... ],
        "flags": "<GSP-Spec quality flag string>" | None,
    }

DR4 adds calibrated values (``*_calib``), which are preferred when present,
and abundance upper limits (``*_ulim``), shown when no measurement exists.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from markupsafe import Markup

from bhumi import flags

# Atmospheric parameters: (column base, label markup, unit, format)
PARAMETERS = [
    ("teff", "T<sub>eff</sub>", "K", "%.0f"),
    ("logg", "log g", "dex", "%.2f"),
    ("mh", "[M/H]", "dex", "%.2f"),
    ("alphafe", "[α/Fe]", "dex", "%.2f"),
    ("feh", "[Fe/H]", "dex", "%.2f"),
]
_PARAMETER_BASES = {p[0] for p in PARAMETERS}

# FLAME parameters derived from the GSP-Spec solution (DR4 ``ApRvs``)
FLAME = [
    ("mass_flame_spec", "Mass", "M<sub>☉</sub>", "%.2f"),
    ("radius_flame_spec", "Radius", "R<sub>☉</sub>", "%.2f"),
    ("lum_flame_spec", "Luminosity", "L<sub>☉</sub>", "%.2f"),
    ("age_flame_spec", "Age", "Gyr", "%.2f"),
    ("evolstage_flame_spec", "Evolutionary stage", "", "%.0f"),
]

_ABUNDANCE_COLUMN = re.compile(r"^([a-z]+)_gspspec$")

# Display order for abundances (others are appended alphabetically)
_ABUNDANCE_ORDER = [
    "fem", "feiim", "mgfe", "sife", "sfe", "cafe", "tife", "crfe", "nife",
    "nafe", "alfe", "pfe", "clfe", "kfe", "nfe", "zrfe", "cefe", "ndfe",
]  # fmt: skip


def abundance_label(key: str) -> str:
    """'mgfe' → '[Mg/Fe]'; 'fem' → '[Fe/M]'; 'feiim' → '[Fe II/M]'."""
    if key == "fem":
        return "[Fe/M]"
    if key == "feiim":
        return "[Fe II/M]"
    if key.endswith("fe"):
        return f"[{key[:-2].capitalize()}/Fe]"
    return f"[{key}]"


def abundance_keys(columns: Iterable[str]) -> list[str]:
    """Abundance column bases present in ``columns``, in display order."""
    found = set()
    for c in columns:
        m = _ABUNDANCE_COLUMN.match(c)
        if m is None:
            continue
        key = m.group(1)
        # Abundances are [X/Fe] ("…fe") or iron relative to metals ("fem",
        # "feiim"); this excludes flags_gspspec, logchisq_gspspec, the DR3
        # CN/DIB measurements, and the atmospheric parameters.
        if key in _PARAMETER_BASES:
            continue
        if key.endswith("fe") or key in ("fem", "feiim"):
            found.add(key)
    ordered = [k for k in _ABUNDANCE_ORDER if k in found]
    return ordered + sorted(found - set(ordered))


def needed_columns(columns: Iterable[str]) -> list[str]:
    """All GSP-Spec / FLAME-spec columns among ``columns`` (for projected reads)."""
    return [c for c in columns if "gspspec" in c or "flame_spec" in c]


def _num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(f) else f


def _pick(
    get: Callable[[str], Any], base: str
) -> tuple[float | None, float | None, float | None, bool]:
    """(value, lower, upper, calibrated) preferring ``<base>_calib`` columns."""
    calib = _num(get(f"{base}_calib"))
    if calib is not None:
        return (
            calib,
            _num(get(f"{base}_calib_lower")),
            _num(get(f"{base}_calib_upper")),
            True,
        )
    return (
        _num(get(base)),
        _num(get(f"{base}_lower")),
        _num(get(f"{base}_upper")),
        False,
    )


def _pick_param(get: Callable[[str], Any], name: str) -> tuple:
    # Parameter calibrated columns are named e.g. teff_gspspec_calib and
    # teff_gspspec_lower_calib (suffix order differs from abundances).
    calib = _num(get(f"{name}_gspspec_calib"))
    if calib is not None:
        return (
            calib,
            _num(get(f"{name}_gspspec_lower_calib")),
            _num(get(f"{name}_gspspec_upper_calib")),
            True,
        )
    base = f"{name}_gspspec"
    return (
        _num(get(base)),
        _num(get(f"{base}_lower")),
        _num(get(f"{base}_upper")),
        False,
    )


def build_rvs_params(row: dict[str, Any], release: str = "") -> dict[str, Any] | None:
    """Display payload from a dict of GSP-Spec columns, or None if empty."""

    def get(col: str) -> Any:
        return row.get(col)

    parameters = []
    for name, label, unit, fmt in PARAMETERS:
        value, lower, upper, calibrated = _pick_param(get, name)
        if value is None:
            continue
        parameters.append(
            {
                "key": name,
                "number": value,  # raw value (e.g. for the page narrative)
                "label": Markup(label),
                "value": fmt % value,
                "lower": fmt % lower if lower is not None else None,
                "upper": fmt % upper if upper is not None else None,
                "unit": unit,
                "calibrated": calibrated,
            }
        )

    flame = []
    for col, label, unit, fmt in FLAME:
        value = _num(get(col))
        if value is None:
            continue
        lower, upper = _num(get(f"{col}_lower")), _num(get(f"{col}_upper"))
        flame.append(
            {
                "label": label,
                "value": fmt % value,
                "lower": fmt % lower if lower is not None else None,
                "upper": fmt % upper if upper is not None else None,
                "unit": Markup(unit),
            }
        )

    abundances = []
    for key in abundance_keys(row):
        value, lower, upper, calibrated = _pick(get, f"{key}_gspspec")
        ulim = _num(get(f"{key}_gspspec_ulim"))
        if value is None and ulim is None:
            continue
        nlines = _num(get(f"{key}_gspspec_nlines"))
        abundances.append(
            {
                "key": key,
                "label": abundance_label(key),
                "value": value,
                "lower": lower,
                "upper": upper,
                "nlines": int(nlines) if nlines is not None else None,
                "linescatter": _num(get(f"{key}_gspspec_linescatter")),
                "upper_limit": ulim if value is None else None,
                "calibrated": calibrated,
            }
        )

    if not (parameters or flame or abundances):
        return None

    def text(col: str) -> str | None:
        val = get(col)
        if isinstance(val, bytes):
            val = val.decode()
        return str(val) if val else None

    # Quality flags, decoded where the release's definitions are known
    decoded = flags.decode_gspspec(text("flags_gspspec"), release)
    if decoded and decoded["documented"]:
        for a in abundances:
            a["quality"] = decoded["abundances"].get(a["key"])
    return {
        "parameters": parameters,
        "flame": flame,
        "abundances": abundances,
        "flags": text("flags_gspspec"),
        "flags_decoded": decoded,
        "flame_flags": flags.decode_flame(text("flags_flame_spec")) if flame else None,
    }
