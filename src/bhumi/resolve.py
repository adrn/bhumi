"""Resolve search-box input to a source_id in a target release.

Resolution order:

1. A bare integer is taken as a source_id in the target release.
2. A Gaia designation ("Gaia DR3 123", "Gaia EDR3 123", "DR4 123", …):
   used directly if it names the target release, otherwise mapped through
   the local DR3 <-> DR4 cross-match (probable matches only). EDR3 and DR3
   source_ids are identical.
3. Anything else (e.g. "HD 4925", or a Gaia DR2 id) goes to the Sesame
   name resolver (SIMBAD); the object's Gaia identifier for the target
   release — or its DR3 identifier, mapped as in (2) — is used.

``releases`` holds the releases public right now: a designation for any
other release (e.g. an embargoed DR4) is not mapped — its cross-match is
never consulted.

Errors come back as a message for the user (e.g. when the name resolver is
unavailable) rather than as exceptions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bhumi import simbad
from bhumi.releases.base import Release, parse_source_id

# "Gaia DR3 123", "GaiaDR3 123", "Gaia EDR3 123", "DR3 123", "gaia_dr4 123"
_DESIGNATION = re.compile(
    r"^\s*(?:gaia[\s_]*)?(e?dr[1-9])[\s_:]*(\d+)\s*$", re.IGNORECASE
)
_SIMBAD_GAIA_ID = re.compile(r"^Gaia (DR[1-9]) (\d+)$")


@dataclass
class Resolution:
    """Outcome of resolving a query in a target release."""

    query: str
    source_id: int | None = None
    error: str | None = None
    steps: list[str] = field(default_factory=list)  # human-readable trail

    @property
    def ok(self) -> bool:
        return self.source_id is not None


def parse_designation(text: str) -> tuple[str, int] | None:
    """('dr3', 123) for 'Gaia DR3 123' / 'Gaia EDR3 123' / 'DR3 123', else None."""
    m = _DESIGNATION.match(text)
    if m is None:
        return None
    release = m.group(1).lower()
    if release == "edr3":  # EDR3 and DR3 share source_ids
        release = "dr3"
    sid = parse_source_id(m.group(2))
    return (release, sid) if sid is not None else None


def _label(release: str) -> str:
    return f"Gaia {release.upper()}"


def resolve(query: str, target: Release, releases: dict[str, Release]) -> Resolution:
    """Resolve ``query`` to a source_id in ``target`` (see module docstring)."""
    query = " ".join(query.split())
    res = Resolution(query=query)
    if not query:
        res.error = "Please enter a source ID or name."
        return res

    sid = parse_source_id(query)
    if sid is not None:
        res.source_id = sid
        return res

    designation = parse_designation(query)
    if designation is not None and designation[0] in ("dr3", "dr4"):
        return _from_release(res, *designation, target, releases)

    # Not a local designation: ask the name resolver
    try:
        ids = simbad.identifiers(query)
    except simbad.NameServiceUnavailable:
        res.error = (
            f"Could not resolve “{query}”: the name resolver (Sesame/SIMBAD) "
            f"is unavailable right now. Enter a {target.label} source_id instead."
        )
        return res
    if ids is None:
        res.error = f"“{query}” was not found by the name resolver (SIMBAD)."
        return res

    gaia = {}
    for name in ids:
        m = _SIMBAD_GAIA_ID.match(name)
        if m:
            gaia[m.group(1).lower()] = int(m.group(2))
    # Prefer the target release's own identifier, then DR3 (mapped locally)
    for release in (target.name, "dr3"):
        if release in gaia:
            res.steps.append(f"{query} → {_label(release)} {gaia[release]} (SIMBAD)")
            return _from_release(res, release, gaia[release], target, releases)
    res.error = f"“{query}” has no Gaia DR3 identifier in SIMBAD."
    return res


def _from_release(
    res: Resolution,
    release: str,
    sid: int,
    target: Release,
    releases: dict[str, Release],
) -> Resolution:
    """Map ``sid`` in ``release`` to ``target`` (identity or cross-match)."""
    if release == target.name:
        res.source_id = sid
        return res
    if release not in releases:
        res.error = f"{_label(release)} data are not available here."
        return res
    mapped = target.source_id_from(release, sid)
    if mapped is None and release in releases:
        # Fall back to the other release's forward cross-match
        other = releases[release]
        xm = other.get_crossmatch(sid)
        best = xm and xm.get("release") == target.name and xm["best"]
        if best and best["probable_match"]:
            mapped = best["source_id"]
    if mapped is None:
        res.error = (
            f"{_label(release)} {sid} has no probable-match counterpart in "
            f"{target.label}."
        )
        return res
    res.steps.append(f"{_label(release)} {sid} → {target.label} {mapped} (cross-match)")
    res.source_id = mapped
    return res
