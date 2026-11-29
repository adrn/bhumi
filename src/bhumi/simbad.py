"""Object identifiers from SIMBAD, via the Sesame name resolver.

Sesame resolves a name against the SIMBAD database and, with the ``I``
option, returns all of the object's identifiers — e.g. "HD 4925" →
[..., "Gaia DR3 414379239290221312"]. It is a plain HTTP service (faster and
more available than SIMBAD's TAP).

Sesame runs at CDS and on VizieR mirrors (CfA, South Africa). All mirrors
are queried in parallel and the first that finds the object wins: during a
CDS SIMBAD outage the CDS and CfA services answer only from their caches
("Nothing found" for anything uncached, e.g. "HIP 8102" while "HD 10700"
resolves), while the South Africa mirror still resolves live.

Two uses:

* ``get_simbad_names``: alternate names shown on a source page (fetched by
  the browser after page load, never during rendering).
* ``identifiers``: name resolution for the search box (``bhumi.resolve``).

Every query has a hard timeout; results are cached, and after a failure the
service is not contacted for a backoff period.
"""

from __future__ import annotations

import logging
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

# Sesame endpoints (XML output with all identifiers, SIMBAD only)
SESAME_MIRRORS = {
    "CDS": "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxI/S?",
    "CfA": "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxI/S?",
    "South Africa": "https://vizier.idia.ac.za/viz-bin/nph-sesame/-oxI/S?",
}
# SIMBAD web pages linked from source pages. The CfA mirror, while the CDS
# SIMBAD is down (Nov 2026); the CDS one is https://simbad.cds.unistra.fr/simbad
SIMBAD_WEB = "https://simbad.cfa.harvard.edu/simbad"
TIMEOUT_S = 5.0
BACKOFF_S = 120.0
CACHE_SIZE = 10_000

_cache: OrderedDict[str, list[str] | None] = OrderedDict()
_lock = threading.Lock()
_down_until = 0.0


class NameServiceUnavailable(RuntimeError):
    """The name resolver could not be reached (or is backed off)."""


_mirror_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="sesame")


def _query(name: str) -> list[str] | None:
    """Identifiers of ``name`` from the first mirror that finds it.

    Returns None if no mirror finds it and at least one answered ("Nothing
    found" may just mean a cache-only mirror). Raises if every mirror fails.
    """
    futures = {
        _mirror_pool.submit(_query_mirror, url, name): label
        for label, url in SESAME_MIRRORS.items()
    }
    answered = False
    errors = []
    try:
        for fut in as_completed(futures, timeout=TIMEOUT_S + 1):
            try:
                result = fut.result()
            except Exception as e:
                errors.append(f"{futures[fut]}: {e}")
                continue
            answered = True
            if result is not None:
                return result  # other queries finish in the background
    except TimeoutError:
        errors.append("timed out")
    if answered:
        return None
    raise RuntimeError("all Sesame mirrors failed: " + "; ".join(errors))


def _query_mirror(base_url: str, name: str) -> list[str] | None:
    """One Sesame mirror: identifiers of ``name``, or None if not found.

    Raises on network/service errors.
    """
    url = base_url + urllib.parse.quote(name)
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
        root = ET.fromstring(resp.read())
    resolver = root.find(".//Resolver")
    if resolver is None or resolver.find("oname") is None:
        return None  # "Nothing found"
    names = [resolver.findtext("oname")]
    names += [a.text for a in resolver.findall("alias") if a.text]
    # Sesame pads names for alignment ("HD   4925"); normalize whitespace
    return list(dict.fromkeys(" ".join(n.split()) for n in names if n))


def identifiers(name: str) -> list[str] | None:
    """All SIMBAD identifiers of ``name`` (None if unknown to SIMBAD).

    Raises:
        NameServiceUnavailable: the service failed, timed out, or is in its
            backoff period after a recent failure.
    """
    global _down_until
    key = " ".join(name.split()).lower()
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        if time.monotonic() < _down_until:
            raise NameServiceUnavailable("name resolver recently failed; backing off")
    try:
        result = _query(name)
    except Exception as e:
        logger.warning("Sesame lookup failed for %r: %s", name, e)
        with _lock:
            _down_until = time.monotonic() + BACKOFF_S
        raise NameServiceUnavailable(str(e)) from e
    with _lock:
        _cache[key] = result
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return result


def simbad_url(name: str) -> str:
    """SIMBAD web page for an identifier."""
    return f"{SIMBAD_WEB}/sim-id?Ident=" + urllib.parse.quote_plus(name)


def get_simbad_names(
    label: str, source_id: int, fallback: tuple[str, int] | None = None
) -> dict:
    """Alternate identifiers for e.g. ``label="Gaia DR3"``, ``source_id=123``.

    ``fallback`` (e.g. ``("Gaia DR3", dr3_id)``) is tried if SIMBAD does not
    know the designation itself — SIMBAD has no DR4 identifiers until DR4
    is public, so DR4 pages look up their DR3 counterpart.

    Returns a dict with keys:
        'names': list of alternate identifier strings (may be empty)
        'error': True if the lookup failed or the service is backed off
        'url': SIMBAD URL for this object, or None if not found
    """
    gaia_name = f"{label} {source_id}"
    candidates = [gaia_name]
    if fallback is not None:
        candidates.append(f"{fallback[0]} {fallback[1]}")
    for name in candidates:
        try:
            ids = identifiers(name)
        except NameServiceUnavailable:
            return {"names": [], "error": True, "url": None}
        if ids is not None:
            names = [n for n in ids if n != gaia_name]
            return {"names": names, "error": False, "url": simbad_url(name)}
    return {"names": [], "error": False, "url": None}
