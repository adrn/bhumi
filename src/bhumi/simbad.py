"""Object identifiers from SIMBAD, via the CDS Sesame name resolver.

Sesame (``https://cds.unistra.fr/cgi-bin/nph-sesame``) resolves a name
against the SIMBAD database and, with the ``I`` option, returns all of the
object's identifiers — e.g. "HD 4925" → [..., "Gaia DR3 414379239290221312"].
It is a plain HTTP service (faster and more available than SIMBAD's TAP).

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

logger = logging.getLogger(__name__)

SESAME_URL = "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxI/S?"
TIMEOUT_S = 5.0
BACKOFF_S = 120.0
CACHE_SIZE = 10_000

_cache: OrderedDict[str, list[str] | None] = OrderedDict()
_lock = threading.Lock()
_down_until = 0.0


class NameServiceUnavailable(RuntimeError):
    """The name resolver could not be reached (or is backed off)."""


def _query(name: str) -> list[str] | None:
    """Raw Sesame query: identifiers of ``name``, or None if not found.

    Raises on network/service errors.
    """
    url = SESAME_URL + urllib.parse.quote(name)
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


def get_simbad_names(label: str, source_id: int) -> dict:
    """Alternate identifiers for e.g. ``label="Gaia DR3"``, ``source_id=123``.

    Returns a dict with keys:
        'names': list of alternate identifier strings (may be empty)
        'error': True if the lookup failed or the service is backed off
        'url': SIMBAD URL for this object, or None if not found
    """
    gaia_name = f"{label} {source_id}"
    try:
        ids = identifiers(gaia_name)
    except NameServiceUnavailable:
        return {"names": [], "error": True, "url": None}
    if ids is None:
        return {"names": [], "error": False, "url": None}
    url = "https://simbad.u-strasbg.fr/simbad/sim-id?Ident=" + urllib.parse.quote_plus(
        gaia_name
    )
    return {"names": [n for n in ids if n != gaia_name], "error": False, "url": url}
