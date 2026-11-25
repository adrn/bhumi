"""SIMBAD alternate-name lookup, hardened against a slow or unavailable SIMBAD.

The lookup is never done during page rendering: the browser calls
``/{release}/api/simbad/{id}`` after the page loads. Each query runs in a
small dedicated thread pool with a hard timeout; successful results are
cached, and after a failure SIMBAD is not contacted for a backoff period.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

logger = logging.getLogger(__name__)

SIMBAD_TIMEOUT_S = 5.0
SIMBAD_BACKOFF_S = 120.0
SIMBAD_CACHE_SIZE = 10_000

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="simbad")
_cache: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()
_down_until = 0.0


def _query(gaia_name: str) -> dict:
    """Run the (blocking) SIMBAD query. Raises on any service error."""
    from astroquery.simbad import Simbad

    result = Simbad.query_objectids(gaia_name)
    if result is None or len(result) == 0:
        return {"names": [], "error": False, "url": None}

    url = "https://simbad.u-strasbg.fr/simbad/sim-id?Ident=" + gaia_name.replace(
        " ", "+"
    )
    names = [str(row["id"]) for row in result if row["id"] != gaia_name]
    return {"names": names, "error": False, "url": url}


def get_simbad_names(label: str, source_id: int) -> dict:
    """Alternate identifiers for e.g. ``label="Gaia DR3"``, ``source_id=123``.

    Returns a dict with keys:
        'names': list of alternate identifier strings (may be empty)
        'error': True if the lookup failed, timed out, or SIMBAD is backed off
        'url': SIMBAD URL for this object, or None if not found
    """
    global _down_until
    gaia_name = f"{label} {source_id}"

    with _lock:
        if gaia_name in _cache:
            _cache.move_to_end(gaia_name)
            return _cache[gaia_name]
        if time.monotonic() < _down_until:
            return {"names": [], "error": True, "url": None}

    future = _executor.submit(_query, gaia_name)
    try:
        result = future.result(timeout=SIMBAD_TIMEOUT_S)
    except FutureTimeoutError:
        logger.warning(
            "SIMBAD timed out after %.0fs for %s", SIMBAD_TIMEOUT_S, gaia_name
        )
        result = None
    except Exception:
        logger.warning("SIMBAD lookup failed for %s", gaia_name, exc_info=True)
        result = None

    with _lock:
        if result is None:
            _down_until = time.monotonic() + SIMBAD_BACKOFF_S
            return {"names": [], "error": True, "url": None}
        _cache[gaia_name] = result
        while len(_cache) > SIMBAD_CACHE_SIZE:
            _cache.popitem(last=False)
    return result
