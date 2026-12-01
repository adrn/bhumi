"""Derived astrophysical quantities and orbital analysis.

Computes Galactic coordinates, distances, velocities, and orbital
parameters from Gaia DR3 source data using astropy and gala.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import astropy.coordinates as coord
import astropy.units as u
import gala.dynamics as gd
import gala.potential as gp
import numpy as np

logger = logging.getLogger(__name__)

# Galactocentric frame, shared by every release, the precomputed velocity
# density maps (scripts/precompute_densities.py), the notebooks and the DR4
# actions catalog (bhumi.vac.ActionsCatalog). Solar position R0 = 8.275 kpc
# (GRAVITY 2021); solar velocity [8.4, 251.8, 8.4] km/s; z_sun from astropy's
# v4.0 defaults (20.8 pc).
GALCEN_DISTANCE_KPC = 8.275
GALCEN_V_SUN_KMS = (8.4, 251.8, 8.4)
coord.galactocentric_frame_defaults.set("v4.0")
GALCEN_FRAME = coord.Galactocentric(
    galcen_distance=GALCEN_DISTANCE_KPC * u.kpc,
    galcen_v_sun=list(GALCEN_V_SUN_KMS) * u.km / u.s,
)

# Minimum parallax S/N for using 1/parallax as a distance: distances,
# kinematics, orbits, and CMD background stars all require it.
PARALLAX_SNR_MIN = 5.0

# Milky Way potential for orbit integration
MW_POTENTIAL = gp.MilkyWayPotential(version="v2")

# Maximum number of CMD neighbor stars returned to the frontend
MAX_CMD_NEIGHBORS = 10_000

# Orbit integration parameters: 8 Gyr backward
ORBIT_DT = -0.5 * u.Myr
ORBIT_N_STEPS = 16_000


def compute_derived_quantities(source: dict[str, Any]) -> dict[str, Any]:
    """Compute derived astrometric and photometric quantities.

    Adds distance, distance modulus, Galactic coordinates, tangential
    velocity, and formatted display strings to the source data.

    Args:
        source: Raw source data dictionary from data.get_source().

    Returns:
        New dictionary with original + derived fields.
    """
    result = dict(source)

    parallax = source.get("parallax")
    parallax_error = source.get("parallax_error")
    plx_snr = (
        abs(parallax) / parallax_error
        if parallax is not None and parallax_error is not None and parallax_error > 0
        else 0.0
    )

    # Distance and distance modulus — only when parallax > 0 and S/N is high enough
    good_parallax = parallax is not None and parallax > 0 and plx_snr > PARALLAX_SNR_MIN
    if good_parallax:
        distance_kpc = 1.0 / parallax  # parallax in mas → d = 1/plx kpc
        distance_pc = distance_kpc * 1000.0
        dist_mod = 5.0 * np.log10(distance_pc / 10.0)
        result["distance_kpc"] = round(distance_kpc, 4)
        result["distance_modulus"] = round(dist_mod, 3)

        # MC error propagation (drop negative parallax samples)
        if parallax_error is not None and parallax_error > 0:
            rng = np.random.default_rng(int(source.get("source_id", 0)) % 2**31)
            plx_samples = rng.normal(parallax, parallax_error, size=10_000)
            plx_samples = plx_samples[plx_samples > 0]
            if len(plx_samples) > 10:
                d_samples_kpc = 1.0 / plx_samples
                d_samples_pc = d_samples_kpc * 1000.0
                dm_samples = 5.0 * np.log10(d_samples_pc / 10.0)
                result["distance_kpc_err"] = round(float(np.std(d_samples_kpc)), 4)
                result["distance_modulus_err"] = round(float(np.std(dm_samples)), 3)
            else:
                result["distance_kpc_err"] = None
                result["distance_modulus_err"] = None
        else:
            result["distance_kpc_err"] = None
            result["distance_modulus_err"] = None
    else:
        result["distance_kpc"] = None
        result["distance_kpc_err"] = None
        result["distance_modulus"] = None
        result["distance_modulus_err"] = None

    # Tangential velocity: v_t = 4.74047 * mu_tot / parallax [km/s]
    # where mu_tot in mas/yr and parallax in mas
    pmra = source.get("pmra")
    pmdec = source.get("pmdec")
    if parallax is not None and parallax > 0 and pmra is not None and pmdec is not None:
        mu_tot = np.sqrt(pmra**2 + pmdec**2)
        v_tan = 4.74047 * mu_tot / parallax
        result["pm_total"] = round(float(mu_tot), 4)
        result["v_tan_km_s"] = round(float(v_tan), 2)
    else:
        result["pm_total"] = None
        result["v_tan_km_s"] = None

    # S/N values for proper motions
    if pmra is not None and source.get("pmra_error") is not None:
        pmra_err = source["pmra_error"]
        result["pmra_snr"] = round(abs(pmra) / pmra_err, 1) if pmra_err > 0 else None
    else:
        result["pmra_snr"] = None

    if pmdec is not None and source.get("pmdec_error") is not None:
        pmdec_err = source["pmdec_error"]
        result["pmdec_snr"] = (
            round(abs(pmdec) / pmdec_err, 1) if pmdec_err > 0 else None
        )
    else:
        result["pmdec_snr"] = None

    # Radial velocity S/N
    rv = source.get("radial_velocity")
    rv_err = source.get("radial_velocity_error")
    if rv is not None and rv_err is not None and rv_err > 0:
        result["rv_snr"] = round(abs(rv) / rv_err, 1)
    else:
        result["rv_snr"] = None

    # Whether the star has usable 6D phase-space information: an RV, proper
    # motions, and a parallax good enough to invert for distance
    result["has_radial_velocity"] = rv is not None
    has_motion = rv is not None and pmra is not None and pmdec is not None
    result["has_6d"] = has_motion and good_parallax
    result["orbit_skipped_reason"] = None
    if has_motion and not good_parallax:
        result["orbit_skipped_reason"] = (
            f"Parallax S/N = {plx_snr:.1f} is below {PARALLAX_SNR_MIN:g}, so 1/parallax "
            "is not a reliable distance; kinematics and orbit are not computed."
            if parallax is not None and parallax > 0
            else "Parallax is missing or non-positive; kinematics and orbit are not computed."
        )

    return result


def _build_skycoord(source: dict[str, Any]) -> coord.SkyCoord:
    """Build an astropy SkyCoord from source data.

    Args:
        source: Source dictionary with ra, dec, parallax, pmra, pmdec,
                and optionally radial_velocity.

    Returns:
        SkyCoord in ICRS with distance and velocity info.
    """
    kwargs: dict[str, Any] = {
        "ra": source["ra"] * u.deg,
        "dec": source["dec"] * u.deg,
        "distance": (1.0 / source["parallax"]) * u.kpc,
        "pm_ra_cosdec": source["pmra"] * u.mas / u.yr,
        "pm_dec": source["pmdec"] * u.mas / u.yr,
    }
    if source.get("radial_velocity") is not None:
        kwargs["radial_velocity"] = source["radial_velocity"] * u.km / u.s

    return coord.SkyCoord(**kwargs)


def compute_galactocentric(source: dict[str, Any]) -> dict[str, Any] | None:
    """Compute Galactocentric Cartesian and cylindrical velocities.

    Args:
        source: Source dictionary (must have full 6D phase-space info).

    Returns:
        Dictionary with Galactocentric position and velocity components,
        or None if the source lacks 6D information.
    """
    if not source.get("has_6d", False):
        return None

    sc = _build_skycoord(source)
    galcen = sc.transform_to(GALCEN_FRAME)
    w = gd.PhaseSpacePosition(galcen.data)

    # Cartesian
    x = galcen.x.to(u.kpc).value
    y = galcen.y.to(u.kpc).value
    z = galcen.z.to(u.kpc).value
    v_x = galcen.v_x.to(u.km / u.s).value
    v_y = galcen.v_y.to(u.km / u.s).value
    v_z = galcen.v_z.to(u.km / u.s).value

    # Cylindrical
    cyl = w.cylindrical
    R = cyl.rho.to(u.kpc).value
    phi = cyl.phi.to(u.deg).value
    z_cyl = cyl.z.to(u.kpc).value
    v_R = cyl.v_rho.to(u.km / u.s).value
    v_phi = (
        (cyl.rho * cyl.pm_phi)
        .to(u.km / u.s, equivalencies=u.dimensionless_angles())
        .value
    )
    v_z_cyl = cyl.v_z.to(u.km / u.s).value

    # Spherical radial velocity: v_r = (r_vec . v_vec) / |r_vec|
    r_sph = float(np.sqrt(x**2 + y**2 + z**2))
    v_r_sph = float((x * v_x + y * v_y + z * v_z) / r_sph) if r_sph > 0 else 0.0

    result = {
        "cartesian": {
            "x_kpc": round(float(x), 4),
            "y_kpc": round(float(y), 4),
            "z_kpc": round(float(z), 4),
            "v_x_km_s": round(float(v_x), 2),
            "v_y_km_s": round(float(v_y), 2),
            "v_z_km_s": round(float(v_z), 2),
        },
        "cylindrical": {
            "R_kpc": round(float(R), 4),
            "phi_deg": round(float(phi), 2),
            "z_kpc": round(float(z_cyl), 4),
            "v_R_km_s": round(float(v_R), 2),
            "v_phi_km_s": round(float(v_phi), 2),
            "v_z_km_s": round(float(v_z_cyl), 2),
        },
        "spherical": {
            "r_kpc": round(float(r_sph), 4),
            "v_r_km_s": round(float(v_r_sph), 2),
        },
    }
    result.update(_galactocentric_uncertainty(source))
    return result


# Monte Carlo uncertainty propagation: draws of the Gaia measurements
N_KINEMATICS_SAMPLES = 1000  # cheap (coordinate transforms only)
N_PLOT_SAMPLES = 200  # points shown as a cloud on the velocity diagrams
N_ORBIT_SAMPLES = 100  # orbits integrated on request (~2-3 s)

# Rounding (decimals) of each Galactocentric quantity, by output group/key
_GALCEN_DECIMALS = {"kpc": 4, "km_s": 2, "deg": 2}


def _decimals(key: str) -> int:
    return next(d for suffix, d in _GALCEN_DECIMALS.items() if key.endswith(suffix))


def _finite_round(value: Any, decimals: int) -> float | None:
    """Round to a JSON-safe float: NaN/inf (e.g. undefined orbit params) → None."""
    value = float(value)
    return round(value, decimals) if np.isfinite(value) else None


def sample_measurements(
    source: dict[str, Any], n: int, seed: int | None = None
) -> dict[str, np.ndarray]:
    """Draws of (parallax, pmra, pmdec, radial_velocity) from the Gaia errors.

    Parallax and proper motions are drawn jointly using the catalog
    correlations (``parallax_pmra_corr``, ``parallax_pmdec_corr``,
    ``pmra_pmdec_corr``; 0 when absent), the RV independently. Draws with a
    non-positive parallax are dropped. Seeded by ``source_id`` by default so
    repeated requests give the same numbers.
    """
    if seed is None:
        seed = int(source.get("source_id") or 0) % 2**32
    rng = np.random.default_rng(seed)

    names = ("parallax", "pmra", "pmdec")
    mean = np.array([source[k] for k in names], dtype=float)
    err = np.array([source.get(f"{k}_error") or 0.0 for k in names], dtype=float)
    corr = np.eye(3)
    for (i, a), (j, b) in (((0, "parallax"), (1, "pmra")),
                           ((0, "parallax"), (2, "pmdec")),
                           ((1, "pmra"), (2, "pmdec"))):  # fmt: skip
        rho = source.get(f"{a}_{b}_corr")
        if rho is not None and np.isfinite(rho):
            corr[i, j] = corr[j, i] = rho
    cov = corr * np.outer(err, err)
    astrometry = rng.multivariate_normal(mean, cov, size=n, method="eigh")

    rv_err = source.get("radial_velocity_error") or 0.0
    rv = rng.normal(source["radial_velocity"], rv_err, size=n)

    keep = astrometry[:, 0] > 0
    return {
        "parallax": astrometry[keep, 0],
        "pmra": astrometry[keep, 1],
        "pmdec": astrometry[keep, 2],
        "radial_velocity": rv[keep],
    }


def _sample_phase_space(
    source: dict[str, Any], n: int
) -> tuple[coord.SkyCoord, gd.PhaseSpacePosition]:
    """Galactocentric coordinates + phase-space positions for n draws."""
    d = sample_measurements(source, n)
    m = len(d["parallax"])
    sc = coord.SkyCoord(
        ra=np.full(m, source["ra"]) * u.deg,
        dec=np.full(m, source["dec"]) * u.deg,
        distance=(1.0 / d["parallax"]) * u.kpc,
        pm_ra_cosdec=d["pmra"] * u.mas / u.yr,
        pm_dec=d["pmdec"] * u.mas / u.yr,
        radial_velocity=d["radial_velocity"] * u.km / u.s,
    )
    galcen = sc.transform_to(GALCEN_FRAME)
    return galcen, gd.PhaseSpacePosition(galcen.data)


def _galactocentric_columns(
    galcen: coord.SkyCoord, w: gd.PhaseSpacePosition
) -> dict[str, dict[str, np.ndarray]]:
    """Arrays of every quantity compute_galactocentric reports, by group."""
    kpc, kms = u.kpc, u.km / u.s
    xyz = np.array(
        [galcen.x.to_value(kpc), galcen.y.to_value(kpc), galcen.z.to_value(kpc)]
    )
    vxyz = np.array(
        [galcen.v_x.to_value(kms), galcen.v_y.to_value(kms), galcen.v_z.to_value(kms)]
    )
    cyl = w.cylindrical
    r = np.sqrt(np.sum(xyz**2, axis=0))
    return {
        "cartesian": {
            "x_kpc": xyz[0], "y_kpc": xyz[1], "z_kpc": xyz[2],
            "v_x_km_s": vxyz[0], "v_y_km_s": vxyz[1], "v_z_km_s": vxyz[2],
        },
        "cylindrical": {
            "R_kpc": cyl.rho.to_value(kpc),
            "phi_deg": cyl.phi.to_value(u.deg),
            "z_kpc": cyl.z.to_value(kpc),
            "v_R_km_s": cyl.v_rho.to_value(kms),
            "v_phi_km_s": (cyl.rho * cyl.pm_phi).to_value(
                kms, equivalencies=u.dimensionless_angles()
            ),
            "v_z_km_s": cyl.v_z.to_value(kms),
        },
        "spherical": {
            "r_kpc": r,
            "v_r_km_s": np.sum(xyz * vxyz, axis=0) / r,
        },
    }  # fmt: skip


def _galactocentric_uncertainty(source: dict[str, Any]) -> dict[str, Any]:
    """68% ranges (16th, 84th percentiles) of the Galactocentric quantities,
    plus a subset of draws for the velocity-diagram clouds."""
    galcen, w = _sample_phase_space(source, N_KINEMATICS_SAMPLES)
    cols = _galactocentric_columns(galcen, w)
    uncertainty = {
        group: {
            key: [
                _finite_round(v, _decimals(key)) for v in np.percentile(arr, [16, 84])
            ]
            for key, arr in values.items()
        }
        for group, values in cols.items()
    }
    # phi wraps at ±180°; a range is meaningless if the draws straddle it
    phi = cols["cylindrical"]["phi_deg"]
    if np.ptp(phi) > 180:
        uncertainty["cylindrical"]["phi_deg"] = None

    k = min(N_PLOT_SAMPLES, len(phi))
    cyl, sph = cols["cylindrical"], cols["spherical"]
    samples = {
        "neg_v_phi_km_s": np.round(-cyl["v_phi_km_s"][:k], 1).tolist(),
        "v_perp_km_s": np.round(np.hypot(cyl["v_R_km_s"][:k], cyl["v_z_km_s"][:k]), 1).tolist(),
        "v_r_km_s": np.round(sph["v_r_km_s"][:k], 1).tolist(),
    }  # fmt: skip
    return {"uncertainty": uncertainty, "samples": samples}


def binding(w: gd.PhaseSpacePosition) -> dict[str, np.ndarray]:
    """Energy, speed and local escape speed in MW_POTENTIAL (km/s units)."""
    phi = MW_POTENTIAL.energy(w.xyz).to_value(u.km**2 / u.s**2)
    v2 = np.sum(w.v_xyz.to_value(u.km / u.s) ** 2, axis=0)
    return {
        "energy": phi + 0.5 * v2,
        "v_tot": np.sqrt(v2),
        "v_esc": np.sqrt(np.clip(-2 * phi, 0, None)),
    }


def compute_orbit(source: dict[str, Any]) -> dict[str, Any] | None:
    """Integrate the Galactic orbit and compute orbital parameters.

    Uses MilkyWayPotential(version="v2") and integrates 8 Gyr backward.

    Args:
        source: Source dictionary (must have full 6D phase-space info).

    Returns:
        Dictionary with orbit projections (arrays for plotting) and
        orbital parameter summary, or None if no 6D info.
    """
    if not source.get("has_6d", False):
        return None

    sc = _build_skycoord(source)
    galcen = sc.transform_to(GALCEN_FRAME)
    w0 = gd.PhaseSpacePosition(galcen.data)

    orbit = MW_POTENTIAL.integrate_orbit(w0, dt=ORBIT_DT, n_steps=ORBIT_N_STEPS)

    # Extract orbit projections for plotting
    x = orbit.x.to(u.kpc).value
    y = orbit.y.to(u.kpc).value
    z = orbit.z.to(u.kpc).value
    cyl = orbit.cylindrical
    R = cyl.rho.to(u.kpc).value

    # Downsample for the frontend (every 4th point → ~4000 points)
    step = 4
    projections = {
        "x": x[::step].tolist(),
        "y": y[::step].tolist(),
        "z": z[::step].tolist(),
        "R": R[::step].tolist(),
    }

    # Orbital parameters (NaN when the orbit has no peri-/apocenter in the
    # integration; gala's empty-extrema warnings are expected then)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pericenter = orbit.pericenter().to(u.kpc).value
        apocenter = orbit.apocenter().to(u.kpc).value
        eccentricity = orbit.eccentricity()
        zmax = orbit.zmax().to(u.kpc).value

    params = {
        "pericenter_kpc": _finite_round(pericenter, 3),
        "apocenter_kpc": _finite_round(apocenter, 3),
        "eccentricity": _finite_round(eccentricity, 4),
        "zmax_kpc": _finite_round(zmax, 3),
    }

    # Bound? E >= 0: unbound. E < 0 but no full radial oscillation within the
    # integration (gala returns NaN peri/apocenter): marginal, params undefined
    b = {k: float(np.ravel(v)[0]) for k, v in binding(w0).items()}
    if b["energy"] >= 0:
        status = "unbound"  # apocenter/eccentricity meaningless: report none
        params = dict.fromkeys(params)
    elif params["pericenter_kpc"] is None or params["apocenter_kpc"] is None:
        status = "marginal"
    else:
        status = "bound"

    return {
        "projections": projections,
        "params": params,
        "binding": {
            "status": status,
            "energy_km2_s2": round(b["energy"], 1),
            "v_tot_km_s": round(b["v_tot"], 1),
            "v_esc_km_s": round(b["v_esc"], 1),
        },
    }


ORBIT_PARAM_KEYS = ("pericenter_kpc", "apocenter_kpc", "eccentricity", "zmax_kpc")


def compute_orbit_uncertainty(
    source: dict[str, Any], n: int = N_ORBIT_SAMPLES
) -> dict[str, Any] | None:
    """Percentiles (16, 50, 84) of the orbital parameters over n orbits drawn
    from the Gaia uncertainties (see sample_measurements).

    Same potential and integration as compute_orbit; peri/apocenter and z_max
    use gala's ``approximate=True`` (mean of the local extrema on the time
    grid, no interpolation), which is much faster. ``unbound_fraction``: draws
    with E >= 0. ``no_turnaround_fraction``: bound draws with no peri- or
    apocenter within the integration (parameters undefined, as for the
    "marginal" status). Percentiles use the draws with defined parameters,
    and are None when those are fewer than half of all draws.
    """
    if not source.get("has_6d", False):
        return None

    _, w0 = _sample_phase_space(source, n)
    n_drawn = w0.shape[0]
    bound = binding(w0)["energy"] < 0
    result: dict[str, Any] = {
        "n_samples": int(n_drawn),
        "unbound_fraction": round(float(1 - bound.mean()), 3) if n_drawn else None,
        "no_turnaround_fraction": None,
        "percentiles": [16, 50, 84],
        "params": {k: None for k in ORBIT_PARAM_KEYS},
    }
    if not bound.any():
        return result

    orbit = MW_POTENTIAL.integrate_orbit(w0[bound], dt=ORBIT_DT, n_steps=ORBIT_N_STEPS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        peri = np.atleast_1d(orbit.pericenter(approximate=True).to_value(u.kpc))
        apo = np.atleast_1d(orbit.apocenter(approximate=True).to_value(u.kpc))
        zmax = np.atleast_1d(orbit.zmax(approximate=True).to_value(u.kpc))
    defined = np.isfinite(peri) & np.isfinite(apo)
    result["no_turnaround_fraction"] = round(float((~defined).sum() / n_drawn), 3)
    if defined.sum() < max(2, n_drawn / 2):
        return result

    peri, apo, zmax = peri[defined], apo[defined], zmax[defined]
    values = {
        "pericenter_kpc": (peri, 3),
        "apocenter_kpc": (apo, 3),
        "eccentricity": ((apo - peri) / (apo + peri), 4),
        # NaN only for orbits without a z extremum (e.g. exactly planar)
        "zmax_kpc": (np.where(np.isfinite(zmax), zmax, 0.0), 3),
    }
    result["params"] = {
        k: [_finite_round(p, d) for p in np.percentile(v, [16, 50, 84])]
        for k, (v, d) in values.items()
    }
    return result

    orbit = MW_POTENTIAL.integrate_orbit(w0[bound], dt=ORBIT_DT, n_steps=ORBIT_N_STEPS)
    peri = orbit.pericenter(approximate=True).to_value(u.kpc)
    apo = orbit.apocenter(approximate=True).to_value(u.kpc)
    values = {
        "pericenter_kpc": (peri, 3),
        "apocenter_kpc": (apo, 3),
        "eccentricity": ((apo - peri) / (apo + peri), 4),
        "zmax_kpc": (orbit.zmax(approximate=True).to_value(u.kpc), 3),
    }
    result["params"] = {
        k: [_finite_round(p, d) for p in np.percentile(v, [16, 50, 84])]
        for k, (v, d) in values.items()
    }
    return result


# ---------------------------------------------------------------------------
# Stellar / orbit narrative
# ---------------------------------------------------------------------------


def _classify_stellar_type(teff: float | None, logg: float | None) -> str | None:
    """Classify stellar type from T_eff (K) and log g (dex)."""
    if teff is None or logg is None:
        return None

    if logg >= 6.0:
        return "white dwarf"

    # Spectral-type descriptor from temperature
    if teff >= 7500:
        spec = "OBA-type"
    elif teff >= 6000:
        spec = "FG-type"
    elif teff >= 3800:
        spec = "GK-type"
    elif teff >= 2400:
        spec = "M-type"
    else:
        spec = "unknown-type"

    # Luminosity class from log g
    if logg < 3.0:
        # Check red clump first (narrow box)
        if 4300 <= teff <= 5200 and 2.2 <= logg <= 2.8:
            return "red clump giant"
        return f"{spec} giant"
    if logg < 4.0:
        return f"{spec} subgiant"

    # Dwarfs (logg >= 4.0)
    return f"{spec} dwarf"


def _classify_orbit(
    vphi: float | None, ecc: float | None, zmax: float | None
) -> str | None:
    """Build an orbit description from v_phi, eccentricity, and z_max."""
    if vphi is None or ecc is None:
        return None

    parts: list[str] = []

    # flip vphi for checks:
    vphi = -vphi

    # Eccentricity descriptor
    if ecc < 0.1:
        parts.append("nearly circular")
    elif ecc < 0.3:
        parts.append("mildly eccentric")
    elif ecc < 0.6:
        parts.append("eccentric")
    else:
        parts.append("highly eccentric")

    # Direction
    if vphi < 0:
        parts.append("retrograde")

    # Population
    if vphi < 0 or (ecc > 0.5) or (zmax is not None and zmax > 5.0):
        parts.append("halo-like orbit")
    elif vphi > 180 and ecc < 0.25 and (zmax is None or zmax < 1.0):
        parts.append("thin disk-like orbit")
    else:
        parts.append("thick disk-like orbit")

    return ", ".join(parts)


def _describe_metallicity(feh: float | None) -> str | None:
    """Return a short metallicity descriptor from [Fe/H]."""
    if feh is None:
        return None
    if feh < -2.0:
        return "very metal-poor"
    if feh < -1.0:
        return "metal-poor"
    if feh < -0.5:
        return "moderately metal-poor"
    if feh < 0.2:
        return "near-solar metallicity"
    return "metal-rich"


def generate_narrative(
    zhang: dict[str, Any] | None,
    galcen: dict[str, Any] | None,
    orbit_params: dict[str, Any] | None,
    binding_status: str | None = None,
) -> str | None:
    """Generate a one-sentence narrative description of the star.

    Args:
        zhang: Zhang, Green & Rix 2023 catalog parameters (or None).
        galcen: Galactocentric velocity dict from compute_galactocentric.
        orbit_params: Orbital parameters dict from compute_orbit.
        binding_status: compute_orbit's ``binding["status"]``; "unbound" or
            "marginal" replace the orbit classification.

    Returns:
        A narrative string, or None if insufficient data.
    """
    stellar = None
    metallicity = None
    if zhang is not None:
        stellar = _classify_stellar_type(
            zhang.get("zhang_teff"), zhang.get("zhang_logg")
        )
        metallicity = _describe_metallicity(zhang.get("zhang_feh"))

    vphi = None
    if galcen is not None:
        vphi = galcen.get("cylindrical", {}).get("v_phi_km_s")

    ecc = None
    zmax = None
    if orbit_params is not None:
        ecc = orbit_params.get("eccentricity")
        zmax = orbit_params.get("zmax_kpc")

    if binding_status == "unbound":
        orbit_desc = "unbound orbit (faster than the local escape speed)"
    elif binding_status == "marginal":
        orbit_desc = "barely bound orbit"
    else:
        orbit_desc = _classify_orbit(vphi, ecc, zmax)

    # Build the stellar descriptor, optionally with metallicity
    if stellar and metallicity:
        star_desc = f"{metallicity} {stellar}"
    elif stellar:
        star_desc = stellar
    elif metallicity:
        star_desc = f"{metallicity} star"
    else:
        star_desc = None

    if star_desc and orbit_desc:
        return f"This may be a {star_desc} on a {orbit_desc}."
    if star_desc:
        return f"This may be a {star_desc}."
    if orbit_desc:
        return f"This star may be on a {orbit_desc}."
    return None


# ---------------------------------------------------------------------------
# Color-magnitude diagram
# ---------------------------------------------------------------------------
def cmd_from_arrays(
    source_id: int,
    all_ids: np.ndarray,
    parallax: np.ndarray,
    g_mag: np.ndarray,
    bp_mag: np.ndarray,
    rp_mag: np.ndarray,
    parallax_snr: np.ndarray | None = None,
    max_neighbors: int = MAX_CMD_NEIGHBORS,
) -> dict[str, Any] | None:
    """Build CMD payload (target + subsampled neighbors) from column arrays.

    Shared by all releases: callers supply the columns for the stars near the
    target (DR3: same HDF5 chunk; DR4: same parquet row group). Background
    stars need parallax S/N > PARALLAX_SNR_MIN (when ``parallax_snr`` is
    given); the target only needs a positive parallax.
    """
    valid = (
        np.isfinite(parallax)
        & (parallax > 0)
        & np.isfinite(g_mag)
        & np.isfinite(bp_mag)
        & np.isfinite(rp_mag)
    )
    target_rows = np.flatnonzero(all_ids == source_id)
    if target_rows.size == 0:
        logger.warning("source_id=%d not found in CMD neighbors", source_id)
        return None
    if not valid[target_rows[0]]:
        logger.warning(
            "source_id=%d has invalid photometry/parallax for CMD", source_id
        )
        return None

    is_target = all_ids == source_id
    if parallax_snr is not None:
        with np.errstate(invalid="ignore"):
            valid &= is_target | (np.nan_to_num(parallax_snr) > PARALLAX_SNR_MIN)

    ids = all_ids[valid]
    # M_G = G + 5 log10(parallax_mas) - 10
    abs_g = g_mag[valid] + 5.0 * np.log10(parallax[valid]) - 10.0
    bp_rp = bp_mag[valid] - rp_mag[valid]
    target_idx = int(np.flatnonzero(ids == source_id)[0])

    n_stars = len(abs_g)
    if n_stars > max_neighbors:
        rng = np.random.default_rng(seed=source_id)
        keep = rng.choice(n_stars, size=max_neighbors, replace=False)
        if target_idx not in keep:
            keep[0] = target_idx  # always include the target
        keep.sort()
        abs_g, bp_rp, ids = abs_g[keep], bp_rp[keep], ids[keep]
        target_idx = int(np.flatnonzero(ids == source_id)[0])

    return {
        "bp_rp": bp_rp.tolist(),
        "abs_g": abs_g.tolist(),
        "target_bp_rp": float(bp_rp[target_idx]),
        "target_abs_g": float(abs_g[target_idx]),
        "n_stars": len(abs_g),
    }


# ---------------------------------------------------------------------------
# Keplerian radial-velocity model
# ---------------------------------------------------------------------------


def kepler_rv(
    t: np.ndarray,
    period: float,
    t_periastron: float,
    eccentricity: float,
    arg_periastron_deg: float,
    semi_amplitude: float,
    gamma: float,
) -> np.ndarray:
    """Radial velocity of a Keplerian orbit.

    ``v = gamma + K [cos(nu + omega) + e cos(omega)]`` with true anomaly ``nu``
    from mean anomaly ``M = 2π (t − t_periastron) / P``. Times share one
    zero-point (callers convert). For the secondary of an SB2, pass its own
    semi-amplitude and ``arg_periastron + 180``.
    """
    t = np.asarray(t, dtype=float)
    e = float(eccentricity)
    M = np.mod(2 * np.pi * (t - t_periastron) / period, 2 * np.pi)
    E = M.copy()
    for _ in range(100):  # Newton iterations on Kepler's equation
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= dE
        if np.all(np.abs(dE) < 1e-10):
            break
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    w = np.deg2rad(arg_periastron_deg)
    return gamma + semi_amplitude * (np.cos(nu + w) + e * np.cos(w))
