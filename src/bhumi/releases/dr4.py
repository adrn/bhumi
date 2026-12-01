"""Gaia DR4 backend: region-partitioned parquet tables (the bulk-download mirror).

Layout under the DR4 root (default ``/mnt/ceph/users/gaia/dr4``); see
``bhumi.storage.parquet_table`` for how a source is located in a table.

Conventions verified against the data (2026-11):

* Epoch times (``g_obs_time``, ``obs_time_rv``, EpochAstrometry
  ``obs_time_tcb`` / 86400e9) are days since J2010.0 = JD 2455197.5 (TCB),
  the same zero-point as DR3.
* RVS mean spectra are sampled on 846–870 nm in 0.025 nm steps (961 values);
  ``flux`` is defined at every grid point.
* EpochAstrometry AL abscissae (``centroid_pos_al``, mas) are relative to the
  reference point (ra0, dec0) = catalog position at ``ref_epoch``; the catalog
  solution predicts ``w = parallax * parallax_factor_al
  + (pmra * sin(psi) + pmdec * cos(psi)) * (t - ref_epoch)`` with ``psi`` the
  scan position angle. (A free least-squares fit of this model reproduces the
  catalog parallax and proper motions.)
* Dr3Neighbourhood ``angular_distance`` is in mas.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from markupsafe import Markup

from bhumi import ACKNOWLEDGEMENT, SITE_URL, flags, gspspec, nss, science
from bhumi.export import ExportItem
from bhumi.releases.base import (
    CAP_ACTIONS,
    CAP_DOWNLOAD,
    CAP_EPOCH_RVS_SPECTRA,
    CAP_ASTRO_PARAMS,
    CAP_CROSSMATCH,
    CAP_EPOCH_ASTROM,
    CAP_EPOCH_PHOT,
    CAP_EPOCH_RV,
    CAP_NOTEBOOK,
    CAP_NSS,
    CAP_RVS,
    CAP_RVS_PARAMS,
    CAP_VAC,
    CAP_VARI,
    RANDOM_KINDS,
    Release,
    cached_by_source,
    format_crossmatch,
    to_python,
)
from bhumi.storage.parquet_table import ParquetTable
from bhumi.vac import ActionsCatalog, ValueAddedCatalogs

logger = logging.getLogger(__name__)

# Table name → path relative to the DR4 root
TABLES = {
    "GaiaSource": "GaiaSource",
    "GaiaSourceWithRv": "GaiaSourceWithRv",
    "RvsMeanSpectrum": "Spectroscopy/RvsMeanSpectrum",
    "EpochPhotometry": "Photometry/EpochPhotometry",
    "EpochAstrometry": "Astrometry/EpochAstrometry",
    "RvsEpochParametersSingle": "Spectroscopy/RvsEpochParametersSingle",
    "RvsEpochSpectrum": "Spectroscopy/RvsEpochSpectrum",
    "RvsEpochParametersDouble": "Spectroscopy/RvsEpochParametersDouble",
    "ApRvs": "Astrophysical_parameters/ApRvs",
    "ApChem": "Astrophysical_parameters/ApChem",
    "VariClassifierResult": "Variability/VariClassifierResult",
    "NssTwoBodyOrbit": "Non-single_stars/NssTwoBodyOrbit",
    "NssMultipleOrbits": "Non-single_stars/NssMultipleOrbits",
    "NssAccelerationAstro": "Non-single_stars/NssAccelerationAstro",
    "NssNonLinearSpectro": "Non-single_stars/NssNonLinearSpectro",
    "NssVimFl": "Non-single_stars/NssVimFl",
    "NssResolvedPair": "Non-single_stars/NssResolvedPair",
    "OpticalPair": "Non-single_stars/OpticalPair",
    "NssMasses": "Non-single_stars/NssMasses",
    "NssMultiplicity": "Non-single_stars/NssMultiplicity",
    "RvsTwoBodyOrbit": "Spectroscopy/RvsTwoBodyOrbit",
    "VariEclipsingBinary": "Variability/VariEclipsingBinary",
    "VariRrlyrae": "Variability/VariRrlyrae",
    "VariCepheid": "Variability/VariCepheid",
    "VariLongPeriodVariable": "Variability/VariLongPeriodVariable",
    "VariRotationModulation": "Variability/VariRotationModulation",
    "Dr3Neighbourhood": "Cross_match/Dr3Neighbourhood",
}

# GaiaSource columns → normalized record (see releases/base.py) + DR4 extras
SOURCE_COLUMNS = [
    "source_id",
    "ra",
    "dec",
    "l",
    "b",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "radial_velocity",
    "radial_velocity_error",
    "parallax_pmra_corr",
    "parallax_pmdec_corr",
    "pmra_pmdec_corr",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "ruwe",
    # DR4-specific extras
    "ref_epoch",
    "astrometry_origin",
    "unreliable_astrometry",
    "tentative_parallax_bias",
    "grvs_mag",
    "rvs_spec_sig_to_noise",
    "phot_variable_flag",
    "phot_variable_best_class",
    # pipeline astrophysical parameters
    "ap_origin",
    "teff",
    "logg",
    "mh",
    "ag",
    "ebpminrp",
    "distance_gspphot",
]

RVS_WAVELENGTH_NM = np.linspace(846.0, 870.0, 961)

# Days from J2010.0 (the epoch-time zero-point) to the DR4 reference epoch
DAYS_J2010_TO_J2017_5 = 7.5 * 365.25
TIME_LABEL = "BJD(TCB) − 2455197.5 (days)"
NS_PER_DAY = 86400e9
MAG_ERR_FACTOR = 2.5 / np.log(10)  # σ_mag ≈ 1.0857 / (flux / σ_flux)

MAX_TIMESERIES_POINTS = 5000

# NSS / RVS two-body t_periastron is in days from J2017.5 (the DR4 reference
# epoch): verified by evaluating the Keplerian RV model against epoch RVs
# (chi2/dof ~ 1 for NSS SB1 solutions; J2010.0 and J2016.0 fit far worse).
T_PERIASTRON_OFFSET_DAYS = DAYS_J2010_TO_J2017_5

# HDF5 download: (group path, table) for every per-source table the page
# draws on. Value-added catalogs are deliberately excluded. XP data: add here
# with the XP viewer (TODO.md).
EXPORT_TABLES = [
    ("gaia_source", "GaiaSource"),
    ("spectra/rvs_mean", "RvsMeanSpectrum"),
    ("spectra/rvs_epoch", "RvsEpochSpectrum"),
    ("timeseries/epoch_photometry", "EpochPhotometry"),
    ("timeseries/epoch_rv_single", "RvsEpochParametersSingle"),
    ("timeseries/epoch_rv_double", "RvsEpochParametersDouble"),
    ("timeseries/epoch_astrometry", "EpochAstrometry"),
    ("astrophysical_parameters/ap_rvs", "ApRvs"),
    ("astrophysical_parameters/ap_chem", "ApChem"),
    ("variability/vari_classifier_result", "VariClassifierResult"),
    ("variability/vari_eclipsing_binary", "VariEclipsingBinary"),
    ("variability/vari_rrlyrae", "VariRrlyrae"),
    ("variability/vari_cepheid", "VariCepheid"),
    ("variability/vari_long_period_variable", "VariLongPeriodVariable"),
    ("variability/vari_rotation_modulation", "VariRotationModulation"),
    ("nss/two_body_orbit", "NssTwoBodyOrbit"),
    ("nss/rvs_two_body_orbit", "RvsTwoBodyOrbit"),
    ("nss/multiple_orbits", "NssMultipleOrbits"),
    ("nss/acceleration_astro", "NssAccelerationAstro"),
    ("nss/non_linear_spectro", "NssNonLinearSpectro"),
    ("nss/vim_fl", "NssVimFl"),
    ("nss/masses", "NssMasses"),
    ("nss/multiplicity", "NssMultiplicity"),
    ("nss/resolved_pair", "NssResolvedPair"),
    ("nss/optical_pair", "OpticalPair"),
    ("crossmatch/dr3_neighbourhood", "Dr3Neighbourhood"),
]
# Pair tables are keyed by the primary; also export rows where this source
# is the secondary
EXPORT_SECONDARY_TABLES = [
    ("nss/resolved_pair_as_secondary", "NssResolvedPair"),
    ("nss/optical_pair_as_secondary", "OpticalPair"),
]

# Bhumi-derived keys of the normalized source record exported under /derived
_DERIVED_KEYS = [
    "parallax", "parallax_over_error", "parallax_catalog", "parallax_bias",
    "parallax_corrected", "distance_kpc", "distance_kpc_err", "distance_modulus",
    "distance_modulus_err", "pm_total", "v_tan_km_s", "pmra_snr", "pmdec_snr",
    "rv_snr", "has_radial_velocity", "has_6d", "orbit_skipped_reason",
]  # fmt: skip


def _round_list(values, ndigits: int) -> list[float | None]:
    out = []
    for v in values:
        out.append(
            None if v is None or not np.isfinite(v) else round(float(v), ndigits)
        )
    return out


class DR4Release(Release):
    """Gaia DR4 from the local region-partitioned parquet mirror."""

    name = "dr4"
    label = "Gaia DR4"
    release_page_url = "https://www.cosmos.esa.int/web/gaia/dr4"
    random_kinds = (*RANDOM_KINDS, "nss")
    capabilities = frozenset(
        {
            CAP_RVS,
            CAP_RVS_PARAMS,
            CAP_EPOCH_RVS_SPECTRA,
            CAP_DOWNLOAD,
            CAP_ASTRO_PARAMS,
            CAP_VARI,
            CAP_NSS,
            CAP_VAC,
            CAP_CROSSMATCH,
            CAP_EPOCH_PHOT,
            CAP_EPOCH_RV,
            CAP_EPOCH_ASTROM,
            CAP_NOTEBOOK,
        }
    )

    def __init__(
        self,
        root: Path,
        vac: ValueAddedCatalogs | None = None,
        actions: ActionsCatalog | None = None,
    ) -> None:
        super().__init__(vac=vac)
        self.root = Path(root)
        # Orbital actions come from the DR4 actions VAC (vac.ActionsCatalog);
        # the capability is on only when the catalog file is readable.
        self.actions = actions
        if actions is not None and actions.available:
            self.capabilities = type(self).capabilities | {CAP_ACTIONS}

    @cached_property
    def tables(self) -> dict[str, ParquetTable]:
        return {k: ParquetTable(self.root / rel) for k, rel in TABLES.items()}

    def table(self, name: str) -> ParquetTable:
        return self.tables[name]

    def warm_up(self) -> None:
        super().warm_up()
        for t in self.tables.values():
            if t.available:
                t.regions  # parses the manifest

    def _read_one(
        self, table: str, source_id: int, columns: list[str] | None
    ) -> dict | None:
        t = self.table(table)
        if not t.available:
            return None
        try:
            return t.read_one(source_id, columns)
        except Exception as e:
            logger.error("%s lookup failed for %d: %s", table, source_id, e)
            return None

    def _read(self, table: str, source_id: int, columns: list[str]):
        t = self.table(table)
        if not t.available:
            return None
        try:
            return t.read(source_id, columns)
        except Exception as e:
            logger.error("%s lookup failed for %d: %s", table, source_id, e)
            return None

    # -- core ---------------------------------------------------------------

    @cached_by_source()
    def get_source(self, source_id: int) -> dict[str, Any] | None:
        row = self._read_one("GaiaSource", source_id, SOURCE_COLUMNS)
        if row is None:
            return None
        src = apply_parallax_bias({k: to_python(v) for k, v in row.items()})
        # Availability hints: unknown without reading the product tables, so
        # leave RVS as None ("try"); DR4 XP sampled spectra are not served.
        src["has_rvs"] = None
        src["has_xp_continuous"] = False
        return src

    def get_cmd_neighbors(self, source_id: int) -> dict[str, Any] | None:
        """CMD of the stars in the same GaiaSource row group (a patch of sky)."""
        cols = [
            "parallax",
            "parallax_error",
            "tentative_parallax_bias",
            "phot_g_mean_mag",
            "phot_bp_mean_mag",
            "phot_rp_mean_mag",
        ]
        try:
            res = self.table("GaiaSource").read_neighborhood(source_id, cols)
        except Exception as e:
            logger.error("CMD read failed for %d: %s", source_id, e)
            return None
        if res is None:
            return None
        tbl, _ = res

        def arr(c):
            return tbl[c].to_numpy(zero_copy_only=False).astype(float)

        # Zero-point-corrected parallaxes (uncorrected where the bias is null)
        plx = arr("parallax") - np.nan_to_num(arr("tentative_parallax_bias"))
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = plx / arr("parallax_error")
        return science.cmd_from_arrays(
            source_id,
            tbl["source_id"].to_numpy(),
            plx,
            arr("phot_g_mean_mag"),
            arr("phot_bp_mean_mag"),
            arr("phot_rp_mean_mag"),
            parallax_snr=snr,
        )

    def random_source_id(self, kind: str = "any", max_attempts: int = 20) -> int | None:
        if kind == "nss":
            # Pick a random NSS table first, so rare solution kinds (VIM,
            # multiple orbits, trends, pairs) come up, not just two-body orbits
            tables = [t for t, *_ in nss.SOLUTION_TABLES + nss.PAIR_TABLES]
            tables = [t for t in tables if self.table(t).available]
            if not tables:
                return None
            rng = np.random.default_rng()
            return self._random_from(tables[int(rng.integers(len(tables)))])
        if kind == "orbit":
            # Stars with an RV, until one passes the parallax S/N cut
            for _ in range(max_attempts):
                sid = self._random_from("GaiaSourceWithRv")
                src = self.get_source(sid) if sid is not None else None
                if src and science.compute_derived_quantities(src)["has_6d"]:
                    return sid
            return None
        table = {
            "any": "GaiaSource",
            "spectra": "RvsMeanSpectrum",
            "orbit": "GaiaSourceWithRv",
        }.get(kind, "GaiaSource")
        return self._random_from(table)

    def _random_from(self, table: str) -> int | None:
        try:
            return self.table(table).random_source_id()
        except Exception as e:
            logger.error("Random pick from %s failed: %s", table, e)
            return None

    # -- spectra ------------------------------------------------------------

    def get_rvs_spectrum(
        self, source_id: int, source: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        row = self._read_one("RvsMeanSpectrum", source_id, ["flux", "flux_error"])
        if row is None or not row.get("flux"):
            return None
        flux, err = row["flux"], row["flux_error"]
        if len(flux) != len(RVS_WAVELENGTH_NM):
            logger.warning(
                "Unexpected RVS spectrum length %d for %d", len(flux), source_id
            )
            return None
        return {
            "wavelength": RVS_WAVELENGTH_NM.round(3).tolist(),
            "flux": _round_list(flux, 5),
            "flux_error": _round_list(err, 5),
        }

    def get_epoch_spectra(self, kind: str, source_id: int) -> dict[str, Any] | None:
        """Per-transit RVS spectra (barycentric) with each epoch's RV."""
        if kind != "rvs":
            return None
        tbl = self._read(
            "RvsEpochSpectrum",
            source_id,
            ["transit_id", "obs_time_rv", "flux", "combined_ccds", "is_contaminated"],
        )
        if tbl is None:
            return None
        rows = sorted(
            tbl.to_pylist(),
            key=lambda r: r["obs_time_rv"] if r["obs_time_rv"] is not None else np.inf,
        )

        # Epoch RVs, joined on transit_id; only valid RVs are used for shifts
        rvs: dict[int, tuple[float, float | None]] = {}
        params = self._read(
            "RvsEpochParametersSingle",
            source_id,
            [
                "transit_id",
                "radial_velocity",
                "radial_velocity_error",
                "rv_validity_flag",
            ],
        )
        for r in params.to_pylist() if params is not None else []:
            rv = to_python(r["radial_velocity"])
            if r["rv_validity_flag"] and rv is not None:
                rvs[r["transit_id"]] = (rv, to_python(r["radial_velocity_error"]))

        epochs, flux = [], []
        for r in rows:
            f = r["flux"] or []
            if len(f) != len(RVS_WAVELENGTH_NM):
                continue
            rv, rv_err = rvs.get(r["transit_id"], (None, None))
            epochs.append(
                {
                    "transit_id": int(r["transit_id"]),
                    "time": to_python(r["obs_time_rv"]),
                    "rv": round(rv, 3) if rv is not None else None,
                    "rv_error": round(rv_err, 3) if rv_err is not None else None,
                    "contaminated": bool(r["is_contaminated"]),
                    "combined_ccds": to_python(r["combined_ccds"]),
                }
            )
            flux.append(_round_list(f, 4))
        if not epochs:
            return None
        mean = self.get_rvs_spectrum(source_id)
        return {
            "kind": "rvs",
            "wavelength": RVS_WAVELENGTH_NM.round(3).tolist(),
            "frame": "barycentric",
            "epochs": epochs,
            "flux": flux,
            "mean_flux": mean["flux"] if mean else None,
        }

    # -- parameters, variability, multiplicity ------------------------------

    def get_astro_params(self, source_id: int) -> dict[str, Any] | None:
        """Pipeline parameters from GaiaSource, as generic display rows."""
        src = self.get_source(source_id)
        if src is None:
            return None
        # Labels are trusted markup; the module name in ap_origin is data, so
        # it is escaped by Markup.format.
        origin = src.get("ap_origin")
        via = Markup(" ({})").format(origin) if origin else Markup("")
        spec = [
            (Markup("T<sub>eff</sub>") + via, "teff", "%.0f", "K"),
            (Markup("log g") + via, "logg", "%.3f", "dex"),
            (Markup("[M/H]") + via, "mh", "%.3f", "dex"),
            (Markup("A<sub>G</sub>"), "ag", "%.3f", "mag"),
            (Markup("E(BP−RP)"), "ebpminrp", "%.3f", "mag"),
            (Markup("Distance (GSP-Phot)"), "distance_gspphot", "%.1f", "pc"),
        ]
        rows = [
            {"label": label, "value": fmt % src[key], "unit": unit}
            for label, key, fmt, unit in spec
            if src.get(key) is not None
        ]
        return {"rows": rows} if rows else None

    def get_stellar_params(self, source_id: int) -> dict[str, Any] | None:
        src = self.get_source(source_id)
        if src is None or src.get("teff") is None:
            return None
        origin = src.get("ap_origin")
        return {
            "teff": src["teff"],
            "logg": src.get("logg"),
            "mh": src.get("mh"),
            "origin": f"Gaia DR4 pipeline, {origin}" if origin else "Gaia DR4 pipeline",
        }

    def get_rvs_params(self, source_id: int) -> dict[str, Any] | None:
        """GSP-Spec parameters (ApRvs) and abundances (ApChem)."""
        values: dict[str, Any] = {}
        for table in ("ApRvs", "ApChem"):
            row = self._read_one(table, source_id, None)
            if row:
                values.update({k: to_python(v) for k, v in row.items()})
        return gspspec.build_rvs_params(values, "dr4") if values else None

    @cached_by_source()
    def get_nss(self, source_id: int) -> dict[str, Any] | None:
        """Everything the NSS tables say about this source (see bhumi.nss)."""
        primary = [t for t, *_ in nss.SOLUTION_TABLES + nss.PAIR_TABLES]
        primary += ["NssMasses", "NssMultiplicity"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = {t: pool.submit(self._read, t, source_id, None) for t in primary}
            as_secondary = {
                t: pool.submit(self._read_as_secondary, t, source_id)
                for t, *_ in nss.PAIR_TABLES
            }
            rows = {t: f.result() for t, f in rows.items()}
            as_secondary = {t: f.result() for t, f in as_secondary.items()}

        def records(tbl):
            return tbl.to_pylist() if tbl is not None else []

        out: dict[str, Any] = {
            "solutions": [],
            "pairs": [],
            "masses": [],
            "multiplicity": None,
        }
        for table, title, keys in nss.SOLUTION_TABLES:
            info = self.table(table).field_info
            for r in records(rows[table]):
                out["solutions"].append(nss.solution_entry(table, title, keys, r, info))
        for table, kind, keys in nss.PAIR_TABLES:
            info = self.table(table).field_info
            for role, tbl in (
                ("primary", rows[table]),
                ("secondary", as_secondary[table]),
            ):
                for r in records(tbl):
                    entry = nss.solution_entry(table, kind, keys, r, info)
                    entry["kind"] = kind
                    entry["role"] = role
                    entry["companion"] = int(
                        r["source_id_secondary"]
                        if role == "primary"
                        else r["source_id"]
                    )
                    out["pairs"].append(entry)
        info = self.table("NssMasses").field_info
        for r in records(rows["NssMasses"]):
            out["masses"].append(
                {
                    "key": nss.key_rows(r, nss.MASS_KEYS, info),
                    "fields": nss.field_rows(r, info),
                }
            )
        for r in records(rows["NssMultiplicity"]):
            related = [int(s) for s in (r.get("related_sources") or [])]
            out["multiplicity"] = {
                "number_of_pairs": r.get("number_of_pairs"),
                "related_sources": related,
            }
        if not (
            out["solutions"] or out["pairs"] or out["masses"] or out["multiplicity"]
        ):
            return None
        return out

    def export_contents(self, source_id: int):
        """Raw rows of every table in EXPORT_TABLES plus Bhumi's derived values."""
        src = self.get_source(source_id)
        if src is None:
            return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            primary = {
                p: pool.submit(self._read, t, source_id, None) for p, t in EXPORT_TABLES
            }
            secondary = {
                p: pool.submit(self._read_as_secondary, t, source_id)
                for p, t in EXPORT_SECONDARY_TABLES
            }
            raw = {p: f.result() for p, f in {**primary, **secondary}.items()}
        tables = dict(EXPORT_TABLES + EXPORT_SECONDARY_TABLES)

        items: dict[str, ExportItem] = {}
        for path, tbl in raw.items():
            if tbl is None or tbl.num_rows == 0:
                continue
            items[path] = ExportItem(
                tbl,
                self.table(tables[path]).field_info,
                {"source_table": tables[path]},
            )

        # Epoch spectra: time order, the wavelength grid, and joined epoch RVs
        if "spectra/rvs_epoch" in items:
            item = items["spectra/rvs_epoch"]
            item.data = item.data.sort_by("obs_time_rv")
            epochs = self.get_epoch_spectra("rvs", source_id) or {"epochs": []}
            rv_by_transit = {e["transit_id"]: e for e in epochs["epochs"]}
            for name, key, desc in (
                (
                    "epoch_radial_velocity",
                    "rv",
                    "Valid epoch RV joined on transit_id (Bhumi)",
                ),
                (
                    "epoch_radial_velocity_error",
                    "rv_error",
                    "Error of the joined epoch RV (Bhumi)",
                ),
            ):
                values = [
                    rv_by_transit.get(t, {}).get(key)
                    for t in item.data["transit_id"].to_pylist()
                ]
                item.data = item.data.append_column(
                    name, pa.array(values, pa.float64())
                )
                item.field_info = {**item.field_info, name: (desc, "km.s**-1")}
            item.attrs["frame"] = "barycentric (the mean spectrum is rest-frame)"
            items["spectra/rvs_epoch_wavelength"] = ExportItem(
                {"wavelength": RVS_WAVELENGTH_NM}, attrs={"unit": "nm"}
            )
        if "spectra/rvs_mean" in items:
            items["spectra/rvs_mean"].attrs["frame"] = "rest"
            items["spectra/rvs_mean_wavelength"] = ExportItem(
                {"wavelength": RVS_WAVELENGTH_NM}, attrs={"unit": "nm"}
            )

        # Bhumi-derived quantities
        derived = science.compute_derived_quantities(src)
        items["derived"] = ExportItem(
            {k: derived.get(k) for k in _DERIVED_KEYS},
            attrs={
                "description": "Quantities derived by Bhumi; parallax is zero-point "
                "corrected (parallax_catalog − parallax_bias) where a bias exists",
                "parallax_snr_min_for_distance": science.PARALLAX_SNR_MIN,
            },
        )
        if derived["has_6d"]:
            galcen = science.compute_galactocentric(derived)
            items["derived/galactocentric"] = ExportItem(
                {k: v for k, v in galcen.items() if k != "samples"},
                attrs={
                    "galcen_distance_kpc": science.GALCEN_DISTANCE_KPC,
                    "galcen_v_sun_km_s": list(science.GALCEN_V_SUN_KMS),
                    "uncertainty": "16th and 84th percentiles of "
                    f"{science.N_KINEMATICS_SAMPLES} Monte Carlo draws from the "
                    "Gaia parallax, proper motion (with correlations) and RV errors",
                },
            )
            orbit = science.compute_orbit(derived)
            if orbit:
                items["derived/orbit"] = ExportItem(
                    {**orbit["params"], "binding": orbit["binding"]},
                    attrs={
                        "potential": 'gala MilkyWayPotential(version="v2")',
                        "integration": "8 Gyr backward, dt = -0.5 Myr",
                    },
                )
        periods = [
            {"label": p["label"], "period_days": p["period"], "t0_days": p["t0"]}
            for p in self.get_periods(source_id)
        ]
        if periods:
            items["derived/periods"] = ExportItem(
                pa.Table.from_pylist(periods),
                attrs={"t0": "days since J2010.0 (periastron for orbits)"},
            )
        if "astrophysical_parameters/ap_rvs" in items:
            flag_str = (
                items["astrophysical_parameters/ap_rvs"]
                .data["flags_gspspec"][0]
                .as_py()
            )
            decoded = flags.decode_gspspec(flag_str, "dr4")
            if decoded and decoded["documented"]:
                items["derived/gspspec_flags"] = ExportItem(
                    {
                        "raw": decoded["raw"],
                        "parameters": decoded["parameters"],
                        "abundances": [
                            {"key": k, **v} for k, v in decoded["abundances"].items()
                        ],
                    },
                    attrs={"source": "Gaia DR4 data model, ap_rvs.flags_gspspec"},
                )
        if "timeseries/epoch_astrometry" in items:
            res = al_residuals(
                items["timeseries/epoch_astrometry"].data.to_pydict(), src
            )
            if res is not None:
                tb, psi, resid, err, used = res
                items["timeseries/epoch_astrometry_residuals"] = ExportItem(
                    {
                        "time_days": tb,
                        "scan_pos_angle_deg": psi,
                        "al_residual_mas": resid,
                        "al_error_mas": err,
                        "used_by_agis": used,
                    },
                    attrs={
                        "description": "Per-CCD along-scan abscissa minus the catalog "
                        "parallax + proper-motion model (Bhumi)",
                        "time": "barycentric, days since J2010.0",
                    },
                )

        root = {
            "source_id": source_id,
            "release": self.label,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "generator": f"Bhumi ({SITE_URL})",
            "acknowledgement": ACKNOWLEDGEMENT,
            "time_convention": "epoch times in days since J2010.0 (JD 2455197.5, TCB)",
            "contents": "Raw Gaia rows (one group per table; column units and "
            "descriptions as attributes) and Bhumi-derived quantities under /derived",
        }
        return root, items

    def _read_as_secondary(self, table: str, source_id: int):
        """Pair-table rows where this source is the secondary component.

        Pair tables are keyed by the primary; both components lie within a
        few arcsec, so the secondary's region (computed from its own
        source_id) is scanned for ``source_id_secondary``.
        """
        t = self.table(table)
        if not t.available:
            return None
        try:
            region = t.regions.region_for_source_id(source_id)
            if region is None:
                return None
            return t.read_region_where(region, "source_id_secondary", source_id)
        except Exception as e:
            logger.error("%s secondary lookup failed for %d: %s", table, source_id, e)
            return None

    @cached_by_source()  # page render and /api/orbit both look it up
    def get_actions(self, source_id: int) -> dict[str, Any] | None:
        return self.actions.lookup(source_id) if self.actions else None

    def get_variability(self, source_id: int) -> dict[str, Any] | None:
        tbl = self._read(
            "VariClassifierResult",
            source_id,
            [
                "classifier_name",
                "classifier_best_class_name",
                "classifier_best_class_prob",
            ],
        )
        if tbl is None:
            return None
        rows = tbl.to_pylist()
        best = max(rows, key=lambda r: r["classifier_best_class_prob"] or 0.0)
        prob = to_python(best["classifier_best_class_prob"])
        return {
            "best_class_name": best["classifier_best_class_name"],
            "best_class_description": (
                f"classifier: {best['classifier_name']}"
                if best.get("classifier_name")
                else None
            ),
            "best_class_score": round(prob, 4) if prob is not None else None,
        }

    def get_nss_orbit(self, source_id: int) -> dict[str, Any] | None:
        tbl = self._read(
            "NssTwoBodyOrbit",
            source_id,
            [
                "solution_type",
                "period",
                "eccentricity",
                "semi_amplitude_primary",
                "significance",
            ],
        )
        if tbl is None:
            return None
        rows = tbl.to_pylist()
        best = max(rows, key=lambda r: r["significance"] or 0.0)
        out: dict[str, Any] = {"nss_solution_type": best["solution_type"]}
        for col in ("period", "eccentricity", "semi_amplitude_primary"):
            val = to_python(best[col])
            out[col] = round(val, 4) if val is not None else None
        if len(rows) > 1:
            out["n_solutions"] = len(rows)
        return out

    # -- cross-match & value-added catalogs ---------------------------------

    @cached_by_source()
    def get_crossmatch(self, source_id: int) -> dict[str, Any] | None:
        return dr4_to_dr3_crossmatch(self.table("Dr3Neighbourhood"), source_id)

    def dr3_source_id_for(self, source_id: int) -> int | None:
        return probable_match_id(self.get_crossmatch(source_id))

    def source_id_from(self, release: str, source_id: int) -> int | None:
        if release == "dr3":
            xm = dr3_to_dr4_crossmatch(self.table("Dr3Neighbourhood"), source_id)
            return probable_match_id(xm)
        return None

    # -- time series --------------------------------------------------------

    def get_timeseries(self, kind: str, source_id: int) -> dict[str, Any] | None:
        fn = {
            CAP_EPOCH_PHOT: self._epoch_photometry,
            CAP_EPOCH_RV: self._epoch_rv,
            CAP_EPOCH_ASTROM: self._epoch_astrometry,
        }.get(kind)
        if fn is None:
            return None
        try:
            payload = fn(source_id)
        except Exception:
            logger.exception("%s time series failed for %d", kind, source_id)
            return None
        if payload and payload.get("panels"):
            for panel in payload["panels"]:
                panel["time_axis"] = panel["x_label"] == TIME_LABEL
            payload["periods"] = [
                {k: p[k] for k in ("id", "label", "period", "t0")}
                for p in self.get_periods(source_id)
            ]
        return payload

    @cached_by_source()
    def get_periods(self, source_id: int) -> list[dict[str, Any]]:
        """Periods (days) and reference epochs (days since J2010) for folding.

        Orbital solutions (NSS, RVS two-body) also carry Keplerian elements,
        used to overlay model RV curves.
        """
        periods: list[dict[str, Any]] = []

        def add(label, period, t0, model=None):
            if period is None or not np.isfinite(period) or period <= 0:
                return
            periods.append(
                {
                    "id": f"p{len(periods)}",
                    "label": label,
                    "period": float(period),
                    "t0": float(t0) if t0 is not None and np.isfinite(t0) else 0.0,
                    "model": model,
                }
            )

        orbit_cols = [
            "period", "t_periastron", "eccentricity", "arg_periastron",
            "semi_amplitude_primary", "center_of_mass_velocity",
        ]  # fmt: skip
        nss = self._read(
            "NssTwoBodyOrbit",
            source_id,
            [*orbit_cols, "solution_type", "semi_amplitude_secondary"],
        )
        for r in nss.to_pylist() if nss is not None else []:
            add(f"NSS {r['solution_type']} orbit", r["period"],
                _tp(r["t_periastron"]), _kepler_model(r))  # fmt: skip
        lia = self._read("RvsTwoBodyOrbit", source_id, orbit_cols)
        for r in lia.to_pylist() if lia is not None else []:
            add(
                "RVS two-body orbit (LIA)",
                r["period"],
                _tp(r["t_periastron"]),
                _kepler_model(r),
            )

        eb = self._read_one(
            "VariEclipsingBinary", source_id, ["frequency", "reference_time"]
        )
        if eb and eb["frequency"]:
            add("Eclipsing binary", 1.0 / eb["frequency"], eb["reference_time"])
        for table, name in (("VariRrlyrae", "RR Lyrae"), ("VariCepheid", "Cepheid")):
            row = self._read_one(table, source_id, ["pf", "p1_o", "epoch_g"])
            if row:
                if row["pf"]:
                    add(f"{name} (fundamental)", row["pf"], row["epoch_g"])
                elif row["p1_o"]:
                    add(f"{name} (first overtone)", row["p1_o"], row["epoch_g"])
        lpv = self._read_one(
            "VariLongPeriodVariable",
            source_id,
            ["model_phot_frequency", "model_reference_time"],
        )
        if lpv and lpv["model_phot_frequency"]:
            add(
                "Long-period variable",
                1.0 / lpv["model_phot_frequency"],
                lpv["model_reference_time"],
            )
        rot = self._read_one(
            "VariRotationModulation", source_id, ["best_rotation_period"]
        )
        if rot:
            add("Rotation", rot["best_rotation_period"], 0.0)
        return periods

    def _epoch_photometry(self, source_id: int) -> dict[str, Any] | None:
        bands = ("g", "bp", "rp")
        cols = [
            f"{b}_{c}" for b in bands for c in ("obs_time", "mag", "flux_over_error")
        ]
        tbl = self._read("EpochPhotometry", source_id, cols)
        if tbl is None:
            return None
        d = tbl.to_pydict()
        series = []
        for b in bands:
            t = np.array(d[f"{b}_obs_time"], dtype=float)
            m = np.array(d[f"{b}_mag"], dtype=float)
            foe = np.array(d[f"{b}_flux_over_error"], dtype=float)
            ok = np.isfinite(t) & np.isfinite(m)
            if not ok.any():
                continue
            err = np.where(foe[ok] > 0, MAG_ERR_FACTOR / foe[ok], np.nan)
            series.append(
                {
                    "name": b.upper(),
                    "x": _round_list(t[ok], 5),
                    "y": _round_list(m[ok], 4),
                    "y_err": _round_list(err, 4),
                    "flagged": None,
                }
            )
        if not series:
            return None
        return {
            "kind": CAP_EPOCH_PHOT,
            "n_points": sum(len(s["x"]) for s in series),
            "panels": [
                {
                    "title": "Light curve",
                    "x_label": TIME_LABEL,
                    "y_label": "Magnitude",
                    "invert_y": True,
                    "series": series,
                }
            ],
        }

    def _epoch_rv(self, source_id: int) -> dict[str, Any] | None:
        """Epoch RVs: single-lined (RV) and double-lined (primary/secondary)."""
        series: list[dict[str, Any]] = []
        n_transits = 0

        single = self._read(
            "RvsEpochParametersSingle",
            source_id,
            [
                "obs_time_rv",
                "radial_velocity",
                "radial_velocity_error",
                "rv_validity_flag",
                "outlier_status",
            ],
        )
        if single is not None:
            d = single.to_pydict()
            n_transits += single.num_rows
            bad = [
                not v or (o or 0) != 0
                for v, o in zip(d["rv_validity_flag"], d["outlier_status"])
            ]
            series += _rv_series("RV", d["obs_time_rv"], d["radial_velocity"],
                                 d["radial_velocity_error"], bad)  # fmt: skip

        double = self._read(
            "RvsEpochParametersDouble",
            source_id,
            [
                "obs_time_rv",
                "radial_velocity_primary", "radial_velocity_primary_error", "rv_validity_flag_primary",
                "radial_velocity_secondary", "radial_velocity_secondary_error", "rv_validity_flag_secondary",
            ],
        )  # fmt: skip
        if double is not None:
            d = double.to_pydict()
            n_transits = max(n_transits, double.num_rows)
            for comp in ("primary", "secondary"):
                series += _rv_series(
                    comp.capitalize(),
                    d["obs_time_rv"],
                    d[f"radial_velocity_{comp}"],
                    d[f"radial_velocity_{comp}_error"],
                    [not v for v in d[f"rv_validity_flag_{comp}"]],
                )

        if not n_transits:
            return None
        if series:
            t_all = np.concatenate([np.array(s["x"], dtype=float) for s in series])
            series += self._rv_model_series(
                source_id, np.nanmin(t_all), np.nanmax(t_all)
            )
        if not any(s.get("mode") != "lines" for s in series):
            # Transits exist but none yields an RV (typically faint stars):
            # say so instead of silently hiding the plot.
            return {
                "kind": CAP_EPOCH_RV,
                "n_points": 0,
                "panels": [],
                "note": f"{n_transits} RVS transit(s), none with a valid radial velocity.",
            }
        return {
            "kind": CAP_EPOCH_RV,
            "n_points": sum(len(s["x"]) for s in series if s.get("mode") != "lines"),
            "panels": [
                {
                    "title": "Epoch radial velocities",
                    "x_label": TIME_LABEL,
                    "y_label": "Radial velocity (km/s)",
                    "invert_y": False,
                    "series": series,
                }
            ],
            "note": "Flagged (hidden by default): invalid RV or nonzero outlier status.",
        }

    def _rv_model_series(
        self, source_id: int, t_min: float, t_max: float
    ) -> list[dict[str, Any]]:
        """Model RV curves for each Keplerian solution, in time and in phase."""
        out = []
        for p in self.get_periods(source_id):
            m = p["model"]
            if m is None:
                continue
            P, t0 = p["period"], p["t0"]
            n = int(np.clip((t_max - t_min) / P * 60, 400, 4000))
            t = np.linspace(
                t_min - 0.02 * (t_max - t_min), t_max + 0.02 * (t_max - t_min), n
            )
            phase = np.linspace(0, 1, 300)
            comps = [("primary", m["K1"], m["omega"])]
            if m.get("K2"):
                comps.append(("secondary", m["K2"], m["omega"] + 180.0))
            for comp, K, omega in comps:

                def curve(tt, K=K, omega=omega):
                    return science.kepler_rv(tt, P, t0, m["e"], omega, K, m["gamma"])

                name = p["label"] + (f" ({comp})" if len(comps) > 1 else "")
                out.append(
                    {
                        "name": name,
                        "mode": "lines",
                        "period_id": p["id"],
                        "x": _round_list(t, 4),
                        "y": _round_list(curve(t), 3),
                        "phase_x": _round_list(phase, 4),
                        "phase_y": _round_list(curve(t0 + phase * P), 3),
                    }
                )
        return out

    def _epoch_astrometry(self, source_id: int) -> dict[str, Any] | None:
        src = self.get_source(source_id)
        if src is None:
            return None
        tbl = self._read(
            "EpochAstrometry",
            source_id,
            [
                "obs_time_tcb",
                "obs_time_bary_corr",
                "scan_pos_angle",
                "parallax_factor_al",
                "centroid_pos_al",
                "centroid_pos_error_al",
                "used_by_agis_al",
            ],
        )
        if tbl is None:
            return None
        res = al_residuals(tbl.to_pydict(), src)
        if res is None:
            return None
        t_bary, psi, resid, err, used = res

        # Keep payloads bounded for very well-observed sources
        if len(resid) > MAX_TIMESERIES_POINTS:
            keep = np.sort(
                np.random.default_rng(source_id).choice(
                    len(resid), MAX_TIMESERIES_POINTS, replace=False
                )
            )
            t_bary, psi, resid, err, used = (
                a[keep] for a in (t_bary, psi, resid, err, used)
            )

        def series(x):
            return [
                {
                    "name": "AL residual",
                    "x": _round_list(x, 5),
                    "y": _round_list(resid, 4),
                    "y_err": _round_list(err, 4),
                    "flagged": (~used).tolist(),
                }
            ]

        terms = (
            "parallax and proper motion"
            if src.get("parallax_catalog", src.get("parallax")) is not None
            else "proper motion"
        )
        return {
            "kind": CAP_EPOCH_ASTROM,
            "n_points": len(resid),
            "panels": [
                {
                    "title": "Along-scan residuals vs time",
                    "x_label": TIME_LABEL,
                    "y_label": "AL residual (mas)",
                    "invert_y": False,
                    "series": series(t_bary),
                },
                {
                    "title": "Along-scan residuals vs scan angle",
                    "x_label": "Scan position angle (deg)",
                    "y_label": "AL residual (mas)",
                    "invert_y": False,
                    "series": series(psi),
                },
            ],
            "note": (
                f"Per-CCD along-scan abscissae minus the catalog {terms} model. "
                "Flagged (hidden by default): CCD transits not used by AGIS."
            ),
        }


def al_residuals(
    d: dict[str, list], src: dict[str, Any]
) -> tuple[np.ndarray, ...] | None:
    """Per-CCD along-scan residuals from the catalog astrometric solution.

    Args:
        d: EpochAstrometry columns as lists (one entry per transit; the
            per-CCD columns are lists of lists).
        src: Normalized source record with parallax, pmra, pmdec (any may be
            None, in which case that term is omitted).

    Returns:
        (barycentric time [days since J2010], scan angle [deg], residual [mas],
        error [mas], used_by_agis [bool]) flat per-CCD arrays, or None.
    """
    t, tb, psi, w, err, used, f_al = [], [], [], [], [], [], []
    for i in range(len(d["centroid_pos_al"])):
        n = len(d["centroid_pos_al"][i] or [])
        bary = d["obs_time_bary_corr"][i] or 0.0
        for k in range(n):
            ti = d["obs_time_tcb"][i][k]
            wi = d["centroid_pos_al"][i][k]
            if ti is None or wi is None:
                continue
            t.append(ti / NS_PER_DAY)
            tb.append((ti + bary) / NS_PER_DAY)
            psi.append(d["scan_pos_angle"][i][k])
            w.append(wi)
            err.append(d["centroid_pos_error_al"][i][k])
            used.append(bool(d["used_by_agis_al"][i][k]))
            f_al.append(d["parallax_factor_al"][i])
    if not w:
        return None

    t, tb, psi, w, err, f_al = (
        np.array(a, dtype=float) for a in (t, tb, psi, w, err, f_al)
    )
    used = np.array(used, dtype=bool)
    psi_rad = np.deg2rad(psi)
    ref_days = (src.get("ref_epoch") or 2017.5) - 2010.0
    dt_yr = (t - ref_days * 365.25) / 365.25

    model = np.zeros_like(w)
    # The epoch abscissae were fitted with the catalog (uncorrected) parallax
    plx = src.get("parallax_catalog", src.get("parallax"))
    if plx is not None:
        model += plx * np.nan_to_num(f_al)
    if src.get("pmra") is not None and src.get("pmdec") is not None:
        model += (
            src["pmra"] * np.sin(psi_rad) + src["pmdec"] * np.cos(psi_rad)
        ) * dt_yr
    return tb, psi, w - model, err, used


def apply_parallax_bias(src: dict[str, Any]) -> dict[str, Any]:
    """Replace ``parallax`` with the zero-point-corrected value, in place.

    DR4 provides ``tentative_parallax_bias`` (typically −0.02 to −0.05 mas);
    the corrected parallax is ``parallax − bias``, and everything downstream
    (distance, S/N cuts, kinematics, orbits) uses it. The catalog value is
    kept as ``parallax_catalog``; sources with a null bias (mostly
    2-parameter solutions) are left uncorrected.
    """
    plx = src.get("parallax")
    bias = src.get("tentative_parallax_bias")
    err = src.get("parallax_error")
    src["parallax_catalog"] = plx
    src["parallax_bias"] = bias
    src["parallax_corrected"] = plx is not None and bias is not None
    if src["parallax_corrected"]:
        src["parallax"] = plx - bias
        if err:
            src["parallax_over_error"] = src["parallax"] / err
    return src


def _rv_series(name: str, t, rv, err, flagged) -> list[dict[str, Any]]:
    """One RV series (empty list if no finite RVs)."""
    t, rv, err = (np.array(a, dtype=float) for a in (t, rv, err))
    ok = np.isfinite(t) & np.isfinite(rv)
    if not ok.any():
        return []
    return [
        {
            "name": name,
            "x": _round_list(t[ok], 5),
            "y": _round_list(rv[ok], 3),
            "y_err": _round_list(err[ok], 3),
            "flagged": np.asarray(flagged, dtype=bool)[ok].tolist(),
        }
    ]


def _tp(t_periastron: float | None) -> float | None:
    """NSS/LIA periastron epoch (days from J2017.5) → days since J2010.0."""
    return None if t_periastron is None else t_periastron + T_PERIASTRON_OFFSET_DAYS


def _kepler_model(r: dict[str, Any]) -> dict[str, float] | None:
    """Keplerian RV elements from a solution row, or None if incomplete."""
    keys = ("period", "t_periastron", "eccentricity", "arg_periastron",
            "semi_amplitude_primary", "center_of_mass_velocity")  # fmt: skip
    if any(r.get(k) is None or not np.isfinite(r[k]) for k in keys):
        return None
    k2 = r.get("semi_amplitude_secondary")
    return {
        "e": float(r["eccentricity"]),
        "omega": float(r["arg_periastron"]),
        "K1": float(r["semi_amplitude_primary"]),
        "K2": float(k2) if k2 is not None and np.isfinite(k2) else None,
        "gamma": float(r["center_of_mass_velocity"]),
    }


# ---------------------------------------------------------------------------
# DR3 <-> DR4 cross-match (Dr3Neighbourhood), shared by both releases
# ---------------------------------------------------------------------------

_XM_COLUMNS = ["angular_distance", "magnitude_difference", "probable_match"]


def _xm_rows(tbl, id_column: str) -> list[dict[str, Any]]:
    return [
        {
            "source_id": int(r[id_column]),
            "angular_distance_mas": to_python(r["angular_distance"]),
            "magnitude_difference": to_python(r["magnitude_difference"]),
            "probable_match": bool(r["probable_match"]),
        }
        for r in tbl.to_pylist()
    ]


def dr4_to_dr3_crossmatch(table: ParquetTable, dr4_id: int) -> dict[str, Any] | None:
    """DR3 counterparts of a DR4 source (table is keyed by DR4 source_id)."""
    if not table.available:
        return None
    try:
        tbl = table.read(dr4_id, ["dr3_source_id", *_XM_COLUMNS])
    except Exception as e:
        logger.error("DR3 cross-match failed for DR4 %d: %s", dr4_id, e)
        return None
    return format_crossmatch("dr3", _xm_rows(tbl, "dr3_source_id")) if tbl else None


def dr3_to_dr4_crossmatch(table: ParquetTable, dr3_id: int) -> dict[str, Any] | None:
    """DR4 counterparts of a DR3 source.

    The table is keyed by DR4 source_id, but the DR3 source_id encodes the
    same sky position, so the region is computable and only that region's
    (single) file is scanned for ``dr3_source_id``.
    """
    if not table.available:
        return None
    try:
        region = table.regions.region_for_source_id(dr3_id)
        if region is None:
            return None
        tbl = table.read_region_where(
            region, "dr3_source_id", dr3_id, columns=["source_id", *_XM_COLUMNS]
        )
    except Exception as e:
        logger.error("DR4 cross-match failed for DR3 %d: %s", dr3_id, e)
        return None
    return format_crossmatch("dr4", _xm_rows(tbl, "source_id")) if tbl else None


def probable_match_id(xm: dict[str, Any] | None) -> int | None:
    """The best counterpart's source_id, if it is flagged a probable match."""
    best = xm and xm["best"]
    return best["source_id"] if best and best["probable_match"] else None
