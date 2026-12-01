"""Gaia DR3 backend: HEALPix-chunked HDF5 files.

Layout under the DR3 root (default ``/mnt/ceph/users/gaia/dr3/hdf5``)::

    GaiaSource/GaiaSource_NNNNNN-NNNNNN.hdf5
    RvsMeanSpectrum/RvsMeanSpectrum_NNNNNN-NNNNNN.hdf5
    XpSampledMeanSpectrum/XpSampledMeanSpectrum_NNNNNN-NNNNNN.hdf5
    AstrophysicalParameters/AstrophysicalParameters_NNNNNN-NNNNNN.hdf5
    VariClassifierResult/VariClassifierResult_NNNNNN-NNNNNN.hdf5
    NssTwoBodyOrbit/NssTwoBodyOrbit_1.hdf5          (single file, unsorted)
"""

from __future__ import annotations

import logging
import threading
from functools import cached_property
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from bhumi import gspspec
from bhumi import science
from bhumi.science import cmd_from_arrays
from bhumi.releases.base import (
    CAP_ASTRO_PARAMS,
    CAP_CROSSMATCH,
    CAP_NOTEBOOK,
    CAP_NSS,
    CAP_RVS,
    CAP_RVS_PARAMS,
    CAP_VAC,
    CAP_VARI,
    CAP_XP,
    Release,
    cached_by_source,
    to_python,
)
from bhumi.storage.parquet_table import ParquetTable
from bhumi.storage.hdf5_chunks import FileIndex, find_row, healpix_from_source_id
from bhumi.vac import ValueAddedCatalogs

logger = logging.getLogger(__name__)

# Columns read from GaiaSource for the normalized source record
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
    "has_rvs",
    "has_xp_continuous",
]


# Fixed spectral grids (nm)
RVS_WAVELENGTH_NM = np.linspace(846.0, 870.0, 2401)
XP_WAVELENGTH_NM = np.linspace(336.0, 1020.0, 343)

# Human-readable descriptions for VariClassifierResult class names. The names
# themselves are read from the HDF5 enum dtype; this only adds descriptions.
VARI_CLASS_DESCRIPTIONS: dict[str, str] = {
    "AGN": "Active Galactic Nuclei (including Quasars)",
    "DSCT|GDOR|SXPHE": "δ Scuti / γ Doradus / SX Phoenicis",
    "WD": "White Dwarf variable (ZZ Ceti types)",
    "LPV": "Long Period Variable (Mira / OGLE SRG / semiregular)",
    "ACV|CP|MCP|ROAM|ROAP|SXARI": "Magnetic / Chemical Peculiar star",
    "S": "Short timescale variability",
    "MICROLENSING": "Microlensing event",
    "CEP": "Cepheid (δ Cep / anomalous / type-II)",
    "YSO": "Young Stellar Object",
    "RS": "RS Canum Venaticorum",
    "ACYG": "α Cygni variable",
    "BCEP": "β Cephei variable",
    "BE|GCAS|SDOR|WR": "Eruptive (Be / γ Cas / S Dor / Wolf-Rayet)",
    "SN": "Supernova",
    "SPB": "Slowly Pulsating B star",
    "ECL": "Eclipsing Binary",
    "ELL": "Ellipsoidal variable",
    "SYST": "Symbiotic variable star",
    "SOLAR_LIKE": "Solar-like variability (flares / spots / rotation)",
    "CV": "Cataclysmic variable",
    "SDB": "Sub-dwarf B star",
    "RR": "RR Lyrae",
    "EP": "Exoplanet transit",
    "RCB": "R Coronae Borealis",
    "GALAXY": "Galaxy",
}

# Columns read from AstrophysicalParameters (GSP-Phot, GSP-Spec, FLAME)
_AP_BASE_COLUMNS = [
    "teff_gspphot",
    "logg_gspphot",
    "mh_gspphot",
    "distance_gspphot",
    "azero_gspphot",
    "teff_gspspec",
    "logg_gspspec",
    "mh_gspspec",
    "alphafe_gspspec",
    "mass_flame",
    "radius_flame",
    "lum_flame",
    "age_flame",
]
AP_FLOAT_COLUMNS = [
    f"{c}{suffix}" for c in _AP_BASE_COLUMNS for suffix in ("", "_lower", "_upper")
]


class DR3Release(Release):
    """Gaia DR3 from the local HEALPix-chunked HDF5 store."""

    name = "dr3"
    label = "Gaia DR3"
    release_page_url = "https://www.cosmos.esa.int/web/gaia/dr3"
    capabilities = frozenset(
        {
            CAP_RVS,
            CAP_RVS_PARAMS,
            CAP_XP,
            CAP_ASTRO_PARAMS,
            CAP_VARI,
            CAP_NSS,
            CAP_VAC,
            CAP_NOTEBOOK,
        }
    )

    def __init__(
        self,
        root: Path,
        vac: ValueAddedCatalogs | None = None,
        dr4_crossmatch: ParquetTable | None = None,
    ) -> None:
        """
        Args:
            root: DR3 HDF5 root directory.
            vac: Value-added catalogs (DR3-keyed).
            dr4_crossmatch: DR4 ``Dr3Neighbourhood`` table, to link DR3
                sources forward to DR4 (enables the crossmatch capability).
        """
        super().__init__(vac=vac)
        self.root = Path(root)
        self._init_lock = threading.Lock()
        self.dr4_crossmatch = dr4_crossmatch
        if dr4_crossmatch is not None:
            self.capabilities = type(self).capabilities | {CAP_CROSSMATCH}

    # -- lazily built indexes (thread-safe: built once under a lock) --------

    def _index(self, attr: str, table: str) -> FileIndex:
        idx = self.__dict__.get(attr)
        if idx is None:
            with self._init_lock:
                idx = self.__dict__.get(attr)
                if idx is None:
                    idx = FileIndex(self.root / table, table)
                    self.__dict__[attr] = idx
        return idx

    @property
    def source_index(self) -> FileIndex:
        return self._index("_source_index", "GaiaSource")

    @property
    def rvs_index(self) -> FileIndex:
        return self._index("_rvs_index", "RvsMeanSpectrum")

    @property
    def xp_index(self) -> FileIndex:
        return self._index("_xp_index", "XpSampledMeanSpectrum")

    @property
    def vari_index(self) -> FileIndex:
        return self._index("_vari_index", "VariClassifierResult")

    @property
    def ap_index(self) -> FileIndex:
        return self._index("_ap_index", "AstrophysicalParameters")

    @property
    def nss_file(self) -> Path:
        return self.root / "NssTwoBodyOrbit" / "NssTwoBodyOrbit_1.hdf5"

    @cached_property
    def _nss_index(self) -> tuple[np.ndarray, np.ndarray]:
        """(sorted source_ids, original row indices) for the unsorted NSS file.

        cached_property assigns the returned tuple in one step, so other
        threads never observe a half-initialized index.
        """
        logger.info("Loading NssTwoBodyOrbit source_id index from %s", self.nss_file)
        with h5py.File(self.nss_file, "r") as f:
            raw_ids = f["source_id"][:]
        sort_idx = np.argsort(raw_ids)
        logger.info("NssTwoBodyOrbit index loaded: %d rows", len(raw_ids))
        return raw_ids[sort_idx], sort_idx

    def warm_up(self) -> None:
        super().warm_up()
        for idx in ("source_index", "rvs_index", "xp_index", "vari_index", "ap_index"):
            getattr(self, idx)
        if self.nss_file.exists():
            self._nss_index

    # -- core ---------------------------------------------------------------

    @cached_by_source()
    def get_source(self, source_id: int) -> dict[str, Any] | None:
        filepath = self.source_index.file_for_source(source_id)
        if filepath is None:
            logger.warning(
                "No file for source_id=%d (healpix=%d)",
                source_id,
                healpix_from_source_id(source_id),
            )
            return None

        with h5py.File(filepath, "r") as f:
            idx = find_row(f, source_id)
            if idx is None:
                logger.warning("source_id=%d not found in %s", source_id, filepath.name)
                return None
            return {
                col: (to_python(f[col][idx]) if col in f else None)
                for col in SOURCE_COLUMNS
            }

    def get_cmd_neighbors(self, source_id: int) -> dict[str, Any] | None:
        filepath = self.source_index.file_for_source(source_id)
        if filepath is None:
            return None

        with h5py.File(filepath, "r") as f:
            all_ids = f["source_id"][:]
            parallax = f["parallax"][:]
            plx_snr = f["parallax_over_error"][:]
            g_mag = f["phot_g_mean_mag"][:]
            bp_mag = f["phot_bp_mean_mag"][:]
            rp_mag = f["phot_rp_mean_mag"][:]

        return cmd_from_arrays(
            source_id, all_ids, parallax, g_mag, bp_mag, rp_mag, parallax_snr=plx_snr
        )

    def random_source_id(self, kind: str = "any") -> int | None:
        if kind == "spectra":
            return self._random_with_spectra()
        if kind == "orbit":
            return self._random_with_orbit()
        return self._random_any()

    # -- spectra ------------------------------------------------------------

    def _read_spectrum(
        self, index: FileIndex, source_id: int, wavelength: np.ndarray, what: str
    ) -> dict[str, Any] | None:
        filepath = index.file_for_source(source_id)
        if filepath is None:
            return None
        try:
            with h5py.File(filepath, "r") as f:
                idx = find_row(f, source_id)
                if idx is None:
                    return None
                flux = f["flux"][idx]
                flux_error = f["flux_error"][idx]
            return {
                "wavelength": wavelength.tolist(),
                "flux": flux.tolist(),
                "flux_error": flux_error.tolist(),
            }
        except Exception as e:
            logger.error("Failed to read %s for source_id=%d: %s", what, source_id, e)
            return None

    def get_rvs_spectrum(
        self, source_id: int, source: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if source is not None and source.get("has_rvs") is False:
            return None
        return self._read_spectrum(
            self.rvs_index, source_id, RVS_WAVELENGTH_NM, "RVS spectrum"
        )

    def get_xp_spectrum(
        self, source_id: int, source: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if source is not None and source.get("has_xp_continuous") is False:
            return None
        return self._read_spectrum(
            self.xp_index, source_id, XP_WAVELENGTH_NM, "XP spectrum"
        )

    # -- parameters, variability, multiplicity ------------------------------

    @cached_by_source()
    def _ap_row(self, source_id: int) -> dict[str, Any] | None:
        """The AstrophysicalParameters columns we display, read once per source.

        Shared by get_astro_params and get_rvs_params: each column is its own
        HDF5 dataset, so a cold read costs one chunk per column.
        """
        filepath = self.ap_index.file_for_source(source_id)
        if filepath is None:
            return None
        try:
            with h5py.File(filepath, "r") as f:
                row = find_row(f, source_id)
                if row is None:
                    return None
                cols = [c for c in AP_FLOAT_COLUMNS if c in f]
                cols += gspspec.needed_columns(f.keys())
                return {col: to_python(f[col][row]) for col in dict.fromkeys(cols)}
        except Exception as e:
            logger.error("AstrophysicalParameters failed for %d: %s", source_id, e)
            return None

    def get_astro_params(self, source_id: int) -> dict[str, Any] | None:
        values = self._ap_row(source_id)
        if values is None:
            return None
        result = {}
        for col in AP_FLOAT_COLUMNS:
            val = values.get(col)
            result[col] = round(val, 4) if isinstance(val, float) else val
        return result if any(v is not None for v in result.values()) else None

    def get_stellar_params(self, source_id: int) -> dict[str, Any] | None:
        """GSP-Phot T_eff and log g. Its [M/H] is left out: it has strong
        systematics (Andrae et al. 2023)."""
        values = self._ap_row(source_id)
        if not values or values.get("teff_gspphot") is None:
            return None
        return {
            "teff": values["teff_gspphot"],
            "logg": values.get("logg_gspphot"),
            "mh": None,
            "origin": "Gaia DR3 GSP-Phot",
        }

    def get_rvs_params(self, source_id: int) -> dict[str, Any] | None:
        """GSP-Spec parameters and abundances from AstrophysicalParameters."""
        values = self._ap_row(source_id)
        return gspspec.build_rvs_params(values, "dr3") if values else None

    def get_variability(self, source_id: int) -> dict[str, Any] | None:
        filepath = self.vari_index.file_for_source(source_id)
        if filepath is None:
            return None
        try:
            with h5py.File(filepath, "r") as f:
                idx = find_row(f, source_id)
                if idx is None:
                    return None

                result: dict[str, Any] = {}
                if "best_class_name" in f:
                    ds = f["best_class_name"]
                    code = int(ds[idx])
                    # Class names are stored as an HDF5 enum: {name: code}
                    enum = h5py.check_enum_dtype(ds.dtype) or {}
                    names = {v: k for k, v in enum.items()}
                    name = names.get(code, str(code))
                    result["best_class_name"] = name
                    result["best_class_description"] = VARI_CLASS_DESCRIPTIONS.get(name)

                if "best_class_score" in f:
                    score = to_python(f["best_class_score"][idx])
                    result["best_class_score"] = (
                        round(score, 4) if score is not None else None
                    )
            return result or None
        except Exception as e:
            logger.error("VariClassifierResult failed for %d: %s", source_id, e)
            return None

    def get_nss_orbit(self, source_id: int) -> dict[str, Any] | None:
        if not self.nss_file.exists():
            return None
        try:
            sorted_ids, sort_idx = self._nss_index
            pos = int(np.searchsorted(sorted_ids, source_id))
            if pos >= len(sorted_ids) or sorted_ids[pos] != source_id:
                return None

            row = int(sort_idx[pos])
            result: dict[str, Any] = {}
            with h5py.File(self.nss_file, "r") as f:
                for col in ("period", "eccentricity", "semi_amplitude_primary"):
                    if col in f:
                        val = to_python(f[col][row])
                        result[col] = round(val, 4) if val is not None else None
                if "nss_solution_type" in f:
                    ds = f["nss_solution_type"]
                    value = to_python(ds[row])
                    # Stored as an HDF5 enum (int8 code → name) in the real files
                    enum = h5py.check_enum_dtype(ds.dtype)
                    if enum:
                        names = {code: name for name, code in enum.items()}
                        value = names.get(value, value)
                    result["nss_solution_type"] = str(value)
            return result or None
        except Exception as e:
            logger.error("NssTwoBodyOrbit failed for %d: %s", source_id, e)
            return None

    def dr3_source_id_for(self, source_id: int) -> int | None:
        return source_id

    @cached_by_source()
    def get_crossmatch(self, source_id: int) -> dict[str, Any] | None:
        """DR4 counterpart(s), from DR4's Dr3Neighbourhood table."""
        if self.dr4_crossmatch is None:
            return None
        from bhumi.releases.dr4 import dr3_to_dr4_crossmatch

        return dr3_to_dr4_crossmatch(self.dr4_crossmatch, source_id)

    def source_id_from(self, release: str, source_id: int) -> int | None:
        if release == "dr4" and self.dr4_crossmatch is not None:
            from bhumi.releases.dr4 import dr4_to_dr3_crossmatch, probable_match_id

            return probable_match_id(
                dr4_to_dr3_crossmatch(self.dr4_crossmatch, source_id)
            )
        return None

    # -- random selection ---------------------------------------------------

    def _random_any(self) -> int | None:
        files = self.source_index.files
        if not files:
            return None
        rng = np.random.default_rng()
        try:
            with h5py.File(files[rng.integers(len(files))], "r") as f:
                ids = f["source_id"]
                return int(ids[rng.integers(len(ids))])
        except Exception as e:
            logger.error("Failed to pick random source: %s", e)
            return None

    def _random_from_rvs_file(self, rng: np.random.Generator) -> int:
        files = self.rvs_index.files
        with h5py.File(files[rng.integers(len(files))], "r") as f:
            ids = f["source_id"]
            return int(ids[rng.integers(len(ids))])

    def _random_with_spectra(self, max_attempts: int = 20) -> int | None:
        """A random source with both RVS and XP spectra."""
        if not len(self.rvs_index) or not len(self.xp_index):
            return None
        rng = np.random.default_rng()
        for _ in range(max_attempts):
            try:
                sid = self._random_from_rvs_file(rng)
                xp_path = self.xp_index.file_for_source(sid)
                if xp_path is None:
                    continue
                with h5py.File(xp_path, "r") as f:
                    if find_row(f, sid) is not None:
                        return sid
            except Exception as e:
                logger.error("Random spectra pick failed: %s", e)
        return None

    def _random_with_orbit(self, max_attempts: int = 20) -> int | None:
        """A random source with an RV and positive parallax."""
        if not len(self.rvs_index):
            return None
        rng = np.random.default_rng()
        for _ in range(max_attempts):
            try:
                sid = self._random_from_rvs_file(rng)
                source = self.get_source(sid)
                if (
                    source is not None
                    and science.compute_derived_quantities(source)["has_6d"]
                ):
                    return sid
            except Exception as e:
                logger.error("Random orbit pick failed: %s", e)
        return None
