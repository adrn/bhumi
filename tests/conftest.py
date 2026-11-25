"""Synthetic data fixtures mimicking the on-disk layouts of each release."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

# Two HEALPix-8 chunk files: pixels 0-99 and 100-199
CHUNKS = [(0, 99), (100, 199)]
N_PER_CHUNK = 50


def _sid(healpix: int, k: int) -> int:
    """A source_id that encodes the given HEALPix-8 pixel."""
    return (healpix << 43) + 1000 + k


def _chunk_name(prefix: str, lo: int, hi: int) -> str:
    return f"{prefix}_{lo:06d}-{hi:06d}.hdf5"


@pytest.fixture(scope="session")
def dr3_root(tmp_path_factory) -> Path:
    """A tiny DR3-layout HDF5 store; all source ids are saved in ``ids.npy``."""
    root = tmp_path_factory.mktemp("dr3")
    rng = np.random.default_rng(42)
    for d in [
        "GaiaSource",
        "RvsMeanSpectrum",
        "XpSampledMeanSpectrum",
        "AstrophysicalParameters",
        "VariClassifierResult",
        "NssTwoBodyOrbit",
    ]:
        (root / d).mkdir()

    all_ids = []
    for lo, hi in CHUNKS:
        hp = rng.integers(lo, hi + 1, size=N_PER_CHUNK)
        ids = np.array([_sid(int(h), k) for k, h in enumerate(hp)], dtype=np.int64)
        all_ids.append(ids)
        n = len(ids)
        plx = rng.uniform(0.5, 5.0, n)
        plx[0] = -0.3  # one negative-parallax star per chunk
        with h5py.File(
            root / "GaiaSource" / _chunk_name("GaiaSource", lo, hi), "w"
        ) as f:
            f["source_id"] = ids
            f["ra"] = rng.uniform(0, 360, n)
            f["dec"] = rng.uniform(-90, 90, n)
            f["l"] = rng.uniform(0, 360, n)
            f["b"] = rng.uniform(-90, 90, n)
            f["parallax"] = plx
            f["parallax_error"] = np.full(n, 0.05)
            f["parallax_over_error"] = (plx / 0.05).astype(np.float32)
            f["pmra"] = rng.normal(0, 10, n)
            f["pmra_error"] = np.full(n, 0.05)
            f["pmdec"] = rng.normal(0, 10, n)
            f["pmdec_error"] = np.full(n, 0.05)
            rv = rng.normal(0, 30, n).astype(np.float32)
            rv[1::2] = np.nan  # half without RV
            f["radial_velocity"] = rv
            f["radial_velocity_error"] = np.full(n, 1.0, dtype=np.float32)
            f["phot_g_mean_mag"] = rng.uniform(8, 18, n).astype(np.float32)
            f["phot_bp_mean_mag"] = rng.uniform(8, 19, n).astype(np.float32)
            f["phot_rp_mean_mag"] = rng.uniform(7, 17, n).astype(np.float32)
            f["ruwe"] = np.full(n, 1.0, dtype=np.float32)
            f["has_rvs"] = np.arange(n) % 2 == 0
            f["has_xp_continuous"] = np.ones(n, dtype=bool)

        # Spectra for the stars with RVs (even rows); XP for all
        for prefix, npix, sel in [
            ("RvsMeanSpectrum", 2401, slice(0, None, 2)),
            ("XpSampledMeanSpectrum", 343, slice(None)),
        ]:
            sub = ids[sel]
            with h5py.File(root / prefix / _chunk_name(prefix, lo, hi), "w") as f:
                f["source_id"] = sub
                f["flux"] = rng.normal(1, 0.01, (len(sub), npix)).astype(np.float32)
                f["flux_error"] = np.full((len(sub), npix), 0.01, dtype=np.float32)

        with h5py.File(
            root
            / "AstrophysicalParameters"
            / _chunk_name("AstrophysicalParameters", lo, hi),
            "w",
        ) as f:
            f["source_id"] = ids
            f["teff_gspphot"] = np.full(n, 5000.0, dtype=np.float32)
            f["logg_gspphot"] = np.full(n, np.nan, dtype=np.float32)

        # Variability: class names stored as an HDF5 enum, like the real files
        enum = h5py.enum_dtype({"AGN": 0, "RR": 21, "GALAXY": 24}, basetype="i1")
        with h5py.File(
            root / "VariClassifierResult" / _chunk_name("VariClassifierResult", lo, hi),
            "w",
        ) as f:
            f["source_id"] = ids[:3]
            f.create_dataset(
                "best_class_name", data=np.array([24, 21, 0], dtype="i1"), dtype=enum
            )
            f["best_class_score"] = np.array([0.9, 0.5, np.nan], dtype=np.float32)

    ids = np.concatenate(all_ids)
    with h5py.File(root / "NssTwoBodyOrbit" / "NssTwoBodyOrbit_1.hdf5", "w") as f:
        nss_ids = ids[[7, 3, 60]]  # deliberately unsorted
        f["source_id"] = nss_ids
        f["period"] = np.array([10.0, 20.0, 30.0])
        f["eccentricity"] = np.array([0.1, 0.2, 0.3])
        f["semi_amplitude_primary"] = np.array([5.0, np.nan, 7.0])
        f["nss_solution_type"] = np.array([b"SB1", b"Orbital", b"SB1"])

    np.save(root / "ids.npy", ids)
    return root


@pytest.fixture(scope="session")
def dr3_ids(dr3_root) -> np.ndarray:
    return np.load(dr3_root / "ids.npy")


@pytest.fixture(scope="session")
def vac_paths(tmp_path_factory, dr3_ids) -> tuple[Path, Path]:
    """Sorted Andrae- and Zhang-style catalogs covering every other DR3 source."""
    d = tmp_path_factory.mktemp("vac")
    ids = np.sort(dr3_ids[::2])
    n = len(ids)
    andrae = d / "andrae.hdf5"
    with h5py.File(andrae, "w") as f:
        f["source_id"] = ids
        f["teff_xgboost"] = np.full(n, 5500.0)
        f["logg_xgboost"] = np.full(n, 4.4)
        f["mh_xgboost"] = np.full(n, -0.1)
        f["in_training_sample"] = np.zeros(n, dtype=bool)
    zhang = d / "zhang.h5"
    with h5py.File(zhang, "w") as f:
        f["gdr3_source_id"] = ids
        est = np.tile([5.6, -0.2, 4.3, 0.1, 2.0], (n, 1)).astype(np.float32)
        f["stellar_params_est"] = est
        f["stellar_params_err"] = np.full((n, 5), 0.05, dtype=np.float32)
        f["quality_flags"] = np.zeros(n, dtype=np.uint8)
        for c in ("feh_confidence", "teff_confidence", "logg_confidence"):
            f[c] = np.ones(n, dtype=np.float16)
    return andrae, zhang


# ---------------------------------------------------------------------------
# DR4-style region-partitioned parquet tables
# ---------------------------------------------------------------------------


def write_dr4_table(
    table_dir: Path,
    files_by_region: dict[str, list[dict]],
    row_group_size: int = 4,
    files_per_sector: int = 2,
) -> list[str]:
    """Write a DR4-layout parquet table plus its ``_MD5SUM.txt`` manifest.

    ``files_by_region`` maps region name → list of column dicts, one per file,
    already in source_id order. Files are spread over sectors of
    ``files_per_sector`` files each. Returns the relative file paths.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    name = table_dir.name
    rels = []
    for region, files in files_by_region.items():
        for k, cols in enumerate(files):
            sector = k // files_per_sector + 1
            rel = (
                f"data/region={region}/sector_{sector:03d}/"
                f"{name}_{region}_{sector:03d}_{k + 1:03d}.parquet"
            )
            (table_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table(cols), table_dir / rel, row_group_size=row_group_size
            )
            rels.append(rel)
    # Manifest in shuffled order: readers must not rely on its ordering
    lines = [f"{'0' * 32}  ./{r}\n" for r in reversed(rels)]
    (table_dir / "_MD5SUM.txt").write_text("".join(lines))
    return rels


def dr4_sid(hp8: int, k: int) -> int:
    return (hp8 << 43) + 10 + k
