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
            # GSP-Spec: only the first source of each chunk has a solution
            gsp = np.full(n, np.nan, dtype=np.float32)
            gsp[0] = 4800.0
            f["teff_gspspec"] = gsp
            f["teff_gspspec_lower"] = gsp - 50
            f["teff_gspspec_upper"] = gsp + 50
            f["mgfe_gspspec"] = np.where(np.isnan(gsp), np.nan, 0.25).astype(np.float32)
            f["mgfe_gspspec_lower"] = np.where(np.isnan(gsp), np.nan, 0.2).astype(
                np.float32
            )
            f["mgfe_gspspec_upper"] = np.where(np.isnan(gsp), np.nan, 0.3).astype(
                np.float32
            )
            f["mgfe_gspspec_nlines"] = np.where(np.isnan(gsp), 0, 3).astype(np.int32)
            f["flags_gspspec"] = np.array([b"0" * 41] * n)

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


# Synthetic DR4 mirror. Sources live in region "000" (HEALPix-8 pixels
# 0-4095), the same sky as the DR3 fixture, so cross-matches resolve.
DR4_N = 12
DR4_PLX_BIAS = -0.03
AL_NOISE_MAS = 0.2


@pytest.fixture(scope="session")
def dr4_root(tmp_path_factory, dr3_ids) -> Path:
    """A tiny DR4-layout parquet mirror; source ids saved in ``ids.npy``.

    - One source keeps dr3_ids[2]'s id and matches it; another matches
      dr3_ids[4] (probable) plus a non-probable neighbour dr3_ids[0]; see
      ``dr4_crossmatch_ids``.
    - Sources 0-5 have epoch photometry/astrometry; 0-2 have epoch RVs
      (source 2's are all invalid); even sources have RVS mean spectra.
    """
    root = tmp_path_factory.mktemp("dr4")
    rng = np.random.default_rng(1)
    hp8 = np.sort(rng.choice(np.arange(0, 4096), DR4_N, replace=False))
    ids = np.array([dr4_sid(int(h), k) for k, h in enumerate(hp8)], dtype=np.int64)
    ids[0] = int(dr3_ids[2])  # unchanged id across releases
    ids = np.sort(ids)
    n = len(ids)
    np.save(root / "ids.npy", ids)

    plx = rng.uniform(0.5, 5.0, n)
    pmra, pmdec = rng.normal(0, 10, n), rng.normal(0, 10, n)
    rv = rng.normal(0, 30, n)
    rv[1::2] = np.nan
    gs = {
        "source_id": ids,
        "ra": rng.uniform(0, 360, n), "dec": rng.uniform(-90, 90, n),
        "l": rng.uniform(0, 360, n), "b": rng.uniform(-90, 90, n),
        "parallax": plx, "parallax_error": np.full(n, 0.05),
        "parallax_over_error": (plx / 0.05).astype(np.float32),
        "pmra": pmra, "pmra_error": np.full(n, 0.05),
        "pmdec": pmdec, "pmdec_error": np.full(n, 0.05),
        "radial_velocity": rv.astype(np.float32),
        "radial_velocity_error": np.full(n, 1.0, dtype=np.float32),
        "parallax_pmra_corr": np.full(n, 0.2, dtype=np.float32),
        "parallax_pmdec_corr": np.full(n, -0.1, dtype=np.float32),
        "pmra_pmdec_corr": np.full(n, 0.05, dtype=np.float32),
        "phot_g_mean_mag": rng.uniform(8, 18, n).astype(np.float32),
        "phot_bp_mean_mag": rng.uniform(8, 19, n).astype(np.float32),
        "phot_rp_mean_mag": rng.uniform(7, 17, n).astype(np.float32),
        "ruwe": np.full(n, 1.0, dtype=np.float32),
        "ref_epoch": np.full(n, 2017.5),
        # zero-point bias; null for the last source (left uncorrected)
        "tentative_parallax_bias": np.append(np.full(n - 1, DR4_PLX_BIAS), np.nan),
        "ap_origin": np.array(["<b>Aeneas</b>"] * n),  # markup must be escaped
        "teff": np.full(n, 5800.0, dtype=np.float32),
        "logg": np.full(n, 4.4, dtype=np.float32),
        "mh": np.full(n, np.nan, dtype=np.float32),
    }  # fmt: skip
    # Two files over two sectors to exercise the file binary search
    half = n // 2
    split = [{k: v[:half] for k, v in gs.items()}, {k: v[half:] for k, v in gs.items()}]
    write_dr4_table(
        root / "GaiaSource", {"000": split}, row_group_size=4, files_per_sector=1
    )
    has_rv = np.isfinite(rv)
    write_dr4_table(
        root / "GaiaSourceWithRv",
        {"000": [{k: v[has_rv] for k, v in gs.items()}]},
    )

    import pyarrow as pa

    spec_ids = ids[::2]
    m = len(spec_ids)
    write_dr4_table(
        root / "Spectroscopy" / "RvsMeanSpectrum",
        {"000": [{
            "source_id": spec_ids,
            "flux": pa.array([np.ones(961, dtype=np.float32)] * m, pa.list_(pa.float32())),
            "flux_error": pa.array([np.full(961, 0.01, dtype=np.float32)] * m, pa.list_(pa.float32())),
        }]},
    )  # fmt: skip

    # Epoch photometry: 20 transits for sources 0-5, BP missing on transit 0
    ep_ids = np.repeat(ids[:6], 20)
    t = np.tile(np.linspace(1700, 3600, 20), 6)
    bp = np.full(len(t), 15.5)
    bp[::20] = np.nan
    write_dr4_table(
        root / "Photometry" / "EpochPhotometry",
        {"000": [{
            "source_id": ep_ids,
            "g_obs_time": t, "g_mag": np.full(len(t), 15.0, dtype=np.float32),
            "g_flux_over_error": np.full(len(t), 100.0, dtype=np.float32),
            "bp_obs_time": t + 0.0001, "bp_mag": bp.astype(np.float32),
            "bp_flux_over_error": np.full(len(t), 50.0, dtype=np.float32),
            "rp_obs_time": t + 0.0002, "rp_mag": np.full(len(t), 14.5, dtype=np.float32),
            "rp_flux_over_error": np.full(len(t), 50.0, dtype=np.float32),
        }]},
        row_group_size=30,  # sources straddle row groups
    )  # fmt: skip

    # Epoch RVs for sources 0-2; source 2 all invalid; source 0 one outlier
    rv_ids = np.repeat(ids[:3], 5)
    valid = np.array([True] * 10 + [False] * 5)
    outlier = np.zeros(15, dtype=np.int32)
    outlier[1] = 8
    rv_vals = np.where(valid, 10.0, np.nan)
    write_dr4_table(
        root / "Spectroscopy" / "RvsEpochParametersSingle",
        {"000": [{
            "source_id": rv_ids, "obs_time_rv": np.tile(np.linspace(1800, 3500, 5), 3),
            "transit_id": np.arange(15, dtype=np.int64) + 1000,
            "radial_velocity": rv_vals.astype(np.float32),
            "radial_velocity_error": np.full(15, 1.0, dtype=np.float32),
            "rv_validity_flag": valid, "outlier_status": outlier,
        }]},
    )  # fmt: skip

    # Epoch astrometry generated from the catalog model + Gaussian noise
    rows = {k: [] for k in [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al",
    ]}  # fmt: skip
    for i in range(6):
        for tr in range(15):
            t_days = 1700 + 130 * tr
            psi = rng.uniform(-180, 180)
            f_al = rng.uniform(-1, 1)
            dt = (t_days - 7.5 * 365.25) / 365.25
            s, c = np.sin(np.deg2rad(psi)), np.cos(np.deg2rad(psi))
            model = plx[i] * f_al + (pmra[i] * s + pmdec[i] * c) * dt
            w = model + rng.normal(0, AL_NOISE_MAS, 10)
            w[0] += 50.0  # sky-mapper CCD: off-model, not used by AGIS
            rows["source_id"].append(ids[i])
            rows["obs_time_tcb"].append([int(t_days * 86400e9)] * 10)
            rows["obs_time_bary_corr"].append(1.5e11)
            rows["scan_pos_angle"].append([psi] * 10)
            rows["parallax_factor_al"].append(f_al)
            rows["centroid_pos_al"].append(w.tolist())
            rows["centroid_pos_error_al"].append([AL_NOISE_MAS] * 10)
            rows["used_by_agis_al"].append([False] + [True] * 9)
    write_dr4_table(
        root / "Astrometry" / "EpochAstrometry", {"000": [rows]}, row_group_size=20
    )

    write_dr4_table(
        root / "Variability" / "VariClassifierResult",
        {"000": [{
            "source_id": np.array([ids[3], ids[3]]),
            "classifier_name": ["nTransits:2+", "nTransits:5+"],
            "classifier_best_class_name": ["RR", "ECL"],
            "classifier_best_class_prob": np.array([0.4, 0.9], dtype=np.float32),
        }]},
    )  # fmt: skip
    # NSS: a complete SB1 for source 0 (has epoch RVs); SB1 + astrometric
    # orbit for source 4. Other variability tables are deliberately absent.
    write_dr4_table(
        root / "Non-single_stars" / "NssTwoBodyOrbit",
        {"000": [{
            "source_id": np.array([ids[0], ids[4], ids[4]]),
            "solution_type": ["SB1", "SB1", "Orbital"],
            "period": np.array([30.0, 12.0, 400.0]),
            "t_periastron": np.array([5.0, np.nan, np.nan]),
            "eccentricity": np.array([0.3, 0.1, 0.3]),
            "arg_periastron": np.array([45.0, np.nan, np.nan]),
            "semi_amplitude_primary": np.array([20.0, 8.0, np.nan]),
            "center_of_mass_velocity": np.array([10.0, np.nan, np.nan]),
            "significance": np.array([30.0, 5.0, 50.0]),
        }]},
    )  # fmt: skip
    # NSS extras: masses for source 0; a resolved pair 5 (primary) + 6
    # (secondary), with multiplicity for 5; an optical pair 7 → 8
    write_dr4_table(
        root / "Non-single_stars" / "NssMasses",
        {"000": [{
            "source_id": np.array([ids[0]]),
            "m1": np.array([1.1]), "m1_lower": np.array([1.0]), "m1_upper": np.array([1.2]),
            "m2": np.array([np.nan]),
            "combination_method": ["SB1_M1"],
        }]},
    )  # fmt: skip
    write_dr4_table(
        root / "Non-single_stars" / "NssResolvedPair",
        {"000": [{
            "source_id": np.array([ids[5]]), "source_id_secondary": np.array([ids[6]]),
            "solution_type": ["ResolvedPairLinear"],
            "separation": np.array([517.7]), "separation_error": np.array([0.5]),
            "position_angle": np.array([-70.6]),
        }]},
    )  # fmt: skip
    write_dr4_table(
        root / "Non-single_stars" / "NssMultiplicity",
        {"000": [{
            "source_id": np.array([ids[5]]), "number_of_pairs": np.array([1], dtype=np.int32),
            "related_sources": [[int(ids[6])]],
        }]},
    )  # fmt: skip
    write_dr4_table(
        root / "Non-single_stars" / "OpticalPair",
        {"000": [{
            "source_id": np.array([ids[7]]), "source_id_secondary": np.array([ids[8]]),
            "separation": np.array([1671.2]), "acceleration_flag": np.array([0], dtype=np.int32),
        }]},
    )  # fmt: skip
    write_dr4_table(
        root / "Variability" / "VariEclipsingBinary",
        {"000": [{
            "source_id": np.array([ids[0]]),
            "frequency": np.array([0.5]),
            "reference_time": np.array([2000.0]),
        }]},
    )  # fmt: skip
    # RVS epoch spectra for source 0, stored out of time order. Transits
    # 1000/1001 have valid epoch RVs (10 km/s); 9999 has no RV row.
    import pyarrow as pa  # noqa: F811

    ep_flux = [np.ones(961, dtype=np.float32) * v for v in (0.9, 1.0, 1.1)]
    ep_flux[2][5] = np.nan
    write_dr4_table(
        root / "Spectroscopy" / "RvsEpochSpectrum",
        {"000": [{
            "source_id": np.repeat(ids[0], 3),
            "transit_id": np.array([9999, 1000, 1001], dtype=np.int64),
            "obs_time_rv": np.array([3000.0, 1800.0, 2225.0]),
            "flux": pa.array(ep_flux, pa.list_(pa.float32())),
            "combined_ccds": np.array([3, 3, 2], dtype=np.int32),
            "is_contaminated": np.array([False, False, True]),
        }]},
    )  # fmt: skip

    # SB2 epoch RVs for source 3: primary valid, secondary partly invalid
    write_dr4_table(
        root / "Spectroscopy" / "RvsEpochParametersDouble",
        {"000": [{
            "source_id": np.repeat(ids[3], 4),
            "obs_time_rv": np.linspace(1800, 3000, 4),
            "radial_velocity_primary": np.array([20.0, -20.0, 15.0, -15.0], dtype=np.float32),
            "radial_velocity_primary_error": np.full(4, 2.0, dtype=np.float32),
            "rv_validity_flag_primary": np.ones(4, dtype=bool),
            "radial_velocity_secondary": np.array([-30.0, 30.0, np.nan, 25.0], dtype=np.float32),
            "radial_velocity_secondary_error": np.full(4, 3.0, dtype=np.float32),
            "rv_validity_flag_secondary": np.array([True, True, False, False]),
        }]},
    )  # fmt: skip

    # GSP-Spec for source 0: calibrated + raw parameters, FLAME, abundances
    write_dr4_table(
        root / "Astrophysical_parameters" / "ApRvs",
        {"000": [{
            "source_id": np.array([ids[0]]),
            "teff_gspspec": np.array([5000.0], dtype=np.float32),
            "teff_gspspec_lower": np.array([4950.0], dtype=np.float32),
            "teff_gspspec_upper": np.array([5050.0], dtype=np.float32),
            "teff_gspspec_calib": np.array([5100.0], dtype=np.float32),
            "teff_gspspec_lower_calib": np.array([5040.0], dtype=np.float32),
            "teff_gspspec_upper_calib": np.array([5160.0], dtype=np.float32),
            "logg_gspspec": np.array([2.5], dtype=np.float32),
            "logg_gspspec_calib": np.array([np.nan], dtype=np.float32),
            "mh_gspspec": np.array([np.nan], dtype=np.float32),
            "mass_flame_spec": np.array([1.2], dtype=np.float32),
            "mass_flame_spec_lower": np.array([1.1], dtype=np.float32),
            "mass_flame_spec_upper": np.array([1.3], dtype=np.float32),
            # 59-char DR4 flags: fluxNoise=1, loggCalibFlag=1; Mg pair (chars
            # 19-20) = "10"; Ce pair (chars 39-40) = "99"; others 0/9
            "flags_gspspec": ["0000001000000001" + "99" + "10" + "9" * 18 + "99" + "9" * 18 + "9"],
            "flags_flame_spec": ["1010"],
        }]},
    )  # fmt: skip
    write_dr4_table(
        root / "Astrophysical_parameters" / "ApChem",
        {"000": [{
            "source_id": np.array([ids[0]]),
            "mgfe_gspspec": np.array([0.30], dtype=np.float32),
            "mgfe_gspspec_lower": np.array([0.25], dtype=np.float32),
            "mgfe_gspspec_upper": np.array([0.35], dtype=np.float32),
            "mgfe_gspspec_nlines": np.array([4], dtype=np.int32),
            "mgfe_gspspec_calib": np.array([0.28], dtype=np.float32),
            "mgfe_gspspec_calib_lower": np.array([0.22], dtype=np.float32),
            "mgfe_gspspec_calib_upper": np.array([0.33], dtype=np.float32),
            "fem_gspspec": np.array([-0.05], dtype=np.float32),
            "cefe_gspspec": np.array([np.nan], dtype=np.float32),
            "cefe_gspspec_ulim": np.array([0.8], dtype=np.float32),
            "zrfe_gspspec": np.array([np.nan], dtype=np.float32),
        }]},
    )  # fmt: skip

    # Cross-match rows, sorted by DR4 source_id like the real files
    same, other = dr4_crossmatch_ids(ids, dr3_ids)
    xm = sorted([
        (same, int(dr3_ids[2]), 0.3, 0.01, True),
        (other, int(dr3_ids[0]), 900.0, 2.0, False),
        (other, int(dr3_ids[4]), 1.2, 0.02, True),
    ])  # fmt: skip
    write_dr4_table(
        root / "Cross_match" / "Dr3Neighbourhood",
        {"000": [{
            "source_id": np.array([r[0] for r in xm]),
            "dr3_source_id": np.array([r[1] for r in xm]),
            "angular_distance": np.array([r[2] for r in xm], dtype=np.float32),
            "magnitude_difference": np.array([r[3] for r in xm], dtype=np.float32),
            "proper_motion_propagation": np.ones(len(xm), dtype=bool),
            "probable_match": np.array([r[4] for r in xm]),
        }]},
    )  # fmt: skip
    return root


def dr4_crossmatch_ids(ids: np.ndarray, dr3_ids: np.ndarray) -> tuple[int, int]:
    """(DR4 source sharing dr3_ids[2]'s id, a DR4 source matched to dr3_ids[4])."""
    same = int(dr3_ids[2])
    other = int(ids[ids != same][0])
    return same, other


@pytest.fixture(scope="session")
def dr4_ids(dr4_root) -> np.ndarray:
    return np.load(dr4_root / "ids.npy")
