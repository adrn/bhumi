#!/usr/bin/env python
"""Precompute the background density maps shown behind the target on source pages.

Maps (log10 counts on a 2D grid, written as JSON for Plotly heatmaps):

* ``cmd``: color–absolute-magnitude diagram (BP−RP vs M_G) of sources with
  parallax S/N > 8 and BP/RP photometry  →  ``cmd_density.json``
* ``kinematics``: Galactocentric velocity diagrams of sources with parallax
  S/N > 5, proper motions and an RV, in the shared frame
  ``bhumi.science.GALCEN_FRAME``  →  ``toomre_density.json`` (−v_φ vs
  √(v_R² + v_z²)) and ``sausage_density.json`` (spherical v_r vs −v_φ);
  for DR4 with the actions catalog (``bhumi.vac.ActionsCatalog``) also
  ``actions_density.json``, the action diamond: J_φ/J_tot (prograde
  positive) vs (J_z − J_R)/J_tot, from the per-file catalog parquet files that
  match each GaiaSourceWithRv file row for row

The maps are log-density backgrounds, so by default only an evenly spaced
sample of ~300 files per table is read. Files are in HEALPix order, so this
covers the whole sky; use ``--sample-files 0`` to read everything. For DR4,
parallaxes are zero-point corrected (as in the web app), and the kinematic
maps read the smaller GaiaSourceWithRv table.

Outputs go to ``src/bhumi/static/<release>/`` by default.

Usage:
    uv run python scripts/precompute_densities.py --release dr4
    # quick test on a few files, written elsewhere:
    uv run python scripts/precompute_densities.py --release dr4 --sample-files 4 --output-dir /tmp/x
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

from bhumi.config import Settings
from bhumi.scan import list_files, read_columns

STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "bhumi" / "static"

# Bin definitions: (x_range, y_range, x_bin, y_bin). Ranges must match the
# axis ranges in app.js.
GRIDS = {
    # x = BP−RP, y = M_G (plotted inverted)
    "cmd": ((-1.0, 6.0), (-6.0, 16.0), 0.02, 0.05),
    # x = −v_φ, y = √(v_R² + v_z²)
    "toomre": ((-150, 450), (0, 400), 2.0, 2.0),
    # x = spherical v_r, y = −v_φ
    "sausage": ((-400, 400), (-400, 400), 2.0, 2.0),
    # x = J_φ/J_tot (prograde > 0), y = (J_z − J_R)/J_tot
    "actions": ((-1.0, 1.0), (-1.0, 1.0), 0.01, 0.01),
}
MAP_OUTPUTS = {"cmd": ["cmd"], "kinematics": ["toomre", "sausage", "actions"]}
CMD_PARALLAX_SNR = 8.0
KINEMATICS_PARALLAX_SNR = 5.0


def edges(name: str) -> tuple[np.ndarray, np.ndarray]:
    (x0, x1), (y0, y1), dx, dy = GRIDS[name]
    return np.arange(x0, x1 + dx / 2, dx), np.arange(y0, y1 + dy / 2, dy)


def empty_hist(name: str) -> np.ndarray:
    xe, ye = edges(name)
    return np.zeros((len(ye) - 1, len(xe) - 1))


def _good_parallax(d: dict, snr_min: float) -> np.ndarray:
    plx, err = d["parallax"], d["parallax_error"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.isfinite(plx) & (plx > 0) & (err > 0) & (plx / err > snr_min)


def cmd_file(release: str, path: Path) -> tuple[dict[str, np.ndarray], int, int]:
    cols = [
        "parallax",
        "parallax_error",
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
    ]
    d = read_columns(release, path, cols)
    good = (
        _good_parallax(d, CMD_PARALLAX_SNR)
        & np.isfinite(d["phot_g_mean_mag"])
        & np.isfinite(d["phot_bp_mean_mag"])
        & np.isfinite(d["phot_rp_mean_mag"])
    )
    bp_rp = d["phot_bp_mean_mag"][good] - d["phot_rp_mean_mag"][good]
    abs_g = d["phot_g_mean_mag"][good] + 5.0 * np.log10(d["parallax"][good]) - 10.0
    xe, ye = edges("cmd")
    h, _, _ = np.histogram2d(abs_g, bp_rp, bins=[ye, xe])
    return {"cmd": h}, len(good), int(good.sum())


def actions_file_for(path: Path, catalog_dir: Path) -> Path:
    """Actions catalog file matching a GaiaSourceWithRv parquet file.

    ``.../GaiaSourceWithRv/data/region=R/sector_S/GaiaSourceWithRv_R_S_K.parquet``
    → ``<catalog_dir>/actions/region=R/sector_S/GaiaSourceWithRv_R_S_K-actions.parquet``
    """
    rel = str(path).split("/data/", 1)[1]
    return catalog_dir / "actions" / rel.replace(".parquet", "-actions.parquet")


def action_diamond(path: Path, source_id: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Action-diamond histogram of the ``good`` rows (finite catalog actions only)."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["source_id", "J_R", "J_phi", "J_z", "flags"])
    if not np.array_equal(t["source_id"].to_numpy(), source_id):
        raise ValueError(f"{path.name}: rows do not match the parquet file")
    j = np.column_stack(
        [
            t[c].to_numpy(zero_copy_only=False).astype(float)
            for c in ("J_R", "J_phi", "J_z")
        ]
    )
    flags = t["flags"].to_numpy(zero_copy_only=False)
    j_r, j_phi, j_z = j[:, 0], j[:, 1], j[:, 2]
    j_tot = j_r + np.abs(j_phi) + j_z
    ok = good & (flags >= 0) & np.all(np.isfinite(j), axis=1) & (j_tot > 0)
    xe, ye = edges("actions")
    x = -j_phi[ok] / j_tot[ok]  # prograde positive (catalog L_z < 0 for prograde)
    y = (j_z[ok] - j_r[ok]) / j_tot[ok]
    return np.histogram2d(y, x, bins=[ye, xe])[0]


def kinematics_file(
    release: str, path: Path, actions_dir: Path | None = None
) -> tuple[dict[str, np.ndarray], int, int]:
    import astropy.coordinates as coord
    import astropy.units as u

    from bhumi.science import GALCEN_FRAME

    cols = [
        "ra",
        "dec",
        "parallax",
        "parallax_error",
        "pmra",
        "pmdec",
        "radial_velocity",
    ]
    if actions_dir is not None:
        cols.append("source_id")
    d = read_columns(release, path, cols)
    good = (
        _good_parallax(d, KINEMATICS_PARALLAX_SNR)
        & np.isfinite(d["pmra"])
        & np.isfinite(d["pmdec"])
        & np.isfinite(d["radial_velocity"])
    )
    hists = {"toomre": empty_hist("toomre"), "sausage": empty_hist("sausage")}
    if actions_dir is not None:
        try:
            hists["actions"] = action_diamond(
                actions_file_for(path, actions_dir), d["source_id"], good
            )
        except (OSError, ValueError, KeyError) as e:
            # A bad catalog file only drops this file from the actions map
            print(f"  WARNING actions skipped: {e}", file=sys.stderr)
            hists["actions"] = empty_hist("actions")
    if good.any():
        sc = coord.SkyCoord(
            ra=d["ra"][good] * u.deg,
            dec=d["dec"][good] * u.deg,
            distance=(1.0 / d["parallax"][good]) * u.kpc,
            pm_ra_cosdec=d["pmra"][good] * u.mas / u.yr,
            pm_dec=d["pmdec"][good] * u.mas / u.yr,
            radial_velocity=d["radial_velocity"][good] * u.km / u.s,
        )
        g = sc.transform_to(GALCEN_FRAME)
        x, y, z = (getattr(g, c).to_value(u.kpc) for c in "xyz")
        vx, vy, vz = (getattr(g, c).to_value(u.km / u.s) for c in ("v_x", "v_y", "v_z"))
        R = np.hypot(x, y)
        r = np.sqrt(x**2 + y**2 + z**2)
        v_R = (x * vx + y * vy) / R
        v_phi = (x * vy - y * vx) / R  # same sign convention as science.py
        v_r = (x * vx + y * vy + z * vz) / r
        neg_vphi = -v_phi
        xe, ye = edges("toomre")
        hists["toomre"] = np.histogram2d(np.hypot(v_R, vz), neg_vphi, bins=[ye, xe])[0]
        xe, ye = edges("sausage")
        hists["sausage"] = np.histogram2d(neg_vphi, v_r, bins=[ye, xe])[0]
    return hists, len(good), int(good.sum())


FILE_FUNCS = {"cmd": (cmd_file, "all"), "kinematics": (kinematics_file, "rv")}


def write_density(path: Path, name: str, hist: np.ndarray) -> None:
    xe, ye = edges(name)
    log = np.where(hist > 0, np.log10(np.where(hist > 0, hist, 1)), np.nan)
    payload = {
        "x": ((xe[:-1] + xe[1:]) / 2).round(4).tolist(),
        "y": ((ye[:-1] + ye[1:]) / 2).round(4).tolist(),
        "z": [
            [None if np.isnan(v) else round(float(v), 3) for v in row] for row in log
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def run_map(args, settings: Settings, map_name: str) -> None:
    func, subset = FILE_FUNCS[map_name]
    outputs = list(MAP_OUTPUTS[map_name])
    if map_name == "kinematics":
        catalog = settings.dr4_actions_catalog if args.release == "dr4" else None
        if catalog is not None and catalog.exists():
            func = partial(func, actions_dir=catalog)
        else:
            outputs.remove("actions")
    files = list_files(settings, args.release, subset)
    if args.sample_files and args.sample_files < len(files):
        # Evenly spaced over the HEALPix-ordered list → uniform sky coverage
        idx = np.linspace(0, len(files) - 1, args.sample_files).round().astype(int)
        files = [files[i] for i in np.unique(idx)]
    print(
        f"[{map_name}] {len(files)} files ({args.release}, subset={subset}), {args.workers} workers"
    )

    totals = {name: empty_hist(name) for name in outputs}
    n_rows = n_sel = n_err = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(func, args.release, f): f for f in files}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                hists, n, k = fut.result()
            except Exception as e:
                n_err += 1
                print(f"  ERROR {futures[fut].name}: {e}", file=sys.stderr)
                continue
            for name, h in hists.items():
                totals[name] += h
            n_rows += n
            n_sel += k
            if i % 100 == 0 or i == len(files):
                el = time.time() - t0
                print(f"  [{i}/{len(files)}] {n_sel:,} selected of {n_rows:,} "
                      f"({el:.0f}s, ~{el / i * (len(files) - i):.0f}s left)", flush=True)  # fmt: skip

    print(f"[{map_name}] done: {n_sel:,} of {n_rows:,} sources, {n_err} file errors, "
          f"{time.time() - t0:.0f}s")  # fmt: skip
    out_dir = Path(args.output_dir) if args.output_dir else STATIC_DIR / args.release
    for name, hist in totals.items():
        write_density(out_dir / f"{name}_density.json", name, hist)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--release", required=True, choices=["dr3", "dr4"])
    ap.add_argument(
        "--maps", default="cmd,kinematics", help="comma-separated: cmd, kinematics"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--sample-files", type=int, default=300, help="files per table; 0 = all"
    )
    ap.add_argument(
        "--output-dir", default=None, help="default: src/bhumi/static/<release>/"
    )
    args = ap.parse_args()

    settings = Settings.from_env({**os.environ, "BHUMI_RELEASES": args.release})
    for map_name in args.maps.split(","):
        if map_name not in FILE_FUNCS:
            sys.exit(f"Unknown map {map_name!r}; choose from {list(FILE_FUNCS)}")
        run_map(args, settings, map_name)


if __name__ == "__main__":
    main()
