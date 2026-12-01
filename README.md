# Bhumi

A web viewer for [Gaia](https://www.cosmos.esa.int/web/gaia) data releases,
designed to run on a machine with local access to full release mirrors. It
currently serves [DR3](https://www.cosmos.esa.int/web/gaia/dr3) (HEALPix-chunked
HDF5 files) and DR4 (the region-partitioned parquet bulk download), side by
side.

Enter a `source_id`, a Gaia designation (`Gaia DR3 <id>`, `Gaia EDR3 <id>`,
`Gaia DR4 <id>` — mapped to the release you are browsing through the local
DR3↔DR4 cross-match), or an object name (e.g. `HD 4925`, resolved with the CDS
Sesame/SIMBAD service) and get a summary page: astrometry and photometry with
derived quantities, a color–magnitude diagram, spectra, pipeline and RVS
(GSP-Spec) stellar parameters and abundances, value-added catalogs,
variability and binarity, Galactic kinematics and an orbit (when full 6D
phase-space information with parallax S/N > 5 exists), and — for DR4 — epoch
photometry, radial velocities, and astrometry, with phase-folding and orbit
model overlays. Each page links to its counterpart in the other release and
offers a downloadable notebook that reproduces it. DR4 pages also offer all of
the source's data as one HDF5 file (raw Gaia rows with units and
descriptions, plus Bhumi's derived quantities).

## URLs

Each release is served under its own path; pages are shareable:

| URL                       | What                                        |
| ------------------------- | ------------------------------------------- |
| `/dr3/`, `/dr4/`          | Landing page for a release                  |
| `/dr4/?source_id=<id>`    | Source page                                 |
| `/dr4/?q=<name or id>`    | Resolve a name/designation, then redirect   |
| `/dr4/api/...`            | JSON API used by the page (`/docs` for all) |
| `/`, `/?source_id=<id>`   | Redirect to the default release             |
| `/api/...` (un-prefixed)  | Redirect to the default release's API       |

## Requirements

- [uv](https://docs.astral.sh/uv/) for package management
- Local access to the Gaia release mirrors you enable (see below)

## Installation

```sh
git clone https://github.com/adrn/bhumi.git
cd bhumi
uv sync
```

## Configuration

Settings are read from environment variables:

| Variable                | Meaning                                    | Default                              |
| ----------------------- | ------------------------------------------ | ------------------------------------ |
| `BHUMI_RELEASES`        | Comma-separated enabled releases           | `dr3,dr4`                            |
| `BHUMI_DEFAULT_RELEASE` | Release that `/` redirects to              | latest public release                |
| `BHUMI_DR4_PUBLIC_AT`   | Embargo: hide DR4 until this time (ISO 8601 with UTC offset); empty = public now | `2026-12-02T06:00:00-05:00` |
| `BHUMI_DR3_ROOT`        | DR3 HDF5 root (alias `BHUMI_GAIA_DATA_ROOT`) | `/mnt/ceph/users/gaia/dr3/hdf5`    |
| `BHUMI_DR4_ROOT`        | DR4 parquet root                           | `/mnt/ceph/users/gaia/dr4`           |
| `BHUMI_ANDRAE_CATALOG`  | Andrae+2023 catalog (HDF5, sorted by id)   | see `src/bhumi/config.py`            |
| `BHUMI_ZHANG_CATALOG`   | Zhang+2023 catalog (HDF5, sorted by id)    | see `src/bhumi/config.py`            |
| `BHUMI_DR4_ACTIONS_CATALOG` | DR4 orbital-actions catalog directory (parquet); empty = off | the VAC on the DR4 mirror |

With no variables set, both releases are served and `/` points to DR4 (once
it is public). For example, to serve DR3 only:

```sh
export BHUMI_RELEASES=dr3
```

### Scheduled release (embargo)

DR4 is hidden until 6 AM US Eastern on 2 December 2026 by default
(`DEFAULT_PUBLIC_AT` in `src/bhumi/config.py`). To use another time, set it
with an explicit UTC offset; set it empty to make DR4 public now:

```sh
export BHUMI_DR4_PUBLIC_AT=2026-12-02T06:00:00-05:00   # 6 AM US Eastern
export BHUMI_DR4_PUBLIC_AT=                            # public now
```

Until then every URL under `/dr4` and `/static/dr4` returns 404, `/`
redirects to DR3, and DR3 pages show no DR4 tab, counterparts or search
mappings. From that moment the running server serves DR4 and `/` redirects
to it, with no restart (visibility is checked on every request; embargoed
responses are sent with `Cache-Control: no-store`). The data must already be
mounted; it is warmed up at startup. A time without a UTC offset is refused
at startup. Check the server clock (`date -u`) after deploying.

## Usage

### Quick start (foreground)

```sh
uv run uvicorn bhumi.app:app --reload --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser (through an SSH tunnel if
the server runs on a remote machine: `ssh -L 8000:localhost:8000 <host>`).

### Server management script

A management script runs the server as a background process (it reads the
same environment variables):

```sh
./bhumi-server.sh start      # start in the background
./bhumi-server.sh status     # check if it is running
./bhumi-server.sh logs -f    # follow the log
./bhumi-server.sh restart
./bhumi-server.sh stop
```

### Docker

The image installs only runtime dependencies; mount the data directories at
the paths given by the environment variables above.

## Precomputed background maps

The color–magnitude and velocity (Toomre, v_r–v_φ) diagrams show a density
background stored in `src/bhumi/static/<release>/`. To regenerate it (e.g.
after changing the Galactocentric frame in `bhumi.science`):

```sh
uv run python scripts/precompute_densities.py --release dr4 --workers 8
```

By default the script reads an evenly spaced, sky-uniform sample of ~300 files
per table (about a minute per map); `--sample-files 0` reads everything.

## Development

```sh
uv run pytest          # tests use small synthetic DR3/DR4 mirrors
uv run ruff check .
uv run ruff format .
```

See `CLAUDE.md` for architecture notes and data conventions.

## License

See [LICENSE](LICENSE).
