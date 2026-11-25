"""Server settings, read from environment variables.

Environment variables:
    BHUMI_RELEASES         Comma-separated list of enabled releases (default: "dr3").
    BHUMI_DEFAULT_RELEASE  Release that "/" redirects to (default: last enabled release).
    BHUMI_DR3_ROOT         Gaia DR3 HDF5 root (default: /mnt/ceph/users/gaia/dr3/hdf5).
    BHUMI_DR4_ROOT         Gaia DR4 parquet root (default: /mnt/ceph/users/gaia/dr4).
    BHUMI_ANDRAE_CATALOG   Andrae+2023 catalog (sorted HDF5).
    BHUMI_ZHANG_CATALOG    Zhang, Green & Rix 2023 catalog (sorted HDF5).
    BHUMI_DR4_ACTIONS_CATALOG  DR4 orbital-actions catalog (sorted HDF5; optional,
                           see bhumi.vac.ActionsCatalog). Unset → no actions.

BHUMI_GAIA_DATA_ROOT is accepted as a legacy alias for BHUMI_DR3_ROOT.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

KNOWN_RELEASES = ("dr3", "dr4")

_DEFAULT_DR3_ROOT = "/mnt/ceph/users/gaia/dr3/hdf5"
_DEFAULT_DR4_ROOT = "/mnt/ceph/users/gaia/dr4"
_DEFAULT_ANDRAE = "/mnt/home/apricewhelan/data/Gaia/vac/Andrae2023/table_1_catwise.hdf5"
_DEFAULT_ZHANG = (
    "/mnt/home/apricewhelan/data/Gaia/vac/Zhang2023/stellar_params_catalog_all.h5"
)


@dataclass(frozen=True)
class Settings:
    """Immutable server configuration."""

    releases: tuple[str, ...] = ("dr3",)
    default_release: str = "dr3"
    dr3_root: Path = Path(_DEFAULT_DR3_ROOT)
    dr4_root: Path = Path(_DEFAULT_DR4_ROOT)
    andrae_catalog: Path = Path(_DEFAULT_ANDRAE)
    zhang_catalog: Path = Path(_DEFAULT_ZHANG)
    dr4_actions_catalog: Path | None = None

    def __post_init__(self) -> None:
        if not self.releases:
            raise ValueError("At least one release must be enabled")
        unknown = set(self.releases) - set(KNOWN_RELEASES)
        if unknown:
            raise ValueError(
                f"Unknown release(s) {sorted(unknown)}; known: {KNOWN_RELEASES}"
            )
        if self.default_release not in self.releases:
            raise ValueError(
                f"Default release {self.default_release!r} is not enabled "
                f"(enabled: {self.releases})"
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        """Build settings from environment variables (or a given mapping)."""
        env = os.environ if env is None else env
        releases = tuple(
            r.strip().lower()
            for r in env.get("BHUMI_RELEASES", "dr3").split(",")
            if r.strip()
        )
        default = env.get("BHUMI_DEFAULT_RELEASE", "").strip().lower()
        if not default and releases:
            # Latest enabled release, in release order
            default = max(releases, key=KNOWN_RELEASES.index, default="dr3")
        dr3_root = env.get("BHUMI_DR3_ROOT") or env.get(
            "BHUMI_GAIA_DATA_ROOT", _DEFAULT_DR3_ROOT
        )
        return cls(
            releases=releases,
            default_release=default,
            dr3_root=Path(dr3_root),
            dr4_root=Path(env.get("BHUMI_DR4_ROOT", _DEFAULT_DR4_ROOT)),
            andrae_catalog=Path(env.get("BHUMI_ANDRAE_CATALOG", _DEFAULT_ANDRAE)),
            zhang_catalog=Path(env.get("BHUMI_ZHANG_CATALOG", _DEFAULT_ZHANG)),
            dr4_actions_catalog=(
                Path(env["BHUMI_DR4_ACTIONS_CATALOG"])
                if env.get("BHUMI_DR4_ACTIONS_CATALOG")
                else None
            ),
        )
