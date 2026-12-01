"""Server settings, read from environment variables.

Environment variables:
    BHUMI_RELEASES         Comma-separated list of enabled releases
                           (default: DEFAULT_RELEASES, "dr3,dr4").
    BHUMI_DEFAULT_RELEASE  Release that "/" redirects to (default: latest public release).
    BHUMI_DR4_PUBLIC_AT    Embargo: DR4 is hidden (every /dr4 URL is 404, and DR3
                           pages show no DR4 links) until this time, then served
                           with no restart. ISO 8601 with a UTC offset, e.g.
                           "2026-12-02T06:00:00-05:00". Unset → DEFAULT_PUBLIC_AT
                           (DR4: 6 AM US Eastern, 2 Dec 2026); empty → public now.
    BHUMI_DR3_ROOT         Gaia DR3 HDF5 root (default: /mnt/ceph/users/gaia/dr3/hdf5).
    BHUMI_DR4_ROOT         Gaia DR4 parquet root (default: /mnt/ceph/users/gaia/dr4).
    BHUMI_ANDRAE_CATALOG   Andrae+2023 catalog (sorted HDF5).
    BHUMI_ZHANG_CATALOG    Zhang, Green & Rix 2023 catalog (sorted HDF5).
    BHUMI_DR4_ACTIONS_CATALOG  DR4 orbital-actions catalog directory (parquet,
                           file-for-file with GaiaSourceWithRv; see
                           bhumi.vac.ActionsCatalog). Default: the VAC on the
                           DR4 mirror; empty → no actions. A missing directory
                           also means no actions.

BHUMI_GAIA_DATA_ROOT is accepted as a legacy alias for BHUMI_DR3_ROOT.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

KNOWN_RELEASES = ("dr3", "dr4")

# Defaults used when the matching environment variable is unset
DEFAULT_RELEASES = ("dr3", "dr4")
DEFAULT_PUBLIC_AT = {"dr4": "2026-12-02T06:00:00-05:00"}  # 6 AM US Eastern

_DEFAULT_DR3_ROOT = "/mnt/ceph/users/gaia/dr3/hdf5"
_DEFAULT_DR4_ROOT = "/mnt/ceph/users/gaia/dr4"
_DEFAULT_ANDRAE = "/mnt/home/apricewhelan/data/Gaia/vac/Andrae2023/table_1_catwise.hdf5"
_DEFAULT_DR4_ACTIONS = "/mnt/ceph/users/gaia/dr4/value_added_catalogs/GaiaSourceWithRv_actions_Price-Whelan"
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
    # Release → time it becomes public (timezone-aware); absent → public
    public_at: dict[str, datetime] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, when in self.public_at.items():
            if when.tzinfo is None or when.utcoffset() is None:
                raise ValueError(f"public_at[{name!r}] must include a UTC offset")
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
            for r in env.get("BHUMI_RELEASES", ",".join(DEFAULT_RELEASES)).split(",")
            if r.strip()
        )
        default = env.get("BHUMI_DEFAULT_RELEASE", "").strip().lower()
        if not default and releases:
            # Latest enabled release, in release order
            default = max(releases, key=KNOWN_RELEASES.index, default="dr3")
        dr3_root = env.get("BHUMI_DR3_ROOT") or env.get(
            "BHUMI_GAIA_DATA_ROOT", _DEFAULT_DR3_ROOT
        )
        public_at = {}
        for name in KNOWN_RELEASES:
            var = f"BHUMI_{name.upper()}_PUBLIC_AT"
            # Unset → default embargo; set but empty → public now
            value = env.get(var, DEFAULT_PUBLIC_AT.get(name, "")).strip()
            if value:
                public_at[name] = parse_public_at(var, value)
        return cls(
            releases=releases,
            public_at=public_at,
            default_release=default,
            dr3_root=Path(dr3_root),
            dr4_root=Path(env.get("BHUMI_DR4_ROOT", _DEFAULT_DR4_ROOT)),
            andrae_catalog=Path(env.get("BHUMI_ANDRAE_CATALOG", _DEFAULT_ANDRAE)),
            zhang_catalog=Path(env.get("BHUMI_ZHANG_CATALOG", _DEFAULT_ZHANG)),
            dr4_actions_catalog=(
                Path(actions)
                if (
                    actions := env.get(
                        "BHUMI_DR4_ACTIONS_CATALOG", _DEFAULT_DR4_ACTIONS
                    )
                )
                else None
            ),
        )


def parse_public_at(var: str, value: str) -> datetime:
    """An embargo time: ISO 8601 with an explicit UTC offset (else ValueError).

    A time without an offset is refused rather than read in the server's
    local time zone, which in a container is usually UTC.
    """
    try:
        when = datetime.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"{var}={value!r} is not an ISO 8601 time") from e
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(
            f"{var}={value!r} has no UTC offset; write e.g. 2026-12-02T06:00:00-05:00"
        )
    return when
