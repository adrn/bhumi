FROM python:3.12-slim

# Install uv (pinned; bump deliberately)
COPY --from=ghcr.io/astral-sh/uv:0.13.3 /uv /usr/local/bin/uv

USER 524104
WORKDIR /app
ENV HOME=/app \
    UV_LINK_MODE=copy

COPY . .
# Runtime dependencies only (no dev/test groups), exactly as locked
RUN uv sync --locked --no-default-groups

# Run from the venv directly: `uv run` would re-sync and add default groups
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

# Configuration via environment variables (see README "Configuration"):
#   BHUMI_RELEASES         enabled releases                          (default: dr3,dr4)
#   BHUMI_DEFAULT_RELEASE  release that "/" redirects to             (default: latest public)
#   BHUMI_DR4_PUBLIC_AT    hide DR4 until this time (default: 2026-12-02T06:00:00-05:00; empty = public now)
#   BHUMI_DR3_ROOT         DR3 HDF5 root   (default: /mnt/ceph/users/gaia/dr3/hdf5)
#   BHUMI_DR4_ROOT         DR4 parquet root (default: /mnt/ceph/users/gaia/dr4)
#   BHUMI_ANDRAE_CATALOG   Andrae+2023 sorted HDF5 catalog
#   BHUMI_ZHANG_CATALOG    Zhang, Green & Rix 2023 sorted HDF5 catalog
#   BHUMI_DR4_ACTIONS_CATALOG  DR4 orbital-actions catalog (optional)
# The data directories must be mounted into the container at these paths.

CMD ["uvicorn", "bhumi.app:app", "--host", "0.0.0.0", "--port", "8000"]
