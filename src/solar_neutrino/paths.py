"""Filesystem paths for package runtime data."""

from __future__ import annotations

import os
from pathlib import Path


DATA_ROOT_ENV_VAR = "SOLAR_NEUTRINO_DATA_ROOT"
PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
REPOSITORY_ROOT = SRC_ROOT.parent
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data"


def repository_path(relative_path: str | Path) -> Path:
    """Return an absolute path inside the package repository."""

    return (REPOSITORY_ROOT / relative_path).resolve()


def runtime_data_root() -> Path:
    """Return the root used for input data at runtime.

    The default is ``data/`` at the repository root. Set
    ``SOLAR_NEUTRINO_DATA_ROOT`` to point at another directory containing the
    same table layout.
    """

    override = os.environ.get(DATA_ROOT_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_DATA_ROOT


def runtime_data_path(relative_path: str | Path) -> Path:
    """Return an absolute path under the configured runtime data root."""

    return (runtime_data_root() / relative_path).resolve()
