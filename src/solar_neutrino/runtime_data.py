"""Runtime data discovery and validation for supported Python workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .loaders import REGENERATION_SPECS, ROOT_INPUT_SPECS, TableSpec
from .paths import DATA_ROOT_ENV_VAR, runtime_data_path, runtime_data_root


@dataclass(frozen=True)
class RuntimeDataFileStatus:
    """Existence and shape expectation metadata for one runtime data file."""

    name: str
    relative_path: str
    absolute_path: Path
    exists: bool
    expected_rows: int | None
    expected_cols: int | None
    required: bool
    notes: str


@dataclass(frozen=True)
class RuntimeDataStatus:
    """Validation summary for the configured runtime data root."""

    data_root: Path
    env_var: str
    files: tuple[RuntimeDataFileStatus, ...]

    @property
    def missing_required(self) -> tuple[RuntimeDataFileStatus, ...]:
        return tuple(file for file in self.files if file.required and not file.exists)

    @property
    def ok(self) -> bool:
        return not self.missing_required


def get_runtime_data_root() -> Path:
    """Return the active runtime data root.

    By default this is the repository root. Set ``SOLAR_NEUTRINO_DATA_ROOT`` to
    use a copied data tree.
    """

    return runtime_data_root()


def get_runtime_data_path(relative_path: str | Path) -> Path:
    """Return an absolute path for a runtime data file."""

    return runtime_data_path(relative_path)


def validate_runtime_data(
    names: Iterable[str] | None = None,
    *,
    include_regeneration: bool = True,
) -> RuntimeDataStatus:
    """Return deterministic runtime data availability metadata.

    Args:
        names: Optional selected table names from root-input and regeneration
            specs. If omitted, all supported runtime tables are checked.
        include_regeneration: Include precomputed Earth-regeneration tables.
    """

    specs = _selected_specs(names, include_regeneration=include_regeneration)
    files = [
        _status_for_spec(name, spec, required=True)
        for name, spec in sorted(specs.items())
    ]
    return RuntimeDataStatus(
        data_root=runtime_data_root(),
        env_var=DATA_ROOT_ENV_VAR,
        files=tuple(files),
    )


def require_runtime_data(
    names: Iterable[str] | None = None,
    *,
    include_regeneration: bool = True,
) -> RuntimeDataStatus:
    """Validate runtime data and raise a clear error if required files are missing."""

    status = validate_runtime_data(names, include_regeneration=include_regeneration)
    if status.missing_required:
        missing = "\n".join(
            f"- {file.name}: {file.relative_path} (looked under {status.data_root})"
            for file in status.missing_required
        )
        raise FileNotFoundError(
            "Required solar-neutrino runtime data files are missing.\n"
            f"Data root: {status.data_root}\n"
            f"Set {DATA_ROOT_ENV_VAR} to a directory containing the original input tables.\n"
            f"Missing files:\n{missing}"
        )
    return status


def runtime_data_summary(status: RuntimeDataStatus | None = None) -> dict[str, object]:
    """Return a small deterministic summary suitable for examples and smoke tests."""

    status = validate_runtime_data() if status is None else status
    return {
        "data_root": str(status.data_root),
        "env_var": status.env_var,
        "ok": status.ok,
        "file_count": len(status.files),
        "missing_required": [file.relative_path for file in status.missing_required],
    }


def _selected_specs(names: Iterable[str] | None, *, include_regeneration: bool) -> dict[str, TableSpec]:
    specs = dict(ROOT_INPUT_SPECS)
    if include_regeneration:
        specs.update(REGENERATION_SPECS)
    if names is None:
        return specs
    selected: dict[str, TableSpec] = {}
    for name in names:
        if name not in specs:
            raise KeyError(f"unknown runtime data table {name!r}")
        selected[name] = specs[name]
    return selected


def _status_for_spec(name: str, spec: TableSpec, *, required: bool) -> RuntimeDataFileStatus:
    path = runtime_data_path(spec.relative_path)
    return RuntimeDataFileStatus(
        name=name,
        relative_path=spec.relative_path,
        absolute_path=path,
        exists=path.exists(),
        expected_rows=spec.expected_rows,
        expected_cols=spec.expected_cols,
        required=required,
        notes=spec.notes,
    )
