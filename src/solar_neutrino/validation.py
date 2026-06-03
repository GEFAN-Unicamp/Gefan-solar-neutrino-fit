"""Validation helpers for data loading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .loaders import ROOT_INPUT_SPECS, REGENERATION_SPECS, TableSpec, load_table_spec
from .paths import runtime_data_path


@dataclass(frozen=True)
class TableValidation:
    """Summary of a loaded table check."""

    name: str
    relative_path: str
    shape: tuple[int, int]
    expected_shape: tuple[int | None, int | None]
    exists: bool
    shape_matches: bool


def validate_table(name: str, spec: TableSpec) -> TableValidation:
    """Load a table and report whether it matches its expected shape."""

    path = runtime_data_path(spec.relative_path)
    if not path.exists():
        return TableValidation(
            name=name,
            relative_path=spec.relative_path,
            shape=(0, 0),
            expected_shape=(spec.expected_rows, spec.expected_cols),
            exists=False,
            shape_matches=False,
        )

    table = load_table_spec(spec)
    expected = (spec.expected_rows, spec.expected_cols)
    shape_matches = True
    if spec.expected_rows is not None:
        shape_matches = shape_matches and table.shape[0] == spec.expected_rows
    if spec.expected_cols is not None:
        shape_matches = shape_matches and table.shape[1] == spec.expected_cols
    return TableValidation(
        name=name,
        relative_path=spec.relative_path,
        shape=table.shape,
        expected_shape=expected,
        exists=True,
        shape_matches=shape_matches,
    )


def validate_all_known_tables() -> list[TableValidation]:
    """Validate root-driver and regeneration input tables."""

    specs = {**ROOT_INPUT_SPECS, **REGENERATION_SPECS}
    return [validate_table(name, spec) for name, spec in specs.items()]


def assert_nonempty_numeric_table(table: np.ndarray) -> None:
    """Raise if a loaded table is empty or contains non-finite values."""

    if table.ndim != 2:
        raise AssertionError(f"expected a 2D table, got ndim={table.ndim}")
    if table.size == 0:
        raise AssertionError("expected a non-empty table")
    if not np.isfinite(table).all():
        raise AssertionError("expected all table values to be finite")
