"""Generic ASCII table loaders for root-driver input files.

The functions in this module correspond to the input-loading sections of
``rateschi2-all.f`` and to the table-reading role of ``subpreg.f``. They only
parse numeric tables into NumPy arrays. They do not apply physics
transformations, unit conversions, interpolation, oscillation probabilities,
detector rates, chi-square calculations, or minimization behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

from .paths import runtime_data_path


@dataclass(frozen=True)
class TableSpec:
    """Expected structure for a read-only Fortran input table."""

    relative_path: str
    expected_rows: int | None = None
    expected_cols: int | None = None
    fortran_source: str = "rateschi2-all.f"
    notes: str = ""


ROOT_INPUT_SPECS: dict[str, TableSpec] = {
    "sk1_elastic_el": TableSpec("detectors/superk/skspecel.zenithbins.dat", 181, 11),
    "sk1_elastic_mu": TableSpec("detectors/superk/skspecmu.zenithbins.dat", 181, 11),
    "sk3_elastic_el": TableSpec("detectors/superk/sk-iii.specel.dat", 196, 22),
    "sk3_elastic_mu": TableSpec("detectors/superk/sk-iii.specmu.dat", 196, 22),
    "sk4_elastic_el": TableSpec("detectors/superk/sk-iv.specel.dat", 196, 24),
    "sk4_elastic_mu": TableSpec("detectors/superk/sk-iv.specmu.dat", 196, 24),
    "sno_3phase": TableSpec(
        "detectors/sno/sno3phase.in",
        124,
        7,
        notes="Fortran root driver reads all seven columns via a continuation line.",
    ),
    "borexino_elastic_el": TableSpec("detectors/borexino/borexino-el.dat", 196, 7),
    "borexino_elastic_mu": TableSpec("detectors/borexino/borexino-mu.dat", 196, 7),
    "gallium_cross": TableSpec("detectors/low_energy/galliumcross.dat", 58, 2),
    "chlorine_cross": TableSpec(
        "detectors/low_energy/chlorinecross.dat",
        19,
        3,
        notes="The root Fortran read statement consumes the first two columns.",
    ),
    "pp_spectrum": TableSpec("solar/ppenergy.dat", 84, 2),
    "cno_spectrum": TableSpec("solar/cno.dat", 502, 4),
    "b8_spectrum": TableSpec(
        "solar/b8spec-2006.dat",
        155,
        3,
        notes=(
            "The root Fortran loop reads 155 numeric rows and later scales the "
            "second column by 1.e-3; this loader returns raw file contents."
        ),
    ),
    "hep_spectrum": TableSpec("solar/hepspectrum.dat", 1000, 2),
    "solar_density": TableSpec(
        "solar/bs2005op.dat",
        1268,
        4,
        notes="The root Fortran read statement consumes the first three columns.",
    ),
    "solar_production": TableSpec("solar/bs05opflux2.dat", 501, 9),
}


REGENERATION_SPECS: dict[str, TableSpec] = {
    "pregsk": TableSpec(
        "regeneration/normal/pregsk.dat",
        46 * 339,
        9,
        fortran_source="subpreg.f",
        notes="Blank-line separated tg blocks; seven SK columns after tg, dm.",
    ),
    "pregsno": TableSpec(
        "regeneration/normal/pregsno.dat",
        46 * 339,
        3,
        fortran_source="subpreg.f",
        notes="Blank-line separated tg blocks; one SNO night-average column.",
    ),
    "pregsg": TableSpec(
        "regeneration/normal/pregsg.dat",
        46 * 339,
        3,
        fortran_source="subpreg.f",
        notes="Blank-line separated tg blocks; one gallium/SAGE column.",
    ),
}


def load_ascii_table(
    path: str | Path,
    *,
    min_columns: int | None = None,
    max_rows: int | None = None,
) -> np.ndarray:
    """Load a whitespace-delimited numeric table into a 2D NumPy array.

    Blank lines and comment lines beginning with ``#`` are ignored. This matches
    the basic table-reading needs of the root driver and ``subpreg.f`` while
    remaining intentionally generic.
    """

    cached = _load_ascii_table_cached(
        str(Path(path).expanduser().resolve()),
        min_columns,
        max_rows,
    )
    return cached.copy()


def immutable_array(values: np.ndarray) -> np.ndarray:
    """Return a read-only float64 copy suitable for immutable data caches."""

    array = np.asarray(values, dtype=np.float64).copy()
    array.setflags(write=False)
    return array


@lru_cache(maxsize=None)
def _load_ascii_table_cached(
    path: str,
    min_columns: int | None,
    max_rows: int | None,
) -> np.ndarray:
    """Load and cache one immutable parsed ASCII table."""

    rows: list[list[float]] = []
    table_path = Path(path)
    with table_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            values = [float(token.replace("D", "E").replace("d", "e")) for token in stripped.split()]
            if min_columns is not None and len(values) < min_columns:
                raise ValueError(
                    f"{table_path}:{line_number} has {len(values)} columns; "
                    f"expected at least {min_columns}"
                )
            rows.append(values)
            if max_rows is not None and len(rows) >= max_rows:
                break

    if not rows:
        return immutable_array(np.empty((0, 0), dtype=np.float64))

    column_counts = {len(row) for row in rows}
    if len(column_counts) != 1:
        raise ValueError(f"{table_path} is not rectangular; column counts: {sorted(column_counts)}")

    return immutable_array(np.asarray(rows, dtype=np.float64))


def load_table_spec(spec: TableSpec) -> np.ndarray:
    """Load a table described by ``TableSpec`` from the runtime data root."""

    table = load_ascii_table(runtime_data_path(spec.relative_path), min_columns=spec.expected_cols)
    return table


def load_root_input_tables(names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load root-driver numeric input tables.

    Corresponds to the input-loading blocks in ``rateschi2-all.f`` for SK,
    SNO, Borexino, radiochemical cross sections, solar spectra, solar density,
    and solar production distributions.
    """

    selected = ROOT_INPUT_SPECS if names is None else {name: ROOT_INPUT_SPECS[name] for name in names}
    return {name: load_table_spec(spec) for name, spec in selected.items()}


def load_regeneration_tables(names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load precomputed Earth-regeneration tables used by ``subpreg.f``.

    The original Fortran reads `pregsk.dat`, `pregsno.dat`, and `pregsg.dat`
    with blank lines between `tg` blocks. This generic loader ignores the blank
    lines and returns rectangular numeric arrays.
    """

    selected = REGENERATION_SPECS if names is None else {name: REGENERATION_SPECS[name] for name in names}
    return {name: load_table_spec(spec) for name, spec in selected.items()}
