"""Isolated SNO table loading and component-rate prediction.

This module ports the table/component construction at the start of
``subsno.f``:

```
call sno(deltam,nenu,dm4e,probsnodd,probsnonn,rsno)
```

The original routine first builds six SNO component arrays in COMMON
``/fluxsno2/`` before fitting five polynomial parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .earth_probabilities import compute_earth_probabilities
from .loaders import immutable_array, load_root_input_tables
from .numerics import divdif_prechecked
from .paths import runtime_data_root
from .solar_probabilities import compute_pe2


N_SNO_POINTS = 124
N_SNO_PROBABILITY_POINTS = 401
_B8_SOURCE_INDEX = 4


@dataclass(frozen=True)
class SNOThreePhaseTables:
    """SNO all-phase table corresponding to COMMON ``/fluxsno1/``."""

    energy_mev: np.ndarray
    cc_day: np.ndarray
    cc_night: np.ndarray
    es_e_day: np.ndarray
    es_e_night: np.ndarray
    es_mu_day: np.ndarray
    es_mu_night: np.ndarray


@dataclass(frozen=True)
class SNOProbabilityGrid:
    """Fortran ``dm4e``, ``probsnodd``, and ``probsnonn`` inputs for SNO."""

    dm4e_log10: np.ndarray
    prob_day: np.ndarray
    prob_night: np.ndarray


@dataclass(frozen=True)
class SNOComponentPrediction:
    """SNO component arrays corresponding to COMMON ``/fluxsno2/``."""

    cc_day: np.ndarray
    cc_night: np.ndarray
    es_e_day: np.ndarray
    es_e_night: np.ndarray
    es_mu_day: np.ndarray
    es_mu_night: np.ndarray
    prob_day_at_sno_energy: np.ndarray
    prob_night_at_sno_energy: np.ndarray
    dm4e_query_log10: np.ndarray

    @property
    def component_totals(self) -> np.ndarray:
        """Return sums in Fortran ``/fluxsno2/`` component order."""

        return np.array(
            [
                self.cc_day.sum(),
                self.cc_night.sum(),
                self.es_e_day.sum(),
                self.es_e_night.sum(),
                self.es_mu_day.sum(),
                self.es_mu_night.sum(),
            ],
            dtype=np.float64,
        )


def load_sno_three_phase_tables() -> SNOThreePhaseTables:
    """Load ``sno3phase.in`` as used by ``rateschi2-all.f`` and ``subsno.f``."""

    return _load_sno_three_phase_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_sno_three_phase_tables_cached(data_root: str) -> SNOThreePhaseTables:
    table = load_root_input_tables(["sno_3phase"])["sno_3phase"]
    return SNOThreePhaseTables(
        energy_mev=immutable_array(table[:, 0]),
        cc_day=immutable_array(table[:, 1]),
        cc_night=immutable_array(table[:, 2]),
        es_e_day=immutable_array(table[:, 3]),
        es_e_night=immutable_array(table[:, 4]),
        es_mu_day=immutable_array(table[:, 5]),
        es_mu_night=immutable_array(table[:, 6]),
    )


def build_sno_probability_grid(
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None = None,
) -> SNOProbabilityGrid:
    """Build root-driver SNO probabilities as functions of ``log10(dm/4E)``.

    The root driver sets ``dm4e(j)=log10(dm)`` for a fixed grid in
    ``dm = Delta m^2/(4E)`` and fills:

    - ``probsnodd(j)=pday(5)`` for B8 daytime survival;
    - ``probsnonn(j)=pnight(5,8)`` for the SNO night-average profile.

    Python uses zero-based source/profile indices but preserves the same
    physical ordering.
    """

    if dm_over_4e_grid is None:
        dm_over_4e_grid = 10.0 ** np.linspace(-13.0, -9.0, N_SNO_PROBABILITY_POINTS)
    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    if dm_grid.ndim != 1 or dm_grid.size < 4:
        raise ValueError("dm_over_4e_grid must be a one-dimensional array with at least four points")
    if not np.isfinite(dm_grid).all() or np.any(dm_grid <= 0.0):
        raise ValueError("dm_over_4e_grid must contain positive finite values")
    if not np.all(np.diff(dm_grid) > 0.0):
        raise ValueError("dm_over_4e_grid must be strictly increasing")

    prob_day = np.empty(dm_grid.size, dtype=np.float64)
    prob_night = np.empty_like(prob_day)
    for index, dm_over_4e in enumerate(dm_grid):
        pe2 = compute_pe2(float(dm_over_4e), tg, s2_13)
        earth = compute_earth_probabilities(float(dm_over_4e), tg, s2_13, pe2)
        prob_day[index] = earth.pday[_B8_SOURCE_INDEX]
        prob_night[index] = earth.pnight[_B8_SOURCE_INDEX, 7]

    return SNOProbabilityGrid(
        dm4e_log10=np.log10(dm_grid),
        prob_day=prob_day,
        prob_night=prob_night,
    )


def _build_sno_probability_grid_from_earth_probabilities(
    dm_over_4e_grid: np.ndarray,
    pday: np.ndarray,
    pnight: np.ndarray,
) -> SNOProbabilityGrid:
    """Build the SNO probability grid from shared Earth probabilities."""

    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    pday_array = np.asarray(pday, dtype=np.float64)
    pnight_array = np.asarray(pnight, dtype=np.float64)
    prob_day = np.empty(dm_grid.size, dtype=np.float64)
    prob_night = np.empty_like(prob_day)
    for index in range(dm_grid.size):
        prob_day[index] = pday_array[index, _B8_SOURCE_INDEX]
        prob_night[index] = pnight_array[index, _B8_SOURCE_INDEX, 7]
    return SNOProbabilityGrid(
        dm4e_log10=np.log10(dm_grid),
        prob_day=prob_day,
        prob_night=prob_night,
    )


def compute_sno_component_prediction(
    deltam: float,
    probability_grid: SNOProbabilityGrid,
    tables: SNOThreePhaseTables | None = None,
) -> SNOComponentPrediction:
    """Build the SNO component arrays used by the SNO fit in ``subsno.f``.

    Args:
        deltam: Solar mass splitting used in the root driver. The Fortran query
            is ``log10(deltam/4.e6/esno(i))``.
        probability_grid: ``dm4e``, daytime, and SNO-night probabilities.
        tables: Optional preloaded ``sno3phase.in`` table.

    Returns:
        Six component arrays in the same order as COMMON ``/fluxsno2/``:
        charged-current day/night, electron-scattering electron flavor
        day/night, and electron-scattering non-electron flavor day/night.
    """

    if tables is None:
        tables = load_sno_three_phase_tables()
    _validate_sno_inputs(deltam, probability_grid, tables)

    query = np.log10(float(deltam) / 4.0e6 / tables.energy_mev)
    prob_day = np.empty(N_SNO_POINTS, dtype=np.float64)
    prob_night = np.empty_like(prob_day)
    for index, dm4e_value in enumerate(query):
        prob_day[index] = divdif_prechecked(
            probability_grid.prob_day,
            probability_grid.dm4e_log10,
            probability_grid.dm4e_log10.size,
            dm4e_value,
            2,
        )
        prob_night[index] = divdif_prechecked(
            probability_grid.prob_night,
            probability_grid.dm4e_log10,
            probability_grid.dm4e_log10.size,
            dm4e_value,
            2,
        )

    return SNOComponentPrediction(
        cc_day=prob_day * tables.cc_day,
        cc_night=prob_night * tables.cc_night,
        es_e_day=prob_day * tables.es_e_day,
        es_e_night=prob_night * tables.es_e_night,
        es_mu_day=(1.0 - prob_day) * tables.es_mu_day,
        es_mu_night=(1.0 - prob_night) * tables.es_mu_night,
        prob_day_at_sno_energy=prob_day,
        prob_night_at_sno_energy=prob_night,
        dm4e_query_log10=query,
    )


def _validate_sno_inputs(
    deltam: float,
    probability_grid: SNOProbabilityGrid,
    tables: SNOThreePhaseTables,
) -> None:
    if not np.isfinite(deltam) or deltam <= 0.0:
        raise ValueError("deltam must be positive and finite")
    if probability_grid.dm4e_log10.ndim != 1 or probability_grid.dm4e_log10.size < 4:
        raise ValueError("dm4e_log10 must be a one-dimensional array with at least four points")
    if probability_grid.prob_day.shape != probability_grid.dm4e_log10.shape:
        raise ValueError("prob_day must match dm4e_log10 shape")
    if probability_grid.prob_night.shape != probability_grid.dm4e_log10.shape:
        raise ValueError("prob_night must match dm4e_log10 shape")
    if not np.isfinite(probability_grid.dm4e_log10).all():
        raise ValueError("dm4e_log10 must contain finite values")
    if not np.all(np.diff(probability_grid.dm4e_log10) > 0.0):
        raise ValueError("dm4e_log10 must be strictly increasing")
    if not np.isfinite(probability_grid.prob_day).all() or not np.isfinite(probability_grid.prob_night).all():
        raise ValueError("SNO probability arrays must contain finite values")
    if np.any((probability_grid.prob_day < 0.0) | (probability_grid.prob_day > 1.0)):
        raise ValueError("SNO day probabilities must be in [0, 1]")
    if np.any((probability_grid.prob_night < 0.0) | (probability_grid.prob_night > 1.0)):
        raise ValueError("SNO night probabilities must be in [0, 1]")

    table_arrays = (
        tables.energy_mev,
        tables.cc_day,
        tables.cc_night,
        tables.es_e_day,
        tables.es_e_night,
        tables.es_mu_day,
        tables.es_mu_night,
    )
    if any(array.shape != (N_SNO_POINTS,) for array in table_arrays):
        raise ValueError(f"SNO table arrays must have shape {(N_SNO_POINTS,)}")
    if any(not np.isfinite(array).all() for array in table_arrays):
        raise ValueError("SNO table arrays must contain finite values")
    if np.any(tables.energy_mev <= 0.0) or not np.all(np.diff(tables.energy_mev) > 0.0):
        raise ValueError("SNO energy grid must be positive and strictly increasing")
    query_min = np.log10(float(deltam) / 4.0e6 / tables.energy_mev[-1])
    query_max = np.log10(float(deltam) / 4.0e6 / tables.energy_mev[0])
    if query_min < probability_grid.dm4e_log10[0] or query_max > probability_grid.dm4e_log10[-1]:
        raise ValueError("SNO dm4e query range is outside the probability grid")
