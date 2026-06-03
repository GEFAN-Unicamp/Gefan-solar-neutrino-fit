"""Isolated port of the solar probability logic in ``subprobsun.f``.

This module computes only the source-averaged solar quantity ``pe2(1:8)`` from
the original Fortran routine ``subprobsun.f``. It does not implement
``subprobearth.f``, Earth propagation, detector rates, chi-square calculations,
or minimization logic.

Fortran correspondence:

```
call probsun(dm, tg, s2_13, pe2)
```

where the Fortran variable ``dm`` is the grid variable later used as
``Delta m^2 / 4E`` in the global driver. The eight source order is:

1. pp
2. pep
3. hep
4. Be7
5. B8
6. N13
7. O15
8. F17

TODO: The interpolation helper ``divdif`` still needs direct validation against
legacy references when a suitable baseline is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .loaders import immutable_array, load_root_input_tables
from .paths import runtime_data_root
from .numerics import divdif_prechecked


SOLAR_SOURCE_NAMES = ("pp", "pep", "hep", "Be7", "B8", "N13", "O15", "F17")
N_SOLAR_SOURCES = 8


@dataclass(frozen=True)
class SolarTables:
    """Solar density and production-distribution tables used by ``probsun``.

    Attributes mirror the COMMON-block data used by ``subprobsun.f``:

    - ``rr_b`` and ``rho_b`` correspond to ``/sun1/`` density arrays.
    - ``r0`` and ``production`` correspond to the source production arrays
      ``fl1r0`` through ``fl8r0`` in ``/sun1/`` and ``/sun2/``.
    """

    rr_b: np.ndarray
    rho_b: np.ndarray
    r0: np.ndarray
    production: np.ndarray


@dataclass(frozen=True)
class SolarProbabilityResult:
    """Result of the isolated ``subprobsun.f`` calculation."""

    pe2: np.ndarray
    production_sums: np.ndarray
    weighted_probability_sums: np.ndarray


@dataclass(frozen=True)
class _SolarPrecomputedInputs:
    """Static interpolation results for one immutable solar table set."""

    density_log10_at_r0: np.ndarray
    source_weights: np.ndarray
    production_sums: np.ndarray


_SOLAR_PRECOMPUTED_CACHE: dict[int, tuple[SolarTables, _SolarPrecomputedInputs]] = {}


def load_solar_tables() -> SolarTables:
    """Load solar input tables needed by ``subprobsun.f``.

    Source files:

    - ``bs2005op.dat``: Fortran reads ``rr_b``, ``rho_b``, and an ignored third
      value. The raw file has an additional fourth column, also ignored here.
    - ``bs05opflux2.dat``: Fortran reads ``r0`` and eight source production
      distributions.
    """

    return _load_solar_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_solar_tables_cached(data_root: str) -> SolarTables:
    tables = load_root_input_tables(["solar_density", "solar_production"])
    density = tables["solar_density"]
    production = tables["solar_production"]
    return SolarTables(
        rr_b=immutable_array(density[:, 0]),
        rho_b=immutable_array(density[:, 1]),
        r0=immutable_array(production[:, 0]),
        production=immutable_array(production[:, 1 : 1 + N_SOLAR_SOURCES]),
    )


def compute_pe2(dm_over_4e: float, tg: float, s2_13: float, tables: SolarTables | None = None) -> np.ndarray:
    """Compute source-averaged ``pe2(1:8)`` as in ``subprobsun.f``.

    Args:
        dm_over_4e: Fortran ``dm`` argument, effectively ``Delta m^2 / 4E``.
        tg: ``tan^2(theta12)``.
        s2_13: ``sin^2(theta13)``.
        tables: Optional preloaded solar tables. If omitted, the tables are
            loaded from the read-only repository inputs.

    Returns:
        NumPy array of shape ``(8,)`` in the Fortran source order:
        pp, pep, hep, Be7, B8, N13, O15, F17.
    """

    return compute_solar_probability_result(dm_over_4e, tg, s2_13, tables).pe2


def compute_solar_probability_result(
    dm_over_4e: float,
    tg: float,
    s2_13: float,
    tables: SolarTables | None = None,
) -> SolarProbabilityResult:
    """Compute ``pe2`` plus intermediate sums for validation.

    This preserves the structure of ``subprobsun.f``: loop over all 501
    production radii, interpolate solar density with order 2, interpolate each
    source distribution with order 1, accumulate source weights, and divide the
    weighted sums by the source sums.
    """

    if tables is None:
        tables = load_solar_tables()
    _validate_inputs(dm_over_4e, tg, s2_13, tables)

    c_2t = (1.0 - tg) / (1.0 + tg)
    s_2t = np.sqrt(1.0 - c_2t**2)

    precomputed = _precomputed_inputs_for_tables(tables)
    production_sums = precomputed.production_sums.copy()
    weighted_probability_sums = np.zeros(N_SOLAR_SOURCES, dtype=np.float64)

    for radius_index, density_log10 in enumerate(precomputed.density_log10_at_r0):
        rhosol = (1.0 - s2_13) * 10.0**density_log10

        aa = rhosol - dm_over_4e * c_2t
        bb = dm_over_4e * s_2t
        c_2tm = -aa / np.sqrt(aa**2 + bb**2)
        pe2tmp = 0.5 * (1.0 - c_2tm)

        for source_index in range(N_SOLAR_SOURCES):
            source_weight = precomputed.source_weights[radius_index, source_index]
            weighted_probability_sums[source_index] += source_weight * pe2tmp

    if np.any(production_sums == 0.0):
        raise ValueError("encountered zero production sum while computing pe2")

    pe2 = weighted_probability_sums / production_sums
    return SolarProbabilityResult(
        pe2=pe2,
        production_sums=production_sums,
        weighted_probability_sums=weighted_probability_sums,
    )


def _precomputed_inputs_for_tables(tables: SolarTables) -> _SolarPrecomputedInputs:
    if _tables_are_immutable(tables):
        cache_key = id(tables)
        cached = _SOLAR_PRECOMPUTED_CACHE.get(cache_key)
        if cached is None or cached[0] is not tables:
            precomputed = _build_precomputed_inputs(tables)
            _SOLAR_PRECOMPUTED_CACHE[cache_key] = (tables, precomputed)
            return precomputed
        return cached[1]
    return _build_precomputed_inputs(tables)


def _build_precomputed_inputs(tables: SolarTables) -> _SolarPrecomputedInputs:
    density_log10_at_r0 = np.empty(tables.r0.size, dtype=np.float64)
    source_weights = np.empty((tables.r0.size, N_SOLAR_SOURCES), dtype=np.float64)
    production_sums = np.zeros(N_SOLAR_SOURCES, dtype=np.float64)

    for radius_index, rr in enumerate(tables.r0):
        # The first production point is r0=0, while bs2005op.dat starts at
        # rr_b=0.0016. The legacy divided-difference call handles this boundary
        # case; allow only this explicit solar-density extrapolation path here.
        density_log10_at_r0[radius_index] = divdif_prechecked(
            tables.rho_b,
            tables.rr_b,
            tables.rr_b.size,
            float(rr),
            2,
            allow_extrapolation=True,
        )

        for source_index in range(N_SOLAR_SOURCES):
            source_weight = divdif_prechecked(
                tables.production[:, source_index],
                tables.r0,
                tables.r0.size,
                abs(float(rr)),
                1,
            )
            source_weights[radius_index, source_index] = source_weight
            production_sums[source_index] += source_weight

    density_log10_at_r0.setflags(write=False)
    source_weights.setflags(write=False)
    production_sums.setflags(write=False)
    return _SolarPrecomputedInputs(
        density_log10_at_r0=density_log10_at_r0,
        source_weights=source_weights,
        production_sums=production_sums,
    )


def _tables_are_immutable(tables: SolarTables) -> bool:
    return (
        not tables.rr_b.flags.writeable
        and not tables.rho_b.flags.writeable
        and not tables.r0.flags.writeable
        and not tables.production.flags.writeable
    )


def _validate_inputs(dm_over_4e: float, tg: float, s2_13: float, tables: SolarTables) -> None:
    if not np.isfinite(dm_over_4e) or dm_over_4e <= 0.0:
        raise ValueError("dm_over_4e must be positive and finite")
    if not np.isfinite(tg) or tg <= 0.0:
        raise ValueError("tg must be positive and finite")
    if not np.isfinite(s2_13) or not (0.0 <= s2_13 <= 1.0):
        raise ValueError("s2_13 must be finite and in [0, 1]")
    if tables.rr_b.shape != (1268,):
        raise ValueError(f"unexpected rr_b shape {tables.rr_b.shape}")
    if tables.rho_b.shape != (1268,):
        raise ValueError(f"unexpected rho_b shape {tables.rho_b.shape}")
    if tables.r0.shape != (501,):
        raise ValueError(f"unexpected r0 shape {tables.r0.shape}")
    if tables.production.shape != (501, N_SOLAR_SOURCES):
        raise ValueError(f"unexpected production shape {tables.production.shape}")
    for name, array in {
        "rr_b": tables.rr_b,
        "rho_b": tables.rho_b,
        "r0": tables.r0,
        "production": tables.production,
    }.items():
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values")
