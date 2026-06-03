"""Isolated table-usage port of ``subprobearth.f``.

This module combines source-averaged solar quantities ``pe2(1:8)`` with the
precomputed Earth-regeneration tables reconstructed from ``subpreg.f``. It
ports only the table-usage and probability-combination logic in
``subprobearth.f``. It does not implement the separate Earth-propagation
generator routines, detector rates, chi-square calculations, or minimization
logic.

Fortran correspondence:

```
call probearthdetector(dm, tg, s2_13, pday, pnight, pe2)
```

The Fortran COMMON block ``/preg/a2e,na2e,preg`` is represented by
``RegenerationTables`` from ``regeneration_tables.py``. Python arrays use
zero-based indexing:

- ``pday[source]`` maps to Fortran ``pday(n)``.
- ``pnight[source, profile]`` maps to Fortran ``pnight(n,k)``.
- ``p2e[profile]`` maps to Fortran ``p2e(k)``.

The nine night profiles follow the comments in ``subprobearth.f`` and the table
layout from ``subpreg.f``:

1. SK zenith bin 1
2. SK zenith bin 2
3. SK zenith bin 3
4. SK zenith bin 4
5. SK zenith bin 5
6. SK zenith bin 6
7. SK night average
8. SNO night average
9. GALLEX/GNO and SAGE night average

The Fortran routine uses regular-grid interpolation on ``tg`` and
``log10(dm)``. This port delegates to ``numerics.fint``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerics import fint
from .regeneration_tables import (
    NDM,
    N_PROFILES,
    NTG,
    RegenerationTables,
    load_normal_regeneration_tables,
)
from .solar_probabilities import N_SOLAR_SOURCES


N_NIGHT_PROFILES = N_PROFILES
N_SK_ZENITH_BINS = 6
NIGHT_PROFILE_NAMES = (
    "SK zenith bin 1",
    "SK zenith bin 2",
    "SK zenith bin 3",
    "SK zenith bin 4",
    "SK zenith bin 5",
    "SK zenith bin 6",
    "SK night average",
    "SNO night average",
    "GALLEX/GNO and SAGE night average",
)


@dataclass(frozen=True)
class EarthProbabilityResult:
    """Result of the isolated ``subprobearth.f`` table-usage calculation."""

    pday: np.ndarray
    pnight: np.ndarray
    p2e: np.ndarray


def compute_earth_probabilities(
    dm_over_4e: float,
    tg: float,
    s2_13: float,
    pe2: np.ndarray,
    tables: RegenerationTables | None = None,
) -> EarthProbabilityResult:
    """Compute day and night probabilities from ``pe2`` and ``/preg/`` tables.

    Args:
        dm_over_4e: Fortran ``dm`` argument, used as ``log10(dm)`` for Earth
            regeneration table lookup.
        tg: ``tan^2(theta12)``.
        s2_13: ``sin^2(theta13)``.
        pe2: Source-averaged solar quantity from ``subprobsun.f`` with shape
            ``(8,)``.
        tables: Optional reconstructed ``/preg/`` COMMON contents. If omitted,
            the normal precomputed regeneration tables are loaded from the
            read-only repository files.

    Returns:
        ``EarthProbabilityResult`` containing ``pday(8)``, ``pnight(8,9)``, and
        intermediate ``p2e(9)`` in the Fortran source/profile order.
    """

    if tables is None:
        tables = load_normal_regeneration_tables()

    pe2_array = np.asarray(pe2, dtype=np.float64)
    _validate_inputs(dm_over_4e, tg, s2_13, pe2_array, tables)

    s2_t = tg / (1.0 + tg)
    c2_t = 1.0 / (1.0 + tg)
    c2_13 = 1.0 - s2_13

    p2e = _compute_p2e_profiles(dm_over_4e, tg, s2_t, tables)

    pday = c2_13**2 * ((1.0 - pe2_array) * c2_t + pe2_array * s2_t) + s2_13**2

    pnight = np.empty((N_SOLAR_SOURCES, N_NIGHT_PROFILES), dtype=np.float64)
    for source_index in range(N_SOLAR_SOURCES):
        for profile_index in range(N_NIGHT_PROFILES):
            p_2e = p2e[profile_index]
            p_1e = 1.0 - p_2e
            pnight[source_index, profile_index] = (
                c2_13**2
                * ((1.0 - pe2_array[source_index]) * p_1e + pe2_array[source_index] * p_2e)
                + s2_13**2
            )

    return EarthProbabilityResult(pday=pday, pnight=pnight, p2e=p2e)


def _compute_p2e_profiles(
    dm_over_4e: float,
    tg: float,
    s2_t: float,
    tables: RegenerationTables,
) -> np.ndarray:
    log10_dm = float(np.log10(dm_over_4e))

    # Fortran fallback:
    # if(x2e(2).gt.a2e(na2e(1)+na2e(2))) p2e(i)=s2_t
    if log10_dm > tables.log10_dm_grid[-1]:
        return np.full(N_NIGHT_PROFILES, s2_t, dtype=np.float64)

    p2e = np.empty(N_NIGHT_PROFILES, dtype=np.float64)
    for profile_index in range(N_NIGHT_PROFILES):
        p2e[profile_index] = _interpolate_profile_with_fint(
            tables.preg_common[profile_index],
            tables.na2e,
            tables.a2e,
            tg,
            log10_dm,
        )
    return p2e


def _interpolate_profile_with_fint(
    profile: np.ndarray,
    na2e: np.ndarray,
    a2e: np.ndarray,
    tg: float,
    log10_dm: float,
) -> float:
    """Interpolate one ``preg(k,:,:)`` profile on ``tg`` and ``log10(dm)``.

    This mirrors the Fortran call
    ``fint(2,x2e,na2e,a2e,pregtmp)``. The profile array uses logical Fortran
    axis order ``preg(k,itg,jdm)``, represented in Python as
    ``profile[itg_index, jdm_index]``.
    """

    if profile.shape != (NTG, NDM):
        raise ValueError(f"unexpected profile shape {profile.shape}; expected {(NTG, NDM)}")

    return fint(
        2,
        np.array([tg, log10_dm], dtype=np.float64),
        na2e,
        a2e,
        profile,
    )


def _validate_inputs(
    dm_over_4e: float,
    tg: float,
    s2_13: float,
    pe2: np.ndarray,
    tables: RegenerationTables,
) -> None:
    if not np.isfinite(dm_over_4e) or dm_over_4e <= 0.0:
        raise ValueError("dm_over_4e must be positive and finite")
    if not np.isfinite(tg) or tg <= 0.0:
        raise ValueError("tg must be positive and finite")
    if not np.isfinite(s2_13) or not (0.0 <= s2_13 <= 1.0):
        raise ValueError("s2_13 must be finite and in [0, 1]")
    if pe2.shape != (N_SOLAR_SOURCES,):
        raise ValueError(f"unexpected pe2 shape {pe2.shape}; expected {(N_SOLAR_SOURCES,)}")
    if not np.isfinite(pe2).all():
        raise ValueError("pe2 must contain only finite values")
    if tables.preg_common.shape != (N_NIGHT_PROFILES, NTG, NDM):
        raise ValueError(f"unexpected preg_common shape {tables.preg_common.shape}")
    if tables.tg_grid.shape != (NTG,):
        raise ValueError(f"unexpected tg_grid shape {tables.tg_grid.shape}")
    if tables.log10_dm_grid.shape != (NDM,):
        raise ValueError(f"unexpected log10_dm_grid shape {tables.log10_dm_grid.shape}")
    if not np.isfinite(tables.preg_common).all():
        raise ValueError("preg_common contains non-finite values")
