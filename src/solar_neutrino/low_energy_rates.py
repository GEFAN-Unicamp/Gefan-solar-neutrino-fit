"""Isolated rate-prediction port of ``sublowenu.f``.

This module ports only the rate-calculation routine:

```
call rates(nenu, enu, probgach, rr)
```

It does not implement ``subchi2lowenu.f`` or any chi-square calculation.

Fortran source order:

1. pp
2. pep
3. hep
4. Be7
5. B8
6. N13
7. O15
8. F17

Final Python rate array shape is ``(8, 3)`` and maps to the post-shuffle
Fortran ``RR(1:8,1:3)``:

1. Gallium/GNO-like
2. SAGE-like, copied from Gallium/GNO by the Fortran routine
3. Homestake/Chlorine-like

The root driver builds ``probgach(j,k)=0.5*(pday(k)+pnight(k,9))`` on an
``enu`` grid in eV. This module provides a helper to reproduce that input grid
from the already ported solar and Earth probability functions. It also retains
the driver-side Be7 day/night probability vectors used to compute the separate
``rbe7`` input to ``chi2lowenu``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .earth_probabilities import compute_earth_probabilities
from .loaders import immutable_array, load_root_input_tables
from .numerics import divdif_prechecked, simps
from .paths import runtime_data_root
from .solar_probabilities import N_SOLAR_SOURCES, SOLAR_SOURCE_NAMES, compute_pe2


LOW_ENERGY_EXPERIMENT_NAMES = ("Gallium/GNO", "SAGE", "Homestake/Chlorine")
N_LOW_ENERGY_EXPERIMENTS = 3
N_SPECTRAL_INTERVALS = 100

SSM_FLUX = np.array(
    [
        5.98,
        1.44e-2,
        7.98e-7,
        4.93e-1,
        5.46e-4,
        2.78e-2,
        2.05e-2,
        5.28e-4,
    ],
    dtype=np.float64,
)

_GALLIUM_THRESHOLD_MEV = 0.233
_CHLORINE_THRESHOLD_MEV = 0.814
_PEP_ENERGY_MEV = 1.445
_BE7_HIGH_ENERGY_MEV = 0.8631
_BE7_LOW_ENERGY_MEV = 0.3855

_SPECTRAL_SOURCE_MAX_ENERGY_MEV = {
    0: 0.42341,
    2: 18.784,
    4: 16.36,
    5: 1.202,
    6: 1.732,
    7: 1.7389,
}


@dataclass(frozen=True)
class LowEnergyTables:
    """Input spectra and cross sections used by ``sublowenu.f``."""

    gallium_energy: np.ndarray
    gallium_cross: np.ndarray
    chlorine_energy: np.ndarray
    chlorine_cross: np.ndarray
    pp_energy: np.ndarray
    pp_spectrum: np.ndarray
    cno_energy: np.ndarray
    n13_spectrum: np.ndarray
    o15_spectrum: np.ndarray
    f17_spectrum: np.ndarray
    b8_energy: np.ndarray
    b8_spectrum: np.ndarray
    hep_energy: np.ndarray
    hep_spectrum: np.ndarray


@dataclass(frozen=True)
class LowEnergyProbabilityGrid:
    """Fortran ``enu`` and ``probgach`` inputs for ``rates``."""

    enu_ev: np.ndarray
    probgach: np.ndarray
    dm_over_4e_grid: np.ndarray
    probbe7dd: np.ndarray
    probbe7nn: np.ndarray


@dataclass(frozen=True)
class LowEnergyRateResult:
    """Rate result corresponding to the post-shuffle Fortran ``RR(8,3)``."""

    rates: np.ndarray
    raw_rates_before_shuffle: np.ndarray


def load_low_energy_tables() -> LowEnergyTables:
    """Load read-only low-energy inputs used by ``sublowenu.f``.

    The B8 spectrum is scaled by ``1.e-3`` here because the root driver applies
    that scaling immediately after reading ``b8spec-2006.dat`` into COMMON
    storage. Other tables are kept in their raw Fortran units.
    """

    return _load_low_energy_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_low_energy_tables_cached(data_root: str) -> LowEnergyTables:
    tables = load_root_input_tables(
        [
            "gallium_cross",
            "chlorine_cross",
            "pp_spectrum",
            "cno_spectrum",
            "b8_spectrum",
            "hep_spectrum",
        ]
    )
    gallium = tables["gallium_cross"]
    chlorine = tables["chlorine_cross"]
    pp = tables["pp_spectrum"]
    cno = tables["cno_spectrum"]
    b8 = tables["b8_spectrum"]
    hep = tables["hep_spectrum"]
    return LowEnergyTables(
        gallium_energy=immutable_array(gallium[:, 0]),
        gallium_cross=immutable_array(gallium[:, 1]),
        chlorine_energy=immutable_array(chlorine[:, 0]),
        chlorine_cross=immutable_array(chlorine[:, 1]),
        pp_energy=immutable_array(pp[:, 0]),
        pp_spectrum=immutable_array(pp[:, 1]),
        cno_energy=immutable_array(cno[:, 0]),
        n13_spectrum=immutable_array(cno[:, 1]),
        o15_spectrum=immutable_array(cno[:, 2]),
        f17_spectrum=immutable_array(cno[:, 3]),
        b8_energy=immutable_array(b8[:, 0]),
        b8_spectrum=immutable_array(1.0e-3 * b8[:, 1]),
        hep_energy=immutable_array(hep[:, 0]),
        hep_spectrum=immutable_array(hep[:, 1]),
    )


def build_low_energy_probability_grid(
    deltam: float,
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None = None,
) -> LowEnergyProbabilityGrid:
    """Build the ``enu`` and ``probgach`` arrays as in ``rateschi2-all.f``.

    Args:
        deltam: Physical solar mass splitting used by the root driver.
        tg: ``tan^2(theta12)``.
        s2_13: ``sin^2(theta13)``.
        dm_over_4e_grid: Optional grid for the Fortran variable named ``dm`` in
            ``probsun``. If omitted, the root driver's 401-point
            ``10**(-13: -9)`` grid is used.
    """

    if not np.isfinite(deltam) or deltam <= 0.0:
        raise ValueError("deltam must be positive and finite")
    if dm_over_4e_grid is None:
        dm_over_4e_grid = 10.0 ** np.linspace(-13.0, -9.0, 401)
    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    if dm_grid.ndim != 1 or dm_grid.size < 4:
        raise ValueError("dm_over_4e_grid must be a one-dimensional array with at least four points")
    if not np.isfinite(dm_grid).all() or np.any(dm_grid <= 0.0):
        raise ValueError("dm_over_4e_grid must contain positive finite values")
    if not np.all(np.diff(dm_grid) > 0):
        raise ValueError("dm_over_4e_grid must be strictly increasing")

    enu_ev = deltam / dm_grid / 4.0
    probgach = np.empty((dm_grid.size, N_SOLAR_SOURCES), dtype=np.float64)
    probbe7dd = np.empty(dm_grid.size, dtype=np.float64)
    probbe7nn = np.empty(dm_grid.size, dtype=np.float64)
    for index, dm_over_4e in enumerate(dm_grid):
        pe2 = compute_pe2(float(dm_over_4e), tg, s2_13)
        earth = compute_earth_probabilities(float(dm_over_4e), tg, s2_13, pe2)
        probgach[index, :] = 0.5 * (earth.pday + earth.pnight[:, 8])
        probbe7dd[index] = earth.pday[3]
        probbe7nn[index] = earth.pnight[3, 8]

    return LowEnergyProbabilityGrid(
        enu_ev=enu_ev,
        probgach=probgach,
        dm_over_4e_grid=dm_grid.copy(),
        probbe7dd=probbe7dd,
        probbe7nn=probbe7nn,
    )


def _build_low_energy_probability_grid_from_earth_probabilities(
    deltam: float,
    dm_over_4e_grid: np.ndarray,
    pday: np.ndarray,
    pnight: np.ndarray,
) -> LowEnergyProbabilityGrid:
    """Build the low-energy grid from shared per-point Earth probabilities."""

    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    pday_array = np.asarray(pday, dtype=np.float64)
    pnight_array = np.asarray(pnight, dtype=np.float64)
    enu_ev = deltam / dm_grid / 4.0
    probgach = np.empty((dm_grid.size, N_SOLAR_SOURCES), dtype=np.float64)
    probbe7dd = np.empty(dm_grid.size, dtype=np.float64)
    probbe7nn = np.empty(dm_grid.size, dtype=np.float64)
    for index in range(dm_grid.size):
        probgach[index, :] = 0.5 * (pday_array[index, :] + pnight_array[index, :, 8])
        probbe7dd[index] = pday_array[index, 3]
        probbe7nn[index] = pnight_array[index, 3, 8]
    return LowEnergyProbabilityGrid(
        enu_ev=enu_ev,
        probgach=probgach,
        dm_over_4e_grid=dm_grid.copy(),
        probbe7dd=probbe7dd,
        probbe7nn=probbe7nn,
    )


def compute_driver_be7_rate(probability_grid: LowEnergyProbabilityGrid, deltam: float) -> float:
    """Compute the driver-side ``rbe7`` prediction from ``rateschi2-all.f``.

    The root driver interpolates the Be7 day and night probability vectors at
    ``log10(deltam / 4E)`` for the 0.8631 MeV Be7 line, averages them, and
    converts the survival probability to the scalar ``rbe7`` prediction passed
    to ``chi2lowenu``.
    """

    if not np.isfinite(deltam) or deltam <= 0.0:
        raise ValueError("deltam must be positive and finite")
    _validate_be7_probability_grid(probability_grid)

    dm4e_log10 = np.log10(probability_grid.dm_over_4e_grid)
    dmbe7 = np.log10(float(deltam) / 4.0e6 / _BE7_HIGH_ENERGY_MEV)
    pbe7d = divdif_prechecked(probability_grid.probbe7dd, dm4e_log10, dm4e_log10.size, dmbe7, 2)
    pbe7n = divdif_prechecked(probability_grid.probbe7nn, dm4e_log10, dm4e_log10.size, dmbe7, 2)
    pprob = 0.5 * (pbe7d + pbe7n)
    return float((pprob + (1.0 - pprob) * 0.22) * 74.0)


def compute_low_energy_rates(
    enu_ev: np.ndarray,
    probgach: np.ndarray,
    tables: LowEnergyTables | None = None,
    flux: np.ndarray = SSM_FLUX,
) -> LowEnergyRateResult:
    """Compute Gallium/GNO, SAGE, and Homestake source rates.

    Args:
        enu_ev: Fortran ``enu(nenu)`` grid in eV.
        probgach: Survival probabilities with shape ``(nenu, 8)`` in source
            order pp, pep, hep, Be7, B8, N13, O15, F17.
        tables: Optional preloaded low-energy spectra and cross sections.
        flux: Flux normalization vector from COMMON ``/nuflux/``.

    Returns:
        ``LowEnergyRateResult`` with post-shuffle ``rates(8,3)`` and the
        intermediate two-column raw rates for Gallium-like and Chlorine-like
        branches before the final Fortran copy operations.
    """

    if tables is None:
        tables = load_low_energy_tables()
    enu = np.asarray(enu_ev, dtype=np.float64)
    probabilities = np.asarray(probgach, dtype=np.float64)
    flux_array = np.asarray(flux, dtype=np.float64)
    _validate_rate_inputs(enu, probabilities, flux_array, tables)

    raw_rates = np.zeros((N_SOLAR_SOURCES, 2), dtype=np.float64)
    for source_index in range(N_SOLAR_SOURCES):
        for experiment_index in range(2):
            if source_index == 1:
                raw_rates[source_index, experiment_index] = _pep_rate(
                    experiment_index, enu, probabilities[:, source_index], tables, flux_array[source_index]
                )
            elif source_index == 3:
                raw_rates[source_index, experiment_index] = _be7_rate(
                    experiment_index, enu, probabilities[:, source_index], tables, flux_array[source_index]
                )
            else:
                raw_rates[source_index, experiment_index] = _spectral_source_rate(
                    source_index, experiment_index, enu, probabilities[:, source_index], tables, flux_array[source_index]
                )

    rates = np.zeros((N_SOLAR_SOURCES, N_LOW_ENERGY_EXPERIMENTS), dtype=np.float64)
    rates[:, 0] = raw_rates[:, 0]
    rates[:, 1] = raw_rates[:, 0]
    rates[:, 2] = raw_rates[:, 1]
    return LowEnergyRateResult(rates=rates, raw_rates_before_shuffle=raw_rates)


def _spectral_source_rate(
    source_index: int,
    experiment_index: int,
    enu_ev: np.ndarray,
    probability: np.ndarray,
    tables: LowEnergyTables,
    flux: float,
) -> float:
    emin = _GALLIUM_THRESHOLD_MEV if experiment_index == 0 else _CHLORINE_THRESHOLD_MEV
    emax = _SPECTRAL_SOURCE_MAX_ENERGY_MEV[source_index]
    if emax < emin:
        return 0.0

    integrand = np.empty(N_SPECTRAL_INTERVALS + 1, dtype=np.float64)
    for point_index in range(N_SPECTRAL_INTERVALS + 1):
        energy = emin + (emax - emin) * float(point_index) / float(N_SPECTRAL_INTERVALS)
        cross = _cross_section(experiment_index, energy, tables)
        if cross < 0.0:
            cross = 0.0
        spectrum = _source_spectrum(source_index, energy, tables)
        survival = divdif_prechecked(probability, enu_ev, enu_ev.size, 1.0e6 * energy, 3, increasing=False)
        integrand[point_index] = spectrum * cross * survival
    return float(flux * simps(integrand, emin, emax, N_SPECTRAL_INTERVALS))


def _pep_rate(
    experiment_index: int,
    enu_ev: np.ndarray,
    probability: np.ndarray,
    tables: LowEnergyTables,
    flux: float,
) -> float:
    survival = divdif_prechecked(probability, enu_ev, enu_ev.size, 1.0e6 * _PEP_ENERGY_MEV, 3, increasing=False)
    cross = _cross_section(experiment_index, _PEP_ENERGY_MEV, tables)
    return float(flux * survival * cross)


def _be7_rate(
    experiment_index: int,
    enu_ev: np.ndarray,
    probability: np.ndarray,
    tables: LowEnergyTables,
    flux: float,
) -> float:
    survival_high = divdif_prechecked(probability, enu_ev, enu_ev.size, 1.0e6 * _BE7_HIGH_ENERGY_MEV, 3, increasing=False)
    survival_low = divdif_prechecked(probability, enu_ev, enu_ev.size, 1.0e6 * _BE7_LOW_ENERGY_MEV, 3, increasing=False)
    if experiment_index == 0:
        cross_high = divdif_prechecked(
            tables.gallium_cross,
            tables.gallium_energy,
            tables.gallium_energy.size,
            _BE7_HIGH_ENERGY_MEV,
            3,
            allow_extrapolation=True,
        )
        cross_low = divdif_prechecked(
            tables.gallium_cross,
            tables.gallium_energy,
            tables.gallium_energy.size,
            _BE7_LOW_ENERGY_MEV,
            3,
            allow_extrapolation=True,
        )
        rate_without_flux = 0.897 * survival_high * cross_high + 0.103 * survival_low * cross_low
    else:
        rate_without_flux = survival_high * 2.4
    return float(flux * rate_without_flux)


def _cross_section(experiment_index: int, energy_mev: float, tables: LowEnergyTables) -> float:
    if experiment_index == 0:
        return divdif_prechecked(
            tables.gallium_cross,
            tables.gallium_energy,
            tables.gallium_energy.size,
            energy_mev,
            3,
            allow_extrapolation=True,
        )
    return divdif_prechecked(
        tables.chlorine_cross,
        tables.chlorine_energy,
        tables.chlorine_energy.size,
        energy_mev,
        3,
        allow_extrapolation=True,
    )


def _source_spectrum(source_index: int, energy_mev: float, tables: LowEnergyTables) -> float:
    if source_index == 0:
        return divdif_prechecked(tables.pp_spectrum, tables.pp_energy, tables.pp_energy.size, energy_mev, 3)
    if source_index == 2:
        return divdif_prechecked(tables.hep_spectrum, tables.hep_energy, tables.hep_energy.size, energy_mev, 3)
    if source_index == 4:
        return b8_low_energy_spectrum(tables, energy_mev)
    if source_index == 5:
        return divdif_prechecked(tables.n13_spectrum, tables.cno_energy, tables.cno_energy.size, energy_mev, 3)
    if source_index == 6:
        return divdif_prechecked(tables.o15_spectrum, tables.cno_energy, tables.cno_energy.size, energy_mev, 3)
    if source_index == 7:
        return divdif_prechecked(tables.f17_spectrum, tables.cno_energy, tables.cno_energy.size, energy_mev, 3)
    raise ValueError(f"source index {source_index} is not a spectral branch")


def b8_low_energy_spectrum(tables: LowEnergyTables, energy_mev: float) -> float:
    """Return the low-energy B8 spectrum with explicit zero-tail behavior.

    This is a low-energy-rate endpoint policy, not generic ``divdif``
    extrapolation. The validation-only Fortran helper returns zero before
    calling strict ``divdif`` when the B8 integration grid extends above the
    final tabulated B8 energy. Python follows that same local policy here so
    the controlled ``RR(8,3)`` comparison uses matching endpoint semantics.
    """

    energy = float(energy_mev)
    lower = float(tables.b8_energy[0])
    upper = float(tables.b8_energy[-1])
    if not np.isfinite(energy):
        raise ValueError("B8 spectrum query energy must be finite")
    if energy > upper:
        return 0.0
    if energy < lower:
        raise ValueError(
            f"B8 low-energy spectrum query {energy} is below table support {lower}"
        )
    return divdif_prechecked(
        tables.b8_spectrum,
        tables.b8_energy,
        tables.b8_energy.size,
        energy,
        3,
    )


def _validate_rate_inputs(
    enu_ev: np.ndarray,
    probgach: np.ndarray,
    flux: np.ndarray,
    tables: LowEnergyTables,
) -> None:
    if enu_ev.ndim != 1:
        raise ValueError("enu_ev must be one-dimensional")
    if enu_ev.size < 4:
        raise ValueError("enu_ev must contain at least four points for order-3 interpolation")
    if probgach.shape != (enu_ev.size, N_SOLAR_SOURCES):
        raise ValueError(f"probgach shape {probgach.shape} does not match expected {(enu_ev.size, N_SOLAR_SOURCES)}")
    if flux.shape != (N_SOLAR_SOURCES,):
        raise ValueError(f"flux shape {flux.shape} does not match expected {(N_SOLAR_SOURCES,)}")
    arrays = {
        "enu_ev": enu_ev,
        "probgach": probgach,
        "flux": flux,
        "gallium_energy": tables.gallium_energy,
        "gallium_cross": tables.gallium_cross,
        "chlorine_energy": tables.chlorine_energy,
        "chlorine_cross": tables.chlorine_cross,
        "pp_energy": tables.pp_energy,
        "pp_spectrum": tables.pp_spectrum,
        "cno_energy": tables.cno_energy,
        "n13_spectrum": tables.n13_spectrum,
        "o15_spectrum": tables.o15_spectrum,
        "f17_spectrum": tables.f17_spectrum,
        "b8_energy": tables.b8_energy,
        "b8_spectrum": tables.b8_spectrum,
        "hep_energy": tables.hep_energy,
        "hep_spectrum": tables.hep_spectrum,
    }
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values")
    if not (np.all(np.diff(enu_ev) > 0) or np.all(np.diff(enu_ev) < 0)):
        raise ValueError("enu_ev must be strictly monotonic")
    if np.any(probgach < 0.0) or np.any(probgach > 1.0):
        raise ValueError("probgach values must be in [0, 1]")


def _validate_be7_probability_grid(probability_grid: LowEnergyProbabilityGrid) -> None:
    dm_grid = np.asarray(probability_grid.dm_over_4e_grid, dtype=np.float64)
    if dm_grid.ndim != 1 or dm_grid.size < 3:
        raise ValueError("dm_over_4e_grid must be one-dimensional with at least three points")
    if probability_grid.probbe7dd.shape != (dm_grid.size,):
        raise ValueError("probbe7dd length does not match dm_over_4e_grid")
    if probability_grid.probbe7nn.shape != (dm_grid.size,):
        raise ValueError("probbe7nn length does not match dm_over_4e_grid")
    if not np.isfinite(dm_grid).all() or np.any(dm_grid <= 0.0):
        raise ValueError("dm_over_4e_grid must contain positive finite values")
    if not np.all(np.diff(dm_grid) > 0.0):
        raise ValueError("dm_over_4e_grid must be strictly increasing")
    if not np.isfinite(probability_grid.probbe7dd).all():
        raise ValueError("probbe7dd contains non-finite values")
    if not np.isfinite(probability_grid.probbe7nn).all():
        raise ValueError("probbe7nn contains non-finite values")
    if np.any(probability_grid.probbe7dd < 0.0) or np.any(probability_grid.probbe7dd > 1.0):
        raise ValueError("probbe7dd values must be in [0, 1]")
    if np.any(probability_grid.probbe7nn < 0.0) or np.any(probability_grid.probbe7nn > 1.0):
        raise ValueError("probbe7nn values must be in [0, 1]")
