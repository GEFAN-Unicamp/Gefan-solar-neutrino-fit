"""Isolated rate-prediction port of ``subbrx-HE.f``.

This module ports only the Borexino high-energy prediction routine:

```
call brx_he(nenu, enu, probbxnhep, probbxnb8, rbrx)
```

It does not implement ``subchi2brx2.f`` or the other detector routines.

Fortran bin order is preserved as the six Borexino high-energy bins. The code
defines bin labels through ``tini=3+2*(ispec-1)`` and ``tend=3+2*ispec``, but
those labels are not used in the numerical integration. The rate output has
shape ``(6,)`` and maps directly to Fortran ``rbrx(1:6)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .earth_probabilities import compute_earth_probabilities
from .loaders import immutable_array, load_root_input_tables
from .low_energy_rates import SSM_FLUX
from .numerics import divdif_prechecked, simps
from .paths import runtime_data_root
from .solar_probabilities import compute_pe2


N_BOREXINO_HE_BINS = 6
N_BOREXINO_RESPONSE_POINTS = 196
_INTEGRATION_INTERVALS = 194
_INTEGRATION_LOWER_MEV = 0.6
_INTEGRATION_UPPER_MEV = 20.0
_ANORM = 75.0 * 5.88 / 2.4 / 0.19002149
_B8_SOURCE_INDEX = 4
_HEP_SOURCE_INDEX = 2


@dataclass(frozen=True)
class BorexinoHighEnergyTables:
    """Input spectra and response tables used by ``subbrx-HE.f``."""

    response_energy_mev: np.ndarray
    electron_response: np.ndarray
    muon_response: np.ndarray
    b8_energy_mev: np.ndarray
    b8_spectrum: np.ndarray
    hep_energy_mev: np.ndarray
    hep_spectrum: np.ndarray


@dataclass(frozen=True)
class BorexinoHighEnergyProbabilityGrid:
    """Fortran ``enu``, ``probbxnhep``, and ``probbxnb8`` inputs."""

    enu_ev: np.ndarray
    probbxnhep: np.ndarray
    probbxnb8: np.ndarray
    dm_over_4e_grid: np.ndarray


@dataclass(frozen=True)
class BorexinoHighEnergyRateResult:
    """Borexino high-energy rate result corresponding to ``rbrx(1:6)``."""

    rates: np.ndarray
    electron_b8_integrals: np.ndarray
    electron_hep_integrals: np.ndarray
    muon_b8_integrals: np.ndarray
    muon_hep_integrals: np.ndarray


def load_borexino_high_energy_tables() -> BorexinoHighEnergyTables:
    """Load Borexino high-energy response and solar spectra tables.

    The B8 spectrum is scaled by ``1.e-3`` here because ``rateschi2-all.f``
    applies that scaling immediately after reading ``b8spec-2006.dat``. The
    Borexino response tables and hep spectrum are otherwise preserved as raw
    Fortran input values.
    """

    return _load_borexino_high_energy_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_borexino_high_energy_tables_cached(data_root: str) -> BorexinoHighEnergyTables:
    tables = load_root_input_tables(
        [
            "borexino_elastic_el",
            "borexino_elastic_mu",
            "b8_spectrum",
            "hep_spectrum",
        ]
    )
    electron = tables["borexino_elastic_el"]
    muon = tables["borexino_elastic_mu"]
    b8 = tables["b8_spectrum"]
    hep = tables["hep_spectrum"]
    return BorexinoHighEnergyTables(
        response_energy_mev=immutable_array(electron[:, 0]),
        electron_response=immutable_array(electron[:, 1 : N_BOREXINO_HE_BINS + 1]),
        muon_response=immutable_array(muon[:, 1 : N_BOREXINO_HE_BINS + 1]),
        b8_energy_mev=immutable_array(b8[:, 0]),
        b8_spectrum=immutable_array(1.0e-3 * b8[:, 1]),
        hep_energy_mev=immutable_array(hep[:, 0]),
        hep_spectrum=immutable_array(hep[:, 1]),
    )


def build_borexino_high_energy_probability_grid(
    deltam: float,
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None = None,
) -> BorexinoHighEnergyProbabilityGrid:
    """Build the ``brx_he`` probability inputs as in ``rateschi2-all.f``.

    The root driver sets ``probbxnhep(j)=pnight(3,9)`` and
    ``probbxnb8(j)=pnight(5,9)`` on the same ``enu=deltam/(4*dm)`` grid used by
    detector-rate routines. Python uses zero-based source indices 2 for hep and
    4 for B8, and zero-based night-profile index 8 for Fortran column 9.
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
    probhep = np.empty(dm_grid.size, dtype=np.float64)
    probb8 = np.empty(dm_grid.size, dtype=np.float64)
    for index, dm_over_4e in enumerate(dm_grid):
        pe2 = compute_pe2(float(dm_over_4e), tg, s2_13)
        earth = compute_earth_probabilities(float(dm_over_4e), tg, s2_13, pe2)
        probhep[index] = earth.pnight[_HEP_SOURCE_INDEX, 8]
        probb8[index] = earth.pnight[_B8_SOURCE_INDEX, 8]

    return BorexinoHighEnergyProbabilityGrid(
        enu_ev=enu_ev,
        probbxnhep=probhep,
        probbxnb8=probb8,
        dm_over_4e_grid=dm_grid.copy(),
    )


def _build_borexino_high_energy_probability_grid_from_earth_probabilities(
    deltam: float,
    dm_over_4e_grid: np.ndarray,
    pnight: np.ndarray,
) -> BorexinoHighEnergyProbabilityGrid:
    """Build the Borexino high-energy grid from shared Earth probabilities."""

    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    pnight_array = np.asarray(pnight, dtype=np.float64)
    enu_ev = deltam / dm_grid / 4.0
    probhep = np.empty(dm_grid.size, dtype=np.float64)
    probb8 = np.empty(dm_grid.size, dtype=np.float64)
    for index in range(dm_grid.size):
        probhep[index] = pnight_array[index, _HEP_SOURCE_INDEX, 8]
        probb8[index] = pnight_array[index, _B8_SOURCE_INDEX, 8]
    return BorexinoHighEnergyProbabilityGrid(
        enu_ev=enu_ev,
        probbxnhep=probhep,
        probbxnb8=probb8,
        dm_over_4e_grid=dm_grid.copy(),
    )


def compute_borexino_high_energy_rates(
    enu_ev: np.ndarray,
    probbxnhep: np.ndarray,
    probbxnb8: np.ndarray,
    tables: BorexinoHighEnergyTables | None = None,
    flux: np.ndarray = SSM_FLUX,
) -> BorexinoHighEnergyRateResult:
    """Compute Borexino high-energy rates corresponding to ``brx_he``."""

    if tables is None:
        tables = load_borexino_high_energy_tables()
    enu = np.asarray(enu_ev, dtype=np.float64)
    probhep = np.asarray(probbxnhep, dtype=np.float64)
    probb8 = np.asarray(probbxnb8, dtype=np.float64)
    flux_array = np.asarray(flux, dtype=np.float64)
    _validate_inputs(enu, probhep, probb8, flux_array, tables)

    flb8 = 1.0e4 * flux_array[_B8_SOURCE_INDEX]
    flhep = 1.0e4 * flux_array[_HEP_SOURCE_INDEX]

    relb8 = np.zeros((N_BOREXINO_RESPONSE_POINTS, N_BOREXINO_HE_BINS), dtype=np.float64)
    relhep = np.zeros_like(relb8)
    rmub8 = np.zeros_like(relb8)
    rmuhep = np.zeros_like(relb8)

    for energy_index, energy_mev in enumerate(tables.response_energy_mev):
        b8_flux = _spectrum_flux(
            energy_mev,
            tables.b8_energy_mev,
            tables.b8_spectrum,
            155,
            flb8,
        )
        hep_flux = _spectrum_flux(
            energy_mev,
            tables.hep_energy_mev,
            tables.hep_spectrum,
            1000,
            flhep,
        )
        prob_b8 = divdif_prechecked(probb8, enu, enu.size, 1.0e6 * energy_mev, 2, increasing=False)
        prob_hep = divdif_prechecked(probhep, enu, enu.size, 1.0e6 * energy_mev, 2, increasing=False)
        for bin_index in range(N_BOREXINO_HE_BINS):
            relb8[energy_index, bin_index] = tables.electron_response[energy_index, bin_index] * b8_flux * prob_b8
            relhep[energy_index, bin_index] = tables.electron_response[energy_index, bin_index] * hep_flux * prob_hep
            rmub8[energy_index, bin_index] = tables.muon_response[energy_index, bin_index] * b8_flux * (1.0 - prob_b8)
            rmuhep[energy_index, bin_index] = tables.muon_response[energy_index, bin_index] * hep_flux * (1.0 - prob_hep)

    electron_b8_integrals = np.empty(N_BOREXINO_HE_BINS, dtype=np.float64)
    electron_hep_integrals = np.empty(N_BOREXINO_HE_BINS, dtype=np.float64)
    muon_b8_integrals = np.empty(N_BOREXINO_HE_BINS, dtype=np.float64)
    muon_hep_integrals = np.empty(N_BOREXINO_HE_BINS, dtype=np.float64)
    rates = np.empty(N_BOREXINO_HE_BINS, dtype=np.float64)

    for bin_index in range(N_BOREXINO_HE_BINS):
        # Fortran copies rel(2:196,ispec) into a 0:194 work array, omitting the
        # 0.5 MeV point and integrating the remaining 0.6..20.0 MeV grid.
        electron_b8_integrals[bin_index] = simps(
            relb8[1:, bin_index],
            _INTEGRATION_LOWER_MEV,
            _INTEGRATION_UPPER_MEV,
            _INTEGRATION_INTERVALS,
        )
        electron_hep_integrals[bin_index] = simps(
            relhep[1:, bin_index],
            _INTEGRATION_LOWER_MEV,
            _INTEGRATION_UPPER_MEV,
            _INTEGRATION_INTERVALS,
        )
        muon_b8_integrals[bin_index] = simps(
            rmub8[1:, bin_index],
            _INTEGRATION_LOWER_MEV,
            _INTEGRATION_UPPER_MEV,
            _INTEGRATION_INTERVALS,
        )
        muon_hep_integrals[bin_index] = simps(
            rmuhep[1:, bin_index],
            _INTEGRATION_LOWER_MEV,
            _INTEGRATION_UPPER_MEV,
            _INTEGRATION_INTERVALS,
        )
        rates[bin_index] = _ANORM * (
            electron_b8_integrals[bin_index]
            + electron_hep_integrals[bin_index]
            + muon_b8_integrals[bin_index]
            + muon_hep_integrals[bin_index]
        )

    return BorexinoHighEnergyRateResult(
        rates=rates,
        electron_b8_integrals=electron_b8_integrals,
        electron_hep_integrals=electron_hep_integrals,
        muon_b8_integrals=muon_b8_integrals,
        muon_hep_integrals=muon_hep_integrals,
    )


def _spectrum_flux(
    energy_mev: float,
    spectrum_energy: np.ndarray,
    spectrum_values: np.ndarray,
    n_points: int,
    flux_scale: float,
) -> float:
    if energy_mev < spectrum_energy[0] or energy_mev > spectrum_energy[n_points - 1]:
        return 0.0
    return flux_scale * divdif_prechecked(spectrum_values, spectrum_energy, n_points, energy_mev, 2)


def _validate_inputs(
    enu_ev: np.ndarray,
    probhep: np.ndarray,
    probb8: np.ndarray,
    flux: np.ndarray,
    tables: BorexinoHighEnergyTables,
) -> None:
    if enu_ev.ndim != 1 or enu_ev.size < 4:
        raise ValueError("enu_ev must be a one-dimensional array with at least four points")
    if probhep.shape != enu_ev.shape:
        raise ValueError("probbxnhep must have the same shape as enu_ev")
    if probb8.shape != enu_ev.shape:
        raise ValueError("probbxnb8 must have the same shape as enu_ev")
    if not np.isfinite(enu_ev).all() or np.any(enu_ev <= 0.0):
        raise ValueError("enu_ev must contain positive finite values")
    if not (np.all(np.diff(enu_ev) > 0.0) or np.all(np.diff(enu_ev) < 0.0)):
        raise ValueError("enu_ev must be strictly monotonic")
    if not np.isfinite(probhep).all() or not np.isfinite(probb8).all():
        raise ValueError("Borexino probabilities must be finite")
    if np.any((probhep < 0.0) | (probhep > 1.0)) or np.any((probb8 < 0.0) | (probb8 > 1.0)):
        raise ValueError("Borexino probabilities must be in [0, 1]")
    if flux.shape != (8,) or not np.isfinite(flux).all():
        raise ValueError("flux must be a finite vector with shape (8,)")
    if tables.response_energy_mev.shape != (N_BOREXINO_RESPONSE_POINTS,):
        raise ValueError("response_energy_mev has unexpected shape")
    if tables.electron_response.shape != (N_BOREXINO_RESPONSE_POINTS, N_BOREXINO_HE_BINS):
        raise ValueError("electron_response has unexpected shape")
    if tables.muon_response.shape != (N_BOREXINO_RESPONSE_POINTS, N_BOREXINO_HE_BINS):
        raise ValueError("muon_response has unexpected shape")
    if not np.isfinite(tables.response_energy_mev).all():
        raise ValueError("response energies must be finite")
    if not np.allclose(tables.response_energy_mev[1:], np.linspace(0.6, 20.0, 195)):
        raise ValueError("Borexino response grid does not match the Fortran 0.6..20.0 integration grid")
