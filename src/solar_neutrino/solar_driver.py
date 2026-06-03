"""Single-point solar-neutrino fit orchestration.

This module wires together probability, detector-rate, detector chi-square,
SNO fitting, and low-energy calculations for one explicit parameter point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .borexino_high_energy_chi2 import BorexinoHighEnergyChi2Result, compute_borexino_high_energy_chi2
from .borexino_high_energy_rates import (
    BorexinoHighEnergyRateResult,
    _build_borexino_high_energy_probability_grid_from_earth_probabilities,
    build_borexino_high_energy_probability_grid,
    compute_borexino_high_energy_rates,
)
from .earth_probabilities import EarthProbabilityResult, compute_earth_probabilities
from .low_energy_chi2 import LowEnergyChi2Result, compute_low_energy_chi2
from .low_energy_rates import (
    LowEnergyRateResult,
    _build_low_energy_probability_grid_from_earth_probabilities,
    build_low_energy_probability_grid,
    compute_driver_be7_rate,
    compute_low_energy_rates,
)
from .sno_chi2 import N_SNO_RSNO_PARAMETERS
from .sno_fit import SNOFitParameters
from .sno_minimization import SNOPythonMinimizationPipelineResult, evaluate_sno_with_python_minimization
from .sno_pipeline import SNONonMinimizingResult, evaluate_sno_without_minimization, rsno_to_parameters
from .sno_rates import (
    SNOComponentPrediction,
    _build_sno_probability_grid_from_earth_probabilities,
    build_sno_probability_grid,
    compute_sno_component_prediction,
    load_sno_three_phase_tables,
)
from .solar_probabilities import SolarProbabilityResult, compute_pe2, compute_solar_probability_result
from .superk_chi2 import (
    SuperKIChi2Result,
    SuperKIIIChi2Result,
    SuperKIVChi2Result,
    compute_superk_i_chi2,
    compute_superk_iii_chi2,
    compute_superk_iv_chi2,
)
from .superk_rates import (
    SuperKIRateResult,
    SuperKIIIRateResult,
    SuperKIVRateResult,
    _build_superk_probability_grid_from_earth_probabilities,
    build_superk_probability_grid,
    compute_superk_i_rates,
    compute_superk_iii_rates,
    compute_superk_iv_rates,
)


DEFAULT_SOLAR_PROBE_DM_OVER_4E = 1.0e-11
FORTRAN_SOLAR_CHI2_TERM_ORDER = (
    "superk_i",
    "superk_iii",
    "superk_iv",
    "sno",
    "borexino_high_energy",
    "low_energy",
)


@dataclass(frozen=True)
class SolarDriverConfig:
    """Flags controlling which single-point blocks are evaluated."""

    include_low_energy: bool = True
    include_borexino_high_energy: bool = True
    include_superk_i: bool = True
    include_superk_iii: bool = True
    include_superk_iv: bool = True
    include_sno: bool = True
    sno_minimization_options: dict[str, Any] | None = None


@dataclass(frozen=True)
class LowEnergyBlock:
    """Low-energy rates and chi-square."""

    rates: LowEnergyRateResult
    chi2: LowEnergyChi2Result | None
    rbe7: float
    rbe7_source: str


@dataclass(frozen=True)
class BorexinoHighEnergyBlock:
    """Borexino high-energy rates and chi-square."""

    rates: BorexinoHighEnergyRateResult
    chi2: BorexinoHighEnergyChi2Result


@dataclass(frozen=True)
class SuperKIBlock:
    """SK-I rates and chi-square."""

    rates: SuperKIRateResult
    chi2: SuperKIChi2Result


@dataclass(frozen=True)
class SuperKIIIBlock:
    """SK-III rates and chi-square."""

    rates: SuperKIIIRateResult
    chi2: SuperKIIIChi2Result


@dataclass(frozen=True)
class SuperKIVBlock:
    """SK-IV rates and chi-square."""

    rates: SuperKIVRateResult
    chi2: SuperKIVChi2Result


@dataclass(frozen=True)
class SNOBlock:
    """SNO component arrays and optional SNO pipeline result."""

    components: SNOComponentPrediction
    pipeline: SNONonMinimizingResult | SNOPythonMinimizationPipelineResult | None
    python_minimized: bool = False


@dataclass(frozen=True)
class SolarDriverResult:
    """Single-point solar-only result with isolated experiment blocks."""

    deltam: float
    tg: float
    s2_13: float
    ff: float
    rbe7: float | None
    solar_probe_dm_over_4e: float
    solar: SolarProbabilityResult
    earth: EarthProbabilityResult
    low_energy: LowEnergyBlock | None
    borexino_high_energy: BorexinoHighEnergyBlock | None
    superk_i: SuperKIBlock | None
    superk_iii: SuperKIIIBlock | None
    superk_iv: SuperKIVBlock | None
    sno: SNOBlock | None
    total_solar_chi2: float
    included_chi2_terms: dict[str, float]


@dataclass(frozen=True)
class _SharedProbabilityContext:
    """Per-physical-point solar/Earth probabilities on one dm/4E grid."""

    deltam: float
    tg: float
    s2_13: float
    dm_over_4e_grid: np.ndarray
    pday: np.ndarray
    pnight: np.ndarray


def evaluate_solar_point(
    *,
    deltam: float,
    tg: float,
    s2_13: float,
    ff: float,
    sno_parameters: SNOFitParameters | np.ndarray | None = None,
    use_python_sno_minimization: bool = False,
    rbe7: float | None = None,
    config: SolarDriverConfig = SolarDriverConfig(),
    dm_over_4e_grid: np.ndarray | None = None,
    solar_probe_dm_over_4e: float = DEFAULT_SOLAR_PROBE_DM_OVER_4E,
) -> SolarDriverResult:
    """Evaluate already-ported solar observables for one parameter point.

    Args:
        deltam: Physical solar mass splitting used by detector-rate grids.
        tg: ``tan^2(theta12)``.
        s2_13: ``sin^2(theta13)``.
    ff: Explicit B8 flux normalization. No minimization is performed.
        sno_parameters: Optional explicit SNO parameters. If supplied as an
            array, it is interpreted as Fortran ``rsno(1:5)`` in order
            ``c0,c1,c2,a0,a1``. If omitted, SNO chi-square is skipped unless
            ``use_python_sno_minimization`` is enabled. When minimization is
            enabled, this value is used only as the optimizer initial point.
        use_python_sno_minimization: Explicit opt-in for Python-only SNO
            minimization with SciPy.
        rbe7: Optional explicit Borexino Be7 prediction needed by
            ``subchi2lowenu.f``. If omitted and low-energy evaluation is
            enabled, it is computed from the driver-side Be7 day/night
            probability vectors as in ``rateschi2-all.f``.
        config: Experiment-block switches.
        dm_over_4e_grid: Optional shared grid passed to the existing detector
            probability-grid builders. SK-IV requires the full observed
            401-point grid.
        solar_probe_dm_over_4e: Diagnostic ``dm/4E`` point used for the top
            level solar and Earth probability fields.
    """

    _validate_scalar_inputs(deltam, tg, s2_13, ff, solar_probe_dm_over_4e)

    solar = compute_solar_probability_result(solar_probe_dm_over_4e, tg, s2_13)
    earth = compute_earth_probabilities(solar_probe_dm_over_4e, tg, s2_13, solar.pe2)
    shared_probabilities = (
        _build_shared_probability_context(deltam, tg, s2_13, dm_over_4e_grid)
        if _needs_probability_grid(config)
        else None
    )

    chi2_terms: dict[str, float] = {}
    superk_grid = (
        _build_superk_probability_grid_from_earth_probabilities(
            shared_probabilities.deltam,
            shared_probabilities.dm_over_4e_grid,
            shared_probabilities.pday,
            shared_probabilities.pnight,
        )
        if _needs_superk(config) and shared_probabilities is not None
        else None
    )

    superk_i = _evaluate_superk_i(superk_grid, ff) if config.include_superk_i else None
    if superk_i is not None:
        chi2_terms["superk_i"] = superk_i.chi2.chi2sk1

    superk_iii = _evaluate_superk_iii(superk_grid, ff) if config.include_superk_iii else None
    if superk_iii is not None:
        chi2_terms["superk_iii"] = superk_iii.chi2.chi2sk3

    superk_iv = _evaluate_superk_iv(superk_grid, ff) if config.include_superk_iv else None
    if superk_iv is not None:
        chi2_terms["superk_iv"] = superk_iv.chi2.chi2sk4

    sno = (
        _evaluate_sno(
            deltam,
            tg,
            s2_13,
            ff,
            sno_parameters,
            use_python_sno_minimization,
            config.sno_minimization_options,
            dm_over_4e_grid,
            shared_probabilities,
        )
        if config.include_sno
        else None
    )
    if sno is not None and sno.pipeline is not None:
        chi2_terms["sno"] = sno.pipeline.chi2.chi2sno3f

    borexino = (
        _evaluate_borexino_high_energy(deltam, tg, s2_13, dm_over_4e_grid, shared_probabilities)
        if config.include_borexino_high_energy
        else None
    )
    if borexino is not None:
        chi2_terms["borexino_high_energy"] = borexino.chi2.chi2brx

    low_energy = (
        _evaluate_low_energy(deltam, tg, s2_13, ff, rbe7, dm_over_4e_grid, shared_probabilities)
        if config.include_low_energy
        else None
    )
    if low_energy is not None and low_energy.chi2 is not None:
        chi2_terms["low_energy"] = low_energy.chi2.chi2le

    ordered_chi2_terms = _ordered_chi2_terms(chi2_terms)
    return SolarDriverResult(
        deltam=float(deltam),
        tg=float(tg),
        s2_13=float(s2_13),
        ff=float(ff),
        rbe7=_result_rbe7(rbe7, low_energy),
        solar_probe_dm_over_4e=float(solar_probe_dm_over_4e),
        solar=solar,
        earth=earth,
        low_energy=low_energy,
        borexino_high_energy=borexino,
        superk_i=superk_i,
        superk_iii=superk_iii,
        superk_iv=superk_iv,
        sno=sno,
        total_solar_chi2=_ordered_chi2_total(ordered_chi2_terms),
        included_chi2_terms=ordered_chi2_terms,
    )


def _evaluate_low_energy(
    deltam: float,
    tg: float,
    s2_13: float,
    ff: float,
    rbe7: float | None,
    dm_over_4e_grid: np.ndarray | None,
    shared_probabilities: _SharedProbabilityContext | None,
) -> LowEnergyBlock:
    if shared_probabilities is None:
        probability_grid = build_low_energy_probability_grid(deltam, tg, s2_13, dm_over_4e_grid)
    else:
        probability_grid = _build_low_energy_probability_grid_from_earth_probabilities(
            shared_probabilities.deltam,
            shared_probabilities.dm_over_4e_grid,
            shared_probabilities.pday,
            shared_probabilities.pnight,
        )
    rates = compute_low_energy_rates(probability_grid.enu_ev, probability_grid.probgach)
    if rbe7 is None:
        effective_rbe7 = compute_driver_be7_rate(probability_grid, deltam)
        rbe7_source = "driver_computed_be7_day_night"
    else:
        effective_rbe7 = float(rbe7)
        rbe7_source = "explicit_input"
    chi2 = compute_low_energy_chi2(rates.rates, effective_rbe7, ff)
    return LowEnergyBlock(
        rates=rates,
        chi2=chi2,
        rbe7=effective_rbe7,
        rbe7_source=rbe7_source,
    )


def _result_rbe7(explicit_rbe7: float | None, low_energy: LowEnergyBlock | None) -> float | None:
    if low_energy is not None:
        return low_energy.rbe7
    return None if explicit_rbe7 is None else float(explicit_rbe7)


def _evaluate_borexino_high_energy(
    deltam: float,
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None,
    shared_probabilities: _SharedProbabilityContext | None,
) -> BorexinoHighEnergyBlock:
    if shared_probabilities is None:
        probability_grid = build_borexino_high_energy_probability_grid(deltam, tg, s2_13, dm_over_4e_grid)
    else:
        probability_grid = _build_borexino_high_energy_probability_grid_from_earth_probabilities(
            shared_probabilities.deltam,
            shared_probabilities.dm_over_4e_grid,
            shared_probabilities.pnight,
        )
    rates = compute_borexino_high_energy_rates(
        probability_grid.enu_ev,
        probability_grid.probbxnhep,
        probability_grid.probbxnb8,
    )
    chi2 = compute_borexino_high_energy_chi2(rates.rates)
    return BorexinoHighEnergyBlock(rates=rates, chi2=chi2)


def _evaluate_superk_i(superk_grid, ff: float) -> SuperKIBlock:
    rates = compute_superk_i_rates(superk_grid.enu_ev, superk_grid.probsk)
    chi2 = compute_superk_i_chi2(rates.b8_rates, rates.hep_rates, ff)
    return SuperKIBlock(rates=rates, chi2=chi2)


def _evaluate_superk_iii(superk_grid, ff: float) -> SuperKIIIBlock:
    rates = compute_superk_iii_rates(superk_grid.enu_ev, superk_grid.probsk)
    chi2 = compute_superk_iii_chi2(rates.b8_rates, rates.hep_rates, ff)
    return SuperKIIIBlock(rates=rates, chi2=chi2)


def _evaluate_superk_iv(superk_grid, ff: float) -> SuperKIVBlock:
    rates = compute_superk_iv_rates(superk_grid.enu_ev, superk_grid.probsk)
    chi2 = compute_superk_iv_chi2(rates.b8_rates, rates.hep_rates, ff)
    return SuperKIVBlock(rates=rates, chi2=chi2)


def _evaluate_sno(
    deltam: float,
    tg: float,
    s2_13: float,
    ff: float,
    sno_parameters: SNOFitParameters | np.ndarray | None,
    use_python_sno_minimization: bool,
    sno_minimization_options: dict[str, Any] | None,
    dm_over_4e_grid: np.ndarray | None,
    shared_probabilities: _SharedProbabilityContext | None,
) -> SNOBlock:
    tables = load_sno_three_phase_tables()
    if shared_probabilities is None:
        probability_grid = build_sno_probability_grid(tg, s2_13, dm_over_4e_grid)
    else:
        probability_grid = _build_sno_probability_grid_from_earth_probabilities(
            shared_probabilities.dm_over_4e_grid,
            shared_probabilities.pday,
            shared_probabilities.pnight,
        )
    components = compute_sno_component_prediction(deltam, probability_grid, tables)
    if use_python_sno_minimization:
        initial = None
        if sno_parameters is not None:
            initial = sno_parameters if isinstance(sno_parameters, SNOFitParameters) else rsno_to_parameters(sno_parameters)
        pipeline = evaluate_sno_with_python_minimization(
            tables,
            components,
            ff,
            initial,
            options=sno_minimization_options,
        )
        return SNOBlock(components=components, pipeline=pipeline, python_minimized=True)

    if sno_parameters is None:
        return SNOBlock(components=components, pipeline=None)

    parameters = sno_parameters if isinstance(sno_parameters, SNOFitParameters) else rsno_to_parameters(sno_parameters)
    pipeline = evaluate_sno_without_minimization(tables, components, parameters, ff)
    return SNOBlock(components=components, pipeline=pipeline, python_minimized=False)


def _needs_superk(config: SolarDriverConfig) -> bool:
    return config.include_superk_i or config.include_superk_iii or config.include_superk_iv


def _needs_probability_grid(config: SolarDriverConfig) -> bool:
    return (
        config.include_low_energy
        or config.include_borexino_high_energy
        or config.include_sno
        or _needs_superk(config)
    )


def _build_shared_probability_context(
    deltam: float,
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None,
) -> _SharedProbabilityContext:
    dm_grid = _resolve_probability_grid(dm_over_4e_grid)
    pday = np.empty((dm_grid.size, 8), dtype=np.float64)
    pnight = np.empty((dm_grid.size, 8, 9), dtype=np.float64)
    for index, dm_over_4e in enumerate(dm_grid):
        pe2 = compute_pe2(float(dm_over_4e), tg, s2_13)
        earth = compute_earth_probabilities(float(dm_over_4e), tg, s2_13, pe2)
        pday[index, :] = earth.pday
        pnight[index, :, :] = earth.pnight
    return _SharedProbabilityContext(
        deltam=float(deltam),
        tg=float(tg),
        s2_13=float(s2_13),
        dm_over_4e_grid=dm_grid,
        pday=pday,
        pnight=pnight,
    )


def _resolve_probability_grid(dm_over_4e_grid: np.ndarray | None) -> np.ndarray:
    if dm_over_4e_grid is None:
        dm_over_4e_grid = 10.0 ** np.linspace(-13.0, -9.0, 401)
    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    if dm_grid.ndim != 1 or dm_grid.size < 4:
        raise ValueError("dm_over_4e_grid must be a one-dimensional array with at least four points")
    if not np.isfinite(dm_grid).all() or np.any(dm_grid <= 0.0):
        raise ValueError("dm_over_4e_grid must contain positive finite values")
    if not np.all(np.diff(dm_grid) > 0.0):
        raise ValueError("dm_over_4e_grid must be strictly increasing")
    return dm_grid.copy()


def _ordered_chi2_terms(chi2_terms: dict[str, float]) -> dict[str, float]:
    """Return detector terms in the active ``rateschi2-all.f`` sum order."""

    return {
        name: float(chi2_terms[name])
        for name in FORTRAN_SOLAR_CHI2_TERM_ORDER
        if name in chi2_terms
    }


def _ordered_chi2_total(chi2_terms: dict[str, float]) -> float:
    """Sum active detector terms in active Fortran objective order."""

    return float(np.sum(list(chi2_terms.values()), dtype=np.float64))


def _validate_scalar_inputs(deltam: float, tg: float, s2_13: float, ff: float, solar_probe_dm_over_4e: float) -> None:
    for name, value in (
        ("deltam", deltam),
        ("tg", tg),
        ("s2_13", s2_13),
        ("ff", ff),
        ("solar_probe_dm_over_4e", solar_probe_dm_over_4e),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if deltam <= 0.0:
        raise ValueError("deltam must be positive")
    if tg <= 0.0:
        raise ValueError("tg must be positive")
    if not (0.0 <= s2_13 < 1.0):
        raise ValueError("s2_13 must be in [0, 1)")
    if solar_probe_dm_over_4e <= 0.0:
        raise ValueError("solar_probe_dm_over_4e must be positive")
