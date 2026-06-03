"""B8 flux-normalization minimization for fixed solar component points.

The original Fortran driver searches the B8 normalization ``ff`` at each grid
point. This module ports that one-dimensional stepping policy as an explicit
Python helper.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig, SolarDriverResult, evaluate_solar_point


DEFAULT_INITIAL_FF = 1.0
DEFAULT_STEP = 1.0e-4
DEFAULT_MAX_STEPS = 10000


@dataclass(frozen=True)
class B8ObjectiveEvaluation:
    """One evaluated B8-normalization point."""

    step_index: int
    ff: float
    chi2: float


@dataclass(frozen=True)
class B8MinimizationResult:
    """Result of the Fortran-style B8 normalization stepping search."""

    ff_min: float
    chi2_min: float
    initial_ff: float
    step_size: float
    signed_step: float
    max_steps: int
    evaluations: tuple[B8ObjectiveEvaluation, ...]
    stopped_by_increase: bool
    caveats: dict[str, bool]

    @property
    def n_evaluations(self) -> int:
        return len(self.evaluations)


@dataclass(frozen=True)
class B8PointMinimizationResult:
    """B8 minimization result plus the best single-point driver output."""

    minimization: B8MinimizationResult
    best_point: SolarDriverResult


def minimize_b8_normalization(
    objective: Callable[[float], float],
    *,
    initial_ff: float = DEFAULT_INITIAL_FF,
    step_size: float = DEFAULT_STEP,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> B8MinimizationResult:
    """Minimize a scalar objective using the Fortran ``ff`` stepping policy.

    The algorithm mirrors the active logic in ``rateschi2-all.f``:

    1. evaluate ``f1`` and ``f1 + delf``;
    2. choose the stepping direction from those two values;
    3. continue in that direction until the objective increases.

    The search is intentionally unbounded because the Fortran code does not
    impose explicit bounds on ``ff``.
    """

    _validate_search_inputs(initial_ff, step_size, max_steps)

    chi2_a = _evaluate_objective(objective, initial_ff)
    chi2_b = _evaluate_objective(objective, initial_ff + step_size)
    signed_step = -step_size if chi2_a < chi2_b else step_size

    evaluations: list[B8ObjectiveEvaluation] = []
    chi2_min = np.inf
    ff_min = float(initial_ff)
    stopped_by_increase = False

    for step_index in range(max_steps + 1):
        ff = float(initial_ff + signed_step * step_index)
        chi2 = _evaluate_objective(objective, ff)
        evaluations.append(B8ObjectiveEvaluation(step_index=step_index, ff=ff, chi2=chi2))
        if chi2 <= chi2_min:
            chi2_min = chi2
            ff_min = ff
        else:
            stopped_by_increase = True
            break

    return B8MinimizationResult(
        ff_min=float(ff_min),
        chi2_min=float(chi2_min),
        initial_ff=float(initial_ff),
        step_size=float(step_size),
        signed_step=float(signed_step),
        max_steps=int(max_steps),
        evaluations=tuple(evaluations),
        stopped_by_increase=stopped_by_increase,
        caveats=_caveats(),
    )


def minimize_b8_for_solar_point(
    *,
    deltam: float,
    tg: float,
    s2_13: float,
    rbe7: float | None = None,
    sno_parameters: SNOFitParameters | np.ndarray | None = None,
    use_python_sno_minimization: bool = False,
    config: SolarDriverConfig = SolarDriverConfig(),
    dm_over_4e_grid: np.ndarray | None = None,
    initial_ff: float = DEFAULT_INITIAL_FF,
    step_size: float = DEFAULT_STEP,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> B8PointMinimizationResult:
    """Run explicit B8 minimization around ``evaluate_solar_point``.

    The returned best point is recomputed at ``ff_min``. The helper remains
    component-level and returns the best recomputed solar point.
    """

    def objective(ff: float) -> float:
        result = evaluate_solar_point(
            deltam=deltam,
            tg=tg,
            s2_13=s2_13,
            ff=ff,
            rbe7=rbe7,
            sno_parameters=sno_parameters,
            use_python_sno_minimization=use_python_sno_minimization,
            config=config,
            dm_over_4e_grid=dm_over_4e_grid,
        )
        return result.total_solar_chi2

    minimization = minimize_b8_normalization(
        objective,
        initial_ff=initial_ff,
        step_size=step_size,
        max_steps=max_steps,
    )
    best_point = evaluate_solar_point(
        deltam=deltam,
        tg=tg,
        s2_13=s2_13,
        ff=minimization.ff_min,
        rbe7=rbe7,
        sno_parameters=sno_parameters,
        use_python_sno_minimization=use_python_sno_minimization,
        config=config,
        dm_over_4e_grid=dm_over_4e_grid,
    )
    return B8PointMinimizationResult(minimization=minimization, best_point=best_point)


def _validate_search_inputs(initial_ff: float, step_size: float, max_steps: int) -> None:
    if not np.isfinite(initial_ff):
        raise ValueError("initial_ff must be finite")
    if not np.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("step_size must be positive and finite")
    if int(max_steps) != max_steps or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")


def _evaluate_objective(objective: Callable[[float], float], ff: float) -> float:
    value = float(objective(float(ff)))
    if not np.isfinite(value):
        raise ValueError(f"B8 objective returned non-finite value at ff={ff:.17g}")
    return value


def _caveats() -> dict[str, bool]:
    return {
        "fortran_stepping_policy_ported": True,
        "detector_global_aggregation_enabled": False,
        "production_global_fit_enabled": False,
    }
