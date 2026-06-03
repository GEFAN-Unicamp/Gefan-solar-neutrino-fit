"""Python SNO minimization wrapper.

This module fits the five SNO ``rsno(1:5)`` parameters by minimizing the
``subsno.f:minfcn`` objective with SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .sno_chi2 import SNOChi2Result, compute_sno_chi2
from .sno_fit import SNOFitObjectiveResult, SNOFitParameters, evaluate_sno_fit_objective
from .sno_pipeline import parameters_to_rsno
from .sno_rates import SNOComponentPrediction, SNOThreePhaseTables


DEFAULT_SNO_MINIMIZATION_METHOD = "Nelder-Mead"
DEFAULT_SNO_MINIMIZATION_OPTIONS: dict[str, float | int] = {
    "maxiter": 10000,
    "xatol": 1.0e-10,
    "fatol": 1.0e-10,
}
SNO_PYTHON_REPLACEMENT_ROLE = "python_minfcn_nelder_mead_rsno_replacement"

SNO_MINIMIZATION_CAVEATS: dict[str, bool] = {
    "accepted_python_replacement": True,
    "fortran_minfcn_objective_ported": True,
    "replaces_minuit_migrad_operationally": True,
    "production_global_fit_enabled": False,
    "b8_minimization_enabled": False,
    "total_solar_chi_square_enabled": False,
}


@dataclass(frozen=True)
class SNOFitResult:
    """Python optimizer result for fitted SNO ``rsno(1:5)`` values."""

    initial_parameters: SNOFitParameters
    parameters: SNOFitParameters
    rsno: np.ndarray
    initial_objective: float
    final_objective: float
    optimizer_method: str
    replacement_role: str
    success: bool
    message: str
    nfev: int
    nit: int | None
    caveats: dict[str, bool]

    def to_rsno(self) -> np.ndarray:
        """Return fitted parameters in Fortran ``rsno(1:5)`` order."""

        return self.rsno.copy()


@dataclass(frozen=True)
class SNOPythonMinimizationPipelineResult:
    """SNO fit plus isolated SNO chi-square evaluation."""

    fit: SNOFitResult
    ff: float
    objective: SNOFitObjectiveResult
    chi2: SNOChi2Result

    @property
    def rsno(self) -> np.ndarray:
        """Return fitted parameters in Fortran ``rsno(1:5)`` order."""

        return self.fit.to_rsno()


def fit_sno_parameters(
    tables: SNOThreePhaseTables,
    components: SNOComponentPrediction,
    initial: SNOFitParameters | np.ndarray | None = None,
    *,
    method: str = DEFAULT_SNO_MINIMIZATION_METHOD,
    options: dict[str, Any] | None = None,
) -> SNOFitResult:
    """Fit SNO parameters with a Python-only SciPy optimizer.

    The default initial values, parameter ordering, and unbounded semantics
    follow the active Fortran parameter setup.
    """

    initial_parameters = _coerce_parameters(initial)
    initial_objective = evaluate_sno_fit_objective(tables, components, initial_parameters).value
    optimizer_options = dict(DEFAULT_SNO_MINIMIZATION_OPTIONS)
    if options is not None:
        optimizer_options.update(options)

    result = minimize(
        _objective_from_array,
        initial_parameters.as_array(),
        args=(tables, components),
        method=method,
        options=optimizer_options,
    )

    fitted_parameters = _parameters_from_array(result.x)
    final_objective = evaluate_sno_fit_objective(tables, components, fitted_parameters).value
    rsno = parameters_to_rsno(fitted_parameters)

    return SNOFitResult(
        initial_parameters=initial_parameters,
        parameters=fitted_parameters,
        rsno=rsno,
        initial_objective=float(initial_objective),
        final_objective=float(final_objective),
        optimizer_method=str(method),
        replacement_role=SNO_PYTHON_REPLACEMENT_ROLE,
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        nit=None if not hasattr(result, "nit") else int(result.nit),
        caveats=dict(SNO_MINIMIZATION_CAVEATS),
    )


def evaluate_sno_with_python_minimization(
    tables: SNOThreePhaseTables,
    components: SNOComponentPrediction,
    ff: float,
    initial: SNOFitParameters | np.ndarray | None = None,
    *,
    method: str = DEFAULT_SNO_MINIMIZATION_METHOD,
    options: dict[str, Any] | None = None,
) -> SNOPythonMinimizationPipelineResult:
    """Fit SNO parameters and evaluate isolated SNO chi-square for fixed ``ff``.

    This helper fits SNO parameters and evaluates the isolated SNO
    chi-square. It is used by the solar driver when Python SNO minimization is
    requested.
    """

    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
    fit = fit_sno_parameters(tables, components, initial, method=method, options=options)
    objective = evaluate_sno_fit_objective(tables, components, fit.parameters)
    chi2 = compute_sno_chi2(fit.rsno, ff)
    return SNOPythonMinimizationPipelineResult(
        fit=fit,
        ff=float(ff),
        objective=objective,
        chi2=chi2,
    )


def _objective_from_array(
    values: np.ndarray,
    tables: SNOThreePhaseTables,
    components: SNOComponentPrediction,
) -> float:
    if values.shape != (5,) or not np.isfinite(values).all():
        return float("inf")
    try:
        parameters = _parameters_from_array(values)
        return evaluate_sno_fit_objective(tables, components, parameters).value
    except ValueError:
        return float("inf")


def _coerce_parameters(initial: SNOFitParameters | np.ndarray | None) -> SNOFitParameters:
    if initial is None:
        return SNOFitParameters.minuit_initial()
    if isinstance(initial, SNOFitParameters):
        _validate_parameter_values(initial.as_array())
        return initial
    return _parameters_from_array(np.asarray(initial, dtype=np.float64))


def _parameters_from_array(values: np.ndarray) -> SNOFitParameters:
    array = np.asarray(values, dtype=np.float64)
    _validate_parameter_values(array)
    return SNOFitParameters(
        c0=float(array[0]),
        c1=float(array[1]),
        c2=float(array[2]),
        a0=float(array[3]),
        a1=float(array[4]),
    )


def _validate_parameter_values(values: np.ndarray) -> None:
    if values.shape != (5,):
        raise ValueError("SNO minimization initial vector must have shape (5,)")
    if not np.isfinite(values).all():
        raise ValueError("SNO minimization parameters must be finite")
