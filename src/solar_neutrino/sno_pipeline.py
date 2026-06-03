"""Non-minimizing SNO adapter for explicit ``rsno(1:5)`` flow.

The original Fortran flow is:

1. ``subsno.f`` builds COMMON ``/fluxsno2/`` component arrays.
2. the SNO objective is minimized;
3. fitted values are written into ``rsno(1:5)``.
4. ``subchi2sno.f`` consumes ``rsno(1:5)`` and ``ff``.

This module provides the explicit-input path and parameter ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sno_chi2 import N_SNO_RSNO_PARAMETERS, SNOChi2Result, compute_sno_chi2
from .sno_fit import SNOFitObjectiveResult, SNOFitParameters, evaluate_sno_fit_objective
from .sno_rates import SNOComponentPrediction, SNOThreePhaseTables


@dataclass(frozen=True)
class SNONonMinimizingResult:
    """Result for a caller-supplied SNO parameter vector.

    ``parameters`` are not fitted. ``rsno`` is only the Fortran-ordered view of
    those supplied parameters.
    """

    parameters: SNOFitParameters
    rsno: np.ndarray
    ff: float
    objective: SNOFitObjectiveResult
    chi2: SNOChi2Result


def parameters_to_rsno(parameters: SNOFitParameters) -> np.ndarray:
    """Convert ``SNOFitParameters`` to Fortran ``rsno(1:5)`` order.

    Mapping:

    - ``rsno(1) = c0``
    - ``rsno(2) = c1``
    - ``rsno(3) = c2``
    - ``rsno(4) = a0``
    - ``rsno(5) = a1``
    """

    rsno = parameters.as_array()
    if rsno.shape != (N_SNO_RSNO_PARAMETERS,) or not np.isfinite(rsno).all():
        raise ValueError("SNO parameters must convert to five finite rsno values")
    return rsno


def rsno_to_parameters(rsno: np.ndarray) -> SNOFitParameters:
    """Convert explicit Fortran ``rsno(1:5)`` ordering to parameters."""

    values = np.asarray(rsno, dtype=np.float64)
    if values.shape != (N_SNO_RSNO_PARAMETERS,):
        raise ValueError(f"rsno must have shape {(N_SNO_RSNO_PARAMETERS,)}")
    if not np.isfinite(values).all():
        raise ValueError("rsno must contain finite values")
    return SNOFitParameters(
        c0=float(values[0]),
        c1=float(values[1]),
        c2=float(values[2]),
        a0=float(values[3]),
        a1=float(values[4]),
    )


def evaluate_sno_without_minimization(
    tables: SNOThreePhaseTables,
    components: SNOComponentPrediction,
    parameters: SNOFitParameters,
    ff: float,
) -> SNONonMinimizingResult:
    """Evaluate SNO objective and chi-square for supplied parameters.

    This simply evaluates the SNO objective, converts the supplied parameters
    to ``rsno(1:5)``, and computes ``subchi2sno.f`` for the supplied ``ff``.
    """

    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
    objective = evaluate_sno_fit_objective(tables, components, parameters)
    rsno = parameters_to_rsno(parameters)
    chi2 = compute_sno_chi2(rsno, ff)
    return SNONonMinimizingResult(
        parameters=parameters,
        rsno=rsno,
        ff=float(ff),
        objective=objective,
        chi2=chi2,
    )
