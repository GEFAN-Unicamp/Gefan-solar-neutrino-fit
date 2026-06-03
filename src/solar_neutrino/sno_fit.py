"""Pure SNO fit objective corresponding to ``minfcn`` in ``subsno.f``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sno_rates import N_SNO_POINTS, SNOComponentPrediction, SNOThreePhaseTables


@dataclass(frozen=True)
class SNOFitParameters:
    """Five parameters passed as ``xval(1:5)`` to Fortran ``minfcn``.

    ``c0``, ``c1``, and ``c2`` define the day polynomial
    ``pdd = c0 + c1 * (enu - 10) + c2 * (enu - 10)**2``.

    ``a0`` and ``a1`` define the asymmetry-like polynomial
    ``aee = a0 + a1 * (enu - 10)``. The night polynomial is then
    ``pnn = pdd * (1 + 0.5*aee) / (1 - 0.5*aee)``.
    """

    c0: float
    c1: float
    c2: float
    a0: float
    a1: float

    @classmethod
    def minuit_initial(cls) -> "SNOFitParameters":
        """Return the initial values from the active ``mnparm`` calls."""

        return cls(c0=0.317, c1=0.0039, c2=-0.001, a0=0.046, a1=-0.016)

    def as_array(self) -> np.ndarray:
        """Return parameters in Fortran ``xval(1:5)`` order."""

        return np.array([self.c0, self.c1, self.c2, self.a0, self.a1], dtype=np.float64)


@dataclass(frozen=True)
class SNOFitModel:
    """Model component arrays computed inside Fortran ``minfcn``."""

    pdd: np.ndarray
    aee: np.ndarray
    pnn: np.ndarray
    cc_day: np.ndarray
    cc_night: np.ndarray
    es_e_day: np.ndarray
    es_e_night: np.ndarray
    es_mu_day: np.ndarray
    es_mu_night: np.ndarray


@dataclass(frozen=True)
class SNOFitObjectiveResult:
    """Objective value plus model arrays for inspection and tests."""

    value: float
    model: SNOFitModel


def evaluate_sno_fit_model(
    tables: SNOThreePhaseTables,
    parameters: SNOFitParameters,
) -> SNOFitModel:
    """Evaluate the five-parameter model used by ``minfcn``.

    Args:
        tables: SNO COMMON ``/fluxsno1/`` arrays loaded from ``sno3phase.in``.
        parameters: Explicit ``c0,c1,c2,a0,a1`` values in Fortran order.

    Returns:
        The six model component arrays and the intermediate ``pdd``, ``aee``,
        and ``pnn`` arrays.
    """

    _validate_sno_tables(tables)
    _validate_parameters(parameters)

    shifted_energy = tables.energy_mev - 10.0
    pdd = parameters.c0 + parameters.c1 * shifted_energy + parameters.c2 * shifted_energy**2
    aee = parameters.a0 + parameters.a1 * shifted_energy
    denominator = 1.0 - 0.5 * aee
    if np.any(denominator == 0.0):
        raise ValueError("SNO night-polynomial denominator is zero")
    pnn = pdd * (1.0 + 0.5 * aee) / denominator

    return SNOFitModel(
        pdd=pdd,
        aee=aee,
        pnn=pnn,
        cc_day=pdd * tables.cc_day,
        cc_night=pnn * tables.cc_night,
        es_e_day=pdd * tables.es_e_day,
        es_e_night=pnn * tables.es_e_night,
        es_mu_day=(1.0 - pdd) * tables.es_mu_day,
        es_mu_night=(1.0 - pnn) * tables.es_mu_night,
    )


def evaluate_sno_fit_objective(
    tables: SNOThreePhaseTables,
    components: SNOComponentPrediction,
    parameters: SNOFitParameters,
) -> SNOFitObjectiveResult:
    """Evaluate the unweighted least-squares objective from ``minfcn``.

    The Fortran objective sums squared differences for all six component arrays
    at each of the 124 SNO energy points:

    ``CC day, CC night, ES electron day, ES electron night, ES non-electron day,
    ES non-electron night``.
    """

    _validate_sno_components(components)
    model = evaluate_sno_fit_model(tables, parameters)
    residual_sum = (
        np.sum((model.cc_day - components.cc_day) ** 2)
        + np.sum((model.cc_night - components.cc_night) ** 2)
        + np.sum((model.es_e_day - components.es_e_day) ** 2)
        + np.sum((model.es_e_night - components.es_e_night) ** 2)
        + np.sum((model.es_mu_day - components.es_mu_day) ** 2)
        + np.sum((model.es_mu_night - components.es_mu_night) ** 2)
    )
    return SNOFitObjectiveResult(value=float(residual_sum), model=model)


def _validate_parameters(parameters: SNOFitParameters) -> None:
    values = parameters.as_array()
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("SNO fit parameters must be five finite values")


def _validate_sno_tables(tables: SNOThreePhaseTables) -> None:
    arrays = (
        tables.energy_mev,
        tables.cc_day,
        tables.cc_night,
        tables.es_e_day,
        tables.es_e_night,
        tables.es_mu_day,
        tables.es_mu_night,
    )
    if any(np.asarray(array).shape != (N_SNO_POINTS,) for array in arrays):
        raise ValueError(f"SNO table arrays must have shape {(N_SNO_POINTS,)}")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("SNO table arrays must contain finite values")


def _validate_sno_components(components: SNOComponentPrediction) -> None:
    arrays = (
        components.cc_day,
        components.cc_night,
        components.es_e_day,
        components.es_e_night,
        components.es_mu_day,
        components.es_mu_night,
    )
    if any(np.asarray(array).shape != (N_SNO_POINTS,) for array in arrays):
        raise ValueError(f"SNO component arrays must have shape {(N_SNO_POINTS,)}")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("SNO component arrays must contain finite values")
