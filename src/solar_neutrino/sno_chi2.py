"""Isolated port of ``subchi2sno.f``.

This module computes only the SNO all-phase chi-square from an explicit
``rsno(1:5)`` vector and B8 flux normalization ``ff``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerics import rinv


N_SNO_CHI2_PARAMETERS = 6
N_SNO_RSNO_PARAMETERS = 5
SNO_B8_FLUX_REFERENCE = 5.25

SNO_CORRELATION = np.array(
    [
        [1.000, -0.723, 0.302, -0.168, 0.028, -0.012],
        [-0.723, 1.000, -0.299, -0.366, -0.376, 0.129],
        [0.302, -0.299, 1.000, -0.206, 0.219, -0.677],
        [-0.168, -0.366, -0.206, 1.000, 0.008, -0.035],
        [0.028, -0.376, 0.219, 0.008, 1.000, -0.297],
        [-0.012, 0.129, -0.677, -0.035, -0.297, 1.000],
    ],
    dtype=np.float64,
)
SNO_OBSERVED_PARAMETERS = np.array([5.25, 0.317, 0.0039, -0.001, 0.046, -0.016], dtype=np.float64)
SNO_STATISTICAL_ERRORS = np.array([0.16, 0.016, 0.0066, 0.0029, 0.031, 0.025], dtype=np.float64)
SNO_SYSTEMATIC_ERRORS = np.array([0.12, 0.009, 0.0045, 0.0015, 0.014, 0.011], dtype=np.float64)


@dataclass(frozen=True)
class SNOChi2Covariance:
    """SNO covariance construction from ``subchi2sno.f`` before inversion."""

    observed: np.ndarray
    statistical_errors: np.ndarray
    systematic_errors: np.ndarray
    total_errors: np.ndarray
    correlation: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class SNOChi2Result:
    """SNO chi-square output and matrices."""

    chi2sno3f: float
    rsno: np.ndarray
    ff: float
    predicted_parameters: np.ndarray
    covariance: SNOChi2Covariance
    sigma_inverse: np.ndarray
    sigma_ifail: int


def compute_sno_chi2(rsno: np.ndarray, ff: float) -> SNOChi2Result:
    """Compute ``chi2sno3f`` as in ``subchi2sno.f``.

    Args:
        rsno: Explicit fitted SNO parameters in Fortran ``rsno(1:5)`` order:
            ``c0, c1, c2, a0, a1``.
        ff: B8 flux normalization. Fortran sets ``ppar(1)=ff*5.25``.
    """

    rsno_values = np.asarray(rsno, dtype=np.float64)
    _validate_inputs(rsno_values, ff)

    covariance = build_sno_covariance()
    inverse_result = rinv(covariance.sigma, N_SNO_CHI2_PARAMETERS, N_SNO_CHI2_PARAMETERS)
    if inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("SNO covariance inversion failed")

    predicted = build_sno_predicted_parameters(rsno_values, ff)
    delta = predicted - covariance.observed
    chi2sno3f = float(delta @ inverse_result.inverse @ delta)

    return SNOChi2Result(
        chi2sno3f=chi2sno3f,
        rsno=rsno_values.copy(),
        ff=float(ff),
        predicted_parameters=predicted,
        covariance=covariance,
        sigma_inverse=inverse_result.inverse,
        sigma_ifail=inverse_result.ifail,
    )


def build_sno_covariance() -> SNOChi2Covariance:
    """Build the fixed SNO covariance before ``rinv`` is applied."""

    total_errors = np.sqrt(SNO_STATISTICAL_ERRORS**2 + SNO_SYSTEMATIC_ERRORS**2)
    sigma = np.outer(total_errors, total_errors) * SNO_CORRELATION
    return SNOChi2Covariance(
        observed=SNO_OBSERVED_PARAMETERS.copy(),
        statistical_errors=SNO_STATISTICAL_ERRORS.copy(),
        systematic_errors=SNO_SYSTEMATIC_ERRORS.copy(),
        total_errors=total_errors,
        correlation=SNO_CORRELATION.copy(),
        sigma=sigma,
    )


def build_sno_predicted_parameters(rsno: np.ndarray, ff: float) -> np.ndarray:
    """Build Fortran ``ppar(1:6)`` from explicit ``rsno`` and ``ff``."""

    rsno_values = np.asarray(rsno, dtype=np.float64)
    _validate_inputs(rsno_values, ff)
    predicted = np.empty(N_SNO_CHI2_PARAMETERS, dtype=np.float64)
    predicted[0] = float(ff) * SNO_B8_FLUX_REFERENCE
    predicted[1:] = rsno_values
    return predicted


def _validate_inputs(rsno: np.ndarray, ff: float) -> None:
    if rsno.shape != (N_SNO_RSNO_PARAMETERS,):
        raise ValueError(f"rsno must have shape {(N_SNO_RSNO_PARAMETERS,)}")
    if not np.isfinite(rsno).all():
        raise ValueError("rsno must contain finite values")
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
