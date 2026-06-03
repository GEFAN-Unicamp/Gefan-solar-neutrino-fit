"""Isolated port of ``subchi2brx2.f``.

This module computes only the Borexino high-energy chi-square from the six-bin
rate output produced by ``borexino_high_energy_rates.py``. It does not
implement the other detector chi-square routines.

Fortran correspondence:

```
call chi2brxhe(rbrx, chi2brx)
```

The input ``rbrx`` is expected in the six-bin ``subbrx-HE.f`` ordering and maps
directly to Fortran ``rbrx(1:6)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .borexino_high_energy_rates import N_BOREXINO_HE_BINS
from .numerics import rinv


BOREXINO_HE_OBSERVED = np.array([29.0, 26.0, 14.0, 5.0, 1.0, 0.0], dtype=np.float64)
BOREXINO_HE_BACKGROUND = np.array([34.2, 3.1, 2.9, 1.8, 0.0, 0.0], dtype=np.float64)
BOREXINO_HE_ENERGY_SCALE_SYSTEMATIC = np.array(
    [-1.93233769e-2, 1.90292820e-2, 8.87698382e-2, 0.22328469, 0.52661246, 1.3736196],
    dtype=np.float64,
)
BOREXINO_HE_FIDUCIAL_VOLUME_SYSTEMATIC = 0.038


@dataclass(frozen=True)
class BorexinoHighEnergyCovariance:
    """Covariance construction from ``subchi2brx2.f`` before inversion."""

    rates: np.ndarray
    observed: np.ndarray
    background: np.ndarray
    energy_scale: np.ndarray
    fiducial_volume: np.ndarray
    statistical_background: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class BorexinoHighEnergyChi2Result:
    """Borexino high-energy chi-square output and matrices."""

    chi2brx: float
    covariance: BorexinoHighEnergyCovariance
    sigma_inverse: np.ndarray
    sigma_ifail: int


def compute_borexino_high_energy_chi2(rbrx: np.ndarray) -> BorexinoHighEnergyChi2Result:
    """Compute ``chi2brx`` as in ``subchi2brx2.f``."""

    covariance = build_borexino_high_energy_covariance(rbrx)
    sigma_inverse_result = rinv(covariance.sigma, N_BOREXINO_HE_BINS, N_BOREXINO_HE_BINS)
    if sigma_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("Borexino high-energy covariance inversion failed")

    delta = covariance.rates - covariance.observed
    chi2brx = float(delta @ sigma_inverse_result.inverse @ delta)

    return BorexinoHighEnergyChi2Result(
        chi2brx=chi2brx,
        covariance=covariance,
        sigma_inverse=sigma_inverse_result.inverse,
        sigma_ifail=sigma_inverse_result.ifail,
    )


def build_borexino_high_energy_covariance(rbrx: np.ndarray) -> BorexinoHighEnergyCovariance:
    """Build the Borexino high-energy covariance before ``rinv`` is applied."""

    rates = np.asarray(rbrx, dtype=np.float64)
    _validate_rates(rates)

    scaled_energy_error = BOREXINO_HE_ENERGY_SCALE_SYSTEMATIC * rates
    energy_scale = np.outer(scaled_energy_error, scaled_energy_error)

    fiducial_volume = (BOREXINO_HE_FIDUCIAL_VOLUME_SYSTEMATIC**2) * np.outer(rates, rates)

    statistical_background = np.zeros((N_BOREXINO_HE_BINS, N_BOREXINO_HE_BINS), dtype=np.float64)
    np.fill_diagonal(statistical_background, BOREXINO_HE_OBSERVED + BOREXINO_HE_BACKGROUND + 1.0)

    sigma = energy_scale + fiducial_volume + statistical_background

    return BorexinoHighEnergyCovariance(
        rates=rates.copy(),
        observed=BOREXINO_HE_OBSERVED.copy(),
        background=BOREXINO_HE_BACKGROUND.copy(),
        energy_scale=energy_scale,
        fiducial_volume=fiducial_volume,
        statistical_background=statistical_background,
        sigma=sigma,
    )


def _validate_rates(rbrx: np.ndarray) -> None:
    if rbrx.shape != (N_BOREXINO_HE_BINS,):
        raise ValueError(f"rbrx shape {rbrx.shape} does not match expected {(N_BOREXINO_HE_BINS,)}")
    if not np.isfinite(rbrx).all():
        raise ValueError("rbrx must contain finite values")
    if np.any(rbrx < 0.0):
        raise ValueError("rbrx must contain non-negative rates")
