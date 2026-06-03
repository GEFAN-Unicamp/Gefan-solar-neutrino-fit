"""Isolated port of ``subchi2lowenu.f``.

This module computes only the low-energy chi-square terms from the rate outputs
produced by ``low_energy_rates.py``.

Fortran correspondence:

```
call chi2lowenu(rr, rbe7, chi2le, chi2gach, chi2be7, ff)
```

The input ``rr`` is expected in the final ``sublowenu.f`` ordering:

1. Gallium/GNO
2. SAGE
3. Homestake/Chlorine

``rbe7`` is a separate Borexino Be7 prediction computed in ``rateschi2-all.f``,
not inside ``sublowenu.f``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .low_energy_rates import N_LOW_ENERGY_EXPERIMENTS
from .numerics import rinv
from .solar_probabilities import N_SOLAR_SOURCES


LOW_ENERGY_OBSERVED = np.array([67.6, 65.4, 2.56, 46.0], dtype=np.float64)
RADIOCHEMICAL_OBSERVED = LOW_ENERGY_OBSERVED[:3]

ASTROPHYSICAL_CORRELATION = np.array(
    [
        [1.000, 0.969, 0.111, -0.163, 0.111, 0.459, 0.416, 0.580],
        [0.969, 1.000, 0.123, -0.062, 0.216, 0.588, 0.546, 0.682],
        [0.111, 0.123, 1.000, 0.038, 0.057, 0.097, 0.090, 0.109],
        [-0.163, -0.062, 0.038, 1.000, 0.889, 0.507, 0.497, 0.509],
        [0.111, 0.216, 0.057, 0.889, 1.000, 0.721, 0.705, 0.719],
        [0.459, 0.588, 0.097, 0.507, 0.721, 1.000, 0.997, 0.857],
        [0.416, 0.546, 0.090, 0.497, 0.705, 0.997, 1.000, 0.826],
        [0.580, 0.682, 0.109, 0.509, 0.719, 0.857, 0.826, 1.000],
    ],
    dtype=np.float64,
)
ASTROPHYSICAL_SIGMA = np.array([0.0105, 0.0167, 0.1549, 0.1052, 0.0, 0.2947, 0.3075, 0.5212])

# Python shape is (source, experiment) while Fortran Del_lnC is (3,8).
DEL_LNC = np.array(
    [
        [0.023, 0.023, 0.0],
        [0.17, 0.17, 0.02],
        [0.32, 0.32, 0.037],
        [0.07, 0.07, 0.02],
        [0.32, 0.32, 0.032],
        [0.06, 0.06, 0.02],
        [0.12, 0.12, 0.02],
        [0.12, 0.12, 0.02],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class LowEnergyCovariance:
    """Covariance construction from ``subchi2lowenu.f`` before inversion."""

    rall: np.ndarray
    rthall: np.ndarray
    rexall: np.ndarray
    statistical: np.ndarray
    systematic: np.ndarray
    astrophysical: np.ndarray
    sigma: np.ndarray
    siggach: np.ndarray
    sigbe7: float


@dataclass(frozen=True)
class LowEnergyChi2Result:
    """Low-energy chi-square outputs and matrices."""

    chi2le: float
    chi2gach: float
    chi2be7: float
    covariance: LowEnergyCovariance
    sigma_inverse: np.ndarray
    siggach_inverse: np.ndarray
    sigma_ifail: int
    siggach_ifail: int


def compute_low_energy_chi2(rr: np.ndarray, rbe7: float, ff: float) -> LowEnergyChi2Result:
    """Compute ``chi2le``, ``chi2gach``, and ``chi2be7`` as in Fortran."""

    covariance = build_low_energy_covariance(rr, rbe7, ff)
    sigma_inverse_result = rinv(covariance.sigma, 4, 4)
    siggach_inverse_result = rinv(covariance.siggach, 3, 3)
    if sigma_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("low-energy 4x4 covariance inversion failed")
    if siggach_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("low-energy 3x3 covariance inversion failed")

    delta_all = covariance.rthall - covariance.rexall
    delta_gach = delta_all[:3]
    chi2le = float(delta_all @ sigma_inverse_result.inverse @ delta_all)
    chi2gach = float(delta_gach @ siggach_inverse_result.inverse @ delta_gach)
    chi2be7 = float((delta_all[3] ** 2) / covariance.sigbe7)

    return LowEnergyChi2Result(
        chi2le=chi2le,
        chi2gach=chi2gach,
        chi2be7=chi2be7,
        covariance=covariance,
        sigma_inverse=sigma_inverse_result.inverse,
        siggach_inverse=siggach_inverse_result.inverse,
        sigma_ifail=sigma_inverse_result.ifail,
        siggach_ifail=siggach_inverse_result.ifail,
    )


def build_low_energy_covariance(rr: np.ndarray, rbe7: float, ff: float) -> LowEnergyCovariance:
    """Build the low-energy covariance matrices before ``rinv`` is applied."""

    rates = np.asarray(rr, dtype=np.float64)
    _validate_inputs(rates, rbe7, ff)

    rall = np.zeros((N_SOLAR_SOURCES, 4), dtype=np.float64)
    rall[:, :3] = rates
    rall[4, :3] *= ff
    rall[3, 3] = rbe7

    statistical = np.zeros((4, 4), dtype=np.float64)
    statistical[0, 0] = 4.0
    statistical[1, 1] = 3.1
    statistical[2, 2] = 0.16
    statistical[3, 3] = 1.5**2

    systematic = np.zeros((4, 4), dtype=np.float64)
    systematic[0, 0] = 3.2**2
    systematic[1, 1] = 2.7**2
    systematic[2, 2] = 0.16**2
    for experiment_index in range(3):
        for source_i in range(N_SOLAR_SOURCES):
            for source_j in range(N_SOLAR_SOURCES):
                sign_i = -1 if source_i in {2, 4} else 1
                sign_j = -1 if source_j in {2, 4} else 1
                if sign_i * sign_j == 1:
                    systematic[experiment_index, experiment_index] += (
                        rall[source_i, experiment_index]
                        * DEL_LNC[source_i, experiment_index]
                        * rall[source_j, experiment_index]
                        * DEL_LNC[source_j, experiment_index]
                    )
    systematic[3, 3] = 1.55**2

    astrophysical = np.zeros((4, 4), dtype=np.float64)
    for experiment_i in range(4):
        for experiment_j in range(4):
            total = 0.0
            for source_i in range(N_SOLAR_SOURCES):
                for source_j in range(N_SOLAR_SOURCES):
                    total += (
                        rall[source_i, experiment_i]
                        * rall[source_j, experiment_j]
                        * ASTROPHYSICAL_SIGMA[source_i]
                        * ASTROPHYSICAL_SIGMA[source_j]
                        * ASTROPHYSICAL_CORRELATION[source_i, source_j]
                    )
            astrophysical[experiment_i, experiment_j] = total

    rthall = np.sum(rall, axis=0)
    sigma = statistical + systematic + astrophysical
    siggach = sigma[:3, :3].copy()
    sigbe7 = float(sigma[3, 3])

    return LowEnergyCovariance(
        rall=rall,
        rthall=rthall,
        rexall=LOW_ENERGY_OBSERVED.copy(),
        statistical=statistical,
        systematic=systematic,
        astrophysical=astrophysical,
        sigma=sigma,
        siggach=siggach,
        sigbe7=sigbe7,
    )


def _validate_inputs(rr: np.ndarray, rbe7: float, ff: float) -> None:
    if rr.shape != (N_SOLAR_SOURCES, N_LOW_ENERGY_EXPERIMENTS):
        raise ValueError(
            f"rr shape {rr.shape} does not match expected "
            f"{(N_SOLAR_SOURCES, N_LOW_ENERGY_EXPERIMENTS)}"
        )
    if not np.isfinite(rr).all():
        raise ValueError("rr must contain finite values")
    if np.any(rr < 0.0):
        raise ValueError("rr must contain non-negative rates")
    if not np.isfinite(rbe7) or rbe7 < 0.0:
        raise ValueError("rbe7 must be finite and non-negative")
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
