"""Isolated Super-Kamiokande chi-square ports.

This module currently ports ``subchi2ski.f``, ``subchi2skiii.f``, and
``subchi2skiv.f``:

```
call chi2ski(rsk1b8, rsk1hep, chi2sk1, ff)
call chi2skiii(rsk3b8, rsk3hep, chi2sk3, ff)
call chi2skiv(rsk4b8, rsk4hep, chi2sk4, ff)
```

Input rate arrays preserve the corresponding Fortran ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerics import rinv
from .superk_rates import N_SK1_OUTPUT_BINS, N_SK3_BINS, N_SK3_OUTPUT_BINS, N_SK4_BINS, N_SK4_OUTPUT_BINS


SK1_OBSERVED = np.array(
    [
        72.1,
        77.1,
        127.0,
        124.0,
        106.0,
        132.0,
        146.0,
        140.0,
        119.0,
        149.0,
        166.0,
        158.0,
        137.0,
        150.0,
        141.0,
        137.0,
        87.8,
        90.7,
        92.1,
        90.5,
        99.8,
        90.3,
        88.5,
        57.1,
        56.5,
        63.3,
        56.8,
        59.6,
        60.1,
        60.9,
        18.7,
        20.0,
        13.8,
        15.3,
        19.5,
        17.0,
        20.4,
        4.28,
        4.78,
        6.97,
        5.82,
        5.58,
        3.70,
        3.93,
        0.240,
        0.423,
    ],
    dtype=np.float64,
)
SK1_STAT = np.array(
    [
        9.5,
        9.1,
        6.0,
        15.0,
        14.0,
        13.0,
        13.0,
        14.0,
        15.0,
        4.0,
        11.0,
        10.0,
        8.0,
        8.0,
        9.0,
        10.0,
        2.6,
        7.0,
        6.6,
        5.7,
        5.8,
        6.2,
        6.8,
        1.9,
        5.0,
        4.8,
        4.0,
        4.1,
        4.5,
        5.0,
        1.0,
        2.6,
        2.2,
        1.9,
        2.1,
        2.2,
        2.5,
        0.46,
        1.27,
        1.45,
        1.1,
        1.07,
        1.0,
        1.1,
        0.120,
        0.132,
    ],
    dtype=np.float64,
)
SK1_SYS_UNCORR = np.array(
    [3.2, 3.2] + [1.7] * 7 + [1.5] * 7 + [1.4] * 7 + [1.4] * 7 + [1.4] * 7 + [1.4] * 7 + [1.4, 1.4],
    dtype=np.float64,
)
SK1_SYS_CORR1 = np.array(
    [-0.05, -0.05] + [0.18] * 7 + [0.67] * 7 + [1.42] * 7 + [2.55] * 7 + [4.19] * 7 + [6.47] * 7 + [10.05, 10.05],
    dtype=np.float64,
)
SK1_SYS_CORR2 = np.array(
    [-0.20, -0.20] + [-0.20] * 7 + [-0.20] * 7 + [-0.13] * 7 + [0.20] * 7 + [1.23] * 7 + [3.43] * 7 + [8.15, 8.15],
    dtype=np.float64,
)
SK1_SYS_CORR3 = np.array(
    [-0.05, -0.05] + [0.08] * 7 + [0.38] * 7 + [0.90] * 7 + [1.76] * 7 + [3.04] * 7 + [4.78] * 7 + [7.15, 7.15],
    dtype=np.float64,
)
SK1_BLOCK_SLICES = (
    slice(0, 2),
    slice(2, 9),
    slice(9, 16),
    slice(16, 23),
    slice(23, 30),
    slice(30, 37),
    slice(37, 44),
    slice(44, 46),
)


SK3_OBSERVED = np.array(
    [
        93.4,
        73.7,
        55.3,
        50.8,
        55.6,
        39.6,
        37.2,
        28.4,
        19.8,
        17.7,
        15.0,
        14.7,
        9.36,
        5.24,
        4.08,
        2.67,
        1.59,
        1.13,
        2.00,
        0.381,
        0.244,
        72.6,
        59.9,
        70.4,
        58.7,
        52.1,
        41.1,
        35.7,
        32.6,
        24.9,
        20.3,
        13.6,
        12.9,
        9.44,
        6.04,
        5.69,
        3.38,
        2.25,
        1.48,
        2.31,
        1.208,
        0.000,
    ],
    dtype=np.float64,
)

SK3_SIGSYS_CORR1 = np.array(
    [
        0.11,
        0.18,
        0.32,
        0.47,
        0.61,
        0.83,
        1.05,
        1.26,
        1.55,
        1.84,
        2.20,
        2.64,
        3.07,
        3.50,
        4.01,
        4.66,
        5.23,
        5.96,
        6.97,
        8.70,
        11.37,
    ],
    dtype=np.float64,
)
SK3_SIGSYS_CORR2 = np.array(
    [
        -0.11,
        -0.11,
        -0.11,
        -0.18,
        -0.25,
        -0.18,
        -0.11,
        -0.04,
        0.04,
        0.11,
        0.32,
        0.54,
        0.76,
        1.12,
        1.55,
        2.06,
        2.71,
        3.43,
        0.87,
        0.33,
        11.95,
    ],
    dtype=np.float64,
)
SK3_SIGSYS_CORR3 = np.array(
    [
        0.18,
        0.25,
        0.25,
        0.25,
        0.32,
        0.40,
        0.40,
        0.47,
        0.47,
        0.54,
        0.54,
        0.69,
        0.69,
        0.76,
        0.83,
        0.83,
        0.90,
        0.90,
        0.97,
        0.12,
        0.41,
    ],
    dtype=np.float64,
)
SK3_SIGSYS_UNCORR = np.array(
    [4.3, 3.0, 2.6, 1.5, 1.3, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    dtype=np.float64,
)
SK3_SIGSTD1 = np.array(
    [15.7, 9.8, 7.0, 3.8, 3.6, 3.1, 2.7, 2.3, 1.9, 1.7, 1.5, 1.4, 1.17, 0.90, 0.79, 0.61, 0.47, 0.39, 0.51, 0.289, 0.238],
    dtype=np.float64,
)
SK3_SIGSTD2 = np.array(
    [14.9, 9.3, 6.5, 3.7, 3.5, 3.0, 2.6, 2.2, 1.8, 1.6, 1.4, 1.3, 1.03, 0.76, 0.66, 0.49, 0.35, 0.27, 0.40, 0.158, 0.117],
    dtype=np.float64,
)
SK3_SIGSTN1 = np.array(
    [13.7, 8.4, 7.1, 3.8, 3.5, 3.1, 2.6, 2.4, 2.1, 1.8, 1.4, 1.3, 1.11, 0.94, 0.85, 0.65, 0.55, 0.47, 0.53, 0.385, 0.123],
    dtype=np.float64,
)
SK3_SIGSTN2 = np.array(
    [13.0, 7.9, 6.7, 3.7, 3.3, 2.9, 2.5, 2.2, 1.9, 1.7, 1.3, 1.2, 0.98, 0.81, 0.73, 0.53, 0.43, 0.35, 0.42, 0.275, 0.401],
    dtype=np.float64,
)


SK4_OBSERVED = np.array(
    [
        96.0,
        64.6,
        79.4,
        65.9,
        58.3,
        51.0,
        45.7,
        41.8,
        35.0,
        28.6,
        24.1,
        17.9,
        14.5,
        10.2,
        7.73,
        6.60,
        3.83,
        3.04,
        2.41,
        1.48,
        1.54,
        0.486,
        0.150,
        81.5,
        85.2,
        84.6,
        72.5,
        60.5,
        56.9,
        49.9,
        39.5,
        36.1,
        28.9,
        23.7,
        19.2,
        14.4,
        11.1,
        9.23,
        6.72,
        4.89,
        3.06,
        1.93,
        1.47,
        1.63,
        0.493,
        0.203,
    ],
    dtype=np.float64,
)

SK4_SIGSYS_CORR1 = np.array(
    [
        -0.27,
        -0.20,
        -0.16,
        0.18,
        0.29,
        0.44,
        0.55,
        0.78,
        0.96,
        1.23,
        1.49,
        1.83,
        2.16,
        2.54,
        3.02,
        3.51,
        4.03,
        4.63,
        5.27,
        5.98,
        7.03,
        8.86,
        8.86,
    ],
    dtype=np.float64,
)
SK4_SIGSYS_CORR2 = np.array(
    [
        -0.12,
        -0.08,
        -0.08,
        -0.01,
        -0.01,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.07,
        0.10,
        0.14,
        0.18,
        0.37,
        0.48,
        0.63,
        0.78,
        1.15,
        1.71,
        1.71,
    ],
    dtype=np.float64,
)
SK4_SIGSYS_CORR3 = np.array(
    [
        0.07,
        0.07,
        0.14,
        0.18,
        0.18,
        0.22,
        0.25,
        0.25,
        0.29,
        0.33,
        0.37,
        0.44,
        0.52,
        0.55,
        0.59,
        0.59,
        0.67,
        0.74,
        0.81,
        0.81,
        0.96,
        1.08,
        1.08,
    ],
    dtype=np.float64,
)
SK4_SIGSYS_UNCORR = np.array(
    [5.0, 2.6, 2.4, 0.9, 0.9, 2.0, 2.0, 1.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    dtype=np.float64,
)
SK4_SIGSTD1 = np.array(
    [16.8, 7.9, 5.1, 3.1, 2.3, 2.1, 1.9, 1.7, 1.5, 1.3, 1.2, 1.0, 0.9, 0.7, 0.61, 0.54, 0.41, 0.35, 0.31, 0.25, 0.25, 0.151, 0.108],
    dtype=np.float64,
)
SK4_SIGSTD2 = np.array(
    [16.3, 7.6, 5.0, 3.0, 2.2, 2.0, 1.8, 1.7, 1.5, 1.3, 1.1, 0.9, 0.8, 0.7, 0.56, 0.49, 0.37, 0.31, 0.27, 0.21, 0.21, 0.112, 0.065],
    dtype=np.float64,
)
SK4_SIGSTN1 = np.array(
    [14.0, 6.9, 4.6, 3.0, 2.2, 2.0, 1.9, 1.6, 1.5, 1.3, 1.1, 1.0, 0.8, 0.7, 0.64, 0.53, 0.44, 0.36, 0.29, 0.25, 0.25, 0.161, 0.113],
    dtype=np.float64,
)
SK4_SIGSTN2 = np.array(
    [13.6, 6.7, 4.5, 2.9, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.1, 0.9, 0.8, 0.7, 0.60, 0.49, 0.40, 0.32, 0.25, 0.21, 0.22, 0.121, 0.071],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SuperKICovariance:
    """Covariance construction from ``subchi2ski.f`` before inversion."""

    predicted: np.ndarray
    observed: np.ndarray
    block_uncorrelated: np.ndarray
    correlated: np.ndarray
    statistical: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class SuperKIIICovariance:
    """Covariance construction from ``subchi2skiii.f`` before inversion."""

    predicted: np.ndarray
    observed: np.ndarray
    correlated: np.ndarray
    day_night_cross: np.ndarray
    statistical_uncorrelated: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class SuperKIVCovariance:
    """Covariance construction from ``subchi2skiv.f`` before inversion."""

    predicted: np.ndarray
    observed: np.ndarray
    correlated: np.ndarray
    day_night_cross: np.ndarray
    statistical_uncorrelated: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class SuperKIChi2Result:
    """SK-I chi-square output and matrices."""

    chi2sk1: float
    covariance: SuperKICovariance
    sigma_inverse: np.ndarray
    sigma_ifail: int


@dataclass(frozen=True)
class SuperKIIIChi2Result:
    """SK-III chi-square output and matrices."""

    chi2sk3: float
    covariance: SuperKIIICovariance
    sigma_inverse: np.ndarray
    sigma_ifail: int


@dataclass(frozen=True)
class SuperKIVChi2Result:
    """SK-IV chi-square output and matrices."""

    chi2sk4: float
    covariance: SuperKIVCovariance
    sigma_inverse: np.ndarray
    sigma_ifail: int


def compute_superk_i_chi2(rsk1b8: np.ndarray, rsk1hep: np.ndarray, ff: float) -> SuperKIChi2Result:
    """Compute ``chi2sk1`` as in ``subchi2ski.f``.

    ``ff`` is the B8 flux normalization scanned by ``rateschi2-all.f``. The
    Fortran routine applies it as ``rsk1 = ff*rsk1b8 + rsk1hep`` before building
    the covariance.
    """

    covariance = build_superk_i_covariance(rsk1b8, rsk1hep, ff)
    sigma_inverse_result = rinv(covariance.sigma, N_SK1_OUTPUT_BINS, N_SK1_OUTPUT_BINS)
    if sigma_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("SK-I covariance inversion failed")

    delta = covariance.predicted - covariance.observed
    chi2sk1 = float(delta @ sigma_inverse_result.inverse @ delta)
    return SuperKIChi2Result(
        chi2sk1=chi2sk1,
        covariance=covariance,
        sigma_inverse=sigma_inverse_result.inverse,
        sigma_ifail=sigma_inverse_result.ifail,
    )


def build_superk_i_covariance(rsk1b8: np.ndarray, rsk1hep: np.ndarray, ff: float) -> SuperKICovariance:
    """Build the SK-I covariance and prediction vector before ``rinv``.

    The active Fortran covariance has three pieces:

    - block-filled uncorrelated systematic terms within the eight SK-I energy
      groups;
    - three fully correlated shape terms proportional to the predicted rates;
    - statistical variances on the diagonal.
    """

    b8 = np.asarray(rsk1b8, dtype=np.float64)
    hep = np.asarray(rsk1hep, dtype=np.float64)
    _validate_inputs(b8, hep, ff, N_SK1_OUTPUT_BINS, "rsk1b8", "rsk1hep", "SK-I")

    predicted = float(ff) * b8 + hep
    block_uncorrelated = np.zeros((N_SK1_OUTPUT_BINS, N_SK1_OUTPUT_BINS), dtype=np.float64)
    for block in SK1_BLOCK_SLICES:
        indices = np.arange(N_SK1_OUTPUT_BINS)[block]
        block_uncorrelated[np.ix_(indices, indices)] = SK1_SYS_UNCORR[indices, None] ** 2

    corr_shape = (
        np.outer(SK1_SYS_CORR1, SK1_SYS_CORR1)
        + np.outer(SK1_SYS_CORR2, SK1_SYS_CORR2)
        + np.outer(SK1_SYS_CORR3, SK1_SYS_CORR3)
    )
    correlated = 1.0e-4 * corr_shape * np.outer(predicted, predicted)
    statistical = np.diag(SK1_STAT**2)
    sigma = block_uncorrelated + correlated + statistical
    return SuperKICovariance(
        predicted=predicted,
        observed=SK1_OBSERVED.copy(),
        block_uncorrelated=block_uncorrelated,
        correlated=correlated,
        statistical=statistical,
        sigma=sigma,
    )


def compute_superk_iii_chi2(rsk3b8: np.ndarray, rsk3hep: np.ndarray, ff: float) -> SuperKIIIChi2Result:
    """Compute ``chi2sk3`` as in ``subchi2skiii.f``.

    ``ff`` is the B8 flux normalization scanned by ``rateschi2-all.f``. The
    Fortran routine applies it as ``rsk = ff*rsk3b8 + rsk3hep``.
    """

    covariance = build_superk_iii_covariance(rsk3b8, rsk3hep, ff)
    sigma_inverse_result = rinv(covariance.sigma, N_SK3_OUTPUT_BINS, N_SK3_OUTPUT_BINS)
    if sigma_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("SK-III covariance inversion failed")

    delta = covariance.predicted - covariance.observed
    chi2sk3 = float(delta @ sigma_inverse_result.inverse @ delta)
    return SuperKIIIChi2Result(
        chi2sk3=chi2sk3,
        covariance=covariance,
        sigma_inverse=sigma_inverse_result.inverse,
        sigma_ifail=sigma_inverse_result.ifail,
    )


def build_superk_iii_covariance(rsk3b8: np.ndarray, rsk3hep: np.ndarray, ff: float) -> SuperKIIICovariance:
    """Build the SK-III covariance and prediction vector before ``rinv``.

    The active Fortran code sets ``j=i`` inside the covariance loop. Therefore
    only same-bin day and night diagonal terms are populated. The commented
    full day-day, night-night, and day-night correlated blocks are intentionally
    not included here.
    """

    b8 = np.asarray(rsk3b8, dtype=np.float64)
    hep = np.asarray(rsk3hep, dtype=np.float64)
    _validate_inputs(b8, hep, ff, N_SK3_OUTPUT_BINS, "rsk3b8", "rsk3hep", "SK-III")

    predicted = float(ff) * b8 + hep
    correlated = np.zeros((N_SK3_OUTPUT_BINS, N_SK3_OUTPUT_BINS), dtype=np.float64)
    day_night_cross = np.zeros_like(correlated)
    statistical_uncorrelated = np.zeros_like(correlated)

    day_observed = SK3_OBSERVED[:N_SK3_BINS]
    night_observed = SK3_OBSERVED[N_SK3_BINS:]
    diag_corr = SK3_SIGSYS_CORR1**2 + SK3_SIGSYS_CORR2**2 + SK3_SIGSYS_CORR3**2
    for index in range(N_SK3_BINS):
        correlated[index, index] = 1.0e-4 * diag_corr[index] * day_observed[index] ** 2
        correlated[index + N_SK3_BINS, index + N_SK3_BINS] = 1.0e-4 * diag_corr[index] * night_observed[index] ** 2

        statistical_uncorrelated[index, index] = (
            (0.5 * (SK3_SIGSTD1[index] + SK3_SIGSTD2[index])) ** 2
            + 1.0e-4 * SK3_SIGSYS_UNCORR[index] ** 2 * day_observed[index] ** 2
        )
        statistical_uncorrelated[index + N_SK3_BINS, index + N_SK3_BINS] = (
            (0.5 * (SK3_SIGSTN1[index] + SK3_SIGSTN2[index])) ** 2
            + 1.0e-4 * SK3_SIGSYS_UNCORR[index] ** 2 * night_observed[index] ** 2
        )

    sigma = correlated + day_night_cross + statistical_uncorrelated
    return SuperKIIICovariance(
        predicted=predicted,
        observed=SK3_OBSERVED.copy(),
        correlated=correlated,
        day_night_cross=day_night_cross,
        statistical_uncorrelated=statistical_uncorrelated,
        sigma=sigma,
    )


def compute_superk_iv_chi2(rsk4b8: np.ndarray, rsk4hep: np.ndarray, ff: float) -> SuperKIVChi2Result:
    """Compute ``chi2sk4`` as in ``subchi2skiv.f``.

    ``ff`` is the B8 flux normalization scanned by ``rateschi2-all.f``. The
    Fortran routine applies it as ``rsk = ff*rsk4b8 + rsk4hep``.
    """

    covariance = build_superk_iv_covariance(rsk4b8, rsk4hep, ff)
    sigma_inverse_result = rinv(covariance.sigma, N_SK4_OUTPUT_BINS, N_SK4_OUTPUT_BINS)
    if sigma_inverse_result.ifail != 0:
        raise np.linalg.LinAlgError("SK-IV covariance inversion failed")

    delta = covariance.predicted - covariance.observed
    chi2sk4 = float(delta @ sigma_inverse_result.inverse @ delta)
    return SuperKIVChi2Result(
        chi2sk4=chi2sk4,
        covariance=covariance,
        sigma_inverse=sigma_inverse_result.inverse,
        sigma_ifail=sigma_inverse_result.ifail,
    )


def build_superk_iv_covariance(rsk4b8: np.ndarray, rsk4hep: np.ndarray, ff: float) -> SuperKIVCovariance:
    """Build the SK-IV covariance and prediction vector before ``rinv``."""

    b8 = np.asarray(rsk4b8, dtype=np.float64)
    hep = np.asarray(rsk4hep, dtype=np.float64)
    _validate_inputs(b8, hep, ff, N_SK4_OUTPUT_BINS, "rsk4b8", "rsk4hep", "SK-IV")

    predicted = float(ff) * b8 + hep
    correlated = np.zeros((N_SK4_OUTPUT_BINS, N_SK4_OUTPUT_BINS), dtype=np.float64)
    day_night_cross = np.zeros_like(correlated)
    statistical_uncorrelated = np.zeros_like(correlated)

    corr_covariance = (
        np.outer(SK4_SIGSYS_CORR1, SK4_SIGSYS_CORR1)
        + np.outer(SK4_SIGSYS_CORR2, SK4_SIGSYS_CORR2)
        + np.outer(SK4_SIGSYS_CORR3, SK4_SIGSYS_CORR3)
    )
    day_observed = SK4_OBSERVED[:N_SK4_BINS]
    night_observed = SK4_OBSERVED[N_SK4_BINS:]
    correlated[:N_SK4_BINS, :N_SK4_BINS] = 1.0e-4 * corr_covariance * np.outer(day_observed, day_observed)
    correlated[N_SK4_BINS:, N_SK4_BINS:] = 1.0e-4 * corr_covariance * np.outer(night_observed, night_observed)

    diag_corr = SK4_SIGSYS_CORR1**2 + SK4_SIGSYS_CORR2**2 + SK4_SIGSYS_CORR3**2
    for index in range(N_SK4_BINS):
        value = 1.0e-4 * diag_corr[index] * day_observed[index] * night_observed[index]
        day_night_cross[index, index + N_SK4_BINS] = value
        day_night_cross[index + N_SK4_BINS, index] = value

        statistical_uncorrelated[index, index] = (
            (0.5 * (SK4_SIGSTD1[index] + SK4_SIGSTD2[index])) ** 2
            + 1.0e-4 * SK4_SIGSYS_UNCORR[index] ** 2 * day_observed[index] ** 2
        )
        statistical_uncorrelated[index + N_SK4_BINS, index + N_SK4_BINS] = (
            (0.5 * (SK4_SIGSTN1[index] + SK4_SIGSTN2[index])) ** 2
            + 1.0e-4 * SK4_SIGSYS_UNCORR[index] ** 2 * night_observed[index] ** 2
        )

    sigma = correlated + day_night_cross + statistical_uncorrelated
    return SuperKIVCovariance(
        predicted=predicted,
        observed=SK4_OBSERVED.copy(),
        correlated=correlated,
        day_night_cross=day_night_cross,
        statistical_uncorrelated=statistical_uncorrelated,
        sigma=sigma,
    )


def _validate_inputs(b8: np.ndarray, hep: np.ndarray, ff: float, expected_bins: int, b8_name: str, hep_name: str, label: str) -> None:
    if b8.shape != (expected_bins,):
        raise ValueError(f"{b8_name} shape {b8.shape} does not match expected {(expected_bins,)}")
    if hep.shape != (expected_bins,):
        raise ValueError(f"{hep_name} shape {hep.shape} does not match expected {(expected_bins,)}")
    if not np.isfinite(b8).all() or not np.isfinite(hep).all():
        raise ValueError(f"{label} rate inputs must contain finite values")
    if np.any(b8 < 0.0) or np.any(hep < 0.0):
        raise ValueError(f"{label} rate inputs must be non-negative")
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
