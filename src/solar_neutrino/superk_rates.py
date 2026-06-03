"""Isolated Super-Kamiokande rate-prediction ports.

This module currently ports ``subsk-i.f``, ``subsk-iii.f``, and ``subsk-iv.f``:

```
call ski(nenu, enu, probsk, rsk1b8, rsk1hep)
call skiii(nenu, enu, probsk, rsk3b8, rsk3hep)
call skiv(nenu, enu, probsk, rsk4b8, rsk4hep)
```

It does not implement the Super-K chi-square routines.

Fortran ordering is preserved. SK-I has 8 energy bins expanded into a
46-element zenith-bin output. SK-III has 21 energy bins and SK-IV has 23 energy
bins; both return day bins first, followed by night bins:

- ``rsk1b8[0]``: SK-I energy bin 1 day, Fortran ``rsk1b8(1)``
- ``rsk1b8[1]``: SK-I energy bin 1 night average, Fortran ``rsk1b8(2)``
- ``rsk1b8[2:44]``: SK-I energy bins 2..7 with day and six zenith bins,
  Fortran ``rsk1b8(3:44)``
- ``rsk1b8[44]``: SK-I energy bin 8 day, Fortran ``rsk1b8(45)``
- ``rsk1b8[45]``: SK-I energy bin 8 night average, Fortran ``rsk1b8(46)``
- ``rsk3b8[0:21]``: B8 day bins, Fortran ``rsk3b8(1:21)``
- ``rsk3b8[21:42]``: B8 night bins, Fortran ``rsk3b8(22:42)``
- ``rsk4b8[0:23]``: B8 day bins, Fortran ``rsk4b8(1:23)``
- ``rsk4b8[23:46]``: B8 night bins, Fortran ``rsk4b8(24:46)``
The hep arrays use the same layouts.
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


N_SK4_BINS = 23
N_SK4_OUTPUT_BINS = 2 * N_SK4_BINS
N_SK3_BINS = 21
N_SK3_OUTPUT_BINS = 2 * N_SK3_BINS
N_SK1_BINS = 8
N_SK1_OUTPUT_BINS = 46
N_SK1_RESPONSE_POINTS = 181
N_SK1_PROFILES = 8
N_SK_RESPONSE_POINTS = 196
N_SK4_PROBABILITY_POINTS = 401
_INTEGRATION_INTERVALS = 194
_INTEGRATION_LOWER_MEV = 0.6
_INTEGRATION_UPPER_MEV = 20.0
_SK1_INTEGRATION_INTERVALS = 1000
_SK1_INTEGRATION_LOWER_MEV = 2.2
_SK1_INTEGRATION_UPPER_MEV = 18.784
_SK1_B8_UPPER_MEV = 16.34
_B8_SOURCE_INDEX = 4
_HEP_SOURCE_INDEX = 2

SK1_B8_SSM_RAW = np.array(
    [
        1.82866090e-04,
        3.19422223e-04,
        3.57678422e-04,
        2.23680123e-04,
        1.43400146e-04,
        4.43975077e-05,
        1.24992976e-05,
        6.03666990e-07,
    ],
    dtype=np.float64,
)
SK1_HEP_SSM_RAW = np.array(
    [
        3.17977083e-07,
        6.03931426e-07,
        8.04221202e-07,
        6.63202229e-07,
        6.54652581e-07,
        4.10399679e-07,
        3.55849011e-07,
        9.48806331e-08,
    ],
    dtype=np.float64,
)
SK1_B8_SSM_RATE = np.array([182.9, 320.0, 358.0, 223.8, 143.4, 44.4, 9.33, 0.611], dtype=np.float64)
SK1_HEP_SSM_RATE = np.array([0.309, 0.603, 0.799, 0.653, 0.631, 0.379, 0.211, 0.068], dtype=np.float64)

SK3_B8_SSM_RAW = np.array(
    [
        16246.9912,
        14736.4590,
        13210.1875,
        11694.9678,
        10216.8193,
        8799.71973,
        7464.80420,
        6229.68018,
        5107.99414,
        4109.22852,
        3238.43579,
        2496.07349,
        1878.34875,
        1377.52539,
        982.678894,
        680.578430,
        456.730621,
        296.430481,
        297.854309,
        101.465950,
        38.3304329,
    ],
    dtype=np.float64,
)
SK3_HEP_SSM_RAW = np.array(
    [
        31.7931805,
        30.4524746,
        29.0198669,
        27.5050259,
        25.9198418,
        24.2778511,
        22.5937614,
        20.8831959,
        19.1622353,
        17.4475384,
        15.7558861,
        14.1034470,
        12.5059481,
        10.9778719,
        9.53240585,
        8.18098927,
        6.93311787,
        5.79609537,
        8.64636230,
        5.50050831,
        6.23191881,
    ],
    dtype=np.float64,
)
SK3_B8_SSM_RATE = np.array(
    [
        189.7,
        172.2,
        155.2,
        134.3,
        117.1,
        101.2,
        85.8,
        71.7,
        58.5,
        47.1,
        37.0,
        28.5,
        21.45,
        15.76,
        11.21,
        7.79,
        5.22,
        3.39,
        3.49,
        1.227,
        0.513,
    ],
    dtype=np.float64,
)
SK3_HEP_SSM_RATE = np.array(
    [
        0.334,
        0.321,
        0.310,
        0.289,
        0.271,
        0.257,
        0.240,
        0.223,
        0.205,
        0.186,
        0.169,
        0.151,
        0.134,
        0.118,
        0.102,
        0.088,
        0.074,
        0.062,
        0.092,
        0.059,
        0.068,
    ],
    dtype=np.float64,
)

SK4_B8_SSM_RAW = np.array(
    [
        19122.3555,
        17722.1621,
        16253.9531,
        14742.9980,
        13215.9121,
        11699.7266,
        10220.4971,
        8802.34082,
        7466.53271,
        6230.66992,
        5108.43359,
        4109.37549,
        3238.41772,
        2496.06445,
        1878.43237,
        1377.74512,
        983.039734,
        681.042175,
        457.246460,
        296.945953,
        298.719116,
        102.002228,
        38.7173576,
    ],
    dtype=np.float64,
)
SK4_HEP_SSM_RAW = np.array(
    [
        34.1817284,
        33.0443764,
        31.8033485,
        30.4627590,
        29.0297432,
        27.5140934,
        25.9277287,
        24.2843075,
        22.5987396,
        20.8865662,
        19.1640129,
        17.4479160,
        15.7549229,
        14.1014280,
        12.5030661,
        10.9744520,
        9.52873516,
        8.17738438,
        6.92985296,
        5.79339933,
        8.64319801,
        5.50062656,
        6.24590111,
    ],
    dtype=np.float64,
)
SK4_B8_SSM_RATE = np.array(
    [
        196.8,
        182.8,
        167.8,
        153.3,
        137.8,
        121.9,
        106.8,
        92.1,
        78.0,
        65.2,
        53.4,
        42.9,
        33.8,
        26.0,
        19.55,
        14.34,
        10.24,
        7.10,
        4.80,
        3.11,
        3.18,
        1.117,
        0.464,
    ],
    dtype=np.float64,
)
SK4_HEP_SSM_RATE = np.array(
    [
        0.346,
        0.335,
        0.323,
        0.312,
        0.298,
        0.282,
        0.266,
        0.250,
        0.232,
        0.214,
        0.197,
        0.179,
        0.162,
        0.144,
        0.128,
        0.112,
        0.097,
        0.083,
        0.070,
        0.059,
        0.088,
        0.056,
        0.064,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SuperKITables:
    """SK-I response and spectra tables used by ``subsk-i.f``."""

    response_energy_mev: np.ndarray
    electron_response: np.ndarray
    muon_response: np.ndarray
    b8_energy_mev: np.ndarray
    b8_spectrum: np.ndarray
    hep_energy_mev: np.ndarray
    hep_spectrum: np.ndarray


@dataclass(frozen=True)
class SuperKIVTables:
    """SK-IV response and spectra tables used by ``subsk-iv.f``."""

    response_energy_mev: np.ndarray
    electron_response: np.ndarray
    muon_response: np.ndarray
    b8_energy_mev: np.ndarray
    b8_spectrum: np.ndarray
    hep_energy_mev: np.ndarray
    hep_spectrum: np.ndarray


@dataclass(frozen=True)
class SuperKIIITables:
    """SK-III response and spectra tables used by ``subsk-iii.f``."""

    response_energy_mev: np.ndarray
    electron_response: np.ndarray
    muon_response: np.ndarray
    b8_energy_mev: np.ndarray
    b8_spectrum: np.ndarray
    hep_energy_mev: np.ndarray
    hep_spectrum: np.ndarray


@dataclass(frozen=True)
class SuperKProbabilityGrid:
    """Fortran ``enu`` and ``probsk`` inputs for SK rate routines."""

    enu_ev: np.ndarray
    probsk: np.ndarray
    dm_over_4e_grid: np.ndarray


@dataclass(frozen=True)
class SuperKIRateResult:
    """SK-I rate arrays corresponding to ``rsk1b8`` and ``rsk1hep``."""

    b8_rates: np.ndarray
    hep_rates: np.ndarray
    b8_profile_integrals: np.ndarray
    hep_profile_integrals: np.ndarray


@dataclass(frozen=True)
class SuperKIVRateResult:
    """SK-IV rate arrays corresponding to ``rsk4b8`` and ``rsk4hep``."""

    b8_rates: np.ndarray
    hep_rates: np.ndarray
    b8_day_integrals: np.ndarray
    b8_night_integrals: np.ndarray
    hep_day_integrals: np.ndarray
    hep_night_integrals: np.ndarray


@dataclass(frozen=True)
class SuperKIIIRateResult:
    """SK-III rate arrays corresponding to ``rsk3b8`` and ``rsk3hep``."""

    b8_rates: np.ndarray
    hep_rates: np.ndarray
    b8_day_integrals: np.ndarray
    b8_night_integrals: np.ndarray
    hep_day_integrals: np.ndarray
    hep_night_integrals: np.ndarray


def load_superk_i_tables() -> SuperKITables:
    """Load read-only SK-I response and solar spectra tables.

    The root driver reads ``skspec*.zenithbins.dat`` as
    ``enusk1, a, b, cs(1:8)``. Only columns ``3:11`` are detector responses.
    The B8 spectrum is scaled by ``1.e-3`` here because the root driver applies
    that scaling immediately after reading ``b8spec-2006.dat``.
    """

    return _load_superk_i_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_superk_i_tables_cached(data_root: str) -> SuperKITables:
    tables = load_root_input_tables(["sk1_elastic_el", "sk1_elastic_mu", "b8_spectrum", "hep_spectrum"])
    electron = tables["sk1_elastic_el"]
    muon = tables["sk1_elastic_mu"]
    b8 = tables["b8_spectrum"]
    hep = tables["hep_spectrum"]
    return SuperKITables(
        response_energy_mev=immutable_array(electron[:, 0]),
        electron_response=immutable_array(electron[:, 3 : 3 + N_SK1_BINS]),
        muon_response=immutable_array(muon[:, 3 : 3 + N_SK1_BINS]),
        b8_energy_mev=immutable_array(b8[:, 0]),
        b8_spectrum=immutable_array(1.0e-3 * b8[:, 1]),
        hep_energy_mev=immutable_array(hep[:, 0]),
        hep_spectrum=immutable_array(hep[:, 1]),
    )


def load_superk_iii_tables() -> SuperKIIITables:
    """Load read-only SK-III response and solar spectra tables.

    The B8 spectrum is scaled by ``1.e-3`` here because the root driver applies
    that scaling immediately after reading ``b8spec-2006.dat``. The SK response
    tables and hep spectrum are otherwise preserved in their raw Fortran units.
    """

    return _load_superk_iii_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_superk_iii_tables_cached(data_root: str) -> SuperKIIITables:
    tables = load_root_input_tables(["sk3_elastic_el", "sk3_elastic_mu", "b8_spectrum", "hep_spectrum"])
    electron = tables["sk3_elastic_el"]
    muon = tables["sk3_elastic_mu"]
    b8 = tables["b8_spectrum"]
    hep = tables["hep_spectrum"]
    return SuperKIIITables(
        response_energy_mev=immutable_array(electron[:, 0]),
        electron_response=immutable_array(electron[:, 1 : N_SK3_BINS + 1]),
        muon_response=immutable_array(muon[:, 1 : N_SK3_BINS + 1]),
        b8_energy_mev=immutable_array(b8[:, 0]),
        b8_spectrum=immutable_array(1.0e-3 * b8[:, 1]),
        hep_energy_mev=immutable_array(hep[:, 0]),
        hep_spectrum=immutable_array(hep[:, 1]),
    )


def load_superk_iv_tables() -> SuperKIVTables:
    """Load read-only SK-IV response and solar spectra tables.

    The B8 spectrum is scaled by ``1.e-3`` here because the root driver applies
    that scaling immediately after reading ``b8spec-2006.dat``. The SK response
    tables and hep spectrum are otherwise preserved in their raw Fortran units.
    """

    return _load_superk_iv_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_superk_iv_tables_cached(data_root: str) -> SuperKIVTables:
    tables = load_root_input_tables(["sk4_elastic_el", "sk4_elastic_mu", "b8_spectrum", "hep_spectrum"])
    electron = tables["sk4_elastic_el"]
    muon = tables["sk4_elastic_mu"]
    b8 = tables["b8_spectrum"]
    hep = tables["hep_spectrum"]
    return SuperKIVTables(
        response_energy_mev=immutable_array(electron[:, 0]),
        electron_response=immutable_array(electron[:, 1 : N_SK4_BINS + 1]),
        muon_response=immutable_array(muon[:, 1 : N_SK4_BINS + 1]),
        b8_energy_mev=immutable_array(b8[:, 0]),
        b8_spectrum=immutable_array(1.0e-3 * b8[:, 1]),
        hep_energy_mev=immutable_array(hep[:, 0]),
        hep_spectrum=immutable_array(hep[:, 1]),
    )


def compute_superk_i_rates(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    tables: SuperKITables | None = None,
    flux: np.ndarray = SSM_FLUX,
) -> SuperKIRateResult:
    """Compute SK-I B8 and hep zenith-bin rates corresponding to ``ski``.

    ``subsk-i.f`` uses all eight ``probsk`` profiles: day, five mantle bins,
    core, and night average. The output is not day/night pairs for every energy
    bin; it preserves the legacy 46-element SK-I ordering documented in the
    module docstring.
    """

    if tables is None:
        tables = load_superk_i_tables()
    enu = np.asarray(enu_ev, dtype=np.float64)
    probabilities = np.asarray(probsk, dtype=np.float64)
    flux_array = np.asarray(flux, dtype=np.float64)
    _validate_sk1_inputs(enu, probabilities, flux_array, tables)

    return _compute_superk_i_rates(
        enu=enu,
        probsk=probabilities,
        response_energy_mev=tables.response_energy_mev,
        electron_response=tables.electron_response,
        muon_response=tables.muon_response,
        b8_energy_mev=tables.b8_energy_mev,
        b8_spectrum=tables.b8_spectrum,
        hep_energy_mev=tables.hep_energy_mev,
        hep_spectrum=tables.hep_spectrum,
        flux=flux_array,
    )


def compute_superk_iii_rates(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    tables: SuperKIIITables | None = None,
    flux: np.ndarray = SSM_FLUX,
) -> SuperKIIIRateResult:
    """Compute SK-III B8 and hep day/night rates corresponding to ``skiii``.

    Unlike ``subsk-iv.f``, ``subsk-iii.f`` passes the runtime ``nenu`` argument
    to all probability interpolation calls. This Python function therefore
    accepts any sufficiently sampled one-dimensional probability grid.
    """

    if tables is None:
        tables = load_superk_iii_tables()
    enu = np.asarray(enu_ev, dtype=np.float64)
    probabilities = np.asarray(probsk, dtype=np.float64)
    flux_array = np.asarray(flux, dtype=np.float64)
    _validate_sk_inputs(enu, probabilities, flux_array, tables, N_SK3_BINS, "SK-III")

    result = _compute_superk_rates(
        enu=enu,
        probsk=probabilities,
        response_energy_mev=tables.response_energy_mev,
        electron_response=tables.electron_response,
        muon_response=tables.muon_response,
        b8_energy_mev=tables.b8_energy_mev,
        b8_spectrum=tables.b8_spectrum,
        hep_energy_mev=tables.hep_energy_mev,
        hep_spectrum=tables.hep_spectrum,
        flux=flux_array,
        n_bins=N_SK3_BINS,
        b8_ssm_raw=SK3_B8_SSM_RAW,
        hep_ssm_raw=SK3_HEP_SSM_RAW,
        b8_ssm_rate=SK3_B8_SSM_RATE,
        hep_ssm_rate=SK3_HEP_SSM_RATE,
        interpolation_points=enu.size,
    )
    return SuperKIIIRateResult(**result.__dict__)


def build_superk_probability_grid(
    deltam: float,
    tg: float,
    s2_13: float,
    dm_over_4e_grid: np.ndarray | None = None,
) -> SuperKProbabilityGrid:
    """Build the root-driver ``probsk`` inputs for SK routines.

    For each grid point, the root driver assigns:

    - ``probsk(1,j,1)=pday(5)`` for B8 day;
    - ``probsk(1,j,2)=pday(3)`` for hep day;
    - ``probsk(k+1,j,1)=pnight(5,k)`` for B8 night profiles ``k=1..7``;
    - ``probsk(k+1,j,2)=pnight(3,k)`` for hep night profiles ``k=1..7``.

    The Python shape is ``(8, nenu, 2)`` with zero-based axes matching the
    logical Fortran ordering.
    """

    if not np.isfinite(deltam) or deltam <= 0.0:
        raise ValueError("deltam must be positive and finite")
    if dm_over_4e_grid is None:
        dm_over_4e_grid = 10.0 ** np.linspace(-13.0, -9.0, N_SK4_PROBABILITY_POINTS)
    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    if dm_grid.ndim != 1 or dm_grid.size < 4:
        raise ValueError("dm_over_4e_grid must be a one-dimensional array with at least four points")
    if not np.isfinite(dm_grid).all() or np.any(dm_grid <= 0.0):
        raise ValueError("dm_over_4e_grid must contain positive finite values")
    if not np.all(np.diff(dm_grid) > 0.0):
        raise ValueError("dm_over_4e_grid must be strictly increasing")

    enu_ev = deltam / dm_grid / 4.0
    probsk = np.empty((8, dm_grid.size, 2), dtype=np.float64)
    for index, dm_over_4e in enumerate(dm_grid):
        pe2 = compute_pe2(float(dm_over_4e), tg, s2_13)
        earth = compute_earth_probabilities(float(dm_over_4e), tg, s2_13, pe2)
        probsk[0, index, 0] = earth.pday[_B8_SOURCE_INDEX]
        probsk[0, index, 1] = earth.pday[_HEP_SOURCE_INDEX]
        for profile_index in range(7):
            probsk[profile_index + 1, index, 0] = earth.pnight[_B8_SOURCE_INDEX, profile_index]
            probsk[profile_index + 1, index, 1] = earth.pnight[_HEP_SOURCE_INDEX, profile_index]

    return SuperKProbabilityGrid(enu_ev=enu_ev, probsk=probsk, dm_over_4e_grid=dm_grid.copy())


def _build_superk_probability_grid_from_earth_probabilities(
    deltam: float,
    dm_over_4e_grid: np.ndarray,
    pday: np.ndarray,
    pnight: np.ndarray,
) -> SuperKProbabilityGrid:
    """Build the SK probability grid from shared per-point Earth probabilities."""

    dm_grid = np.asarray(dm_over_4e_grid, dtype=np.float64)
    pday_array = np.asarray(pday, dtype=np.float64)
    pnight_array = np.asarray(pnight, dtype=np.float64)
    enu_ev = deltam / dm_grid / 4.0
    probsk = np.empty((8, dm_grid.size, 2), dtype=np.float64)
    for index in range(dm_grid.size):
        probsk[0, index, 0] = pday_array[index, _B8_SOURCE_INDEX]
        probsk[0, index, 1] = pday_array[index, _HEP_SOURCE_INDEX]
        for profile_index in range(7):
            probsk[profile_index + 1, index, 0] = pnight_array[index, _B8_SOURCE_INDEX, profile_index]
            probsk[profile_index + 1, index, 1] = pnight_array[index, _HEP_SOURCE_INDEX, profile_index]
    return SuperKProbabilityGrid(enu_ev=enu_ev, probsk=probsk, dm_over_4e_grid=dm_grid.copy())


def compute_superk_iv_rates(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    tables: SuperKIVTables | None = None,
    flux: np.ndarray = SSM_FLUX,
) -> SuperKIVRateResult:
    """Compute SK-IV B8 and hep day/night rates corresponding to ``skiv``."""

    if tables is None:
        tables = load_superk_iv_tables()
    enu = np.asarray(enu_ev, dtype=np.float64)
    probabilities = np.asarray(probsk, dtype=np.float64)
    flux_array = np.asarray(flux, dtype=np.float64)
    _validate_sk4_inputs(enu, probabilities, flux_array, tables)

    result = _compute_superk_rates(
        enu=enu,
        probsk=probabilities,
        response_energy_mev=tables.response_energy_mev,
        electron_response=tables.electron_response,
        muon_response=tables.muon_response,
        b8_energy_mev=tables.b8_energy_mev,
        b8_spectrum=tables.b8_spectrum,
        hep_energy_mev=tables.hep_energy_mev,
        hep_spectrum=tables.hep_spectrum,
        flux=flux_array,
        n_bins=N_SK4_BINS,
        b8_ssm_raw=SK4_B8_SSM_RAW,
        hep_ssm_raw=SK4_HEP_SSM_RAW,
        b8_ssm_rate=SK4_B8_SSM_RATE,
        hep_ssm_rate=SK4_HEP_SSM_RATE,
        interpolation_points=N_SK4_PROBABILITY_POINTS,
    )
    return SuperKIVRateResult(**result.__dict__)


def _compute_superk_i_rates(
    *,
    enu: np.ndarray,
    probsk: np.ndarray,
    response_energy_mev: np.ndarray,
    electron_response: np.ndarray,
    muon_response: np.ndarray,
    b8_energy_mev: np.ndarray,
    b8_spectrum: np.ndarray,
    hep_energy_mev: np.ndarray,
    hep_spectrum: np.ndarray,
    flux: np.ndarray,
) -> SuperKIRateResult:
    fb = 1.0e4 * flux[_B8_SOURCE_INDEX]
    fh = 1.0e4 * flux[_HEP_SOURCE_INDEX]
    energy_grid = np.linspace(_SK1_INTEGRATION_LOWER_MEV, _SK1_INTEGRATION_UPPER_MEV, _SK1_INTEGRATION_INTERVALS + 1)

    b8_profile_integrals = np.empty((N_SK1_BINS, N_SK1_PROFILES), dtype=np.float64)
    hep_profile_integrals = np.empty_like(b8_profile_integrals)

    b8_flux = np.empty_like(energy_grid)
    hep_flux = np.empty_like(energy_grid)
    probabilities_b8 = np.empty((N_SK1_PROFILES, energy_grid.size), dtype=np.float64)
    probabilities_hep = np.empty_like(probabilities_b8)

    for energy_index, energy_mev in enumerate(energy_grid):
        # Fortran calls divdif first and then zeros B8 above 16.34 MeV. The
        # source table itself is zero at its upper endpoint, so returning zero
        # outside the loaded range preserves the active numerical content here.
        b8_flux[energy_index] = 0.0
        if energy_mev <= _SK1_B8_UPPER_MEV:
            b8_flux[energy_index] = _spectrum_flux(energy_mev, b8_energy_mev, b8_spectrum, 155, fb)
        hep_flux[energy_index] = _spectrum_flux(energy_mev, hep_energy_mev, hep_spectrum, 1000, fh)

        query_ev = 1.0e6 * energy_mev
        for profile_index in range(N_SK1_PROFILES):
            probabilities_b8[profile_index, energy_index] = divdif_prechecked(
                probsk[profile_index, :, 0],
                enu,
                enu.size,
                query_ev,
                2,
                increasing=False,
            )
            probabilities_hep[profile_index, energy_index] = divdif_prechecked(
                probsk[profile_index, :, 1],
                enu,
                enu.size,
                query_ev,
                2,
                increasing=False,
            )

    for bin_index in range(N_SK1_BINS):
        spectrum_el = electron_response[:, bin_index]
        spectrum_mu = muon_response[:, bin_index]
        response_el = np.empty_like(energy_grid)
        response_mu = np.empty_like(energy_grid)
        for energy_index, energy_mev in enumerate(energy_grid):
            response_el[energy_index] = max(
                0.0,
                divdif_prechecked(spectrum_el, response_energy_mev, N_SK1_RESPONSE_POINTS, energy_mev, 2),
            )
            response_mu[energy_index] = max(
                0.0,
                divdif_prechecked(spectrum_mu, response_energy_mev, N_SK1_RESPONSE_POINTS, energy_mev, 2),
            )

        for profile_index in range(N_SK1_PROFILES):
            probability_b8 = probabilities_b8[profile_index]
            probability_hep = probabilities_hep[profile_index]
            b8_integrand = b8_flux * (response_el * probability_b8 + response_mu * (1.0 - probability_b8))
            hep_integrand = hep_flux * (response_el * probability_hep + response_mu * (1.0 - probability_hep))
            b8_profile_integrals[bin_index, profile_index] = simps(
                b8_integrand,
                _SK1_INTEGRATION_LOWER_MEV,
                _SK1_INTEGRATION_UPPER_MEV,
                _SK1_INTEGRATION_INTERVALS,
            )
            hep_profile_integrals[bin_index, profile_index] = simps(
                hep_integrand,
                _SK1_INTEGRATION_LOWER_MEV,
                _SK1_INTEGRATION_UPPER_MEV,
                _SK1_INTEGRATION_INTERVALS,
            )

    b8_rates = _pack_superk_i_rates(b8_profile_integrals, SK1_B8_SSM_RAW, SK1_B8_SSM_RATE)
    hep_rates = _pack_superk_i_rates(hep_profile_integrals, SK1_HEP_SSM_RAW, SK1_HEP_SSM_RATE)
    return SuperKIRateResult(
        b8_rates=b8_rates,
        hep_rates=hep_rates,
        b8_profile_integrals=b8_profile_integrals,
        hep_profile_integrals=hep_profile_integrals,
    )


def _pack_superk_i_rates(profile_integrals: np.ndarray, ssm_raw: np.ndarray, ssm_rate: np.ndarray) -> np.ndarray:
    rates = np.empty(N_SK1_OUTPUT_BINS, dtype=np.float64)
    rates[0] = profile_integrals[0, 0] / ssm_raw[0] * ssm_rate[0]
    rates[1] = profile_integrals[0, 7] / ssm_raw[0] * ssm_rate[0]
    for bin_index in range(1, 7):
        start = 2 + (bin_index - 1) * 7
        for profile_index in range(7):
            rates[start + profile_index] = profile_integrals[bin_index, profile_index] / ssm_raw[bin_index] * ssm_rate[bin_index]
    rates[44] = profile_integrals[7, 0] / ssm_raw[7] * ssm_rate[7]
    rates[45] = profile_integrals[7, 7] / ssm_raw[7] * ssm_rate[7]
    return rates


def _compute_superk_rates(
    *,
    enu: np.ndarray,
    probsk: np.ndarray,
    response_energy_mev: np.ndarray,
    electron_response: np.ndarray,
    muon_response: np.ndarray,
    b8_energy_mev: np.ndarray,
    b8_spectrum: np.ndarray,
    hep_energy_mev: np.ndarray,
    hep_spectrum: np.ndarray,
    flux: np.ndarray,
    n_bins: int,
    b8_ssm_raw: np.ndarray,
    hep_ssm_raw: np.ndarray,
    b8_ssm_rate: np.ndarray,
    hep_ssm_rate: np.ndarray,
    interpolation_points: int,
) -> SuperKIVRateResult:
    flb8 = 1.0e10 * flux[_B8_SOURCE_INDEX]
    flhep = 1.0e10 * flux[_HEP_SOURCE_INDEX]

    output_bins = 2 * n_bins
    relb8 = np.zeros((N_SK_RESPONSE_POINTS, output_bins), dtype=np.float64)
    relhep = np.zeros_like(relb8)
    rmub8 = np.zeros_like(relb8)
    rmuhep = np.zeros_like(relb8)

    pb8d = probsk[0, :, 0]
    pb8n = probsk[7, :, 0]
    phepd = probsk[0, :, 1]
    phepn = probsk[7, :, 1]

    for energy_index, energy_mev in enumerate(response_energy_mev):
        b8_flux = _spectrum_flux(energy_mev, b8_energy_mev, b8_spectrum, 155, flb8)
        hep_flux = _spectrum_flux(energy_mev, hep_energy_mev, hep_spectrum, 1000, flhep)
        prob_b8_day = divdif_prechecked(pb8d, enu, interpolation_points, 1.0e6 * energy_mev, 2, increasing=False)
        prob_b8_night = divdif_prechecked(pb8n, enu, interpolation_points, 1.0e6 * energy_mev, 2, increasing=False)
        prob_hep_day = divdif_prechecked(phepd, enu, interpolation_points, 1.0e6 * energy_mev, 2, increasing=False)
        prob_hep_night = divdif_prechecked(phepn, enu, interpolation_points, 1.0e6 * energy_mev, 2, increasing=False)
        for bin_index in range(n_bins):
            relb8[energy_index, bin_index] = (
                electron_response[energy_index, bin_index] * b8_flux * prob_b8_day
            )
            relhep[energy_index, bin_index] = (
                electron_response[energy_index, bin_index] * hep_flux * prob_hep_day
            )
            rmub8[energy_index, bin_index] = (
                muon_response[energy_index, bin_index] * b8_flux * (1.0 - prob_b8_day)
            )
            rmuhep[energy_index, bin_index] = (
                muon_response[energy_index, bin_index] * hep_flux * (1.0 - prob_hep_day)
            )

            night_index = bin_index + n_bins
            relb8[energy_index, night_index] = (
                electron_response[energy_index, bin_index] * b8_flux * prob_b8_night
            )
            relhep[energy_index, night_index] = (
                electron_response[energy_index, bin_index] * hep_flux * prob_hep_night
            )
            rmub8[energy_index, night_index] = (
                muon_response[energy_index, bin_index] * b8_flux * (1.0 - prob_b8_night)
            )
            rmuhep[energy_index, night_index] = (
                muon_response[energy_index, bin_index] * hep_flux * (1.0 - prob_hep_night)
            )

    b8_day_integrals = np.empty(n_bins, dtype=np.float64)
    b8_night_integrals = np.empty(n_bins, dtype=np.float64)
    hep_day_integrals = np.empty(n_bins, dtype=np.float64)
    hep_night_integrals = np.empty(n_bins, dtype=np.float64)
    b8_rates = np.empty(output_bins, dtype=np.float64)
    hep_rates = np.empty(output_bins, dtype=np.float64)

    for bin_index in range(n_bins):
        b8_day_integrals[bin_index] = _integrated_sum(relb8, rmub8, bin_index)
        hep_day_integrals[bin_index] = _integrated_sum(relhep, rmuhep, bin_index)
        b8_rates[bin_index] = b8_day_integrals[bin_index] * b8_ssm_rate[bin_index] / b8_ssm_raw[bin_index]
        hep_rates[bin_index] = (
            hep_day_integrals[bin_index] * hep_ssm_rate[bin_index] / hep_ssm_raw[bin_index]
        )

        night_index = bin_index + n_bins
        b8_night_integrals[bin_index] = _integrated_sum(relb8, rmub8, night_index)
        hep_night_integrals[bin_index] = _integrated_sum(relhep, rmuhep, night_index)
        b8_rates[night_index] = (
            b8_night_integrals[bin_index] * b8_ssm_rate[bin_index] / b8_ssm_raw[bin_index]
        )
        hep_rates[night_index] = (
            hep_night_integrals[bin_index] * hep_ssm_rate[bin_index] / hep_ssm_raw[bin_index]
        )

    return SuperKIVRateResult(
        b8_rates=b8_rates,
        hep_rates=hep_rates,
        b8_day_integrals=b8_day_integrals,
        b8_night_integrals=b8_night_integrals,
        hep_day_integrals=hep_day_integrals,
        hep_night_integrals=hep_night_integrals,
    )


def _integrated_sum(electron_components: np.ndarray, muon_components: np.ndarray, column_index: int) -> float:
    electron_integral = simps(
        electron_components[1:, column_index],
        _INTEGRATION_LOWER_MEV,
        _INTEGRATION_UPPER_MEV,
        _INTEGRATION_INTERVALS,
    )
    muon_integral = simps(
        muon_components[1:, column_index],
        _INTEGRATION_LOWER_MEV,
        _INTEGRATION_UPPER_MEV,
        _INTEGRATION_INTERVALS,
    )
    return electron_integral + muon_integral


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


def _validate_sk1_inputs(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    flux: np.ndarray,
    tables: SuperKITables,
) -> None:
    _validate_sk_inputs(enu_ev, probsk, flux, tables, N_SK1_BINS, "SK-I")
    if tables.response_energy_mev.shape != (N_SK1_RESPONSE_POINTS,):
        raise ValueError("SK-I response_energy_mev has unexpected shape")
    if tables.electron_response.shape != (N_SK1_RESPONSE_POINTS, N_SK1_BINS):
        raise ValueError("SK-I electron_response has unexpected shape")
    if tables.muon_response.shape != (N_SK1_RESPONSE_POINTS, N_SK1_BINS):
        raise ValueError("SK-I muon_response has unexpected shape")
    if tables.response_energy_mev[0] > _SK1_INTEGRATION_LOWER_MEV or tables.response_energy_mev[-1] < _SK1_INTEGRATION_UPPER_MEV:
        raise ValueError("SK-I response grid does not cover the Fortran integration interval")


def _validate_sk4_inputs(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    flux: np.ndarray,
    tables: SuperKIVTables,
) -> None:
    if enu_ev.shape != (N_SK4_PROBABILITY_POINTS,):
        raise ValueError(f"SK-IV enu_ev must have shape {(N_SK4_PROBABILITY_POINTS,)}")
    if probsk.shape != (8, N_SK4_PROBABILITY_POINTS, 2):
        raise ValueError(f"SK-IV probsk must have shape {(8, N_SK4_PROBABILITY_POINTS, 2)}")
    _validate_sk_inputs(enu_ev, probsk, flux, tables, N_SK4_BINS, "SK-IV")


def _validate_sk_inputs(
    enu_ev: np.ndarray,
    probsk: np.ndarray,
    flux: np.ndarray,
    tables: SuperKITables | SuperKIIITables | SuperKIVTables,
    n_bins: int,
    label: str,
) -> None:
    if enu_ev.ndim != 1 or enu_ev.size < 4:
        raise ValueError(f"{label} enu_ev must be a one-dimensional array with at least four points")
    if probsk.shape != (8, enu_ev.size, 2):
        raise ValueError(f"{label} probsk must have shape {(8, enu_ev.size, 2)}")
    if not np.isfinite(enu_ev).all() or np.any(enu_ev <= 0.0):
        raise ValueError("enu_ev must contain positive finite values")
    if not (np.all(np.diff(enu_ev) > 0.0) or np.all(np.diff(enu_ev) < 0.0)):
        raise ValueError("enu_ev must be strictly monotonic")
    if not np.isfinite(probsk).all():
        raise ValueError("probsk must contain finite probabilities")
    if np.any((probsk < 0.0) | (probsk > 1.0)):
        raise ValueError("probsk probabilities must be in [0, 1]")
    if flux.shape != (8,) or not np.isfinite(flux).all():
        raise ValueError("flux must be a finite vector with shape (8,)")
    if label == "SK-I":
        expected_response_points = N_SK1_RESPONSE_POINTS
    else:
        expected_response_points = N_SK_RESPONSE_POINTS
    if tables.response_energy_mev.shape != (expected_response_points,):
        raise ValueError(f"{label} response_energy_mev has unexpected shape")
    if tables.electron_response.shape != (expected_response_points, n_bins):
        raise ValueError(f"{label} electron_response has unexpected shape")
    if tables.muon_response.shape != (expected_response_points, n_bins):
        raise ValueError(f"{label} muon_response has unexpected shape")
    if label != "SK-I" and not np.allclose(tables.response_energy_mev[1:], np.linspace(0.6, 20.0, 195)):
        raise ValueError(f"{label} response grid does not match the Fortran 0.6..20.0 integration grid")
