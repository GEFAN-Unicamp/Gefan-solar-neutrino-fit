"""Reconstruct precomputed Earth-regeneration tables from ``subpreg.f``.

This module ports only the table-reconstruction role of the Fortran routine
``subpreg.f``. It does not implement Earth propagation, interpolation,
oscillation probabilities, detector rates, chi-square calculations, or
minimization logic.

Fortran loop being represented:

```
ntg = 46
ndm = 339
do itg = 1, ntg
   do jdm = 1, ndm
      read(11,*) tg, dm, (preg(k,itg,jdm), k=1,7)
      read(12,*) tg, dm, preg(8,itg,jdm)
      read(13,*) tg, dm, preg(9,itg,jdm)
      a2e(ntg+jdm) = log10(dm)
   enddo
   a2e(itg) = tg
   read(11,*)
   read(12,*)
   read(13,*)
enddo
```

Python arrays use zero-based indexing while preserving the Fortran axis order.
The reconstructed COMMON-like array has shape ``(9, ntg, ndm)`` and maps
``preg_common[fortran_k - 1, itg - 1, jdm - 1]`` to the Fortran
``preg(k,itg,jdm)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .loaders import REGENERATION_SPECS, immutable_array, load_regeneration_tables
from .paths import runtime_data_root


NTG = 46
NDM = 339
N_PROFILES = 9
N_SK_PROFILES = 7


@dataclass(frozen=True)
class RegenerationTables:
    """Python representation of the logical ``/preg/`` COMMON contents.

    Attributes:
        tg_grid: ``tg`` axis, equivalent to logical ``a2e(1:46)``.
        dm_grid: raw positive ``dm`` axis read from the table files.
        log10_dm_grid: ``log10(dm_grid)``, equivalent to logical
            ``a2e(47:385)``.
        a2e: packed interpolation axes in the same logical order used by
            ``subpreg.f``: all ``tg`` values followed by all ``log10(dm)``
            values. This is the populated prefix of the Fortran ``a2e(10000)``.
        na2e: axis sizes, equivalent to Fortran ``na2e = [46, 339]``.
        sk: SK probabilities with shape ``(7, 46, 339)``. The first axis maps
            to Fortran ``preg(1:7,itg,jdm)``.
        sno: SNO night-average probabilities with shape ``(46, 339)``. This
            maps to Fortran ``preg(8,itg,jdm)``.
        ga_sage: Gallium/SAGE night-average probabilities with shape
            ``(46, 339)``. This maps to Fortran ``preg(9,itg,jdm)``.
        preg_common: full COMMON-like probability array with shape
            ``(9, 46, 339)``.
        raw_pregsk: Raw numeric rows from ``pregsk.dat``.
        raw_pregsno: Raw numeric rows from ``pregsno.dat``.
        raw_pregsg: Raw numeric rows from ``pregsg.dat``.
    """

    tg_grid: np.ndarray
    dm_grid: np.ndarray
    log10_dm_grid: np.ndarray
    a2e: np.ndarray
    na2e: np.ndarray
    sk: np.ndarray
    sno: np.ndarray
    ga_sage: np.ndarray
    preg_common: np.ndarray
    raw_pregsk: np.ndarray
    raw_pregsno: np.ndarray
    raw_pregsg: np.ndarray


def load_normal_regeneration_tables() -> RegenerationTables:
    """Load and reconstruct the normal precomputed regeneration tables.

    The source files are:

- ``regeneration/normal/pregsk.dat``
- ``regeneration/normal/pregsno.dat``
- ``regeneration/normal/pregsg.dat``

    Rows are reshaped as ``(itg, jdm)`` using C order because the Fortran files
    are written and read with ``itg`` as the outer loop and ``jdm`` as the inner
    loop. No interpolation or physics transformation is applied; probability
    values remain raw loaded values.
    """

    return _load_normal_regeneration_tables_cached(str(runtime_data_root()))


@lru_cache(maxsize=None)
def _load_normal_regeneration_tables_cached(data_root: str) -> RegenerationTables:
    raw = load_regeneration_tables(["pregsk", "pregsno", "pregsg"])
    tables = _immutable_regeneration_tables(
        RegenerationTables(
            **_reconstruct_common(
                raw_pregsk=raw["pregsk"],
                raw_pregsno=raw["pregsno"],
                raw_pregsg=raw["pregsg"],
            )
        )
    )
    validate_regeneration_tables(tables)
    return tables


def _immutable_regeneration_tables(tables: RegenerationTables) -> RegenerationTables:
    na2e = np.asarray(tables.na2e, dtype=np.int64).copy()
    na2e.setflags(write=False)
    return RegenerationTables(
        tg_grid=immutable_array(tables.tg_grid),
        dm_grid=immutable_array(tables.dm_grid),
        log10_dm_grid=immutable_array(tables.log10_dm_grid),
        a2e=immutable_array(tables.a2e),
        na2e=na2e,
        sk=immutable_array(tables.sk),
        sno=immutable_array(tables.sno),
        ga_sage=immutable_array(tables.ga_sage),
        preg_common=immutable_array(tables.preg_common),
        raw_pregsk=immutable_array(tables.raw_pregsk),
        raw_pregsno=immutable_array(tables.raw_pregsno),
        raw_pregsg=immutable_array(tables.raw_pregsg),
    )


def validate_regeneration_tables(tables: RegenerationTables) -> None:
    """Validate axis consistency, dimensions, finite values, and ordering."""

    expected_na2e = np.array([NTG, NDM], dtype=np.int64)
    if not np.array_equal(tables.na2e, expected_na2e):
        raise ValueError(f"unexpected na2e {tables.na2e}; expected {expected_na2e}")

    if tables.tg_grid.shape != (NTG,):
        raise ValueError(f"unexpected tg_grid shape {tables.tg_grid.shape}")
    if tables.dm_grid.shape != (NDM,):
        raise ValueError(f"unexpected dm_grid shape {tables.dm_grid.shape}")
    if tables.log10_dm_grid.shape != (NDM,):
        raise ValueError(f"unexpected log10_dm_grid shape {tables.log10_dm_grid.shape}")
    if tables.a2e.shape != (NTG + NDM,):
        raise ValueError(f"unexpected a2e shape {tables.a2e.shape}")
    if tables.sk.shape != (N_SK_PROFILES, NTG, NDM):
        raise ValueError(f"unexpected SK shape {tables.sk.shape}")
    if tables.sno.shape != (NTG, NDM):
        raise ValueError(f"unexpected SNO shape {tables.sno.shape}")
    if tables.ga_sage.shape != (NTG, NDM):
        raise ValueError(f"unexpected Ga/SAGE shape {tables.ga_sage.shape}")
    if tables.preg_common.shape != (N_PROFILES, NTG, NDM):
        raise ValueError(f"unexpected preg_common shape {tables.preg_common.shape}")

    arrays = [
        tables.tg_grid,
        tables.dm_grid,
        tables.log10_dm_grid,
        tables.a2e,
        tables.sk,
        tables.sno,
        tables.ga_sage,
        tables.preg_common,
    ]
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("regeneration table reconstruction contains non-finite values")

    _validate_raw_ordering(tables)


def _reconstruct_common(
    *,
    raw_pregsk: np.ndarray,
    raw_pregsno: np.ndarray,
    raw_pregsg: np.ndarray,
) -> dict[str, np.ndarray]:
    _validate_raw_shapes(raw_pregsk, raw_pregsno, raw_pregsg)
    _validate_identical_axes(raw_pregsk, raw_pregsno, raw_pregsg)

    tg_blocks = raw_pregsk[:, 0].reshape(NTG, NDM)
    dm_blocks = raw_pregsk[:, 1].reshape(NTG, NDM)
    _validate_block_axes(tg_blocks, dm_blocks)

    tg_grid = tg_blocks[:, 0].copy()
    dm_grid = dm_blocks[0, :].copy()
    log10_dm_grid = np.log10(dm_grid)
    a2e = np.concatenate([tg_grid, log10_dm_grid])
    na2e = np.array([NTG, NDM], dtype=np.int64)

    sk_by_grid_then_profile = raw_pregsk[:, 2 : 2 + N_SK_PROFILES].reshape(
        NTG, NDM, N_SK_PROFILES
    )
    sk = np.moveaxis(sk_by_grid_then_profile, 2, 0).copy()
    sno = raw_pregsno[:, 2].reshape(NTG, NDM).copy()
    ga_sage = raw_pregsg[:, 2].reshape(NTG, NDM).copy()

    preg_common = np.empty((N_PROFILES, NTG, NDM), dtype=np.float64)
    preg_common[:N_SK_PROFILES, :, :] = sk
    preg_common[7, :, :] = sno
    preg_common[8, :, :] = ga_sage

    return {
        "tg_grid": tg_grid,
        "dm_grid": dm_grid,
        "log10_dm_grid": log10_dm_grid,
        "a2e": a2e,
        "na2e": na2e,
        "sk": sk,
        "sno": sno,
        "ga_sage": ga_sage,
        "preg_common": preg_common,
        "raw_pregsk": raw_pregsk,
        "raw_pregsno": raw_pregsno,
        "raw_pregsg": raw_pregsg,
    }


def _validate_raw_shapes(raw_pregsk: np.ndarray, raw_pregsno: np.ndarray, raw_pregsg: np.ndarray) -> None:
    expected_shapes = {
        "pregsk": (NTG * NDM, REGENERATION_SPECS["pregsk"].expected_cols),
        "pregsno": (NTG * NDM, REGENERATION_SPECS["pregsno"].expected_cols),
        "pregsg": (NTG * NDM, REGENERATION_SPECS["pregsg"].expected_cols),
    }
    actual_shapes = {
        "pregsk": raw_pregsk.shape,
        "pregsno": raw_pregsno.shape,
        "pregsg": raw_pregsg.shape,
    }
    mismatches = {
        name: (actual_shapes[name], expected_shapes[name])
        for name in expected_shapes
        if actual_shapes[name] != expected_shapes[name]
    }
    if mismatches:
        raise ValueError(f"unexpected regeneration raw shapes: {mismatches}")


def _validate_identical_axes(raw_pregsk: np.ndarray, raw_pregsno: np.ndarray, raw_pregsg: np.ndarray) -> None:
    if not np.array_equal(raw_pregsk[:, :2], raw_pregsno[:, :2]):
        raise ValueError("pregsk.dat and pregsno.dat do not share identical tg/dm columns")
    if not np.array_equal(raw_pregsk[:, :2], raw_pregsg[:, :2]):
        raise ValueError("pregsk.dat and pregsg.dat do not share identical tg/dm columns")


def _validate_block_axes(tg_blocks: np.ndarray, dm_blocks: np.ndarray) -> None:
    tg_grid = tg_blocks[:, 0]
    dm_grid = dm_blocks[0, :]
    if not np.all(tg_blocks == tg_grid[:, np.newaxis]):
        raise ValueError("tg values are not constant within each Fortran itg block")
    if not np.all(dm_blocks == dm_grid[np.newaxis, :]):
        raise ValueError("dm axis is not identical across Fortran itg blocks")
    if not np.all(np.diff(tg_grid) > 0):
        raise ValueError("tg grid is not strictly increasing")
    if not np.all(np.diff(dm_grid) > 0):
        raise ValueError("dm grid is not strictly increasing")


def _validate_raw_ordering(tables: RegenerationTables) -> None:
    sample_indices = [
        (0, 0),
        (0, min(10, NDM - 1)),
        (min(5, NTG - 1), min(17, NDM - 1)),
        (NTG - 1, NDM - 1),
    ]
    for itg_index, jdm_index in sample_indices:
        raw_index = itg_index * NDM + jdm_index
        if tables.tg_grid[itg_index] != tables.raw_pregsk[raw_index, 0]:
            raise ValueError("tg grid does not preserve raw row ordering")
        if tables.dm_grid[jdm_index] != tables.raw_pregsk[raw_index, 1]:
            raise ValueError("dm grid does not preserve raw row ordering")
        if not np.array_equal(tables.sk[:, itg_index, jdm_index], tables.raw_pregsk[raw_index, 2:9]):
            raise ValueError("SK reshape does not preserve raw row ordering")
        if tables.sno[itg_index, jdm_index] != tables.raw_pregsno[raw_index, 2]:
            raise ValueError("SNO reshape does not preserve raw row ordering")
        if tables.ga_sage[itg_index, jdm_index] != tables.raw_pregsg[raw_index, 2]:
            raise ValueError("Ga/SAGE reshape does not preserve raw row ordering")
