"""Solar-only scan projection and reduction helpers.

The original Fortran driver stores running minima for projected surfaces:

- `chi2tgdm(tg,deltam)` minimizes over `s2_13`;
- `chi2t12t13(tg,s2_13)` minimizes over `deltam`;
- `chi2dmt13(deltam,s2_13)` minimizes over `tg`.

This module provides the corresponding reduction mechanics for already
evaluated Python scan points.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .scan import SolarScanPoint, SolarScanResult


PROJECTION_AXES = ("s2_13", "tg", "deltam")


@dataclass(frozen=True)
class SolarProjectionRow:
    """One minimized solar-only projection row."""

    coordinates: dict[str, float]
    minimized_axes: tuple[str, ...]
    minimized_coordinates: dict[str, float]
    solar_chi2: float
    source_point: SolarScanPoint
    tie_break_key: tuple[float, float, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "coordinates": dict(self.coordinates),
            "minimized_axes": list(self.minimized_axes),
            "minimized_coordinates": dict(self.minimized_coordinates),
            "solar_chi2": self.solar_chi2,
            "tie_break_key": list(self.tie_break_key),
            "source_point": {
                "s2_13": self.source_point.s2_13,
                "tg": self.source_point.tg,
                "deltam": self.source_point.deltam,
                "ff": self.source_point.ff,
                "solar_chi_square": dict(self.source_point.solar_chi_square),
                "b8_minimization": dict(self.source_point.b8_minimization),
                "block_status": dict(self.source_point.block_status),
            },
        }


@dataclass(frozen=True)
class SolarProjectionResult:
    """A deterministic solar-only projection surface."""

    keep_axes: tuple[str, ...]
    minimized_axes: tuple[str, ...]
    rows: tuple[SolarProjectionRow, ...]
    caveats: dict[str, bool | str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "keep_axes": list(self.keep_axes),
            "minimized_axes": list(self.minimized_axes),
            "rows": [row.as_dict() for row in self.rows],
            "caveats": dict(self.caveats),
        }


def collect_scan_points(scan_results: Iterable[SolarScanResult]) -> tuple[SolarScanPoint, ...]:
    """Return scan points from one or more scan results in deterministic order."""

    points: list[SolarScanPoint] = []
    for scan_result in scan_results:
        points.extend(scan_result.points)
    return tuple(sorted(points, key=_coordinate_key))


def project_scan_points(
    points: Iterable[SolarScanPoint],
    *,
    keep_axes: tuple[str, ...],
) -> SolarProjectionResult:
    """Minimize evaluated scan points over axes not listed in `keep_axes`.

    Ties are broken deterministically by the full coordinate tuple
    `(s2_13, tg, deltam)` after chi-square. This makes equal-minimum reductions
    reproducible and independent of input iteration order.
    """

    _validate_keep_axes(keep_axes)
    point_tuple = tuple(points)
    if not point_tuple:
        raise ValueError("projection requires at least one scan point")

    minimized_axes = tuple(axis for axis in PROJECTION_AXES if axis not in keep_axes)
    groups: dict[tuple[float, ...], list[SolarScanPoint]] = {}
    for point in point_tuple:
        groups.setdefault(_axes_key(point, keep_axes), []).append(point)

    rows = []
    for key, candidates in groups.items():
        selected = min(candidates, key=_projection_sort_key)
        rows.append(
            SolarProjectionRow(
                coordinates={axis: value for axis, value in zip(keep_axes, key, strict=True)},
                minimized_axes=minimized_axes,
                minimized_coordinates={axis: _axis_value(selected, axis) for axis in minimized_axes},
                solar_chi2=_solar_chi2(selected),
                source_point=selected,
                tie_break_key=_coordinate_key(selected),
            )
        )

    return SolarProjectionResult(
        keep_axes=keep_axes,
        minimized_axes=minimized_axes,
        rows=tuple(sorted(rows, key=lambda row: tuple(row.coordinates[axis] for axis in keep_axes))),
        caveats={
            "solar_only": True,
            "production_global_fit_enabled": False,
            "tie_break_policy": "minimum solar_chi2, then lexicographic (s2_13,tg,deltam)",
        },
    )


def project_tg_deltam(points: Iterable[SolarScanPoint]) -> SolarProjectionResult:
    """Solar-only analog of `chi2tgdm.tmp`: keep `(tg, deltam)`."""

    return project_scan_points(points, keep_axes=("tg", "deltam"))


def project_tg_s2_13(points: Iterable[SolarScanPoint]) -> SolarProjectionResult:
    """Solar-only analog of `chi2t12t13.tmp`: keep `(tg, s2_13)`."""

    return project_scan_points(points, keep_axes=("tg", "s2_13"))


def project_deltam_s2_13(points: Iterable[SolarScanPoint]) -> SolarProjectionResult:
    """Solar-only analog of `chi2dmt13.tmp`: keep `(deltam, s2_13)`."""

    return project_scan_points(points, keep_axes=("deltam", "s2_13"))


def _validate_keep_axes(keep_axes: tuple[str, ...]) -> None:
    if not keep_axes:
        raise ValueError("keep_axes must not be empty")
    if len(set(keep_axes)) != len(keep_axes):
        raise ValueError("keep_axes must not contain duplicates")
    invalid = [axis for axis in keep_axes if axis not in PROJECTION_AXES]
    if invalid:
        raise ValueError(f"invalid projection axes: {invalid}")
    if len(keep_axes) >= len(PROJECTION_AXES):
        raise ValueError("projection must minimize over at least one axis")


def _projection_sort_key(point: SolarScanPoint) -> tuple[float, float, float, float]:
    return (_solar_chi2(point), *_coordinate_key(point))


def _coordinate_key(point: SolarScanPoint) -> tuple[float, float, float]:
    return (float(point.s2_13), float(point.tg), float(point.deltam))


def _axes_key(point: SolarScanPoint, axes: tuple[str, ...]) -> tuple[float, ...]:
    return tuple(_axis_value(point, axis) for axis in axes)


def _axis_value(point: SolarScanPoint, axis: str) -> float:
    return float(getattr(point, axis))


def _solar_chi2(point: SolarScanPoint) -> float:
    value = float(point.solar_chi_square["total"])
    if not np.isfinite(value):
        raise ValueError("projection point has non-finite solar chi-square")
    return value
