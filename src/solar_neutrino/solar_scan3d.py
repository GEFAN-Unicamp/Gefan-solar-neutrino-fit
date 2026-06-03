"""Controlled solar-only three-axis scan orchestration.

The original Fortran loop shape is:

1. `s2_13` outer loop;
2. `tg` middle loop;
3. `deltam` inner loop;
4. B8 normalization minimization inside each `(s2_13,tg,deltam)` point;
5. row emission and projection-minimum updates after the point is evaluated.

This module mirrors that topology for the Python solar components.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .b8_minimization import (
    DEFAULT_MAX_STEPS as DEFAULT_B8_MAX_STEPS,
    DEFAULT_STEP as DEFAULT_B8_STEP,
    minimize_b8_for_solar_point,
)
from .scan import SolarScanPoint
from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig, evaluate_solar_point
from .progress import ProgressCallback


@dataclass(frozen=True, order=True)
class SolarScanCoordinate:
    """One canonical three-axis scan coordinate."""

    i_s2_13: int
    i_tg: int
    i_deltam: int
    s2_13: float
    tg: float
    deltam: float

    @property
    def index(self) -> tuple[int, int, int]:
        return (self.i_s2_13, self.i_tg, self.i_deltam)

    @property
    def values(self) -> tuple[float, float, float]:
        return (self.s2_13, self.tg, self.deltam)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "i_s2_13": self.i_s2_13,
            "i_tg": self.i_tg,
            "i_deltam": self.i_deltam,
            "s2_13": self.s2_13,
            "tg": self.tg,
            "deltam": self.deltam,
        }


@dataclass(frozen=True)
class SolarScanGrid3D:
    """Explicit three-axis parameter grid in Fortran loop order."""

    s2_13_values: np.ndarray
    tg_values: np.ndarray
    deltam_values: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.s2_13_values.size, self.tg_values.size, self.deltam_values.size)

    def coordinates(self) -> tuple[SolarScanCoordinate, ...]:
        coords: list[SolarScanCoordinate] = []
        for i_s2_13, s2_13 in enumerate(self.s2_13_values):
            for i_tg, tg in enumerate(self.tg_values):
                for i_deltam, deltam in enumerate(self.deltam_values):
                    coords.append(
                        SolarScanCoordinate(
                            i_s2_13=i_s2_13,
                            i_tg=i_tg,
                            i_deltam=i_deltam,
                            s2_13=float(s2_13),
                            tg=float(tg),
                            deltam=float(deltam),
                        )
                    )
        return tuple(coords)

    def as_dict(self) -> dict[str, Any]:
        return {
            "axis_order": ["s2_13", "tg", "deltam"],
            "s2_13_values": [float(value) for value in self.s2_13_values],
            "tg_values": [float(value) for value in self.tg_values],
            "deltam_values": [float(value) for value in self.deltam_values],
            "shape": list(self.shape),
        }


@dataclass(frozen=True)
class SolarScan3DResult:
    """Evaluated controlled three-axis solar-only scan."""

    grid: SolarScanGrid3D
    ff: float
    rbe7: float | None
    use_python_sno_minimization: bool
    minimize_b8: bool
    propagate_b8_initial_ff: bool
    points: tuple[SolarScanPoint, ...]
    caveats: dict[str, bool | str]

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.grid.shape

    def to_dicts(self) -> list[dict[str, Any]]:
        return [point.as_dict() for point in self.points]

    def best_point(self) -> SolarScanPoint:
        if not self.points:
            raise ValueError("scan contains no evaluated points")
        return min(self.points, key=lambda point: (float(point.solar_chi_square["total"]), point.s2_13, point.tg, point.deltam))

    def as_dict(self) -> dict[str, Any]:
        return {
            "grid": self.grid.as_dict(),
            "ff": self.ff,
            "rbe7": self.rbe7,
            "use_python_sno_minimization": self.use_python_sno_minimization,
            "minimize_b8": self.minimize_b8,
            "propagate_b8_initial_ff": self.propagate_b8_initial_ff,
            "points": self.to_dicts(),
            "caveats": dict(self.caveats),
        }


def build_solar_scan_grid3d(
    *,
    s2_13_values: Iterable[float],
    tg_values: Iterable[float],
    deltam_values: Iterable[float],
) -> SolarScanGrid3D:
    """Build and validate a deterministic three-axis scan grid."""

    return SolarScanGrid3D(
        s2_13_values=_validate_s2_13_values(s2_13_values),
        tg_values=_validate_positive_1d_array("tg_values", tg_values),
        deltam_values=_validate_positive_1d_array("deltam_values", deltam_values),
    )


def scan_solar_grid3d(
    *,
    s2_13_values: Iterable[float],
    tg_values: Iterable[float],
    deltam_values: Iterable[float],
    ff: float,
    rbe7: float | None = None,
    sno_parameters: SNOFitParameters | np.ndarray | None = None,
    use_python_sno_minimization: bool = False,
    minimize_b8: bool = False,
    propagate_b8_initial_ff: bool = False,
    b8_step_size: float = DEFAULT_B8_STEP,
    b8_max_steps: int = DEFAULT_B8_MAX_STEPS,
    config: SolarDriverConfig = SolarDriverConfig(),
    dm_over_4e_grid: np.ndarray | None = None,
    progress_callback: ProgressCallback | None = None,
) -> SolarScan3DResult:
    """Evaluate a controlled solar-only scan over `(s2_13,tg,deltam)`."""

    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
    grid = build_solar_scan_grid3d(
        s2_13_values=s2_13_values,
        tg_values=tg_values,
        deltam_values=deltam_values,
    )
    points: list[SolarScanPoint] = []
    current_initial_ff = float(ff)
    previous_ff_min: float | None = None
    current_propagation_group: tuple[int, int] | None = None
    coordinates = grid.coordinates()
    total_points = len(coordinates)
    for point_number, coordinate in enumerate(coordinates, start=1):
        propagation_group = (coordinate.i_s2_13, coordinate.i_tg)
        if propagation_group != current_propagation_group:
            current_propagation_group = propagation_group
            current_initial_ff = float(ff)
            previous_ff_min = None
        effective_initial_ff = (
            current_initial_ff
            if minimize_b8 and propagate_b8_initial_ff
            else float(ff)
        )
        initial_ff_source = (
            "previous_point_ff_min"
            if minimize_b8 and propagate_b8_initial_ff and previous_ff_min is not None
            else "configured_ff"
        )
        point = _evaluate_coordinate(
            coordinate,
            ff=effective_initial_ff,
            rbe7=rbe7,
            sno_parameters=sno_parameters,
            use_python_sno_minimization=use_python_sno_minimization,
            minimize_b8=minimize_b8,
            propagate_b8_initial_ff=bool(minimize_b8 and propagate_b8_initial_ff),
            b8_initial_ff_source=initial_ff_source,
            b8_step_size=b8_step_size,
            b8_max_steps=b8_max_steps,
            config=config,
            dm_over_4e_grid=dm_over_4e_grid,
        )
        points.append(point)
        if progress_callback is not None:
            progress_callback(point_number, total_points)
        if minimize_b8 and propagate_b8_initial_ff:
            previous_ff_min = float(point.b8_minimization["ff_min"])
            current_initial_ff = previous_ff_min
    return SolarScan3DResult(
        grid=grid,
        ff=float(ff),
        rbe7=None if rbe7 is None else float(rbe7),
        use_python_sno_minimization=bool(use_python_sno_minimization),
        minimize_b8=bool(minimize_b8),
        propagate_b8_initial_ff=bool(minimize_b8 and propagate_b8_initial_ff),
        points=tuple(points),
        caveats={
            "solar_only": True,
            "fortran_loop_order": "s2_13 -> tg -> deltam",
            "b8_initial_ff_propagation_enabled": bool(minimize_b8 and propagate_b8_initial_ff),
            "production_global_fit_enabled": False,
        },
    )


def _evaluate_coordinate(
    coordinate: SolarScanCoordinate,
    *,
    ff: float,
    rbe7: float | None,
    sno_parameters: SNOFitParameters | np.ndarray | None,
    use_python_sno_minimization: bool,
    minimize_b8: bool,
    propagate_b8_initial_ff: bool,
    b8_initial_ff_source: str,
    b8_step_size: float,
    b8_max_steps: int,
    config: SolarDriverConfig,
    dm_over_4e_grid: np.ndarray | None,
) -> SolarScanPoint:
    if minimize_b8:
        b8_result = minimize_b8_for_solar_point(
            deltam=coordinate.deltam,
            tg=coordinate.tg,
            s2_13=coordinate.s2_13,
            rbe7=rbe7,
            sno_parameters=sno_parameters,
            use_python_sno_minimization=use_python_sno_minimization,
            config=config,
            dm_over_4e_grid=dm_over_4e_grid,
            initial_ff=ff,
            step_size=b8_step_size,
            max_steps=b8_max_steps,
        )
        from .scan import _b8_minimization_payload

        return SolarScanPoint.from_driver_result(
            coordinate.index,
            b8_result.best_point,
            b8_minimization=_b8_minimization_payload(
                b8_result,
                propagate_initial_ff=propagate_b8_initial_ff,
                initial_ff_source=b8_initial_ff_source,
            ),
        )

    result = evaluate_solar_point(
        deltam=coordinate.deltam,
        tg=coordinate.tg,
        s2_13=coordinate.s2_13,
        ff=ff,
        rbe7=rbe7,
        sno_parameters=sno_parameters,
        use_python_sno_minimization=use_python_sno_minimization,
        config=config,
        dm_over_4e_grid=dm_over_4e_grid,
    )
    return SolarScanPoint.from_driver_result(coordinate.index, result)


def _validate_positive_1d_array(name: str, values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must contain positive values")
    return array


def _validate_s2_13_values(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("s2_13_values must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("s2_13_values must contain finite values")
    if np.any((array < 0.0) | (array >= 1.0)):
        raise ValueError("s2_13_values must be in [0, 1)")
    return array
