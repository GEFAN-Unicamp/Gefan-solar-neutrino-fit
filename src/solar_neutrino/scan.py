"""Solar scan shell for explicit oscillation-parameter grids.

This module is a direct evaluator over user-supplied ``deltam`` and ``tg``
arrays. B8 normalization minimization and SNO minimization are available
through explicit Python opt-in flags. Each point is evaluated by
``evaluate_solar_point`` or the explicit B8 minimization wrapper around it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import Any

import numpy as np

from .b8_minimization import (
    DEFAULT_MAX_STEPS as DEFAULT_B8_MAX_STEPS,
    DEFAULT_STEP as DEFAULT_B8_STEP,
    B8PointMinimizationResult,
    minimize_b8_for_solar_point,
)
from .solar_chi_square import aggregate_solar_chi_square
from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig, SolarDriverResult, evaluate_solar_point


KNOWN_CHI2_TERMS = (
    "low_energy",
    "borexino_high_energy",
    "superk_i",
    "superk_iii",
    "superk_iv",
    "sno",
)

SCAN_NOTES = (
    "SNO is not minimized; rsno is used only when explicit SNO parameters are supplied.",
    "ff is fixed for the whole scan and is not minimized.",
    "Low-energy rbe7 is explicit when supplied; otherwise it is computed by the driver Be7 path.",
)


@dataclass(frozen=True)
class SolarScanPoint:
    """Compact record for one explicitly evaluated solar grid point."""

    index: tuple[int, ...]
    deltam: float
    tg: float
    s2_13: float
    ff: float
    rbe7: float | None
    total_solar_chi2: float
    chi2_terms: dict[str, float]
    block_status: dict[str, str]
    solar_chi_square: dict[str, Any]
    sno_minimization: dict[str, Any]
    b8_minimization: dict[str, Any]
    notes: tuple[str, ...]
    detector_outputs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_driver_result(
        cls,
        index: tuple[int, ...],
        result: SolarDriverResult,
        *,
        b8_minimization: dict[str, Any] | None = None,
    ) -> "SolarScanPoint":
        """Build a scan point from the single-point driver result."""

        block_status = _block_status(result)
        b8_payload = _b8_minimization_payload(None) if b8_minimization is None else b8_minimization
        solar_chi_square = aggregate_solar_chi_square(
            dict(result.included_chi2_terms),
            block_status,
            b8_minimization=b8_payload,
        )
        return cls(
            index=index,
            deltam=result.deltam,
            tg=result.tg,
            s2_13=result.s2_13,
            ff=result.ff,
            rbe7=result.rbe7,
            total_solar_chi2=result.total_solar_chi2,
            chi2_terms=dict(result.included_chi2_terms),
            block_status=block_status,
            solar_chi_square=solar_chi_square.as_dict(),
            detector_outputs=_detector_outputs(result, block_status),
            sno_minimization=_sno_minimization_payload(result),
            b8_minimization=b8_payload,
            notes=_scan_notes(result, b8_minimized=bool(b8_minimization and b8_minimization.get("enabled"))),
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a deterministic dictionary representation."""

        return {
            "index": self.index,
            "deltam": self.deltam,
            "tg": self.tg,
            "s2_13": self.s2_13,
            "ff": self.ff,
            "rbe7": self.rbe7,
            "total_solar_chi2": self.total_solar_chi2,
            "chi2_terms": {name: self.chi2_terms[name] for name in sorted(self.chi2_terms)},
            "block_status": {name: self.block_status[name] for name in sorted(self.block_status)},
            "solar_chi_square": dict(self.solar_chi_square),
            "detector_outputs": dict(self.detector_outputs),
            "sno_minimization": dict(self.sno_minimization),
            "b8_minimization": dict(self.b8_minimization),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SolarScanResult:
    """Result container for an explicit rectangular ``deltam`` by ``tg`` scan."""

    deltam_values: np.ndarray
    tg_values: np.ndarray
    s2_13: float
    ff: float
    rbe7: float | None
    use_python_sno_minimization: bool
    minimize_b8: bool
    propagate_b8_initial_ff: bool
    points: tuple[SolarScanPoint, ...]

    @property
    def shape(self) -> tuple[int, int]:
        """Return the rectangular scan shape ``(len(deltam), len(tg))``."""

        return (self.deltam_values.size, self.tg_values.size)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Return one dictionary per evaluated grid point."""

        return [point.as_dict() for point in self.points]

    def to_structured_array(self) -> np.ndarray:
        """Return scalar scan contents as a NumPy structured array.

        Variable per-block status text remains available through ``to_dicts``.
        Missing chi-square terms are represented as ``NaN``.
        """

        dtype = [
            ("i_deltam", np.int64),
            ("i_tg", np.int64),
            ("deltam", np.float64),
            ("tg", np.float64),
            ("s2_13", np.float64),
            ("ff", np.float64),
            ("b8_initial_ff", np.float64),
            ("b8_ff_min", np.float64),
            ("b8_chi2_min", np.float64),
            ("b8_n_evaluations", np.int64),
            ("rbe7", np.float64),
            ("total_solar_chi2", np.float64),
        ]
        dtype.extend((f"chi2_{name}", np.float64) for name in KNOWN_CHI2_TERMS)
        rows = np.empty(len(self.points), dtype=dtype)
        for row, point in zip(rows, self.points, strict=True):
            row["i_deltam"] = point.index[0]
            row["i_tg"] = point.index[1]
            row["deltam"] = point.deltam
            row["tg"] = point.tg
            row["s2_13"] = point.s2_13
            row["ff"] = point.ff
            row["b8_initial_ff"] = _optional_float_for_array(point.b8_minimization.get("initial_ff"))
            row["b8_ff_min"] = _optional_float_for_array(point.b8_minimization.get("ff_min"))
            row["b8_chi2_min"] = _optional_float_for_array(point.b8_minimization.get("chi2_min"))
            row["b8_n_evaluations"] = int(point.b8_minimization.get("n_evaluations", 0))
            row["rbe7"] = np.nan if point.rbe7 is None else point.rbe7
            row["total_solar_chi2"] = point.total_solar_chi2
            for name in KNOWN_CHI2_TERMS:
                row[f"chi2_{name}"] = point.chi2_terms.get(name, np.nan)
        return rows

    def best_point(self) -> SolarScanPoint:
        """Return the finite minimum chi-square point on the explicit grid."""

        if not self.points:
            raise ValueError("scan contains no evaluated points")
        finite_points = [point for point in self.points if np.isfinite(point.total_solar_chi2)]
        if not finite_points:
            raise ValueError("scan contains no finite chi-square values")
        return min(finite_points, key=lambda point: point.total_solar_chi2)


def scan_solar_grid(
    deltam_values: Iterable[float],
    tg_values: Iterable[float],
    *,
    s2_13: float,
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
) -> SolarScanResult:
    """Evaluate a direct rectangular solar-only grid.

    Args:
        deltam_values: Explicit physical mass-splitting values.
        tg_values: Explicit ``tan^2(theta12)`` values.
        s2_13: Fixed ``sin^2(theta13)``. This is not scanned here.
        ff: Fixed B8 flux normalization, or the initial B8 normalization when
            ``minimize_b8`` is enabled.
        rbe7: Optional explicit Borexino Be7 prediction for low-energy
            chi-square.
        sno_parameters: Optional explicit SNO ``rsno(1:5)`` equivalent. SNO is
            not fitted unless ``use_python_sno_minimization`` is enabled, in
            which case this value is used as the optimizer initial point.
        use_python_sno_minimization: Explicit opt-in for Python-only SNO
            minimization.
        minimize_b8: Explicit opt-in for Fortran-style B8 normalization
            stepping at each scan point. This records ``ff_min`` and minimized
            component chi-square.
        propagate_b8_initial_ff: Explicit opt-in for the Fortran driver
            ``fini -> ffmin -> fini`` control flow. When enabled with
            ``minimize_b8``, the scan traverses each ``tg`` sweep over
            ``deltam`` values, initializes the first point from ``ff``, and
            initializes subsequent points in that sweep from the previous
            point's ``ff_min``. The default is disabled to preserve legacy
            Python scan behavior.
        b8_step_size: Positive step size for the explicit B8 stepping search.
        b8_max_steps: Maximum number of B8 search steps.
        config: Experiment-block switches passed through to the single-point
            driver.
        dm_over_4e_grid: Optional probability grid passed through unchanged.
    """

    deltam_grid = _validate_positive_1d_array("deltam_values", deltam_values)
    tg_grid = _validate_positive_1d_array("tg_values", tg_values)
    _validate_fixed_inputs(s2_13, ff)

    points: list[SolarScanPoint] = []
    propagation_enabled = bool(minimize_b8 and propagate_b8_initial_ff)
    if propagation_enabled:
        for i_tg, tg in enumerate(tg_grid):
            current_initial_ff = float(ff)
            previous_ff_min: float | None = None
            for i_deltam, deltam in enumerate(deltam_grid):
                initial_ff_source = "previous_point_ff_min" if previous_ff_min is not None else "configured_ff"
                point = _evaluate_scan_grid_point(
                    i_deltam=i_deltam,
                    i_tg=i_tg,
                    deltam=float(deltam),
                    tg=float(tg),
                    s2_13=float(s2_13),
                    ff=current_initial_ff,
                    rbe7=rbe7,
                    sno_parameters=sno_parameters,
                    use_python_sno_minimization=use_python_sno_minimization,
                    minimize_b8=True,
                    propagate_b8_initial_ff=True,
                    b8_initial_ff_source=initial_ff_source,
                    b8_step_size=b8_step_size,
                    b8_max_steps=b8_max_steps,
                    config=config,
                    dm_over_4e_grid=dm_over_4e_grid,
                )
                points.append(point)
                previous_ff_min = float(point.b8_minimization["ff_min"])
                current_initial_ff = previous_ff_min
    else:
        for i_deltam, deltam in enumerate(deltam_grid):
            for i_tg, tg in enumerate(tg_grid):
                points.append(
                    _evaluate_scan_grid_point(
                        i_deltam=i_deltam,
                        i_tg=i_tg,
                        deltam=float(deltam),
                        tg=float(tg),
                        s2_13=float(s2_13),
                        ff=float(ff),
                        rbe7=rbe7,
                        sno_parameters=sno_parameters,
                        use_python_sno_minimization=use_python_sno_minimization,
                        minimize_b8=minimize_b8,
                        propagate_b8_initial_ff=False,
                        b8_initial_ff_source="configured_ff",
                        b8_step_size=b8_step_size,
                        b8_max_steps=b8_max_steps,
                        config=config,
                        dm_over_4e_grid=dm_over_4e_grid,
                    )
                )

    return SolarScanResult(
        deltam_values=deltam_grid,
        tg_values=tg_grid,
        s2_13=float(s2_13),
        ff=float(ff),
        rbe7=None if rbe7 is None else float(rbe7),
        use_python_sno_minimization=bool(use_python_sno_minimization),
        minimize_b8=bool(minimize_b8),
        propagate_b8_initial_ff=propagation_enabled,
        points=tuple(points),
    )


def _evaluate_scan_grid_point(
    *,
    i_deltam: int,
    i_tg: int,
    deltam: float,
    tg: float,
    s2_13: float,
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
            deltam=deltam,
            tg=tg,
            s2_13=s2_13,
            rbe7=rbe7,
            sno_parameters=sno_parameters,
            use_python_sno_minimization=use_python_sno_minimization,
            config=config,
            dm_over_4e_grid=dm_over_4e_grid,
            initial_ff=ff,
            step_size=b8_step_size,
            max_steps=b8_max_steps,
        )
        return SolarScanPoint.from_driver_result(
            (i_deltam, i_tg),
            b8_result.best_point,
            b8_minimization=_b8_minimization_payload(
                b8_result,
                propagate_initial_ff=propagate_b8_initial_ff,
                initial_ff_source=b8_initial_ff_source,
            ),
        )

    result = evaluate_solar_point(
        deltam=deltam,
        tg=tg,
        s2_13=s2_13,
        ff=ff,
        rbe7=rbe7,
        sno_parameters=sno_parameters,
        use_python_sno_minimization=use_python_sno_minimization,
        config=config,
        dm_over_4e_grid=dm_over_4e_grid,
    )
    return SolarScanPoint.from_driver_result((i_deltam, i_tg), result)


def _block_status(result: SolarDriverResult) -> dict[str, str]:
    return {
        "low_energy": _low_energy_status(result),
        "borexino_high_energy": "evaluated" if result.borexino_high_energy is not None else "skipped",
        "superk_i": "evaluated" if result.superk_i is not None else "skipped",
        "superk_iii": "evaluated" if result.superk_iii is not None else "skipped",
        "superk_iv": "evaluated" if result.superk_iv is not None else "skipped",
        "sno": _sno_status(result),
    }


def _low_energy_status(result: SolarDriverResult) -> str:
    if result.low_energy is None:
        return "skipped"
    if result.low_energy.chi2 is None:
        return "rates_only_no_chi2"
    return "evaluated"


def _sno_status(result: SolarDriverResult) -> str:
    if result.sno is None:
        return "skipped"
    if result.sno.pipeline is None:
        return "components_only_missing_explicit_rsno"
    if result.sno.python_minimized:
        return "python_minimized"
    return "explicit_rsno"


def _detector_outputs(
    result: SolarDriverResult,
    block_status: dict[str, str],
) -> dict[str, Any]:
    return {
        "low_energy": _low_energy_output(result.low_energy, block_status["low_energy"]),
        "borexino_high_energy": _borexino_output(
            result.borexino_high_energy,
            block_status["borexino_high_energy"],
        ),
        "superk_i": _superk_output(
            result.superk_i,
            block_status["superk_i"],
            chi2_field="chi2sk1",
        ),
        "superk_iii": _superk_output(
            result.superk_iii,
            block_status["superk_iii"],
            chi2_field="chi2sk3",
        ),
        "superk_iv": _superk_output(
            result.superk_iv,
            block_status["superk_iv"],
            chi2_field="chi2sk4",
        ),
        "sno": _sno_output(result.sno, block_status["sno"]),
    }


def _low_energy_output(block, status: str) -> dict[str, Any]:
    if block is None:
        return {"status": status, "evaluated": False}
    payload: dict[str, Any] = {
        "status": status,
        "evaluated": True,
        "rates_shape": list(block.rates.rates.shape),
        "rate_sum_by_experiment": [
            float(value) for value in np.sum(block.rates.rates, axis=0)
        ],
        "rbe7": float(block.rbe7),
        "rbe7_source": block.rbe7_source,
    }
    if block.chi2 is not None:
        payload["chi2"] = {
            "chi2le": float(block.chi2.chi2le),
            "chi2gach": float(block.chi2.chi2gach),
            "chi2be7": float(block.chi2.chi2be7),
            "sigma_ifail": int(block.chi2.sigma_ifail),
            "siggach_ifail": int(block.chi2.siggach_ifail),
        }
    return payload


def _borexino_output(block, status: str) -> dict[str, Any]:
    if block is None:
        return {"status": status, "evaluated": False}
    return {
        "status": status,
        "evaluated": True,
        "rate_count": int(block.rates.rates.size),
        "rate_sum": float(np.sum(block.rates.rates)),
        "chi2": {
            "chi2brx": float(block.chi2.chi2brx),
            "covariance_dimension": int(block.chi2.covariance.sigma.shape[0]),
            "sigma_ifail": int(block.chi2.sigma_ifail),
        },
    }


def _superk_output(block, status: str, *, chi2_field: str) -> dict[str, Any]:
    if block is None:
        return {"status": status, "evaluated": False}
    return {
        "status": status,
        "evaluated": True,
        "b8_rate_count": int(block.rates.b8_rates.size),
        "hep_rate_count": int(block.rates.hep_rates.size),
        "b8_rate_sum": float(np.sum(block.rates.b8_rates)),
        "hep_rate_sum": float(np.sum(block.rates.hep_rates)),
        "chi2": {
            chi2_field: float(getattr(block.chi2, chi2_field)),
            "covariance_dimension": int(block.chi2.covariance.sigma.shape[0]),
            "sigma_ifail": int(block.chi2.sigma_ifail),
        },
    }


def _sno_output(block, status: str) -> dict[str, Any]:
    if block is None:
        return {"status": status, "evaluated": False}
    payload: dict[str, Any] = {
        "status": status,
        "evaluated": True,
        "component_totals": [
            float(value) for value in block.components.component_totals
        ],
        "python_minimized": bool(block.python_minimized),
    }
    if block.pipeline is not None:
        payload["chi2"] = {
            "chi2sno3f": float(block.pipeline.chi2.chi2sno3f),
            "rsno": [float(value) for value in block.pipeline.rsno],
        }
    return payload


def _scan_notes(result: SolarDriverResult, *, b8_minimized: bool = False) -> tuple[str, ...]:
    ff_note = (
        "B8 normalization is Python-minimized with the observed Fortran stepping policy; "
        "metadata records the selected ff_min."
        if b8_minimized
        else "ff is fixed for the whole scan and is not minimized."
    )
    if result.sno is not None and result.sno.python_minimized:
        return (
            "SNO is Python-minimized with SciPy.",
            ff_note,
            "Low-energy rbe7 is explicit when supplied; otherwise it is computed by the driver Be7 path.",
        )
    if b8_minimized:
        return (
            "SNO is not minimized; rsno is used only when explicit SNO parameters are supplied.",
            ff_note,
            "Low-energy rbe7 is explicit when supplied; otherwise it is computed by the driver Be7 path.",
        )
    return SCAN_NOTES


def _sno_minimization_payload(result: SolarDriverResult) -> dict[str, Any]:
    base: dict[str, Any] = {
        "enabled": False,
        "method": None,
        "replacement_role": None,
        "accepted_python_replacement": False,
        "fortran_minfcn_objective_ported": False,
        "replaces_minuit_migrad_operationally": False,
        "production_global_fit_enabled": False,
        "b8_minimization_enabled": False,
        "total_solar_chi_square_enabled": False,
    }
    if result.sno is None or result.sno.pipeline is None or not result.sno.python_minimized:
        return base
    fit = result.sno.pipeline.fit
    return {
        **base,
        "enabled": True,
        "method": fit.optimizer_method,
        "replacement_role": fit.replacement_role,
        "accepted_python_replacement": fit.caveats["accepted_python_replacement"],
        "fortran_minfcn_objective_ported": fit.caveats["fortran_minfcn_objective_ported"],
        "replaces_minuit_migrad_operationally": fit.caveats["replaces_minuit_migrad_operationally"],
        "production_global_fit_enabled": fit.caveats["production_global_fit_enabled"],
        "b8_minimization_enabled": fit.caveats["b8_minimization_enabled"],
        "total_solar_chi_square_enabled": fit.caveats["total_solar_chi_square_enabled"],
        "success": fit.success,
        "message": fit.message,
        "nfev": fit.nfev,
        "nit": fit.nit,
        "initial_parameters": fit.initial_parameters.as_array().tolist(),
        "fitted_parameters": fit.parameters.as_array().tolist(),
        "initial_objective": fit.initial_objective,
        "final_objective": fit.final_objective,
        "rsno": fit.rsno.tolist(),
    }


def _b8_minimization_payload(
    result: B8PointMinimizationResult | None,
    *,
    propagate_initial_ff: bool = False,
    initial_ff_source: str = "configured_ff",
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "enabled": False,
        "method": None,
        "initial_ff": None,
        "initial_ff_source": None,
        "propagate_initial_ff": False,
        "ff_min": None,
        "chi2_min": None,
        "step_size": None,
        "signed_step": None,
        "max_steps": None,
        "n_evaluations": 0,
        "stopped_by_increase": False,
        "fortran_stepping_policy_ported": False,
        "detector_global_aggregation_enabled": False,
        "production_global_fit_enabled": False,
    }
    if result is None:
        return base
    minimization = result.minimization
    return {
        **base,
        "enabled": True,
        "method": "fortran_style_stepping",
        "initial_ff": minimization.initial_ff,
        "initial_ff_source": initial_ff_source,
        "propagate_initial_ff": bool(propagate_initial_ff),
        "ff_min": minimization.ff_min,
        "chi2_min": minimization.chi2_min,
        "step_size": minimization.step_size,
        "signed_step": minimization.signed_step,
        "max_steps": minimization.max_steps,
        "n_evaluations": minimization.n_evaluations,
        "stopped_by_increase": minimization.stopped_by_increase,
        "fortran_stepping_policy_ported": minimization.caveats["fortran_stepping_policy_ported"],
        "detector_global_aggregation_enabled": minimization.caveats["detector_global_aggregation_enabled"],
        "production_global_fit_enabled": minimization.caveats["production_global_fit_enabled"],
    }


def _validate_positive_1d_array(name: str, values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must contain positive values")
    return array


def _validate_fixed_inputs(s2_13: float, ff: float) -> None:
    if not np.isfinite(s2_13) or not (0.0 <= s2_13 < 1.0):
        raise ValueError("s2_13 must be finite and in [0, 1)")
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")


def _optional_float_for_array(value: float | None) -> float:
    return np.nan if value is None else float(value)
