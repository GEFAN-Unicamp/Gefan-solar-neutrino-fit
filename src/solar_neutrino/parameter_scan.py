"""User-facing parameter scan runner."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .progress import make_progress_printer
from .runtime_data import require_runtime_data
from .solar_driver import SolarDriverConfig
from .solar_scan3d import SolarScan3DResult, scan_solar_grid3d


SCAN_PARAMETERS = ("s2_13", "tg", "deltam")
COMPONENT_PRESETS = ("low_energy", "superk")
CHI2_COLUMNS = (
    "chi2_low_energy",
    "chi2_superk_i",
    "chi2_superk_iii",
    "chi2_superk_iv",
    "chi2_sno",
    "chi2_borexino_high_energy",
)
SCAN_CSV_COLUMNS = (
    "point_index",
    "s2_13",
    "tg",
    "deltam",
    "ff",
    "total_solar_chi2",
    *CHI2_COLUMNS,
)


@dataclass(frozen=True)
class ParameterScanResult:
    """Completed public parameter scan run."""

    component: str
    scanned_parameter: str
    output_dir: Path
    csv_path: Path
    config_path: Path
    summary_path: Path
    scan: SolarScan3DResult
    best_point: Any
    summary: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "scanned_parameter": self.scanned_parameter,
            "output_dir": str(self.output_dir),
            "csv_path": str(self.csv_path),
            "config_path": str(self.config_path),
            "summary_path": str(self.summary_path),
            "summary": dict(self.summary),
        }


def run_parameter_scan(
    *,
    component: str,
    scanned_parameter: str,
    n_points: int,
    min_value: float,
    max_value: float,
    s2_13: float | None = None,
    tg: float | None = None,
    deltam: float | None = None,
    ff: float = 1.0,
    output_dir: str | Path | None = None,
    progress: bool = False,
) -> ParameterScanResult:
    """Run a small public scan and write standard outputs.

    Args:
        component: Component preset, currently ``"low_energy"`` or
            ``"superk"``.
        scanned_parameter: One of ``"s2_13"``, ``"tg"``, or ``"deltam"``.
        n_points: Number of linearly spaced points in the scanned parameter.
        min_value: Minimum scanned value.
        max_value: Maximum scanned value.
        s2_13, tg, deltam: Fixed values for the non-scanned parameters.
        ff: Fixed B8 flux normalization for this public scan helper.
        output_dir: Optional output directory. If omitted, a timestamped
            directory is created under ``outputs/``.
        progress: Print simple point-count progress updates while evaluating.
    """

    component_name = _validate_component(component)
    scan_name = _validate_scanned_parameter(scanned_parameter)
    _validate_scan_range(n_points, min_value, max_value)
    fixed_values = _fixed_values(
        scanned_parameter=scan_name,
        s2_13=s2_13,
        tg=tg,
        deltam=deltam,
    )
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")

    values = np.linspace(float(min_value), float(max_value), int(n_points))
    grid_values = {
        "s2_13": (fixed_values["s2_13"],),
        "tg": (fixed_values["tg"],),
        "deltam": (fixed_values["deltam"],),
    }
    grid_values[scan_name] = tuple(float(value) for value in values)

    require_runtime_data(
        _runtime_data_names(component_name),
        include_regeneration=True,
    )
    scan = scan_solar_grid3d(
        s2_13_values=grid_values["s2_13"],
        tg_values=grid_values["tg"],
        deltam_values=grid_values["deltam"],
        ff=float(ff),
        config=_component_config(component_name),
        dm_over_4e_grid=_dm_over_4e_grid(component_name),
        progress_callback=make_progress_printer() if progress else None,
    )
    best = scan.best_point()
    destination = _resolve_output_dir(
        output_dir=output_dir,
        component=component_name,
        scanned_parameter=scan_name,
    )
    (destination / "results").mkdir(parents=True)
    (destination / "metadata").mkdir(parents=True)

    csv_path = destination / "results" / "scan.csv"
    config_path = destination / "metadata" / "config.json"
    summary_path = destination / "metadata" / "summary.json"
    config_payload = _config_payload(
        component=component_name,
        scanned_parameter=scan_name,
        n_points=int(n_points),
        min_value=float(min_value),
        max_value=float(max_value),
        fixed_values=fixed_values,
        ff=float(ff),
        output_dir=destination,
    )
    summary = _summary_payload(
        component=component_name,
        scanned_parameter=scan_name,
        scan=scan,
        best=best,
        csv_path=csv_path,
        output_dir=destination,
    )
    _write_scan_csv(csv_path, scan)
    _write_json(config_path, config_payload)
    _write_json(summary_path, summary)
    return ParameterScanResult(
        component=component_name,
        scanned_parameter=scan_name,
        output_dir=destination,
        csv_path=csv_path,
        config_path=config_path,
        summary_path=summary_path,
        scan=scan,
        best_point=best,
        summary=summary,
    )


def format_parameter_scan_summary(result: ParameterScanResult) -> str:
    """Return a human-readable summary for CLI output."""

    best = result.best_point
    fixed = result.summary["fixed_parameters"]
    lines = [
        "Solar-neutrino parameter scan",
        "-----------------------------",
        f"component preset  = {result.component}",
        f"scanned parameter = {result.scanned_parameter}",
        f"grid points       = {result.summary['point_count']}",
        "fixed parameters:",
    ]
    for name in SCAN_PARAMETERS:
        if name != result.scanned_parameter:
            lines.append(f"  {name:<7} = {fixed[name]:.6g}")
    lines.extend(
        [
            "",
            "Best point:",
            f"  sin^2 theta13 = {best.s2_13:.6g}",
            f"  tan^2 theta12 = {best.tg:.6g}",
            f"  Delta m^2_21  = {best.deltam:.6g} eV^2",
            f"  chi^2_solar   = {best.total_solar_chi2:.6g}",
            "",
            "Outputs:",
            f"  output directory = {result.output_dir}",
            f"  CSV file         = {result.csv_path}",
            f"  metadata         = {result.output_dir / 'metadata'}",
        ]
    )
    return "\n".join(lines)


def _validate_component(component: str) -> str:
    value = component.strip().lower()
    if value not in COMPONENT_PRESETS:
        raise ValueError(f"component must be one of {COMPONENT_PRESETS}; got {component!r}")
    return value


def _validate_scanned_parameter(scanned_parameter: str) -> str:
    value = scanned_parameter.strip()
    if value not in SCAN_PARAMETERS:
        raise ValueError(f"scanned_parameter must be one of {SCAN_PARAMETERS}; got {scanned_parameter!r}")
    return value


def _validate_scan_range(n_points: int, min_value: float, max_value: float) -> None:
    if int(n_points) < 1:
        raise ValueError("n_points must be at least 1")
    if not np.isfinite(min_value) or not np.isfinite(max_value):
        raise ValueError("min_value and max_value must be finite")
    if int(n_points) > 1 and float(min_value) >= float(max_value):
        raise ValueError("min_value must be smaller than max_value when n_points > 1")


def _fixed_values(
    *,
    scanned_parameter: str,
    s2_13: float | None,
    tg: float | None,
    deltam: float | None,
) -> dict[str, float]:
    supplied = {"s2_13": s2_13, "tg": tg, "deltam": deltam}
    fixed: dict[str, float] = {}
    for name in SCAN_PARAMETERS:
        if name == scanned_parameter:
            fixed[name] = np.nan
            continue
        value = supplied[name]
        if value is None:
            raise ValueError(f"{name} must be supplied when scanning {scanned_parameter}")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        fixed[name] = float(value)
    return fixed


def _component_config(component: str) -> SolarDriverConfig:
    if component == "low_energy":
        return SolarDriverConfig(
            include_low_energy=True,
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=False,
        )
    if component == "superk":
        return SolarDriverConfig(
            include_low_energy=False,
            include_borexino_high_energy=False,
            include_superk_i=True,
            include_superk_iii=True,
            include_superk_iv=True,
            include_sno=False,
        )
    raise AssertionError(f"unexpected component {component!r}")


def _runtime_data_names(component: str) -> tuple[str, ...]:
    common = ("solar_density", "solar_production")
    if component == "low_energy":
        return (
            *common,
            "gallium_cross",
            "chlorine_cross",
            "pp_spectrum",
            "cno_spectrum",
            "b8_spectrum",
            "hep_spectrum",
        )
    if component == "superk":
        return (
            *common,
            "sk1_elastic_el",
            "sk1_elastic_mu",
            "sk3_elastic_el",
            "sk3_elastic_mu",
            "sk4_elastic_el",
            "sk4_elastic_mu",
            "b8_spectrum",
            "hep_spectrum",
        )
    raise AssertionError(f"unexpected component {component!r}")


def _dm_over_4e_grid(component: str) -> np.ndarray | None:
    if component == "low_energy":
        return 10.0 ** np.linspace(-13.0, -9.0, 41)
    return None


def _resolve_output_dir(
    *,
    output_dir: str | Path | None,
    component: str,
    scanned_parameter: str,
) -> Path:
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = Path("outputs") / f"{timestamp}_{component}_{scanned_parameter}_scan"
    else:
        base = Path(output_dir)
    return _with_suffix_if_exists(base)


def _with_suffix_if_exists(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{index:02d}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"could not find unused output directory based on {path}")


def _config_payload(
    *,
    component: str,
    scanned_parameter: str,
    n_points: int,
    min_value: float,
    max_value: float,
    fixed_values: dict[str, float],
    ff: float,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "component": component,
        "scanned_parameter": scanned_parameter,
        "n_points": n_points,
        "min": min_value,
        "max": max_value,
        "fixed_parameters": {name: value for name, value in fixed_values.items() if np.isfinite(value)},
        "ff": ff,
        "output_dir": str(output_dir),
    }


def _summary_payload(
    *,
    component: str,
    scanned_parameter: str,
    scan: SolarScan3DResult,
    best,
    csv_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "component": component,
        "scanned_parameter": scanned_parameter,
        "point_count": len(scan.points),
        "fixed_parameters": {
            "s2_13": best.s2_13 if scanned_parameter != "s2_13" else None,
            "tg": best.tg if scanned_parameter != "tg" else None,
            "deltam": best.deltam if scanned_parameter != "deltam" else None,
        },
        "best_point": {
            "s2_13": best.s2_13,
            "tg": best.tg,
            "deltam": best.deltam,
            "ff": best.ff,
            "total_solar_chi2": best.total_solar_chi2,
            "chi2_terms": dict(best.chi2_terms),
        },
        "csv_path": str(csv_path),
        "output_dir": str(output_dir),
    }


def _write_scan_csv(path: Path, scan: SolarScan3DResult) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCAN_CSV_COLUMNS)
        writer.writeheader()
        for row_index, point in enumerate(scan.points):
            writer.writerow(_csv_row(row_index, point))


def _csv_row(row_index: int, point) -> dict[str, str]:
    row = {
        "point_index": str(row_index),
        "s2_13": _format_float(point.s2_13),
        "tg": _format_float(point.tg),
        "deltam": _format_float(point.deltam),
        "ff": _format_float(point.ff),
        "total_solar_chi2": _format_float(point.total_solar_chi2),
    }
    term_map = {
        "chi2_low_energy": "low_energy",
        "chi2_superk_i": "superk_i",
        "chi2_superk_iii": "superk_iii",
        "chi2_superk_iv": "superk_iv",
        "chi2_sno": "sno",
        "chi2_borexino_high_energy": "borexino_high_energy",
    }
    for column, term in term_map.items():
        value = point.chi2_terms.get(term)
        row[column] = "" if value is None else _format_float(value)
    return row


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _format_float(value: float) -> str:
    return f"{float(value):.16g}"
