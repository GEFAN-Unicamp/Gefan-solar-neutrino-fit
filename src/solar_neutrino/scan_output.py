"""Deterministic serializers for solar scan results.

The helpers in this module do not run scans. They only serialize an existing
``SolarScanResult`` produced by ``solar_neutrino.scan``. Missing chi-square
terms are represented as ``None`` in JSON and as empty fields in CSV.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .scan import KNOWN_CHI2_TERMS, SCAN_NOTES, SolarScanResult
from .solar_projection import SolarProjectionResult


CSV_COLUMNS = (
    "i_deltam",
    "i_tg",
    "deltam",
    "tg",
    "s2_13",
    "ff",
    "b8_initial_ff",
    "b8_ff_min",
    "b8_chi2_min",
    "b8_n_evaluations",
    "rbe7",
    "total_solar_chi2",
    "chi2_low_energy",
    "chi2_borexino_high_energy",
    "chi2_superk_i",
    "chi2_superk_iii",
    "chi2_superk_iv",
    "chi2_sno",
)

SOLAR_ANALYSIS_ROW_COLUMNS = (
    "s2_13",
    "tg",
    "deltam",
    "solar_chi2",
    "ff_initial",
    "ff_min",
    "b8_minimized",
    "chi2_superk_i",
    "chi2_superk_iii",
    "chi2_superk_iv",
    "chi2_sno",
    "chi2_borexino_high_energy",
    "chi2_low_energy",
    "status_superk_i",
    "status_superk_iii",
    "status_superk_iv",
    "status_sno",
    "status_borexino_high_energy",
    "status_low_energy",
    "production_global_fit_enabled",
)

SOLAR_PROJECTION_ROW_COLUMNS = (
    "axis_1",
    "axis_1_value",
    "axis_2",
    "axis_2_value",
    "solar_chi2",
    "minimized_axes",
    "minimized_coordinates",
    "source_s2_13",
    "source_tg",
    "source_deltam",
    "source_ff",
    "b8_minimized",
    "production_global_fit_enabled",
)

LEGACY_MISSING_CSV = ""
LEGACY_MISSING_JSON = None

LEGACY_CHI2ALL_COLUMNS = (
    "s2_13",
    "tg",
    "deltam",
    "solar_chi2",
    "ff_min",
)

LEGACY_CHI2EXP_COLUMNS = (
    "s2_13",
    "tg",
    "deltam",
    "chi2_superk",
    "chi2_sno",
    "chi2_borexino_high_energy",
    "chi2_low_energy",
)

LEGACY_PROJECTION_COLUMNS = (
    "axis_1_value",
    "axis_2_value",
    "delta_chi2_solar",
)


@dataclass(frozen=True)
class LegacyStyleLayout:
    """Explicit column contract for controlled legacy-style output rows."""

    name: str
    fortran_file: str
    columns: tuple[str, ...]
    unavailable_columns: tuple[str, ...]
    caveats: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fortran_file": self.fortran_file,
            "columns": list(self.columns),
            "unavailable_columns": list(self.unavailable_columns),
            "caveats": list(self.caveats),
        }


_LEGACY_CAVEATS = (
    "solar_only",
)

LEGACY_CHI2ALL_LAYOUT = LegacyStyleLayout(
    name="chi2all",
    fortran_file="chi2all.tmp",
    columns=LEGACY_CHI2ALL_COLUMNS,
    unavailable_columns=(),
    caveats=_LEGACY_CAVEATS,
)

LEGACY_CHI2EXP_LAYOUT = LegacyStyleLayout(
    name="chi2exp",
    fortran_file="chi2exp.tmp",
    columns=LEGACY_CHI2EXP_COLUMNS,
    unavailable_columns=(),
    caveats=_LEGACY_CAVEATS,
)

LEGACY_PROJECTION_LAYOUTS = {
    "chi2tgdm": LegacyStyleLayout(
        name="chi2tgdm",
        fortran_file="chi2tgdm.tmp",
        columns=LEGACY_PROJECTION_COLUMNS,
        unavailable_columns=(),
        caveats=_LEGACY_CAVEATS,
    ),
    "chi2t12t13": LegacyStyleLayout(
        name="chi2t12t13",
        fortran_file="chi2t12t13.tmp",
        columns=LEGACY_PROJECTION_COLUMNS,
        unavailable_columns=(),
        caveats=_LEGACY_CAVEATS,
    ),
    "chi2dmt13": LegacyStyleLayout(
        name="chi2dmt13",
        fortran_file="chi2dmt13.tmp",
        columns=LEGACY_PROJECTION_COLUMNS,
        unavailable_columns=(),
        caveats=_LEGACY_CAVEATS,
    ),
}


def scan_result_to_json_dict(scan_result: SolarScanResult) -> dict[str, Any]:
    """Return a deterministic JSON-ready representation of a scan result.

    Missing chi-square terms are explicit ``None`` values in each point's
    ``chi2_terms`` object.
    """

    return {
        "metadata": {
            "kind": "solar_neutrino_scan",
            "schema_version": 1,
            "solar_chi_square_aggregation_enabled": True,
            "sno_minimization_enabled": bool(scan_result.use_python_sno_minimization),
            "sno_minimization_method": _scan_sno_minimization_method(scan_result),
            "sno_minimization_role": _scan_sno_minimization_role(scan_result),
            "sno_minimization_accepted_python_replacement": _scan_sno_minimization_replacement(scan_result),
            "b8_minimization_enabled": bool(scan_result.minimize_b8),
            "b8_minimization_method": _scan_b8_minimization_method(scan_result),
            "production_global_fit_enabled": False,
            "total_solar_chi_square_enabled": False,
        },
        "input_grids": {
            "deltam_values": [float(value) for value in scan_result.deltam_values],
            "tg_values": [float(value) for value in scan_result.tg_values],
        },
        "fixed_parameters": {
            "s2_13": float(scan_result.s2_13),
            "ff": float(scan_result.ff),
            "ff_role": "initial_b8_normalization" if scan_result.minimize_b8 else "fixed_b8_normalization",
            "rbe7": None if scan_result.rbe7 is None else float(scan_result.rbe7),
        },
        "notes": _scan_notes(scan_result),
        "points": [_point_to_json_dict(point) for point in scan_result.points],
    }


def write_scan_json(scan_result: SolarScanResult, path: str | Path) -> None:
    """Write a scan result to deterministic UTF-8 JSON."""

    output_path = Path(path)
    payload = scan_result_to_json_dict(scan_result)
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_scan_csv(scan_result: SolarScanResult, path: str | Path) -> None:
    """Write a scan result to deterministic CSV.

    Missing chi-square terms and missing ``rbe7`` values are written as empty
    fields. Numeric values use ``.17g`` formatting for stable round-tripping.
    """

    output_path = Path(path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in scan_result.points:
            writer.writerow(_point_to_csv_row(point))


def solar_analysis_rows_to_json_dict(scan_result: SolarScanResult) -> dict[str, Any]:
    """Return solar-only production-style analysis rows.

    This is a Python analog of the Fortran `chi2all.tmp` and `chi2exp.tmp`
    solar row intent.
    """

    return {
        "metadata": _solar_analysis_metadata(scan_result),
        "rows": [_solar_analysis_row(point) for point in scan_result.points],
    }


def write_solar_analysis_rows_json(scan_result: SolarScanResult, path: str | Path) -> None:
    """Write solar-only analysis rows to deterministic JSON."""

    output_path = Path(path)
    payload = solar_analysis_rows_to_json_dict(scan_result)
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_solar_analysis_rows_csv(scan_result: SolarScanResult, path: str | Path) -> None:
    """Write solar-only analysis rows to deterministic CSV."""

    output_path = Path(path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOLAR_ANALYSIS_ROW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in scan_result.points:
            writer.writerow(_solar_analysis_csv_row(point))


def solar_projection_to_json_dict(projection: SolarProjectionResult) -> dict[str, Any]:
    """Return a deterministic JSON-ready solar-only projection payload."""

    return {
        "metadata": {
            "kind": "solar_only_projection",
            "schema_version": 1,
            "keep_axes": list(projection.keep_axes),
            "minimized_axes": list(projection.minimized_axes),
            "solar_only": True,
            "production_global_fit_enabled": False,
            "tie_break_policy": projection.caveats["tie_break_policy"],
        },
        "rows": [row.as_dict() for row in projection.rows],
    }


def write_solar_projection_json(projection: SolarProjectionResult, path: str | Path) -> None:
    """Write a solar-only projection payload to deterministic JSON."""

    output_path = Path(path)
    payload = solar_projection_to_json_dict(projection)
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_solar_projection_csv(projection: SolarProjectionResult, path: str | Path) -> None:
    """Write a solar-only projection payload to deterministic CSV."""

    output_path = Path(path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOLAR_PROJECTION_ROW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in projection.rows:
            writer.writerow(_solar_projection_csv_row(row))


def legacy_style_analysis_rows_to_json_dict(scan_result: SolarScanResult) -> dict[str, Any]:
    """Return controlled solar-only rows in legacy-inspired layouts.

    The payload mirrors the structural intent of `chi2all.tmp` and
    `chi2exp.tmp`.
    The layout names correspond to the solar rows used by the original
    workflow.
    """

    return {
        "metadata": _legacy_metadata(),
        "layouts": {
            "chi2all": LEGACY_CHI2ALL_LAYOUT.as_dict(),
            "chi2exp": LEGACY_CHI2EXP_LAYOUT.as_dict(),
        },
        "rows": {
            "chi2all": [_legacy_chi2all_row(point) for point in scan_result.points],
            "chi2exp": [_legacy_chi2exp_row(point) for point in scan_result.points],
        },
    }


def write_legacy_style_analysis_rows_json(
    scan_result: SolarScanResult,
    path: str | Path,
) -> None:
    """Write controlled legacy-style solar analysis layouts to JSON."""

    output_path = Path(path)
    payload = legacy_style_analysis_rows_to_json_dict(scan_result)
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_legacy_style_analysis_rows_csv(
    scan_result: SolarScanResult,
    *,
    chi2all_path: str | Path,
    chi2exp_path: str | Path,
) -> None:
    """Write controlled legacy-style `chi2all` and `chi2exp` CSV rows."""

    with Path(chi2all_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEGACY_CHI2ALL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in scan_result.points:
            writer.writerow(_legacy_chi2all_csv_row(point))

    with Path(chi2exp_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEGACY_CHI2EXP_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in scan_result.points:
            writer.writerow(_legacy_chi2exp_csv_row(point))


def legacy_style_projection_rows_to_json_dict(
    projection: SolarProjectionResult,
    *,
    projection_name: str,
) -> dict[str, Any]:
    """Return controlled legacy-style projection rows.

    `projection_name` must be one of `chi2tgdm`, `chi2t12t13`, or
    `chi2dmt13`; it selects only the layout metadata. Rows are still derived
    from the supplied solar-only projection result.
    """

    layout = _legacy_projection_layout(projection_name)
    global_min = min((float(row.solar_chi2) for row in projection.rows), default=0.0)
    return {
        "metadata": {
            **_legacy_metadata(),
            "projection_name": projection_name,
            "keep_axes": list(projection.keep_axes),
            "minimized_axes": list(projection.minimized_axes),
            "tie_break_policy": projection.caveats["tie_break_policy"],
        },
        "layout": layout.as_dict(),
        "rows": [_legacy_projection_row(row, global_min=global_min) for row in projection.rows],
    }


def write_legacy_style_projection_json(
    projection: SolarProjectionResult,
    path: str | Path,
    *,
    projection_name: str,
) -> None:
    """Write controlled legacy-style projection rows to JSON."""

    output_path = Path(path)
    payload = legacy_style_projection_rows_to_json_dict(
        projection,
        projection_name=projection_name,
    )
    output_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_legacy_style_projection_csv(
    projection: SolarProjectionResult,
    path: str | Path,
    *,
    projection_name: str,
) -> None:
    """Write controlled legacy-style projection rows to deterministic CSV."""

    _legacy_projection_layout(projection_name)
    global_min = min((float(row.solar_chi2) for row in projection.rows), default=0.0)
    output_path = Path(path)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEGACY_PROJECTION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in projection.rows:
            writer.writerow(_legacy_projection_csv_row(row, global_min=global_min))


def _point_to_json_dict(point) -> dict[str, Any]:
    return {
        "i_deltam": int(point.index[0]),
        "i_tg": int(point.index[1]),
        "deltam": float(point.deltam),
        "tg": float(point.tg),
        "s2_13": float(point.s2_13),
        "ff": float(point.ff),
        "rbe7": None if point.rbe7 is None else float(point.rbe7),
        "total_solar_chi2": float(point.total_solar_chi2),
        "solar_chi_square": dict(point.solar_chi_square),
        "detector_outputs": dict(point.detector_outputs),
        "chi2_terms": {name: _optional_float(point.chi2_terms.get(name)) for name in KNOWN_CHI2_TERMS},
        "block_status": {name: point.block_status[name] for name in sorted(point.block_status)},
        "sno_minimization": dict(point.sno_minimization),
        "b8_minimization": dict(point.b8_minimization),
    }


def _solar_analysis_metadata(scan_result: SolarScanResult) -> dict[str, Any]:
    return {
        "kind": "solar_only_analysis_rows",
        "schema_version": 1,
        "fortran_reference_outputs": {
            "chi2all_tmp": "s2_13,tg,deltam,chi2min,ffmin",
            "chi2exp_tmp": "s2_13,tg,deltam,chi2skmin,chi2snomin,chi2brxmin,chi2lemin",
            "projection_tmp_files": [
                "chi2tgdm.tmp",
                "chi2t12t13.tmp",
                "chi2dmt13.tmp",
            ],
        },
        "solar_only": True,
        "b8_minimization_enabled": bool(scan_result.minimize_b8),
        "b8_minimization_method": _scan_b8_minimization_method(scan_result),
        "sno_minimization_enabled": bool(scan_result.use_python_sno_minimization),
        "sno_minimization_method": _scan_sno_minimization_method(scan_result),
        "sno_minimization_role": _scan_sno_minimization_role(scan_result),
        "sno_minimization_accepted_python_replacement": _scan_sno_minimization_replacement(scan_result),
        "production_global_fit_enabled": False,
        "detector_global_aggregation_enabled": False,
    }


def _solar_analysis_row(point) -> dict[str, Any]:
    terms = _component_term_map(point)
    return {
        "s2_13": float(point.s2_13),
        "tg": float(point.tg),
        "deltam": float(point.deltam),
        "solar_chi2": float(point.solar_chi_square["total"]),
        "ff_initial": _b8_initial_ff(point),
        "ff_min": _b8_ff_min(point),
        "b8_minimized": bool(point.b8_minimization.get("enabled")),
        "components": {
            name: {
                "value": terms[name]["value"],
                "status": terms[name]["status"],
                "source_status": terms[name]["source_status"],
                "minimized_by_b8": terms[name]["minimized_by_b8"],
            }
            for name in KNOWN_CHI2_TERMS
        },
        "detector_outputs": dict(point.detector_outputs),
        "caveats": {
            "solar_only": True,
            "production_global_fit_enabled": False,
            "detector_global_aggregation_enabled": False,
        },
    }


def _solar_analysis_csv_row(point) -> dict[str, str]:
    row = {
        "s2_13": _format_float(point.s2_13),
        "tg": _format_float(point.tg),
        "deltam": _format_float(point.deltam),
        "solar_chi2": _format_float(point.solar_chi_square["total"]),
        "ff_initial": _format_float(_b8_initial_ff(point)),
        "ff_min": _format_float(_b8_ff_min(point)),
        "b8_minimized": str(bool(point.b8_minimization.get("enabled"))),
        "production_global_fit_enabled": "False",
    }
    terms = _component_term_map(point)
    for name in KNOWN_CHI2_TERMS:
        row[f"chi2_{name}"] = _optional_csv_float(terms[name]["value"])
        row[f"status_{name}"] = terms[name]["status"]
    return row


def _solar_projection_csv_row(row) -> dict[str, str]:
    keep_axes = tuple(row.coordinates)
    first_axis = keep_axes[0]
    second_axis = keep_axes[1] if len(keep_axes) > 1 else ""
    return {
        "axis_1": first_axis,
        "axis_1_value": _format_float(row.coordinates[first_axis]),
        "axis_2": second_axis,
        "axis_2_value": "" if not second_axis else _format_float(row.coordinates[second_axis]),
        "solar_chi2": _format_float(row.solar_chi2),
        "minimized_axes": ";".join(row.minimized_axes),
        "minimized_coordinates": ";".join(
            f"{axis}={_format_float(row.minimized_coordinates[axis])}"
            for axis in row.minimized_axes
        ),
        "source_s2_13": _format_float(row.source_point.s2_13),
        "source_tg": _format_float(row.source_point.tg),
        "source_deltam": _format_float(row.source_point.deltam),
        "source_ff": _format_float(row.source_point.ff),
        "b8_minimized": str(bool(row.source_point.b8_minimization.get("enabled"))),
        "production_global_fit_enabled": "False",
    }


def _legacy_metadata() -> dict[str, Any]:
    return {
        "kind": "controlled_legacy_style_solar_only_layout",
        "schema_version": 1,
        "solar_only": True,
        "production_global_fit_enabled": False,
        "detector_global_aggregation_enabled": False,
        "missing_value_policy": {
            "json": None,
            "csv": "empty field",
            "reason_fields": "JSON rows preserve missing component values as null",
        },
    }


def _legacy_chi2all_row(point) -> dict[str, Any]:
    chi2min = float(point.solar_chi_square["total"])
    ffmin = _b8_ff_min(point)
    return {
        "s2_13": float(point.s2_13),
        "tg": float(point.tg),
        "deltam": float(point.deltam),
        "solar_chi2": chi2min,
        "ff_min": ffmin,
        "chi2min": chi2min,
        "ffmin": ffmin,
        "status": {
            "solar_only": True,
            "production_global_fit_enabled": False,
        },
        "b8_minimization": dict(point.b8_minimization),
    }


def _legacy_chi2exp_row(point) -> dict[str, Any]:
    terms = _component_term_map(point)
    chi2skmin = _superk_component_sum(terms)
    chi2snomin = terms["sno"]["value"]
    chi2brxmin = terms["borexino_high_energy"]["value"]
    chi2lemin = terms["low_energy"]["value"]
    return {
        "s2_13": float(point.s2_13),
        "tg": float(point.tg),
        "deltam": float(point.deltam),
        "chi2_superk": chi2skmin,
        "chi2_sno": chi2snomin,
        "chi2_borexino_high_energy": chi2brxmin,
        "chi2_low_energy": chi2lemin,
        "chi2skmin": chi2skmin,
        "chi2snomin": chi2snomin,
        "chi2brxmin": chi2brxmin,
        "chi2lemin": chi2lemin,
        "component_status": {name: terms[name]["status"] for name in KNOWN_CHI2_TERMS},
        "status": {
            "solar_only": True,
            "production_global_fit_enabled": False,
        },
    }


def _legacy_chi2all_csv_row(point) -> dict[str, str]:
    return {
        "s2_13": _format_float(point.s2_13),
        "tg": _format_float(point.tg),
        "deltam": _format_float(point.deltam),
        "solar_chi2": _format_float(point.solar_chi_square["total"]),
        "ff_min": _format_float(_b8_ff_min(point)),
    }


def _legacy_chi2exp_csv_row(point) -> dict[str, str]:
    terms = _component_term_map(point)
    return {
        "s2_13": _format_float(point.s2_13),
        "tg": _format_float(point.tg),
        "deltam": _format_float(point.deltam),
        "chi2_superk": _optional_csv_float(_superk_component_sum(terms)),
        "chi2_sno": _optional_csv_float(terms["sno"]["value"]),
        "chi2_borexino_high_energy": _optional_csv_float(terms["borexino_high_energy"]["value"]),
        "chi2_low_energy": _optional_csv_float(terms["low_energy"]["value"]),
    }


def _legacy_projection_row(row, *, global_min: float) -> dict[str, Any]:
    keep_axes = tuple(row.coordinates)
    branch1_minimum = float(row.solar_chi2)
    solar_global_minimum = float(global_min)
    return {
        "axis_1_value": float(row.coordinates[keep_axes[0]]),
        "axis_2_value": float(row.coordinates[keep_axes[1]]),
        "branch1_solar_chi2": branch1_minimum,
        "solar_global_minimum": solar_global_minimum,
        "delta_chi2_solar": branch1_minimum - solar_global_minimum,
        "source_point": {
            "s2_13": float(row.source_point.s2_13),
            "tg": float(row.source_point.tg),
            "deltam": float(row.source_point.deltam),
            "ff": float(row.source_point.ff),
            "b8_minimization": dict(row.source_point.b8_minimization),
        },
        "minimized_coordinates": dict(row.minimized_coordinates),
        "status": {
            "solar_only": True,
            "production_global_fit_enabled": False,
        },
    }


def _legacy_projection_csv_row(row, *, global_min: float) -> dict[str, str]:
    keep_axes = tuple(row.coordinates)
    return {
        "axis_1_value": _format_float(row.coordinates[keep_axes[0]]),
        "axis_2_value": _format_float(row.coordinates[keep_axes[1]]),
        "delta_chi2_solar": _format_float(float(row.solar_chi2) - float(global_min)),
    }


def _legacy_projection_layout(projection_name: str) -> LegacyStyleLayout:
    try:
        return LEGACY_PROJECTION_LAYOUTS[projection_name]
    except KeyError as exc:
        valid = ", ".join(sorted(LEGACY_PROJECTION_LAYOUTS))
        raise ValueError(f"unknown legacy projection name {projection_name!r}; expected one of: {valid}") from exc


def _superk_component_sum(terms: dict[str, dict[str, Any]]) -> float | None:
    values = [
        terms[name]["value"]
        for name in ("superk_i", "superk_iii", "superk_iv")
        if terms[name]["status"] == "active" and terms[name]["value"] is not None
    ]
    if not values:
        return None
    return float(sum(float(value) for value in values))


def _component_term_map(point) -> dict[str, dict[str, Any]]:
    return {
        term["name"]: term
        for term in point.solar_chi_square["terms"]
    }


def _b8_initial_ff(point) -> float:
    if point.b8_minimization.get("enabled"):
        return float(point.b8_minimization["initial_ff"])
    return float(point.ff)


def _b8_ff_min(point) -> float:
    if point.b8_minimization.get("enabled"):
        return float(point.b8_minimization["ff_min"])
    return float(point.ff)


def _point_to_csv_row(point) -> dict[str, str]:
    row = {
        "i_deltam": str(int(point.index[0])),
        "i_tg": str(int(point.index[1])),
        "deltam": _format_float(point.deltam),
        "tg": _format_float(point.tg),
        "s2_13": _format_float(point.s2_13),
        "ff": _format_float(point.ff),
        "b8_initial_ff": _optional_csv_float(point.b8_minimization.get("initial_ff")),
        "b8_ff_min": _optional_csv_float(point.b8_minimization.get("ff_min")),
        "b8_chi2_min": _optional_csv_float(point.b8_minimization.get("chi2_min")),
        "b8_n_evaluations": (
            ""
            if not point.b8_minimization.get("enabled")
            else str(int(point.b8_minimization["n_evaluations"]))
        ),
        "rbe7": "" if point.rbe7 is None else _format_float(point.rbe7),
        "total_solar_chi2": _format_float(point.total_solar_chi2),
    }
    for name in KNOWN_CHI2_TERMS:
        row[f"chi2_{name}"] = "" if name not in point.chi2_terms else _format_float(point.chi2_terms[name])
    return row


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


def _format_float(value: float) -> str:
    return f"{float(value):.17g}"


def _optional_csv_float(value: float | None) -> str:
    return "" if value is None else _format_float(value)


def _scan_sno_minimization_method(scan_result: SolarScanResult) -> str | None:
    if not scan_result.use_python_sno_minimization:
        return None
    for point in scan_result.points:
        method = point.sno_minimization.get("method")
        if method is not None:
            return str(method)
    return None


def _scan_sno_minimization_role(scan_result: SolarScanResult) -> str | None:
    if not scan_result.use_python_sno_minimization:
        return None
    for point in scan_result.points:
        role = point.sno_minimization.get("replacement_role")
        if role is not None:
            return str(role)
    return None


def _scan_sno_minimization_replacement(scan_result: SolarScanResult) -> bool:
    if not scan_result.use_python_sno_minimization:
        return False
    return any(
        bool(point.sno_minimization.get("accepted_python_replacement"))
        for point in scan_result.points
    )


def _scan_b8_minimization_method(scan_result: SolarScanResult) -> str | None:
    if not scan_result.minimize_b8:
        return None
    for point in scan_result.points:
        method = point.b8_minimization.get("method")
        if method is not None:
            return str(method)
    return None


def _scan_notes(scan_result: SolarScanResult) -> list[str]:
    if not scan_result.points:
        return list(SCAN_NOTES)
    return list(scan_result.points[0].notes)
