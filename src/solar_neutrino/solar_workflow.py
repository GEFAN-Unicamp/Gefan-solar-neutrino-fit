"""Solar workflow assembly.

This module coordinates the Python scan pieces in the same broad order as the
original Fortran driver:

1. evaluate the explicit `(s2_13, tg, deltam)` grid;
2. track the current solar-only minimum;
3. assemble projection surfaces from evaluated points;
4. assemble solar output payloads.

It records deterministic workflow metadata and output rows.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .b8_minimization import (
    DEFAULT_MAX_STEPS as DEFAULT_B8_MAX_STEPS,
    DEFAULT_STEP as DEFAULT_B8_STEP,
)
from .scan import SolarScanPoint
from .scan_output import (
    LEGACY_CHI2ALL_COLUMNS,
    LEGACY_CHI2EXP_COLUMNS,
    LEGACY_MISSING_CSV,
    LEGACY_PROJECTION_COLUMNS,
    legacy_style_analysis_rows_to_json_dict,
    legacy_style_projection_rows_to_json_dict,
    solar_analysis_rows_to_json_dict,
    solar_projection_to_json_dict,
)
from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig
from .progress import ProgressCallback
from .solar_projection import (
    SolarProjectionResult,
    project_deltam_s2_13,
    project_tg_deltam,
    project_tg_s2_13,
)
from .solar_scan3d import SolarScan3DResult, scan_solar_grid3d


WORKFLOW_PROJECTION_ORDER = ("chi2tgdm", "chi2t12t13", "chi2dmt13")
WORKFLOW_ARTIFACT_ORDER = (
    "manifest",
    "session",
    "scan_summary",
    "minima",
    "projection_summaries",
    "analysis_rows",
    "projections",
    "legacy_style_analysis_rows",
    "legacy_style_projections",
)


@dataclass(frozen=True)
class SolarWorkflowSession:
    """Deterministic workflow execution settings."""

    axis_order: tuple[str, str, str]
    minimize_b8: bool
    propagate_b8_initial_ff: bool
    use_python_sno_minimization: bool
    projection_order: tuple[str, str, str]
    caveats: dict[str, bool | str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "axis_order": list(self.axis_order),
            "minimize_b8": self.minimize_b8,
            "propagate_b8_initial_ff": self.propagate_b8_initial_ff,
            "use_python_sno_minimization": self.use_python_sno_minimization,
            "projection_order": list(self.projection_order),
            "caveats": dict(self.caveats),
        }


@dataclass(frozen=True)
class SolarWorkflowMinima:
    """Solar-only aggregate minimum bookkeeping."""

    solar_chi2: float
    coordinates: dict[str, float]
    point_index: tuple[int, ...]
    ff: float
    b8_minimization: dict[str, Any]
    tie_break_policy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "solar_chi2": self.solar_chi2,
            "coordinates": dict(self.coordinates),
            "point_index": list(self.point_index),
            "ff": self.ff,
            "b8_minimization": dict(self.b8_minimization),
            "tie_break_policy": self.tie_break_policy,
        }


@dataclass(frozen=True)
class SolarWorkflowProjections:
    """Projection surfaces assembled from a completed solar-only scan."""

    chi2tgdm: SolarProjectionResult
    chi2t12t13: SolarProjectionResult
    chi2dmt13: SolarProjectionResult

    def as_dict(self) -> dict[str, Any]:
        return {
            "chi2tgdm": self.chi2tgdm.as_dict(),
            "chi2t12t13": self.chi2t12t13.as_dict(),
            "chi2dmt13": self.chi2dmt13.as_dict(),
        }


@dataclass(frozen=True)
class SolarWorkflowOutputs:
    """Deterministic output payloads assembled from workflow state."""

    analysis_rows: dict[str, Any]
    projections: dict[str, dict[str, Any]]
    legacy_style_analysis_rows: dict[str, Any]
    legacy_style_projections: dict[str, dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "analysis_rows": self.analysis_rows,
            "projections": self.projections,
            "legacy_style_analysis_rows": self.legacy_style_analysis_rows,
            "legacy_style_projections": self.legacy_style_projections,
        }


@dataclass(frozen=True)
class SolarWorkflowResult:
    """Completed controlled solar-only workflow bundle."""

    session: SolarWorkflowSession
    scan: SolarScan3DResult
    minima: SolarWorkflowMinima
    projections: SolarWorkflowProjections
    outputs: SolarWorkflowOutputs

    def as_dict(self) -> dict[str, Any]:
        return {
            "session": self.session.as_dict(),
            "scan": self.scan.as_dict(),
            "minima": self.minima.as_dict(),
            "projections": self.projections.as_dict(),
            "outputs": self.outputs.as_dict(),
        }


@dataclass(frozen=True)
class WorkflowArtifactMetadata:
    """Top-level provenance and caveat metadata for workflow exports."""

    kind: str
    schema_version: int
    execution_mode: str
    artifact_order: tuple[str, ...]
    caveats: dict[str, bool | str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "execution_mode": self.execution_mode,
            "artifact_order": list(self.artifact_order),
            "caveats": dict(self.caveats),
        }


@dataclass(frozen=True)
class SolarWorkflowManifest:
    """Deterministic manifest for the payloads contained in a snapshot."""

    projection_order: tuple[str, ...]
    legacy_projection_order: tuple[str, ...]
    analysis_layouts: tuple[str, ...]
    scan_point_count: int
    projection_row_counts: dict[str, int]
    legacy_row_counts: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "projection_order": list(self.projection_order),
            "legacy_projection_order": list(self.legacy_projection_order),
            "analysis_layouts": list(self.analysis_layouts),
            "scan_point_count": self.scan_point_count,
            "projection_row_counts": dict(self.projection_row_counts),
            "legacy_row_counts": dict(self.legacy_row_counts),
        }


@dataclass(frozen=True)
class SolarWorkflowSnapshot:
    """Reproducible JSON-ready workflow snapshot."""

    metadata: WorkflowArtifactMetadata
    manifest: SolarWorkflowManifest
    workflow: SolarWorkflowResult

    def as_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.as_dict(),
            "manifest": self.manifest.as_dict(),
            "session": self.workflow.session.as_dict(),
            "scan_summary": _scan_summary(self.workflow.scan),
            "minima": self.workflow.minima.as_dict(),
            "projection_summaries": _projection_summaries(self.workflow.projections),
            "analysis_rows": self.workflow.outputs.analysis_rows,
            "projections": self.workflow.outputs.projections,
            "legacy_style_analysis_rows": self.workflow.outputs.legacy_style_analysis_rows,
            "legacy_style_projections": self.workflow.outputs.legacy_style_projections,
        }


@dataclass(frozen=True)
class SolarWorkflowArtifactBundle:
    """JSON and CSV-ready workflow export bundle."""

    snapshot: SolarWorkflowSnapshot
    csv_rows: dict[str, list[dict[str, str]]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.as_dict(),
            "csv_rows": self.csv_rows,
        }


def run_solar_only_workflow(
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
) -> SolarWorkflowResult:
    """Run the controlled solar-only scan/projection/output workflow."""

    scan = scan_solar_grid3d(
        s2_13_values=s2_13_values,
        tg_values=tg_values,
        deltam_values=deltam_values,
        ff=ff,
        rbe7=rbe7,
        sno_parameters=sno_parameters,
        use_python_sno_minimization=use_python_sno_minimization,
        minimize_b8=minimize_b8,
        propagate_b8_initial_ff=propagate_b8_initial_ff,
        b8_step_size=b8_step_size,
        b8_max_steps=b8_max_steps,
        config=config,
        dm_over_4e_grid=dm_over_4e_grid,
        progress_callback=progress_callback,
    )
    return assemble_solar_only_workflow(scan)


def assemble_solar_only_workflow(scan: SolarScan3DResult) -> SolarWorkflowResult:
    """Assemble workflow minima, projections, and output payloads from a scan."""

    session = _session_from_scan(scan)
    minima = _workflow_minima(scan.points)
    projections = _workflow_projections(scan.points)
    outputs = _workflow_outputs(scan, projections)
    return SolarWorkflowResult(
        session=session,
        scan=scan,
        minima=minima,
        projections=projections,
        outputs=outputs,
    )


def build_workflow_snapshot(workflow: SolarWorkflowResult) -> SolarWorkflowSnapshot:
    """Build a deterministic structured snapshot for a workflow result."""

    return SolarWorkflowSnapshot(
        metadata=WorkflowArtifactMetadata(
            kind="controlled_solar_only_workflow_snapshot",
            schema_version=1,
            execution_mode="solar_only_non_production",
            artifact_order=WORKFLOW_ARTIFACT_ORDER,
            caveats=dict(workflow.session.caveats),
        ),
        manifest=_workflow_manifest(workflow),
        workflow=workflow,
    )


def workflow_snapshot_to_json_dict(workflow: SolarWorkflowResult) -> dict[str, Any]:
    """Return a deterministic JSON-ready workflow snapshot dictionary."""

    return build_workflow_snapshot(workflow).as_dict()


def workflow_snapshot_to_json(workflow: SolarWorkflowResult) -> str:
    """Serialize a workflow snapshot to deterministic JSON text."""

    return json.dumps(
        workflow_snapshot_to_json_dict(workflow),
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"


def export_workflow_snapshot(workflow: SolarWorkflowResult, path: str | Path) -> None:
    """Write a deterministic workflow snapshot JSON file."""

    Path(path).write_text(workflow_snapshot_to_json(workflow), encoding="utf-8")


def workflow_snapshot_to_csv_rows(workflow: SolarWorkflowResult) -> dict[str, list[dict[str, str]]]:
    """Return deterministic CSV-ready rows for workflow legacy-style outputs."""

    legacy_analysis = workflow.outputs.legacy_style_analysis_rows["rows"]
    legacy_projections = workflow.outputs.legacy_style_projections
    return {
        "chi2all": [
            _legacy_chi2all_snapshot_csv_row(row)
            for row in legacy_analysis["chi2all"]
        ],
        "chi2exp": [
            _legacy_chi2exp_snapshot_csv_row(row)
            for row in legacy_analysis["chi2exp"]
        ],
        **{
            name: [
                _legacy_projection_snapshot_csv_row(row)
                for row in legacy_projections[name]["rows"]
            ]
            for name in WORKFLOW_PROJECTION_ORDER
        },
    }


def build_workflow_artifact_bundle(workflow: SolarWorkflowResult) -> SolarWorkflowArtifactBundle:
    """Build JSON and CSV-ready workflow export payloads."""

    return SolarWorkflowArtifactBundle(
        snapshot=build_workflow_snapshot(workflow),
        csv_rows=workflow_snapshot_to_csv_rows(workflow),
    )


def _session_from_scan(scan: SolarScan3DResult) -> SolarWorkflowSession:
    return SolarWorkflowSession(
        axis_order=("s2_13", "tg", "deltam"),
        minimize_b8=bool(scan.minimize_b8),
        propagate_b8_initial_ff=bool(scan.propagate_b8_initial_ff),
        use_python_sno_minimization=bool(scan.use_python_sno_minimization),
        projection_order=WORKFLOW_PROJECTION_ORDER,
        caveats={
            "solar_only": True,
            "production_global_fit_enabled": False,
            "detector_global_aggregation_enabled": False,
            "sno_python_minimization_accepted_python_replacement": bool(scan.use_python_sno_minimization),
            "fortran_loop_order": "s2_13 -> tg -> deltam",
            "b8_initial_ff_propagation_enabled": bool(scan.propagate_b8_initial_ff),
        },
    )


def _workflow_minima(points: tuple[SolarScanPoint, ...]) -> SolarWorkflowMinima:
    if not points:
        raise ValueError("workflow requires at least one scan point")
    best = min(points, key=_minimum_sort_key)
    return SolarWorkflowMinima(
        solar_chi2=float(best.solar_chi_square["total"]),
        coordinates={
            "s2_13": float(best.s2_13),
            "tg": float(best.tg),
            "deltam": float(best.deltam),
        },
        point_index=tuple(int(index) for index in best.index),
        ff=float(best.ff),
        b8_minimization=dict(best.b8_minimization),
        tie_break_policy="minimum solar_chi2, then lexicographic (s2_13,tg,deltam)",
    )


def _workflow_projections(points: tuple[SolarScanPoint, ...]) -> SolarWorkflowProjections:
    return SolarWorkflowProjections(
        chi2tgdm=project_tg_deltam(points),
        chi2t12t13=project_tg_s2_13(points),
        chi2dmt13=project_deltam_s2_13(points),
    )


def _workflow_outputs(
    scan: SolarScan3DResult,
    projections: SolarWorkflowProjections,
) -> SolarWorkflowOutputs:
    projection_map = {
        "chi2tgdm": projections.chi2tgdm,
        "chi2t12t13": projections.chi2t12t13,
        "chi2dmt13": projections.chi2dmt13,
    }
    return SolarWorkflowOutputs(
        analysis_rows=solar_analysis_rows_to_json_dict(scan),
        projections={
            name: solar_projection_to_json_dict(projection_map[name])
            for name in WORKFLOW_PROJECTION_ORDER
        },
        legacy_style_analysis_rows=legacy_style_analysis_rows_to_json_dict(scan),
        legacy_style_projections={
            name: legacy_style_projection_rows_to_json_dict(
                projection_map[name],
                projection_name=name,
            )
            for name in WORKFLOW_PROJECTION_ORDER
        },
    )


def _minimum_sort_key(point: SolarScanPoint) -> tuple[float, float, float, float]:
    value = float(point.solar_chi_square["total"])
    if not np.isfinite(value):
        raise ValueError("workflow point has non-finite solar chi-square")
    return (value, float(point.s2_13), float(point.tg), float(point.deltam))


def _workflow_manifest(workflow: SolarWorkflowResult) -> SolarWorkflowManifest:
    return SolarWorkflowManifest(
        projection_order=WORKFLOW_PROJECTION_ORDER,
        legacy_projection_order=WORKFLOW_PROJECTION_ORDER,
        analysis_layouts=("analysis_rows", "legacy_style_analysis_rows"),
        scan_point_count=len(workflow.scan.points),
        projection_row_counts={
            name: len(workflow.outputs.projections[name]["rows"])
            for name in WORKFLOW_PROJECTION_ORDER
        },
        legacy_row_counts={
            "chi2all": len(workflow.outputs.legacy_style_analysis_rows["rows"]["chi2all"]),
            "chi2exp": len(workflow.outputs.legacy_style_analysis_rows["rows"]["chi2exp"]),
            **{
                name: len(workflow.outputs.legacy_style_projections[name]["rows"])
                for name in WORKFLOW_PROJECTION_ORDER
            },
        },
    )


def _scan_summary(scan: SolarScan3DResult) -> dict[str, Any]:
    return {
        "grid": scan.grid.as_dict(),
        "point_count": len(scan.points),
        "point_order": [
            {
                "index": list(point.index),
                "s2_13": float(point.s2_13),
                "tg": float(point.tg),
                "deltam": float(point.deltam),
                "solar_chi2": float(point.solar_chi_square["total"]),
                "ff": float(point.ff),
                "b8_minimized": bool(point.b8_minimization.get("enabled")),
            }
            for point in scan.points
        ],
        "minimize_b8": bool(scan.minimize_b8),
        "use_python_sno_minimization": bool(scan.use_python_sno_minimization),
        "sno_python_minimization_accepted_python_replacement": bool(scan.use_python_sno_minimization),
        "caveats": dict(scan.caveats),
    }


def _projection_summaries(projections: SolarWorkflowProjections) -> dict[str, Any]:
    projection_map = {
        "chi2tgdm": projections.chi2tgdm,
        "chi2t12t13": projections.chi2t12t13,
        "chi2dmt13": projections.chi2dmt13,
    }
    return {
        name: {
            "keep_axes": list(projection_map[name].keep_axes),
            "minimized_axes": list(projection_map[name].minimized_axes),
            "row_count": len(projection_map[name].rows),
            "minimum_solar_chi2": min(
                (float(row.solar_chi2) for row in projection_map[name].rows),
                default=None,
            ),
            "caveats": dict(projection_map[name].caveats),
        }
        for name in WORKFLOW_PROJECTION_ORDER
    }


def _legacy_chi2all_snapshot_csv_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "s2_13": _format_float(row["s2_13"]),
        "tg": _format_float(row["tg"]),
        "deltam": _format_float(row["deltam"]),
        "solar_chi2": _format_float(row["solar_chi2"]),
        "ff_min": _format_float(row["ff_min"]),
    }


def _legacy_chi2exp_snapshot_csv_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "s2_13": _format_float(row["s2_13"]),
        "tg": _format_float(row["tg"]),
        "deltam": _format_float(row["deltam"]),
        "chi2_superk": _optional_csv_float(row["chi2_superk"]),
        "chi2_sno": _optional_csv_float(row["chi2_sno"]),
        "chi2_borexino_high_energy": _optional_csv_float(row["chi2_borexino_high_energy"]),
        "chi2_low_energy": _optional_csv_float(row["chi2_low_energy"]),
    }


def _legacy_projection_snapshot_csv_row(row: dict[str, Any]) -> dict[str, str]:
    return {
        "axis_1_value": _format_float(row["axis_1_value"]),
        "axis_2_value": _format_float(row["axis_2_value"]),
        "delta_chi2_solar": _format_float(row["delta_chi2_solar"]),
    }


def _format_float(value: float) -> str:
    return f"{float(value):.17g}"


def _optional_csv_float(value: float | None) -> str:
    return LEGACY_MISSING_CSV if value is None else _format_float(value)
