"""Reproducible controlled solar workflow runs.

The runner in this module is a thin orchestration layer around existing
runtime-data validation, solar workflow execution, and workflow artifact
serialization.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .b8_minimization import (
    DEFAULT_MAX_STEPS as DEFAULT_B8_MAX_STEPS,
    DEFAULT_STEP as DEFAULT_B8_STEP,
)
from .progress import ProgressCallback
from .runtime_data import RuntimeDataStatus, runtime_data_summary, validate_runtime_data
from .scan_output import (
    LEGACY_CHI2ALL_COLUMNS,
    LEGACY_CHI2EXP_COLUMNS,
    LEGACY_PROJECTION_COLUMNS,
)
from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig
from .solar_workflow import (
    WORKFLOW_PROJECTION_ORDER,
    SolarWorkflowArtifactBundle,
    SolarWorkflowResult,
    build_workflow_artifact_bundle,
    run_solar_only_workflow,
    workflow_snapshot_to_json,
)


CONTROLLED_WORKFLOW_EXPORT_ORDER = (
    "metadata/runtime_data.json",
    "metadata/smoke_checks.json",
    "metadata/manifest.json",
    "metadata/workflow_snapshot.json",
    "metadata/projections/chi2tgdm.json",
    "metadata/projections/chi2t12t13.json",
    "metadata/projections/chi2dmt13.json",
    "results/chi2all.csv",
    "results/chi2exp.csv",
    "results/chi2tgdm.csv",
    "results/chi2t12t13.csv",
    "results/chi2dmt13.csv",
)
CONTROLLED_WORKFLOW_OUTPUT_KEY_ORDER = (
    "runtime_data",
    "smoke_checks",
    "manifest",
    "workflow_snapshot",
    "projection_chi2tgdm",
    "projection_chi2t12t13",
    "projection_chi2dmt13",
    "result_chi2all",
    "result_chi2exp",
    "result_chi2tgdm",
    "result_chi2t12t13",
    "result_chi2dmt13",
)


@dataclass(frozen=True)
class ControlledWorkflowRunConfig:
    """Explicit settings for one reproducible solar-only workflow run."""

    s2_13_values: tuple[float, ...]
    tg_values: tuple[float, ...]
    deltam_values: tuple[float, ...]
    ff: float
    rbe7: float | None = None
    sno_parameters: SNOFitParameters | np.ndarray | None = None
    use_python_sno_minimization: bool = False
    minimize_b8: bool = False
    propagate_b8_initial_ff: bool = False
    b8_step_size: float = DEFAULT_B8_STEP
    b8_max_steps: int = DEFAULT_B8_MAX_STEPS
    driver_config: SolarDriverConfig = SolarDriverConfig()
    dm_over_4e_grid: np.ndarray | None = None
    runtime_data_names: tuple[str, ...] = ("solar_density", "solar_production")
    include_regeneration_data: bool = False
    fail_on_missing_runtime_data: bool = True
    output_dir: Path | None = None
    progress_callback: ProgressCallback | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "s2_13_values": list(self.s2_13_values),
            "tg_values": list(self.tg_values),
            "deltam_values": list(self.deltam_values),
            "ff": self.ff,
            "rbe7": self.rbe7,
            "use_python_sno_minimization": self.use_python_sno_minimization,
            "minimize_b8": self.minimize_b8,
            "propagate_b8_initial_ff": self.propagate_b8_initial_ff,
            "b8_step_size": self.b8_step_size,
            "b8_max_steps": self.b8_max_steps,
            "runtime_data_names": list(self.runtime_data_names),
            "include_regeneration_data": self.include_regeneration_data,
            "fail_on_missing_runtime_data": self.fail_on_missing_runtime_data,
            "output_dir": None if self.output_dir is None else str(self.output_dir),
            "caveats": _runner_caveats(),
        }


@dataclass(frozen=True)
class WorkflowRunMetadata:
    """Run-level provenance metadata."""

    kind: str
    schema_version: int
    execution_mode: str
    export_order: tuple[str, ...]
    caveats: dict[str, bool | str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "execution_mode": self.execution_mode,
            "export_order": list(self.export_order),
            "caveats": dict(self.caveats),
        }


@dataclass(frozen=True)
class ControlledWorkflowRunResult:
    """Completed controlled workflow run and optional export paths."""

    config: ControlledWorkflowRunConfig
    metadata: WorkflowRunMetadata
    runtime_data: RuntimeDataStatus
    workflow: SolarWorkflowResult
    artifacts: SolarWorkflowArtifactBundle
    smoke_checks: dict[str, bool | str | int]
    output_paths: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.as_dict(),
            "metadata": self.metadata.as_dict(),
            "runtime_data": _runtime_data_export(self.runtime_data),
            "workflow_minima": self.workflow.minima.as_dict(),
            "artifact_manifest": self.artifacts.snapshot.manifest.as_dict(),
            "smoke_checks": dict(self.smoke_checks),
            "output_paths": dict(self.output_paths),
        }


def build_smoke_workflow_config(
    *,
    output_dir: str | Path | None = None,
    minimize_b8: bool = False,
    propagate_b8_initial_ff: bool = False,
) -> ControlledWorkflowRunConfig:
    """Return a small deterministic release-style smoke workflow config."""

    return ControlledWorkflowRunConfig(
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        ff=1.0,
        rbe7=None,
        minimize_b8=minimize_b8,
        propagate_b8_initial_ff=propagate_b8_initial_ff,
        b8_max_steps=2,
        driver_config=SolarDriverConfig(
            include_low_energy=bool(minimize_b8),
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=False,
        ),
        dm_over_4e_grid=10.0 ** np.linspace(-13.0, -9.0, 41),
        runtime_data_names=("solar_density", "solar_production"),
        include_regeneration_data=False,
        output_dir=None if output_dir is None else Path(output_dir),
    )


def run_controlled_solar_workflow(
    config: ControlledWorkflowRunConfig,
) -> ControlledWorkflowRunResult:
    """Validate runtime data, run workflow, build artifacts, and optionally export."""

    _validate_run_config(config)
    runtime_status = validate_runtime_data(
        config.runtime_data_names,
        include_regeneration=config.include_regeneration_data,
    )
    if config.fail_on_missing_runtime_data and not runtime_status.ok:
        missing = ", ".join(file.relative_path for file in runtime_status.missing_required)
        raise FileNotFoundError(f"controlled workflow runtime data missing: {missing}")

    workflow = run_solar_only_workflow(
        s2_13_values=config.s2_13_values,
        tg_values=config.tg_values,
        deltam_values=config.deltam_values,
        ff=config.ff,
        rbe7=config.rbe7,
        sno_parameters=config.sno_parameters,
        use_python_sno_minimization=config.use_python_sno_minimization,
        minimize_b8=config.minimize_b8,
        propagate_b8_initial_ff=config.propagate_b8_initial_ff,
        b8_step_size=config.b8_step_size,
        b8_max_steps=config.b8_max_steps,
        config=config.driver_config,
        dm_over_4e_grid=config.dm_over_4e_grid,
        progress_callback=config.progress_callback,
    )
    artifacts = build_workflow_artifact_bundle(workflow)
    smoke_checks = validate_workflow_artifact_roundtrip(artifacts)
    metadata = WorkflowRunMetadata(
        kind="controlled_solar_only_workflow_run",
        schema_version=1,
        execution_mode="solar_only_non_production",
        export_order=CONTROLLED_WORKFLOW_EXPORT_ORDER,
        caveats=_runner_caveats(),
    )
    output_paths: dict[str, str] = {}
    if config.output_dir is not None:
        output_paths = export_controlled_workflow_run(
            output_dir=config.output_dir,
            metadata=metadata,
            runtime_data=runtime_status,
            artifacts=artifacts,
            smoke_checks=smoke_checks,
        )

    return ControlledWorkflowRunResult(
        config=config,
        metadata=metadata,
        runtime_data=runtime_status,
        workflow=workflow,
        artifacts=artifacts,
        smoke_checks=smoke_checks,
        output_paths=output_paths,
    )


def export_controlled_workflow_run(
    *,
    output_dir: str | Path,
    metadata: WorkflowRunMetadata,
    runtime_data: RuntimeDataStatus,
    artifacts: SolarWorkflowArtifactBundle,
    smoke_checks: dict[str, bool | str | int],
) -> dict[str, str]:
    """Write a transparent deterministic workflow export directory."""

    root = Path(output_dir)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    (root / "metadata/projections").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}
    _write_json(root / "metadata/manifest.json", _export_manifest(metadata, artifacts))
    paths["manifest"] = str(root / "metadata/manifest.json")
    (root / "metadata/workflow_snapshot.json").write_text(
        workflow_snapshot_to_json(artifacts.snapshot.workflow),
        encoding="utf-8",
    )
    paths["workflow_snapshot"] = str(root / "metadata/workflow_snapshot.json")
    _write_json(root / "metadata/runtime_data.json", _runtime_data_export(runtime_data))
    paths["runtime_data"] = str(root / "metadata/runtime_data.json")
    _write_json(root / "metadata/smoke_checks.json", smoke_checks)
    paths["smoke_checks"] = str(root / "metadata/smoke_checks.json")

    _write_csv(root / "results/chi2all.csv", LEGACY_CHI2ALL_COLUMNS, artifacts.csv_rows["chi2all"])
    _write_csv(root / "results/chi2exp.csv", LEGACY_CHI2EXP_COLUMNS, artifacts.csv_rows["chi2exp"])
    paths["result_chi2all"] = str(root / "results/chi2all.csv")
    paths["result_chi2exp"] = str(root / "results/chi2exp.csv")
    for name in WORKFLOW_PROJECTION_ORDER:
        _write_csv(root / f"results/{name}.csv", LEGACY_PROJECTION_COLUMNS, artifacts.csv_rows[name])
        _write_json(
            root / f"metadata/projections/{name}.json",
            artifacts.snapshot.workflow.outputs.projections[name],
        )
        paths[f"result_{name}"] = str(root / f"results/{name}.csv")
        paths[f"projection_{name}"] = str(root / f"metadata/projections/{name}.json")
    return {key: paths[key] for key in CONTROLLED_WORKFLOW_OUTPUT_KEY_ORDER}


def validate_workflow_artifact_roundtrip(
    artifacts: SolarWorkflowArtifactBundle,
) -> dict[str, bool | str | int]:
    """Perform deterministic smoke checks on a workflow artifact bundle."""

    snapshot_dict = artifacts.snapshot.as_dict()
    snapshot_json = json.dumps(snapshot_dict, sort_keys=True, indent=2, allow_nan=False) + "\n"
    parsed = json.loads(snapshot_json)
    csv_rows = artifacts.csv_rows
    return {
        "snapshot_json_roundtrip": parsed == snapshot_dict,
        "projection_order_stable": list(snapshot_dict["manifest"]["projection_order"]) == list(WORKFLOW_PROJECTION_ORDER),
        "csv_tables_present": tuple(csv_rows) == ("chi2all", "chi2exp", *WORKFLOW_PROJECTION_ORDER),
        "minima_present": "solar_chi2" in snapshot_dict["minima"],
        "b8_metadata_present": "b8_minimization" in snapshot_dict["minima"],
        "production_global_fit_disabled": snapshot_dict["metadata"]["caveats"]["production_global_fit_enabled"] is False,
        "scan_point_count": int(snapshot_dict["manifest"]["scan_point_count"]),
    }


def _export_manifest(
    metadata: WorkflowRunMetadata,
    artifacts: SolarWorkflowArtifactBundle,
) -> dict[str, Any]:
    return {
        "metadata": metadata.as_dict(),
        "workflow_manifest": artifacts.snapshot.manifest.as_dict(),
        "files": list(CONTROLLED_WORKFLOW_EXPORT_ORDER),
    }


def _runtime_data_export(status: RuntimeDataStatus) -> dict[str, Any]:
    return {
        "data_root": str(status.data_root),
        "env_var": status.env_var,
        "ok": status.ok,
        "missing_required": [file.relative_path for file in status.missing_required],
        "files": [
            {
                "name": file.name,
                "relative_path": file.relative_path,
                "absolute_path": str(file.absolute_path),
                "exists": file.exists,
                "expected_rows": file.expected_rows,
                "expected_cols": file.expected_cols,
                "required": file.required,
                "notes": file.notes,
            }
            for file in status.files
        ],
    }


def _validate_run_config(config: ControlledWorkflowRunConfig) -> None:
    if config.output_dir is not None and Path(config.output_dir).exists() and not Path(config.output_dir).is_dir():
        raise ValueError("controlled workflow output_dir must be a directory path")
    if not config.runtime_data_names:
        raise ValueError("controlled workflow requires at least one runtime data table name")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _runner_caveats() -> dict[str, bool | str]:
    return {
        "solar_only": True,
        "detector_global_aggregation_enabled": False,
        "total_global_chi_square_enabled": False,
        "production_global_fit_enabled": False,
        "fortran_runtime_executed": False,
    }
