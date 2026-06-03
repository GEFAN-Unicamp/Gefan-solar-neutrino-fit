"""User-facing solar fit workflow runner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .progress import make_progress_printer
from .solar_driver import SolarDriverConfig
from .workflow_runner import ControlledWorkflowRunConfig, ControlledWorkflowRunResult, run_controlled_solar_workflow


FIT_COMPONENT_PRESETS = ("low_energy", "sno", "borexino", "superk", "solar_basic", "all_solar")
ATOMIC_FIT_COMPONENTS = ("low_energy", "sno", "borexino", "superk")
_COMBINED_COMPONENT_PRESETS = ("solar_basic", "all_solar")


@dataclass(frozen=True)
class ComponentSelection:
    """Resolved fit component selection."""

    name: str
    atoms: tuple[str, ...]


@dataclass(frozen=True)
class SolarFitRunResult:
    """Completed public solar fit run."""

    components: str
    output_dir: Path
    workflow_run: ControlledWorkflowRunResult
    summary: dict[str, Any]

    @property
    def output_paths(self) -> dict[str, str]:
        return self.workflow_run.output_paths

    def as_dict(self) -> dict[str, Any]:
        return {
            "components": self.components,
            "output_dir": str(self.output_dir),
            "summary": dict(self.summary),
            "output_paths": dict(self.output_paths),
        }


def run_solar_fit(
    *,
    components: str | Sequence[str],
    s2_13_values: tuple[float, ...],
    tg_values: tuple[float, ...],
    deltam_values: tuple[float, ...],
    ff: float = 1.0,
    minimize_b8: bool = False,
    propagate_b8_initial_ff: bool = False,
    minimize_sno: bool = False,
    output_dir: str | Path | None = None,
    b8_max_steps: int = 1,
    progress: bool = False,
) -> SolarFitRunResult:
    """Run the public solar fit workflow and write standard outputs."""

    selection = resolve_component_selection(components)
    s2_axis = _validate_axis("s2_13_values", s2_13_values)
    tg_axis = _validate_axis("tg_values", tg_values)
    deltam_axis = _validate_axis("deltam_values", deltam_values)
    if not np.isfinite(ff):
        raise ValueError("ff must be finite")
    if int(b8_max_steps) < 1:
        raise ValueError("b8_max_steps must be at least 1")

    destination = _resolve_output_dir(output_dir=output_dir, components=selection.name)
    config = ControlledWorkflowRunConfig(
        s2_13_values=s2_axis,
        tg_values=tg_axis,
        deltam_values=deltam_axis,
        ff=float(ff),
        use_python_sno_minimization=bool(minimize_sno),
        minimize_b8=bool(minimize_b8),
        propagate_b8_initial_ff=bool(propagate_b8_initial_ff),
        b8_max_steps=int(b8_max_steps),
        driver_config=_component_config(selection),
        dm_over_4e_grid=_dm_over_4e_grid(selection),
        runtime_data_names=_runtime_data_names(selection),
        include_regeneration_data=True,
        output_dir=destination,
        progress_callback=make_progress_printer() if progress else None,
    )
    workflow_run = run_controlled_solar_workflow(config)
    summary = _summary_payload(
        components=selection.name,
        workflow_run=workflow_run,
        grid_shape=(len(s2_axis), len(tg_axis), len(deltam_axis)),
        minimize_b8=bool(minimize_b8),
        propagate_b8_initial_ff=bool(propagate_b8_initial_ff),
        minimize_sno=bool(minimize_sno),
    )
    return SolarFitRunResult(
        components=selection.name,
        output_dir=destination,
        workflow_run=workflow_run,
        summary=summary,
    )


def format_solar_fit_summary(result: SolarFitRunResult) -> str:
    """Return a human-readable solar fit summary."""

    best = result.workflow_run.workflow.scan.best_point()
    minima = result.workflow_run.workflow.minima
    summary = result.summary
    lines = [
        "Solar-neutrino fit workflow",
        "---------------------------",
        f"component preset  = {result.components}",
        f"grid shape        = {summary['grid_shape']}",
        f"scan points       = {summary['scan_point_count']}",
        f"B8 minimization   = {_enabled(summary['minimize_b8'])}",
        f"B8 propagation    = {_enabled(summary['propagate_b8_initial_ff'])}",
        f"SNO minimization  = {_enabled(summary['minimize_sno'])}",
    ]
    if _selection_includes_superk(result.components):
        lines.append("runtime note      = Super-K presets can be computationally expensive")
    lines.extend(
        [
            "",
            "Best-fit point:",
            f"  sin^2 theta13 = {minima.coordinates['s2_13']:.6g}",
            f"  tan^2 theta12 = {minima.coordinates['tg']:.6g}",
            f"  Delta m^2_21  = {minima.coordinates['deltam']:.6g} eV^2",
            f"  chi^2_solar   = {minima.solar_chi2:.6g}",
            f"  fB / ff       = {minima.ff:.6g}",
            "",
            "Component chi-square:",
        ]
    )
    if best.chi2_terms:
        for name, value in sorted(best.chi2_terms.items()):
            lines.append(f"  {_label(name):<20} = {value:.6g}")
    else:
        lines.append("  no active chi-square terms")
    lines.extend(
        [
            "",
            "Outputs:",
            f"  output directory = {result.output_dir}",
            "  main CSV files:",
        ]
    )
    for key, path in sorted(result.output_paths.items()):
        if key.startswith("result_"):
            lines.append(f"    - {Path(path).relative_to(result.output_dir)}")
    lines.extend(
        [
            f"  metadata = {result.output_dir / 'metadata'}",
        ]
    )
    return "\n".join(lines)


def values_from_range(min_value: float, max_value: float, n_points: int) -> tuple[float, ...]:
    """Build a validated one-dimensional scan axis."""

    if int(n_points) < 1:
        raise ValueError("n_points must be at least 1")
    if not np.isfinite(min_value) or not np.isfinite(max_value):
        raise ValueError("range values must be finite")
    if int(n_points) == 1:
        if float(min_value) != float(max_value):
            raise ValueError("min and max must match when n_points is 1")
        return (float(min_value),)
    if float(min_value) >= float(max_value):
        raise ValueError("min must be smaller than max when n_points > 1")
    return tuple(float(value) for value in np.linspace(float(min_value), float(max_value), int(n_points)))


def resolve_component_selection(components: str | Sequence[str]) -> ComponentSelection:
    """Resolve a fit preset or explicit atomic component list."""

    tokens = _component_tokens(components)
    if not tokens:
        raise ValueError("components must include a preset or at least one atomic component")

    if len(tokens) == 1 and tokens[0] in FIT_COMPONENT_PRESETS:
        return ComponentSelection(name=tokens[0], atoms=_preset_atoms(tokens[0]))

    mixed_presets = [token for token in tokens if token in _COMBINED_COMPONENT_PRESETS]
    if mixed_presets:
        raise ValueError(
            "combined presets solar_basic and all_solar cannot be mixed with other components; "
            "use the preset alone or list atomic components"
        )

    unknown = [token for token in tokens if token not in ATOMIC_FIT_COMPONENTS]
    if unknown:
        valid = ", ".join(FIT_COMPONENT_PRESETS)
        raise ValueError(f"unknown component(s): {', '.join(unknown)}; expected a preset or atomic components from {valid}")

    duplicates = sorted({token for token in tokens if tokens.count(token) > 1})
    if duplicates:
        raise ValueError(f"duplicate component(s): {', '.join(duplicates)}")

    atoms = tuple(token for token in ATOMIC_FIT_COMPONENTS if token in tokens)
    return ComponentSelection(name=",".join(atoms), atoms=atoms)


def _component_tokens(components: str | Sequence[str]) -> list[str]:
    if isinstance(components, str):
        raw_parts = [components]
    else:
        raw_parts = list(components)
    if any(str(part).strip() == "" for part in raw_parts):
        raise ValueError("components must not contain an empty value")

    tokens: list[str] = []
    for part in raw_parts:
        for token in str(part).split(","):
            value = token.strip().lower()
            if not value:
                raise ValueError("components contains an empty component name")
            tokens.append(value)
    return tokens


def _preset_atoms(component: str) -> tuple[str, ...]:
    if component == "solar_basic":
        return ("low_energy", "sno")
    if component == "all_solar":
        return ATOMIC_FIT_COMPONENTS
    return (component,)


def _validate_axis(name: str, values: tuple[float, ...]) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} must contain at least one value")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return tuple(float(value) for value in array)


def _component_config(selection: ComponentSelection) -> SolarDriverConfig:
    include_low = "low_energy" in selection.atoms
    include_sno = "sno" in selection.atoms
    include_borexino = "borexino" in selection.atoms
    include_superk = "superk" in selection.atoms
    return SolarDriverConfig(
        include_low_energy=include_low,
        include_borexino_high_energy=include_borexino,
        include_superk_i=include_superk,
        include_superk_iii=include_superk,
        include_superk_iv=include_superk,
        include_sno=include_sno,
        sno_minimization_options={"maxiter": 10, "xatol": 1.0e-6, "fatol": 1.0e-6},
    )


def _runtime_data_names(selection: ComponentSelection) -> tuple[str, ...]:
    names = {"solar_density", "solar_production"}
    if "low_energy" in selection.atoms:
        names.update({"gallium_cross", "chlorine_cross", "pp_spectrum", "cno_spectrum", "b8_spectrum", "hep_spectrum"})
    if "sno" in selection.atoms:
        names.add("sno_3phase")
    if "borexino" in selection.atoms:
        names.update({"borexino_elastic_el", "borexino_elastic_mu", "b8_spectrum", "hep_spectrum"})
    if "superk" in selection.atoms:
        names.update(
            {
                "sk1_elastic_el",
                "sk1_elastic_mu",
                "sk3_elastic_el",
                "sk3_elastic_mu",
                "sk4_elastic_el",
                "sk4_elastic_mu",
                "b8_spectrum",
                "hep_spectrum",
            }
        )
    return tuple(sorted(names))


def _dm_over_4e_grid(selection: ComponentSelection) -> np.ndarray | None:
    if "superk" not in selection.atoms:
        return 10.0 ** np.linspace(-13.0, -9.0, 41)
    return None


def _resolve_output_dir(*, output_dir: str | Path | None, components: str) -> Path:
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = Path("outputs") / f"{timestamp}_{components}_solar_fit"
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


def _summary_payload(
    *,
    components: str,
    workflow_run: ControlledWorkflowRunResult,
    grid_shape: tuple[int, int, int],
    minimize_b8: bool,
    propagate_b8_initial_ff: bool,
    minimize_sno: bool,
) -> dict[str, Any]:
    minima = workflow_run.workflow.minima
    best = workflow_run.workflow.scan.best_point()
    return {
        "components": components,
        "grid_shape": grid_shape,
        "scan_point_count": len(workflow_run.workflow.scan.points),
        "minimize_b8": minimize_b8,
        "propagate_b8_initial_ff": propagate_b8_initial_ff,
        "minimize_sno": minimize_sno,
        "best_point": {
            "s2_13": minima.coordinates["s2_13"],
            "tg": minima.coordinates["tg"],
            "deltam": minima.coordinates["deltam"],
            "ff": minima.ff,
            "solar_chi2": minima.solar_chi2,
            "chi2_terms": dict(best.chi2_terms),
        },
        "output_dir": str(workflow_run.config.output_dir),
        "output_paths": dict(workflow_run.output_paths),
    }


def _enabled(value: bool) -> str:
    return "enabled" if value else "disabled"


def _selection_includes_superk(components: str) -> bool:
    if components == "all_solar":
        return True
    return "superk" in components.split(",")


def _label(name: str) -> str:
    labels = {
        "low_energy": "Low-energy rates",
        "borexino_high_energy": "Borexino HE",
        "superk_i": "SK-I",
        "superk_iii": "SK-III",
        "superk_iv": "SK-IV",
        "sno": "SNO",
    }
    return labels.get(name, name.replace("_", " ").title())
