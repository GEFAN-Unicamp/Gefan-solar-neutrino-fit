from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import SolarDriverConfig
from solar_neutrino.progress import make_progress_printer
from solar_neutrino.workflow_runner import ControlledWorkflowRunConfig, run_controlled_solar_workflow


def main() -> None:
    # This root-level demo mirrors the kind of calculation started by
    # `solar-neutrino fit`, but uses the Python workflow objects directly so
    # the script can explain each input. It teaches the output layout, grid
    # meaning, best-fit selection, and component chi-square reporting.
    #
    # A fixed output directory keeps the tutorial predictable: repeated runs
    # update outputs/fit_demo/ instead of creating timestamped directories.
    output_dir = ROOT / "outputs" / "fit_demo"
    if output_dir.exists():
        shutil.rmtree(output_dir)

    s2_13_values = (0.022, 0.023, 0.024)
    tg_values = (0.42, 0.44, 0.46)
    deltam_values = (7.8e-5, 8.0e-5, 8.2e-5)
    ff = 1.0
    progress = make_progress_printer()

    config = ControlledWorkflowRunConfig(
        s2_13_values=s2_13_values,
        tg_values=tg_values,
        deltam_values=deltam_values,
        ff=ff,
        driver_config=SolarDriverConfig(
            include_low_energy=True,
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=False,
        ),
        # Compact interpolation settings keep this tutorial responsive. Larger
        # analyses can use denser grids through the CLI or custom Python API.
        dm_over_4e_grid=10.0 ** np.linspace(-13.0, -9.0, 11),
        runtime_data_names=(
            "solar_density",
            "solar_production",
            "gallium_cross",
            "chlorine_cross",
            "pp_spectrum",
            "cno_spectrum",
            "b8_spectrum",
            "hep_spectrum",
        ),
        include_regeneration_data=True,
        output_dir=output_dir,
        progress_callback=progress,
    )

    print("CLI-oriented fit demo")
    print("---------------------")
    print("This tutorial mirrors a compact `solar-neutrino fit` workflow.")
    print("It evaluates a 3 x 3 x 3 grid of oscillation hypotheses using the")
    print("low_energy component preset.")
    print("\nComponent preset:")
    print("  low_energy")
    print("  This preset evaluates the integrated low-energy solar-rate data")
    print("  from gallium/chlorine-style radiochemical inputs.")
    print("\nGrid:")
    print("  Each grid point is one oscillation hypothesis.")
    print(f"  sin^2 theta13 values = {_format_values(s2_13_values)}")
    print(f"  tan^2 theta12 values = {_format_values(tg_values)}")
    print(f"  Delta m^2_21 values  = {_format_values(deltam_values)} eV^2")
    print(f"  grid shape           = ({len(s2_13_values)}, {len(tg_values)}, {len(deltam_values)})")
    print(f"  evaluated points     = {len(s2_13_values) * len(tg_values) * len(deltam_values)}")
    print(f"  fixed fB / ff        = {ff:.6g}")
    print(f"\nDemo output directory: {output_dir}\n")

    result = run_controlled_solar_workflow(config)
    best = result.workflow.scan.best_point()
    minima = result.workflow.minima

    print("Best-fit point")
    print("--------------")
    print("The best-fit point is the evaluated hypothesis with the lowest")
    print("total solar chi-square in this grid.")
    print(f"  sin^2 theta13 = {minima.coordinates['s2_13']:.6g}")
    print(f"  tan^2 theta12 = {minima.coordinates['tg']:.6g}")
    print(f"  Delta m^2_21  = {minima.coordinates['deltam']:.6g} eV^2")
    print(f"  chi^2_solar   = {minima.solar_chi2:.6g}")
    print(f"  fB / ff       = {minima.ff:.6g}\n")

    print("Component chi-square")
    print("--------------------")
    print("Each listed term is that experiment/component contribution to the")
    print("total chi-square at the best-fit point.")
    for name, value in sorted(best.chi2_terms.items()):
        print(f"  {_label(name):<20} = {value:.6g}")

    _print_outputs(output_dir, result.output_paths)


def _format_values(values: tuple[float, ...]) -> str:
    return ", ".join(f"{value:.6g}" for value in values)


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


def _print_outputs(output_dir: Path, output_paths: dict[str, str]) -> None:
    print("\nGenerated outputs")
    print("-----------------")
    print(f"  output directory = {output_dir}")
    print("  main CSV files:")
    for key, path in sorted(output_paths.items()):
        if key.startswith("result_"):
            print(f"    - {Path(path).relative_to(output_dir)}")
    print("  metadata:")
    print("    - metadata/workflow_snapshot.json")
    print("    - metadata/manifest.json")
    print("    - metadata/*.json")
    print("    - metadata/projections/*.json")


if __name__ == "__main__":
    main()
