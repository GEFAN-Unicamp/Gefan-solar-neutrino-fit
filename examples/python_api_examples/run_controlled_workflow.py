from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import SolarDriverConfig
from solar_neutrino.workflow_runner import ControlledWorkflowRunConfig, run_controlled_solar_workflow


def main() -> None:
    # This Python API example exposes the lower-level workflow configuration
    # object. Use it when you need custom runtime settings beyond the concise
    # `solar-neutrino fit` command.
    #
    # This is a compact demonstration of the end-to-end workflow runner. It is
    # intentionally a one-point scan with a small interpolation grid so new
    # users can run it from a checkout. Increase the grid axes and enable more
    # detector blocks for larger scientific scans.
    output_dir = ROOT / "outputs" / "solar_fit_demo"
    config = ControlledWorkflowRunConfig(
        # The workflow scans over all values listed here. This example uses one
        # value per axis; add more values to run a larger grid.
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        ff=1.0,
        # Enable the two nuisance-parameter workflows that are part of the
        # supported solar fit path: SNO parameter fitting and B8 normalization
        # minimization. Propagating the B8 initial value follows the sequential
        # scan traversal when the grid has multiple deltam points.
        use_python_sno_minimization=True,
        minimize_b8=True,
        propagate_b8_initial_ff=True,
        b8_max_steps=1,
        driver_config=SolarDriverConfig(
            # Keep the demonstration inexpensive. Low-energy integrated rates
            # and SNO are enough to exercise detector chi-square assembly, SNO
            # fitting, B8 minimization, workflow minima, projections, and
            # artifact export.
            include_low_energy=True,
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=True,
            # Bound the example optimizer. Remove or relax these options for a
            # higher-precision SNO fit in a larger analysis.
            sno_minimization_options={"maxiter": 10, "xatol": 1.0e-6, "fatol": 1.0e-6},
        ),
        # A compact grid for the example. Full detector configurations can be
        # substantially more expensive and may require denser grids.
        dm_over_4e_grid=10.0 ** np.linspace(-13.0, -9.0, 41),
        # Only require the files needed by the enabled components.
        runtime_data_names=(
            "solar_density",
            "solar_production",
            "sno_3phase",
            "gallium_cross",
            "chlorine_cross",
            "pp_spectrum",
            "cno_spectrum",
            "b8_spectrum",
            "hep_spectrum",
        ),
        include_regeneration_data=True,
        # The runner writes deterministic JSON/CSV-ready artifacts here.
        output_dir=output_dir,
    )
    result = run_controlled_solar_workflow(config)

    # Print a readable summary. Detailed JSON files are still written for
    # reproducibility and debugging, while CSV files are the easiest starting
    # point for routine plotting and tabular analysis.
    best = result.workflow.scan.best_point()
    minima = result.workflow.minima
    b8 = minima.b8_minimization

    print("Controlled solar fit workflow")
    print("-----------------------------")
    print("This runs a compact end-to-end solar workflow with SNO parameter")
    print("fitting and B8 normalization minimization enabled. The scan compares")
    print("model predictions with the enabled detector data and reports the")
    print("lowest total solar chi-square found in the grid.\n")
    print("Enabled detector components:")
    print("  SNO")
    print("  gallium/chlorine-style low-energy integrated rates\n")
    print("Nuisance-parameter handling:")
    print("  SNO minimization = enabled")
    print("  B8 minimization  = enabled")
    print("  B8 propagation   = enabled for sequential scans\n")
    print("Best-fit point")
    print("--------------")
    print(f"  sin^2 theta13 = {minima.coordinates['s2_13']:.6g}")
    print(f"  tan^2 theta12 = {minima.coordinates['tg']:.6g}")
    print(f"  Delta m^2_21  = {minima.coordinates['deltam']:.6g} eV^2")
    print(f"  chi^2_solar   = {minima.solar_chi2:.6g}")
    print(f"  fB / ff       = {minima.ff:.6g}  (fitted 8B flux normalization)")
    if b8.get("enabled"):
        print(f"  B8 chi^2_min  = {float(b8['chi2_min']):.6g}  (after minimizing fB)")
    print("\nComponent chi-square")
    print("--------------------")
    print("  Each term is that detector/component contribution to the total")
    print("  solar chi-square at the best-fit point.")
    for name, value in sorted(best.chi2_terms.items()):
        print(f"  {_label(name):<20} = {value:.6g}")
    print("\nGenerated outputs")
    print("-----------------")
    print(f"  output directory = {output_dir}")
    result_paths = [
        Path(path)
        for key, path in sorted(result.output_paths.items())
        if key.startswith("result_") and path.endswith(".csv")
    ]
    if result_paths:
        print("  Main analysis files:")
        for path in result_paths:
            print(f"    - {path.relative_to(output_dir)}")
    print("  Detailed metadata:")
    print("    - metadata/workflow_snapshot.json")
    print("    - metadata/manifest.json")
    print("    - metadata/*.json")
    print("    - metadata/projections/*.json")
    print("\nFor ordinary numerical analysis, start with the CSV files, for example:")
    print("  import pandas as pd")
    print('  df = pd.read_csv("outputs/solar_fit_demo/results/chi2all.csv")')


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


if __name__ == "__main__":
    main()
