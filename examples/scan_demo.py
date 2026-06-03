from __future__ import annotations

import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import format_parameter_scan_summary, run_parameter_scan


def main() -> None:
    # This root-level demo mirrors a small `solar-neutrino scan` command while
    # using the Python helper directly. It teaches how a one-parameter grid is
    # built and where the resulting CSV/metadata files are written.
    #
    # A fixed output directory keeps the tutorial predictable: repeated runs
    # update outputs/scan_demo/ instead of creating timestamped directories.
    output_dir = ROOT / "outputs" / "scan_demo"
    if output_dir.exists():
        shutil.rmtree(output_dir)

    component = "low_energy"
    scanned_parameter = "tg"
    n_points = 3
    min_value = 0.42
    max_value = 0.46
    fixed_s2_13 = 0.023
    fixed_deltam = 8.0e-5
    ff = 1.0
    scanned_values = (0.42, 0.44, 0.46)

    print("CLI-oriented scan demo")
    print("----------------------")
    print("This tutorial mirrors a compact `solar-neutrino scan` command.")
    print("\nComponent preset:")
    print("  low_energy")
    print("  This preset evaluates the integrated low-energy solar-rate data")
    print("  from gallium/chlorine-style radiochemical inputs.")
    print("\nGrid:")
    print("  A one-parameter scan varies one oscillation parameter and keeps")
    print("  the other oscillation parameters fixed.")
    print(f"  scanned parameter = tan^2 theta12 ({scanned_parameter})")
    print(f"  scanned values    = {_format_values(scanned_values)}")
    print(f"  fixed sin^2 theta13 = {fixed_s2_13:.6g}")
    print(f"  fixed Delta m^2_21  = {fixed_deltam:.6g} eV^2")
    print(f"  evaluated points    = {n_points}")
    print(f"  fixed fB / ff       = {ff:.6g}")
    print(f"\nDemo output directory: {output_dir}\n")

    result = run_parameter_scan(
        component=component,
        scanned_parameter=scanned_parameter,
        n_points=n_points,
        min_value=min_value,
        max_value=max_value,
        s2_13=fixed_s2_13,
        deltam=fixed_deltam,
        ff=ff,
        output_dir=output_dir,
        progress=True,
    )

    print(format_parameter_scan_summary(result))
    print("\nInterpretation:")
    print("  Each row in results/scan.csv is one oscillation hypothesis.")
    print("  The best point is the row with the lowest total solar chi-square")
    print("  among the evaluated scan points.")


def _format_values(values: tuple[float, ...]) -> str:
    return ", ".join(f"{value:.6g}" for value in values)


if __name__ == "__main__":
    main()
