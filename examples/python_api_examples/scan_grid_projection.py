from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import SolarDriverConfig, project_tg_deltam, scan_solar_grid3d


def main() -> None:
    # This is a Python API example for users who want to build custom scans,
    # projections, or notebook workflows instead of using the CLI defaults.
    #
    # This example runs a tiny three-axis oscillation-parameter scan. The grid
    # is deliberately small so it finishes quickly from a fresh checkout.
    #
    # To expand this into a larger analysis, add more values to the three scan
    # axes, enable additional detector blocks, and consider enabling B8
    # minimization. Runtime grows with the number of grid points and with the
    # cost of the enabled detector and nuisance-parameter calculations.
    s2_13_values = (0.022, 0.023, 0.024)
    tg_values = (0.44,)
    deltam_values = (8.0e-5,)
    result = scan_solar_grid3d(
        s2_13_values=s2_13_values,
        tg_values=tg_values,
        deltam_values=deltam_values,
        ff=1.0,
        config=SolarDriverConfig(
            # Keep the demonstration inexpensive while still exercising
            # detector chi-square assembly and deterministic scan bookkeeping.
            include_low_energy=True,
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=False,
        ),
        dm_over_4e_grid=10.0 ** np.linspace(-13.0, -9.0, 41),
    )

    best = result.best_point()
    projection = project_tg_deltam(result.points)
    first_projection_row = projection.rows[0]

    print("Small solar scan example")
    print("------------------------")
    print("This evaluates three oscillation points and compares each model")
    print("prediction with the enabled gallium/chlorine-style low-energy")
    print("integrated-rate data.\n")
    print("Grid:")
    print(f"  evaluated points = {len(result.points)}")
    print(f"  scanned sin^2 theta13 = {', '.join(f'{value:.6g}' for value in s2_13_values)}")
    print(f"  fixed tan^2 theta12   = {tg_values[0]:.6g}")
    print(f"  fixed Delta m^2_21    = {deltam_values[0]:.6g} eV^2\n")
    print("Best point:")
    print(f"  sin^2 theta13 = {best.s2_13:.6g}")
    print(f"  tan^2 theta12 = {best.tg:.6g}")
    print(f"  Delta m^2_21  = {best.deltam:.6g} eV^2")
    print(f"  chi^2_solar   = {best.solar_chi_square['total']:.6g}\n")
    print("Projection summary:")
    print("  projected surface     = tan^2 theta12 x Delta m^2_21")
    print(f"  best sin^2 theta13    = {first_projection_row.minimized_coordinates['s2_13']:.6g}")
    print(f"  projected chi^2       = {first_projection_row.solar_chi2:.6g}")
    print("\nTo run a larger scan, add more values to the grid axes and enable")
    print("additional detector components as needed.")


if __name__ == "__main__":
    main()
