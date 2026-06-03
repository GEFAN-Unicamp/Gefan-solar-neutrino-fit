from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from solar_neutrino import SolarDriverConfig, evaluate_solar_point


def main() -> None:
    # Python API examples are useful when you want direct access to intermediate
    # objects in a notebook, custom script, or larger analysis pipeline.
    #
    # A single deterministic oscillation point. These values keep the example
    # small while still exercising the probability, radiochemical-rate, and
    # low-energy chi-square path.
    deltam = 8.0e-5
    tg = 0.44
    s2_13 = 0.023
    result = evaluate_solar_point(
        deltam=deltam,
        tg=tg,
        s2_13=s2_13,
        ff=1.0,
        config=SolarDriverConfig(
            # Enable one fast detector/component block for a readable example.
            # To expand this, enable additional detector flags and use a grid
            # size appropriate for the detector tables you want to evaluate.
            include_low_energy=True,
            include_borexino_high_energy=False,
            include_superk_i=False,
            include_superk_iii=False,
            include_superk_iv=False,
            include_sno=False,
        ),
        # The small grid is enough for this component-level example. Larger
        # detector configurations may require denser grids and more runtime.
        dm_over_4e_grid=10.0 ** np.linspace(-13.0, -9.0, 41),
    )

    print("Fixed-point solar component example")
    print("-----------------------------------")
    print("This evaluates one oscillation point with the low-energy integrated")
    print("solar-rate component enabled. The model prediction at this point is")
    print("compared with gallium/chlorine-style rate measurements.\n")
    print("Oscillation point:")
    print(f"  sin^2 theta13 = {s2_13:.6g}")
    print(f"  tan^2 theta12 = {tg:.6g}")
    print(f"  Delta m^2_21  = {deltam:.6g} eV^2\n")
    print("Enabled components:")
    print("  gallium/chlorine-style low-energy integrated rates\n")
    print("Component chi-square:")
    for name, value in sorted(result.included_chi2_terms.items()):
        print(f"  {_label(name):<20} = {value:.6g}")
    print("\nTotal:")
    print(f"  chi^2_solar        = {result.total_solar_chi2:.6g}")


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
