from __future__ import annotations

import solar_neutrino


def test_public_api_imports() -> None:
    assert hasattr(solar_neutrino, "SolarDriverConfig")
    assert hasattr(solar_neutrino, "evaluate_solar_point")
    assert hasattr(solar_neutrino, "run_controlled_solar_workflow")
