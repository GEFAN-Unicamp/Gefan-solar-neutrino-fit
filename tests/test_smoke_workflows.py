from __future__ import annotations

from solar_neutrino import build_smoke_workflow_config, run_controlled_solar_workflow


def test_smoke_workflow_runs_and_exports_snapshot() -> None:
    result = run_controlled_solar_workflow(
        build_smoke_workflow_config(minimize_b8=True, propagate_b8_initial_ff=True)
    )
    assert result.runtime_data.ok
    assert result.workflow.minima.solar_chi2 >= 0.0
    assert result.smoke_checks["snapshot_json_roundtrip"] is True
    assert result.smoke_checks["projection_order_stable"] is True
