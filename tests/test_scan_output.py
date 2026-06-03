from __future__ import annotations

from solar_neutrino import build_smoke_workflow_config, run_controlled_solar_workflow


def test_public_output_schema_is_solar_only() -> None:
    result = run_controlled_solar_workflow(build_smoke_workflow_config())
    snapshot = result.artifacts.snapshot.as_dict()
    chi2all_rows = snapshot["legacy_style_analysis_rows"]["rows"]["chi2all"]
    projection_rows = snapshot["legacy_style_projections"]["chi2tgdm"]["rows"]

    assert chi2all_rows
    assert projection_rows
    assert "solar_chi2" in chi2all_rows[0]
    assert "ff_min" in chi2all_rows[0]
    assert set(chi2all_rows[0]) >= {"s2_13", "tg", "deltam", "solar_chi2", "ff_min"}
    assert set(projection_rows[0]) >= {"branch1_solar_chi2", "solar_global_minimum", "delta_chi2_solar"}
