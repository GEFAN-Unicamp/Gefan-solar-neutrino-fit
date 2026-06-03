from __future__ import annotations

from solar_neutrino import runtime_data_summary, validate_runtime_data


def test_runtime_data_available_from_public_repo_root() -> None:
    status = validate_runtime_data(
        names=("solar_density", "solar_production"),
        include_regeneration=False,
    )
    summary = runtime_data_summary(status)
    assert summary["ok"] is True
    assert summary["missing_required"] == []
    assert summary["file_count"] == 2
