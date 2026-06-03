from __future__ import annotations

import pytest

from solar_neutrino import run_solar_fit, values_from_range
from solar_neutrino.solar_fit_runner import resolve_component_selection


def test_low_energy_solar_fit_writes_public_outputs(tmp_path) -> None:
    result = run_solar_fit(
        components="low_energy",
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        output_dir=tmp_path / "fit",
    )

    assert result.output_dir == tmp_path / "fit"
    assert result.workflow_run.workflow.minima.solar_chi2 >= 0.0
    assert (tmp_path / "fit" / "results" / "chi2all.csv").exists()
    assert (tmp_path / "fit" / "results" / "chi2exp.csv").exists()
    assert (tmp_path / "fit" / "metadata" / "manifest.json").exists()
    assert (tmp_path / "fit" / "metadata" / "workflow_snapshot.json").exists()
    assert result.summary["components"] == "low_energy"
    assert result.summary["scan_point_count"] == 1


def test_solar_fit_existing_directory_gets_suffix(tmp_path) -> None:
    existing = tmp_path / "fit"
    existing.mkdir()
    result = run_solar_fit(
        components="low_energy",
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        output_dir=existing,
    )
    assert result.output_dir == tmp_path / "fit_01"
    assert (result.output_dir / "results" / "chi2all.csv").exists()


def test_values_from_range_single_point_requires_equal_bounds() -> None:
    assert values_from_range(0.44, 0.44, 1) == (0.44,)


def test_existing_combined_preset_is_preserved(tmp_path) -> None:
    result = run_solar_fit(
        components="solar_basic",
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        minimize_sno=True,
        output_dir=tmp_path / "solar_basic",
    )

    assert result.components == "solar_basic"
    assert result.summary["components"] == "solar_basic"
    terms = result.summary["best_point"]["chi2_terms"]
    assert "low_energy" in terms
    assert "sno" in terms
    assert "borexino_high_energy" not in terms
    assert "superk_i" not in terms


def test_comma_separated_sno_superk_selection_runs(tmp_path) -> None:
    result = run_solar_fit(
        components="sno,superk",
        s2_13_values=(0.023,),
        tg_values=(0.44,),
        deltam_values=(8.0e-5,),
        minimize_sno=True,
        output_dir=tmp_path / "sno_superk",
    )

    assert result.components == "sno,superk"
    terms = result.summary["best_point"]["chi2_terms"]
    assert "sno" in terms
    assert "superk_i" in terms
    assert "superk_iii" in terms
    assert "superk_iv" in terms
    assert "low_energy" not in terms
    assert "borexino_high_energy" not in terms


def test_space_separated_component_selection_is_supported() -> None:
    selection = resolve_component_selection(("sno", "superk"))

    assert selection.name == "sno,superk"
    assert selection.atoms == ("sno", "superk")


def test_invalid_component_selection_fails_clearly() -> None:
    with pytest.raises(ValueError, match="unknown component"):
        resolve_component_selection("sno,unknown")
    with pytest.raises(ValueError, match="empty"):
        resolve_component_selection("")
    with pytest.raises(ValueError, match="duplicate"):
        resolve_component_selection("sno,sno")
    with pytest.raises(ValueError, match="cannot be mixed"):
        resolve_component_selection("all_solar,sno")
