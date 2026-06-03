from __future__ import annotations

import csv
import json

from solar_neutrino import run_parameter_scan


def test_low_energy_parameter_scan_writes_public_outputs(tmp_path) -> None:
    result = run_parameter_scan(
        component="low_energy",
        scanned_parameter="tg",
        n_points=2,
        min_value=0.42,
        max_value=0.44,
        s2_13=0.023,
        deltam=8.0e-5,
        output_dir=tmp_path / "scan",
    )

    assert result.output_dir == tmp_path / "scan"
    assert result.csv_path == tmp_path / "scan" / "results" / "scan.csv"
    assert result.config_path == tmp_path / "scan" / "metadata" / "config.json"
    assert result.summary_path == tmp_path / "scan" / "metadata" / "summary.json"
    assert result.csv_path.exists()
    assert result.config_path.exists()
    assert result.summary_path.exists()

    with result.csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["tg"] == "0.42"
    assert rows[0]["chi2_low_energy"] != ""
    assert rows[0]["chi2_superk_i"] == ""

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["component"] == "low_energy"
    assert summary["scanned_parameter"] == "tg"
    assert summary["point_count"] == 2
    assert summary["csv_path"].endswith("results/scan.csv")


def test_parameter_scan_existing_directory_gets_suffix(tmp_path) -> None:
    existing = tmp_path / "scan"
    existing.mkdir()
    result = run_parameter_scan(
        component="low_energy",
        scanned_parameter="tg",
        n_points=1,
        min_value=0.42,
        max_value=0.42,
        s2_13=0.023,
        deltam=8.0e-5,
        output_dir=existing,
    )
    assert result.output_dir == tmp_path / "scan_01"
    assert result.csv_path.exists()
