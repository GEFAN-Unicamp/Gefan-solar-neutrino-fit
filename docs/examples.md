# Examples

This page documents only the example scripts bundled with the repository.
General CLI and Python API usage is covered in `usage.md`.

## CLI-Oriented Examples

### `examples/scan_demo.py`

What it demonstrates:

- a compact one-parameter scan over `tan^2 theta12`;
- the `low_energy` component preset;
- progress messages during point evaluation;
- the standard `results/` and `metadata/` output layout.

Command/API path it mirrors:

- `solar-neutrino scan --component low_energy --scan tg ...`
- implemented through the high-level `run_parameter_scan(...)` Python helper.

Runtime note:

- short smoke-style scan; runtime depends on machine and selected grid size.

Output directory:

- `outputs/scan_demo/`

Generated files:

- `results/scan.csv`
- `metadata/config.json`
- `metadata/summary.json`

Inspect first:

- `results/scan.csv` for the evaluated grid points and chi-square values.

### `examples/fit_demo.py`

What it demonstrates:

- a compact 3 x 3 x 3 solar fit grid;
- the `low_energy` component preset;
- best-fit point selection from a small grid;
- component chi-square reporting;
- progress messages during workflow execution.

Command/API path it mirrors:

- a compact `solar-neutrino fit --components low_energy ...` workflow;
- implemented through the controlled workflow Python API so each input can be
  shown explicitly.

Runtime note:

- multi-point workflow example; more expensive than the one-parameter scan,
  and runtime depends on machine and selected grid size.

Output directory:

- `outputs/fit_demo/`

Generated files:

- `results/chi2all.csv`
- `results/chi2exp.csv`
- `results/chi2tgdm.csv`
- `results/chi2t12t13.csv`
- `results/chi2dmt13.csv`
- `metadata/workflow_snapshot.json`
- `metadata/manifest.json`
- `metadata/*.json`
- `metadata/projections/*.json`

Inspect first:

- `results/chi2all.csv` for the scan rows and best solar chi-square.
- `results/chi2exp.csv` for component chi-square contributions.

### `examples/fit_global_demo.py`

What it demonstrates:

- a compact multi-experiment solar fit;
- a 3 x 3 x 3 grid using low-energy integrated rates plus Borexino
  high-energy rates;
- how multiple experiment/component terms contribute to the total solar
  chi-square;
- progress messages during workflow execution.

Command/API path it mirrors:

- a multi-component `solar-neutrino fit` workflow;
- implemented through the controlled workflow Python API with a practical
  two-component configuration.

Runtime note:

- multi-point multi-experiment workflow example; more expensive than the
  low-energy-only fit demo, and runtime depends on machine and selected grid
  size.

Output directory:

- `outputs/fit_global_demo/`

Generated files:

- `results/chi2all.csv`
- `results/chi2exp.csv`
- `results/chi2tgdm.csv`
- `results/chi2t12t13.csv`
- `results/chi2dmt13.csv`
- `metadata/workflow_snapshot.json`
- `metadata/manifest.json`
- `metadata/*.json`
- `metadata/projections/*.json`

Inspect first:

- `results/chi2all.csv` for the total solar chi-square grid.
- `results/chi2exp.csv` for the low-energy and Borexino component
  contributions.

## Python API Examples

Python API examples live under `examples/python_api_examples/`. They are useful
for notebooks, custom studies, scripting, and advanced integrations.

### `examples/python_api_examples/check_runtime_data.py`

What it demonstrates:

- checking that bundled runtime input tables are available;
- printing a readable data-root and required-file summary.

API path:

- `validate_runtime_data(...)`

Runtime note:

- short runtime-data smoke check.

Outputs:

- terminal summary only.

Inspect first:

- the reported status and any missing-file list.

### `examples/python_api_examples/evaluate_fixed_point.py`

What it demonstrates:

- evaluating one oscillation point directly through the Python API;
- printing detector/component chi-square values for that point.

API path:

- `evaluate_solar_point(...)` through the public package API.

Runtime note:

- fixed-point calculation; runtime depends on enabled components.

Outputs:

- terminal summary only.

Inspect first:

- the component chi-square values and total solar chi-square.

### `examples/python_api_examples/scan_grid_projection.py`

What it demonstrates:

- running a small three-axis grid through the Python API;
- extracting best-fit information;
- building a projection summary from the scan result.

API path:

- `scan_solar_grid3d(...)` and projection helpers.

Runtime note:

- small demonstration grid; more expensive than a fixed-point calculation.

Outputs:

- terminal summary only.

Inspect first:

- the best-fit point and projection summary printed by the script.

### `examples/python_api_examples/run_controlled_workflow.py`

What it demonstrates:

- running a compact controlled solar fit workflow programmatically;
- writing deterministic CSV and JSON artifacts;
- using the full workflow output layout from Python.

API path:

- `ControlledWorkflowRunConfig`
- `run_controlled_solar_workflow(...)`

Runtime note:

- multi-point workflow example; runtime depends on machine, selected grid
  size, and enabled components.

Output directory:

- `outputs/solar_fit_demo/`

Generated files:

- `results/chi2all.csv`
- `results/chi2exp.csv`
- `results/chi2tgdm.csv`
- `results/chi2t12t13.csv`
- `results/chi2dmt13.csv`
- `metadata/workflow_snapshot.json`
- `metadata/manifest.json`
- `metadata/*.json`
- `metadata/projections/*.json`

Inspect first:

- `results/chi2all.csv` for scan rows.
- `results/chi2exp.csv` for detector/component chi-square values.
