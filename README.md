# gefan-solar-neutrino-fit

Python tools for solar-neutrino detector calculations and solar-experiment fitting. The import package is `solar_neutrino`. The code evaluates solar probabilities, Earth-regeneration table inputs, detector rates, detector chi-square terms, SNO nuisance-parameter fitting, B8 normalization minimization, scan minima, projections, and deterministic JSON/CSV-ready outputs.

## Scientific Purpose

This repository supports solar-neutrino analysis workflows involving Super-Kamiokande, SNO, Borexino, gallium experiments, and chlorine/Homestake-style low-energy inputs. It is intended for reproducible detector-component studies, controlled solar scans, and solar-experiment chi-square assembly.

## Scientific Provenance

The original scientific codebase was developed in Fortran. This repository contains a Python implementation derived from that legacy solar-neutrino workflow. The implementation was produced through a supervised migration effort in which AI agents were used as development assistants. Validation against the legacy workflow was performed where suitable reference material and executable comparisons were available.

## Installation

### Prerequisites

- Git
- Python 3.10 or newer
- pip
- Python virtual environment support

On Debian/Ubuntu systems, the required system packages are typically:

```bash
sudo apt install git python3 python3-venv python3-pip
```

On Arch Linux systems:

```bash
sudo pacman -S git python python-pip
```

On Windows, install Python from python.org or the Microsoft Store, and install
Git for Windows.

### Linux/macOS

```bash
git clone https://github.com/<ORG>/gefan-solar-neutrino-fit.git
cd gefan-solar-neutrino-fit

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Verify the installation:

```bash
python examples/python_api_examples/check_runtime_data.py
python examples/fit_demo.py
python -m pytest tests
```

### Windows PowerShell

```powershell
git clone https://github.com/<ORG>/gefan-solar-neutrino-fit.git
cd gefan-solar-neutrino-fit

py -m venv .venv
.\.venv\Scripts\Activate.ps1

py -m pip install --upgrade pip
py -m pip install -e ".[test]"
```

If PowerShell blocks virtual-environment activation, allow local script
activation for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Verify the installation:

```powershell
py examples/python_api_examples/check_runtime_data.py
py examples/fit_demo.py
py -m pytest tests
```

The example scripts write generated artifacts under `outputs/`, which
is ignored by git.

This repository uses the standard Python `src/solar_neutrino/` package layout.
The top-level `src/` directory is not itself the import package; users import
`solar_neutrino`.

Core dependencies are NumPy and SciPy. The optional `test` extra installs
pytest for the public smoke tests.

## Runtime Data

Bundled input tables live under `data/`:

```text
data/
  solar/
  detectors/
    superk/
    sno/
    borexino/
    low_energy/
  regeneration/
    normal/
```

By default the package reads from this bundled directory. Set
`SOLAR_NEUTRINO_DATA_ROOT` to use another directory with the same layout.
The bundled data are grouped as solar-model inputs, solar-neutrino spectra,
detector-response and cross-section tables, and Earth-regeneration probability
tables. Use `solar_neutrino.validate_runtime_data()` from Python, or run
`examples/python_api_examples/check_runtime_data.py`, to inspect required file
availability.

## Quickstart

The primary user-facing interface is the `solar-neutrino` command. Detailed
workflow runs write CSV and JSON artifacts under `outputs/`. Add `--progress`
to CLI runs to print simple point-count and elapsed-time updates while the grid
is being evaluated.

Run a compact workflow-oriented fit:

```bash
solar-neutrino fit \
  --components low_energy \
  --s2-13-min 0.023 \
  --s2-13-max 0.023 \
  --s2-13-points 1 \
  --tg-min 0.44 \
  --tg-max 0.44 \
  --tg-points 1 \
  --deltam-min 8.0e-5 \
  --deltam-max 8.0e-5 \
  --deltam-points 1
```

For most users, `solar-neutrino fit` is the main workflow command. It runs the
solar fit workflow, tracks minima, and writes `chi2all`, `chi2exp`, and
projection CSV tables. See `docs/usage.md` for the full CLI and Python API
reference.

Run a standard saved one-parameter scan:

```bash
solar-neutrino scan \
  --component low_energy \
  --scan tg \
  --n-points 3 \
  --min 0.42 \
  --max 0.46 \
  --s2-13 0.023 \
  --deltam 8.0e-5
```

For a Super-K scan, use `--component superk`. The Super-K preset evaluates
SK-I, SK-III, and SK-IV and can take longer than the low-energy preset.

Python examples and the Python API are available for notebooks, custom studies,
scripting, and advanced integrations:

```bash
python examples/python_api_examples/check_runtime_data.py
python examples/python_api_examples/evaluate_fixed_point.py
python examples/python_api_examples/scan_grid_projection.py
python examples/python_api_examples/run_controlled_workflow.py
```

For a detailed guide to the bundled CLI-oriented and Python API examples, see
`docs/examples.md`.

The older `solar-neutrino-scan` and `solar-neutrino-fit` commands remain
available as compatibility aliases.

## Outputs

Workflow runs produce deterministic Python objects plus CSV tables and JSON
records for:

- best solar chi-square and coordinates;
- detector component chi-square values;
- SNO fit metadata and fitted `rsno` values when enabled. Here `rsno` means
  the fitted nuisance parameters used by the SNO detector model;
- B8 minimization metadata and `ff_min` when enabled. Here `fB`/`ff` is
  the fitted normalization of the solar B8 neutrino flux;
- solar projection surfaces;
- solar row layouts for `chi2all`, `chi2exp`, and projection grids.

For ordinary numerical analysis, start with the compact CSV tables:

```python
import pandas as pd

df = pd.read_csv("outputs/solar_fit_demo/results/chi2all.csv")
```

A typical workflow output directory looks like:

```text
outputs/solar_fit_demo/
  results/*.csv                compact tabular outputs for analysis and plotting
  metadata/workflow_snapshot.json
  metadata/manifest.json
  metadata/runtime_data.json
  metadata/smoke_checks.json
  metadata/projections/*.json  detailed projection records
```

The `results/` directory is the primary starting point for ordinary numerical
analysis. The `metadata/` directory contains detailed reproducibility,
provenance, and debugging records.

The public scan command writes a smaller run directory:

```text
outputs/YYYY-MM-DD_HH-MM-SS_<component>_<parameter>_scan/
  results/scan.csv
  metadata/config.json
  metadata/summary.json
```

Load scan results with pandas:

```python
import pandas as pd

df = pd.read_csv("outputs/<run_name>/results/scan.csv")
```

The public fit command writes the workflow layout shown above, with
`results/chi2all.csv`, `results/chi2exp.csv`, projection CSV files, and
metadata records. Supported fit component presets are `low_energy`, `sno`,
`borexino`, `superk`, `solar_basic`, and `all_solar`. The `superk` and
`all_solar` presets can be computationally expensive.

## Tests

The public tests are smoke and consistency checks for installation, runtime
data discovery, fixed-point execution, workflow execution, and output schema
health. They are not an exhaustive physics-validation campaign.

```bash
python -m pytest tests
```

## Validation Notes

The package includes focused smoke tests and internal consistency checks for
the supported solar workflow, including solar chi-square bookkeeping, B8
minimization metadata, projection ordering, and output round-tripping. Where
legacy reference material is available with clear provenance, component-level
comparisons can be used for additional checks. Full byte-for-byte output
reproduction is not asserted by the public test suite. See `docs/caveats.md`
for numerical caveats and equivalence notes.

## Documentation

- `docs/usage.md`: CLI and Python API guide.
- `docs/components.md`: fit component and preset guide.
- `docs/examples.md`: command-line and Python example guide.
- `docs/caveats.md`: numerical caveats and equivalence notes.
