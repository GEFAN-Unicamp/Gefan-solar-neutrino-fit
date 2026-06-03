# Usage

There are two ways to use the package:

- **CLI**: the command-line interface. This is recommended for most users who
  want to run fits or scans from a terminal and save standard outputs.
- **Python API**: the programmatic interface. Use this for notebooks, custom
  studies, scripting, and integrations with other analysis code.

The CLI and high-level Python API cover the same common workflows where
appropriate.

## Command-Line Interface

The primary command is `solar-neutrino`. It has two user-facing subcommands:

```bash
solar-neutrino fit ...
solar-neutrino scan ...
```

Use `solar-neutrino fit` for workflow/grid fits. Use `solar-neutrino scan` for
a simpler one-parameter scan with one compact CSV result.

### `solar-neutrino fit`

`solar-neutrino fit` runs the solar fit workflow over a grid of oscillation
parameters. It tracks the best fit, writes detector component rows, and exports
projection tables.
Run `solar-neutrino fit --help` to print the available fit options and accepted
arguments.

Typical compact fit:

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

Required inputs:

- `--components`: component preset or comma-separated atomic component list to
  evaluate, for example `solar_basic` or `sno,superk`.
- `--s2-13-min`, `--s2-13-max`, `--s2-13-points`: scan range for `sin^2(theta13)`.
- `--tg-min`, `--tg-max`, `--tg-points`: scan range for `tan^2(theta12)`.
- `--deltam-min`, `--deltam-max`, `--deltam-points`: scan range for `Delta m^2_21`.

Optional inputs:

- `--ff`: initial or fixed B8 flux normalization. Default: `1.0`.
- `--minimize-b8` / `--no-minimize-b8`: enable or disable B8 normalization minimization.
- `--propagate-b8` / `--no-propagate-b8`: propagate the previous B8 best value across sequential scan points when B8 minimization is enabled.
- `--minimize-sno` / `--no-minimize-sno`: enable or disable Python SNO nuisance-parameter minimization. The fitted SNO nuisance parameters are reported as `rsno`.
- `--output-dir`: write to a specific output directory instead of an automatic timestamped directory.
- `--progress`: print point-count and elapsed-time updates while evaluating the grid.

Component presets:

- `low_energy`: gallium/chlorine-style low-energy integrated rates.
- `sno`: SNO only, with chi-square contribution when SNO minimization is enabled.
- `borexino`: Borexino high-energy only.
- `superk`: SK-I, SK-III, and SK-IV.
- `solar_basic`: low-energy + SNO.
- `all_solar`: low-energy + SNO + Borexino HE + SK-I/III/IV.

`superk` and `all_solar` can be computationally expensive.

Atomic components can also be combined explicitly:

```bash
solar-neutrino fit \
  --components sno,superk \
  --s2-13-min 0.023 \
  --s2-13-max 0.023 \
  --s2-13-points 1 \
  --tg-min 0.44 \
  --tg-max 0.44 \
  --tg-points 1 \
  --deltam-min 8.0e-5 \
  --deltam-max 8.0e-5 \
  --deltam-points 1 \
  --minimize-sno
```

Use a single preset name for predefined combinations such as:

```bash
solar-neutrino fit \
  --components all_solar \
  --s2-13-min 0.023 \
  --s2-13-max 0.023 \
  --s2-13-points 1 \
  --tg-min 0.44 \
  --tg-max 0.44 \
  --tg-points 1 \
  --deltam-min 8.0e-5 \
  --deltam-max 8.0e-5 \
  --deltam-points 1 \
  --minimize-sno
```

Fit outputs:

```text
outputs/YYYY-MM-DD_HH-MM-SS_<components>_solar_fit/
  results/
    chi2all.csv
    chi2exp.csv
    chi2tgdm.csv
    chi2t12t13.csv
    chi2dmt13.csv
  metadata/
    workflow_snapshot.json
    manifest.json
    runtime_data.json
    smoke_checks.json
    projections/*.json
```

Use `results/*.csv` for ordinary analysis and plotting. Use `metadata/` for
reproducibility, provenance, and debugging records.

### `solar-neutrino scan`

`solar-neutrino scan` runs a one-parameter scan and writes a single compact CSV
table. It is useful for quick checks, demonstrations, and small parameter
studies.
Run `solar-neutrino scan --help` to print the available scan options and
accepted arguments.

Typical one-parameter scan:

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

Required inputs:

- `--component`: component preset to evaluate, such as `low_energy` or `superk`.
- `--scan`: parameter to scan: `s2_13`, `tg`, or `deltam`.
- `--n-points`: number of grid points.
- `--min`, `--max`: scan range for the selected parameter.

Fixed-parameter inputs:

- `--s2-13`: fixed `sin^2(theta13)`, unless `--scan s2_13` is used.
- `--tg`: fixed `tan^2(theta12)`, unless `--scan tg` is used.
- `--deltam`: fixed `Delta m^2_21`, unless `--scan deltam` is used.

Optional inputs:

- `--ff`: fixed B8 flux normalization. Default: `1.0`.
- `--output-dir`: write to a specific output directory instead of an automatic timestamped directory.
- `--progress`: print point-count and elapsed-time updates while evaluating scan points.

Scan outputs:

```text
outputs/YYYY-MM-DD_HH-MM-SS_<component>_<parameter>_scan/
  results/scan.csv
  metadata/config.json
  metadata/summary.json
```

The separate `solar-neutrino-scan` and `solar-neutrino-fit` commands remain
available as compatibility aliases.

## Python API

Use the Python API when you need direct access to intermediate objects or want
to build a custom workflow in a notebook or script.

Recommended public imports:

```python
from solar_neutrino import (
    SolarDriverConfig,
    evaluate_solar_point,
    run_parameter_scan,
    run_solar_fit,
    build_smoke_workflow_config,
    run_controlled_solar_workflow,
    validate_runtime_data,
)
```

The repository uses the standard `src/solar_neutrino/` package layout. Keep
imports rooted at `solar_neutrino`; do not import modules directly from `src`.

For standard one-parameter scans, use `run_parameter_scan(...)`. It accepts
component presets such as `low_energy` and `superk`, scans one of `s2_13`,
`tg`, or `deltam`, and writes `results/scan.csv` plus lightweight metadata.

For workflow/grid fits, use `run_solar_fit(...)`. It accepts component presets
such as `low_energy`, `solar_basic`, and `all_solar`, writes workflow CSV files
under `results/`, and stores provenance records under `metadata/`.

For lower-level work, import from `solar_neutrino.api`,
`solar_neutrino.solar_driver`, `solar_neutrino.workflow_runner`, and
`solar_neutrino.scan_output`.

For testing, validation, and numerical caveats, see the README and
`caveats.md`.
