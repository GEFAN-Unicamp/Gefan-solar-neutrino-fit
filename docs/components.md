# Fit Components

`solar-neutrino fit --components` selects which solar-neutrino experimental
contributions enter the fit. The option accepts either an atomic component or
a combined preset.

Atomic components are the individual experiment classes that can be combined
explicitly: `low_energy`, `sno`, `borexino`, and `superk`. Combined presets are
named shortcuts for common selections. Use combined presets alone; use atomic
component names for custom combinations.

## Atomic Components

### `low_energy`

The `low_energy` component represents low-energy solar-neutrino rate
constraints, including gallium and chlorine/Homestake-style inputs.

At a high level, the workflow computes solar survival probabilities on the
rate grid, folds them with solar source spectra and detector cross-section
tables, and evaluates low-energy integrated-rate predictions. It contributes a
low-energy rate chi-square term, shown as `chi2_low_energy` in component CSV
outputs and as `Low-energy rates` in the terminal summary.

Runtime tables include low-energy gallium and chlorine cross sections, solar
source spectra such as pp, CNO, B8, and hep, solar density/production tables,
and Earth-regeneration inputs when required by the workflow.

Relevant CLI options:

- `--ff`: fixed B8 flux normalization when B8 minimization is disabled.
- `--minimize-b8`, `--propagate-b8`, and `--b8-max-steps`: optional B8
  normalization search controls.

### `sno`

The `sno` component represents the SNO three-phase input used by the Python
SNO workflow.

The workflow computes SNO component arrays from solar and Earth probabilities
and the SNO three-phase table. SNO has a nuisance-parameter fitting layer. When
`--minimize-sno` is enabled, the Python SNO minimizer fits the SNO nuisance
parameters before computing the SNO chi-square contribution. The fitted
parameters are reported as `rsno`; here `rsno` denotes the SNO nuisance
parameter vector used by the SNO detector model.

SNO contributes a SNO chi-square term, shown as `chi2_sno` in component CSV
outputs and as `SNO` in the terminal summary. It can be used alone or combined
with other atomic components.

Runtime tables include the SNO three-phase detector table, solar
density/production tables, and Earth-regeneration inputs.

Relevant CLI options:

- `--minimize-sno`: enables Python SNO nuisance-parameter minimization.
- `--ff`: B8 flux normalization used in SNO chi-square evaluation.
- `--minimize-b8`, `--propagate-b8`, and `--b8-max-steps`: optional B8
  normalization search controls.

### `borexino`

The `borexino` component refers to the high-energy Borexino solar-neutrino
component implemented in this package.

The workflow computes B8/hep high-energy Borexino probability inputs, folds
them with Borexino electron/muon response tables and B8/hep spectra, and
computes the Borexino high-energy rate prediction. It contributes the
`borexino_high_energy` chi-square term, shown as
`chi2_borexino_high_energy` in component CSV outputs and as `Borexino HE` in
the terminal summary.

Runtime tables include Borexino high-energy response tables, B8 and hep solar
spectra, solar density/production tables, and Earth-regeneration inputs.

Relevant CLI options:

- `--ff`: fixed B8 flux normalization when B8 minimization is disabled.
- `--minimize-b8`, `--propagate-b8`, and `--b8-max-steps`: optional B8
  normalization search controls.

### `superk`

The `superk` component represents Super-K solar-neutrino constraints. The
implemented workflow includes SK-I, SK-III, and SK-IV contributions.

The workflow computes Super-K B8/hep probability grids with day/night and
profile structure, folds them with Super-K detector response and spectrum
tables, and evaluates the Super-K chi-square terms. The terminal summary may
show the subcomponents as `SK-I`, `SK-III`, and `SK-IV`. Component CSV outputs
may aggregate them under `chi2_superk`.

Runtime tables include SK-I, SK-III, and SK-IV electron/muon response tables,
B8 and hep solar spectra, solar density/production tables, and
Earth-regeneration inputs.

Super-K can be computationally heavier than the simpler rate components
because its calculations include spectral, zenith/profile, and multi-phase
detector structure.

Relevant CLI options:

- `--ff`: fixed B8 flux normalization when B8 minimization is disabled.
- `--minimize-b8`, `--propagate-b8`, and `--b8-max-steps`: optional B8
  normalization search controls.

## B8 Normalization

The fit workflow uses `ff` as the B8 flux-normalization value passed through
the component calculations. Output summaries may also refer to `fB / ff`;
these names refer to the same fitted or fixed B8 normalization concept in this
workflow.

CLI controls:

- `--ff`: initial or fixed B8 flux normalization. The default is `1.0`.
- `--minimize-b8`: enables the one-dimensional B8 normalization search.
- `--propagate-b8`: when B8 minimization is enabled, uses the previous point's
  B8 best value as the next point's initial value.
- `--b8-max-steps`: limits the stepping evaluations used by the B8
  normalization search.

If B8 minimization is disabled, `ff` is fixed by `--ff`.

## Presets And Combinations

Existing combined presets are:

- `solar_basic`: `low_energy` + `sno`.
- `all_solar`: `low_energy` + `sno` + `borexino` + `superk`.

Use combined presets alone:

```bash
solar-neutrino fit --components solar_basic ...
solar-neutrino fit --components all_solar ...
```

For custom combinations, list atomic component names:

```bash
solar-neutrino fit --components sno,superk ...
solar-neutrino fit --components low_energy,borexino ...
solar-neutrino fit --components sno superk ...
```

Do not mix combined presets with atomic component names. For example, prefer
`--components all_solar` or an explicit atomic list rather than
`--components all_solar,sno`.

## Output Interpretation

Fit workflow outputs are written under the chosen output directory:

- `results/chi2all.csv`: total solar chi-square rows for each grid point.
- `results/chi2exp.csv`: component chi-square columns for each grid point.
- `results/chi2tgdm.csv`, `results/chi2t12t13.csv`, and
  `results/chi2dmt13.csv`: projection CSV files.
- `metadata/`: workflow snapshot, manifest, runtime-data summary, smoke
  checks, and projection metadata.

Component chi-square columns may include:

- `chi2_low_energy`
- `chi2_sno`
- `chi2_borexino_high_energy`
- `chi2_superk`

The terminal summary may display Super-K subcomponents separately as `SK-I`,
`SK-III`, and `SK-IV`.
