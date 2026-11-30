# blssbench

Reference scenarios and scoring for life support mass-balance models.

Status: version 0.1.0. Two models have been run against it: `closedloop`, which shares an author with the benchmark, and libRoadRunner, an independent third-party engine. No outside group has reviewed the scenarios or submitted results.

## Purpose

Life support simulators differ in structure and scope, which makes their outputs hard to compare. This suite fixes nine small problems with exact solutions. A model that reproduces them has shown that its integration and its element bookkeeping are correct. The suite tests numerics and accounting. It does not test physiological or engineering realism, and its parameter values are arbitrary.

## Scenarios

| Id | Process | What it tests |
|---|---|---|
| `s1_first_order_transfer` | First-order transfer between two compartments | Integration accuracy |
| `s2_reversible_exchange` | Opposing first-order fluxes | Approach to a steady state |
| `s3_nitrification_chain` | NH4+ to NO2- to NO3- with O2, H+, and H2O | Sequential reactions; N, O, H, and charge balance |
| `s4_import_with_loss` | Constant import, first-order export | Boundary flux accounting |
| `s5_buffer_drawdown` | Zero-order respiration from a stored buffer | Stoichiometric bookkeeping |
| `s6_saturating_uptake` | Michaelis-Menten uptake | Nonlinear kinetics, against a Lambert W closed form |
| `s7_recirculating_biofilter` | Tank and biofilter with ammonium loading and nitrification | Coupled transport, reaction, and boundary input, against a matrix exponential |
| `s8_logistic_growth` | Logistic growth drawing on a feed stock | Self-limiting growth, as in fish or crop growth curves |
| `s9_exponential_uptake` | Uptake proportional to accumulated plant nutrient | Biomass-driven nutrient drawdown |

Each scenario is a JSON file in `scenarios/` giving species, element composition, initial stocks, processes, rate laws, parameters, and the required output time grid. Amounts are in mol. The time unit is arbitrary.

## Submission format

`stocks`: a CSV with the columns `scenario`, `time`, `compartment`, `species`, `amount`, reported on each scenario's time grid.

`boundary`: a CSV with the columns `scenario`, `time`, `species`, `cumulative`, giving cumulative net import. It is required for the open scenarios, `s4_import_with_loss` and `s7_recirculating_biofilter`.

## Scoring

```
pip install -e ".[test]"
python -m blssbench my_stocks.csv --boundary my_boundary.csv --model "my model 1.0"
```

| Metric | Definition | Limit to pass |
|---|---|---|
| Accuracy | Largest normalized RMSE over all series in the scenario | 1e-3 |
| Conservation | Largest relative departure of element inventory change from cumulative boundary flux | 1e-6 |

Conservation is computed from the submission alone, so it measures the internal consistency of the model output. The limits are initial choices and are open to revision.

## Results

### closedloop 0.1.0

| Scenario | Accuracy (max NRMSE) | Conservation (max relative residual) | Result |
|---|---|---|---|
| `s1_first_order_transfer` | 3.28e-11 | 1.78e-16 | pass |
| `s2_reversible_exchange` | 3.01e-11 | 1.78e-16 | pass |
| `s3_nitrification_chain` | 7.22e-11 | 1.78e-16 | pass |
| `s4_import_with_loss` | 3.88e-11 | 0.00e+00 | pass |
| `s5_buffer_drawdown` | 4.16e-17 | 0.00e+00 | pass |
| `s6_saturating_uptake` | 1.39e-10 | 1.78e-16 | pass |
| `s7_recirculating_biofilter` | 2.14e-09 | 8.36e-16 | pass |
| `s8_logistic_growth` | 6.20e-11 | 1.16e-16 | pass |
| `s9_exponential_uptake` | 1.18e-10 | 3.52e-16 | pass |

### libRoadRunner 2.11.0

| Scenario | Accuracy (max NRMSE) | Conservation (max relative residual) | Result |
|---|---|---|---|
| `s1_first_order_transfer` | 2.81e-11 | 3.20e-15 | pass |
| `s2_reversible_exchange` | 2.99e-11 | 1.95e-15 | pass |
| `s3_nitrification_chain` | 2.19e-11 | 7.11e-15 | pass |
| `s4_import_with_loss` | 6.10e-11 | 9.13e-15 | pass |
| `s5_buffer_drawdown` | 2.88e-16 | 5.33e-16 | pass |
| `s6_saturating_uptake` | 6.76e-11 | 2.13e-15 | pass |
| `s7_recirculating_biofilter` | 4.80e-11 | 2.09e-15 | pass |
| `s8_logistic_growth` | 1.67e-10 | 9.32e-16 | pass |
| `s9_exponential_uptake` | 4.85e-10 | 1.64e-15 | pass |

Reproduce with `python -m blssbench.closedloop_adapter results/closedloop` and `python -m blssbench.roadrunner_adapter results/roadrunner`. Both adapters read only the scenario files.

libRoadRunner is an SBML simulation engine developed independently of this benchmark. Its adapter translates each scenario to an Antimony model. Agreement between it, `closedloop`, and the closed forms shows that the scenario files are unambiguous enough for a second implementation to reproduce.

## Leaderboard

`python -m blssbench.leaderboard` scores every directory in `submissions/` and writes `docs/index.html` and `docs/leaderboard.json`. `SUBMITTING.md` describes how to add a model. The page ranks by scenarios passed, then by worst accuracy. Both current entries were produced by the author with adapters in this repository. No outside group has submitted.

## Verification of the references

- Every reference solution conserves each element and charge to within 1e-12 mol.
- The solutions for `s3`, `s4`, and `s6` through `s9` match an independent numerical integration to within 1e-8 mol.
- A deliberately inaccurate submission fails accuracy only, and a deliberately leaky one fails conservation.

## Not included

An adapter for SIMOC, scenarios with physiological parameter sets, coupled nonlinear systems without closed forms, and energy or pressure balances.

## License

MIT.
