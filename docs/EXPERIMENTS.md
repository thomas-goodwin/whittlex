# Reproducing the electricity-demand forecasts

Install WhittleX from the repository root with `python -m pip install '.[test]'`.
Run the forecasts using the [cleaned data included in the repository](DATA.md).

```bash
python docs/run_electricity_experiment.py --quick
```

This command checks all model configurations using the first 1,200 input rows
before lag alignment, two held-out observations, and short fits. The short
chains and neural fits check execution and output alignment.

## Full runs

```bash
python docs/run_electricity_experiment.py
```

| Application | Regression error models | Orders | Neural benchmark |
| --- | --- | --- | --- |
| New England | ARMA, ARFIMA, ARTFIMA | `p=2, q=1` | NHITS |
| Victoria | ARMA, ARFIMA, ARTFIMA, SARMA, SARTFIMA | `p=2, q=0` and `p=2, q=1` | NHITS, run once |

ARFIMA uses Gaussian likelihood evaluation for the model's Toeplitz covariance
via Levinson recursion. The other regression models use the Whittle likelihood.
The seasonal Victoria models add a seasonal MA term at lag 48. Gaussian
likelihood evaluation grows quadratically with training length in this
implementation. The full ARFIMA runs can take substantially longer than
the Whittle runs.

To run one application or model, pass the application name and `--model`.
Use `--q` to select one Victoria order, `--accelerator cpu` for CPU-only NHITS
runs, and `--seed` to change the default seed of 12345.

```bash
python docs/run_electricity_experiment.py gefcom --model nhits
python docs/run_electricity_experiment.py vic_elec --model sartfima --q 0
```

New England uses Maine demand with one-hour lags of squared Maine temperature
and Vermont demand. Victoria uses demand with a one-half-hour temperature lag.
The full runs use 100 held-out points and horizons 1–15. The runner applies the
existing lag alignment and FFT-length convention to all models within each
application. The regression models refit at each origin using 10,000 MCMC
iterations, 2,000 burn-in iterations, thinning by two, and 900 predictive
draws. NHITS fits for 500 steps per window and horizon, with the aligned
covariates supplied as known future inputs.

## Outputs

Each invocation creates a directory under `results/` with a subdirectory for
each model and order. `--output PATH` sets a specific new output directory.
Each model directory contains:

- `run.json` with model settings, sample sizes, and initial optimizer status for regression models.
- `forecasts.csv` with aligned observations, predictive means, and 80% predictive intervals. `target_row` is the one-based row in the input data, excluding its header.
- `scores.csv` with RMSE and empirical CRPS. Regression models also report negative log-predictive density.

Scores and forecasts use the model remainder scale. See
[data reconstruction](README-data.md) for converting observed demand to
megawatts.

The [supplementary notebook](ARTFIMA_supplement_simulations.ipynb) and the
[Victoria prior sensitivity](revision/vic_prior_sensitivity.py) and
[ARFIMA sensitivity](revision/arfima_sensitivity.py) scripts are separate
experiments.
