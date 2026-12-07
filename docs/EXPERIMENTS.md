# Reproducing the electricity-demand forecasts

For the reference CPU run, use Python 3.14.8 on macOS arm64 and install the
[pinned environment](../requirements-reproducible.txt). Run all commands
from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproducible.txt
python -m pip install --no-deps --no-build-isolation .
```

On other platforms use `python -m pip install .`. Package builds and numerical
backends can differ by platform. The forecasts use the
[cleaned data included in the repository](DATA.md).

```bash
python docs/run_electricity_experiment.py --quick --accelerator cpu
```

This command checks all model configurations using the first 1,200 input rows
before lag alignment, two held-out observations, and short fits. The short
chains and neural fits check execution and output alignment.

## Full runs

```bash
python docs/run_electricity_experiment.py --workers 10 --seed 12345 --output results/reference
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
Use `--q` to select one Victoria order. CPU is the default for NHITS, and CPU
training requests deterministic operations. `--workers` runs independent
model configurations in separate processes. Numerical thread counts default
to one per process unless the corresponding environment variables are set.

```bash
python docs/run_electricity_experiment.py gefcom --model nhits
python docs/run_electricity_experiment.py vic_elec --model sartfima --q 0
```

New England uses Maine demand with one-hour lags of squared Maine temperature
and Vermont demand. Victoria uses demand with a one-half-hour temperature lag.
The full runs use 100 held-out points and horizons 1–15. The runner applies the
existing lag alignment and FFT-length convention to all models within each
application. ARFIMA estimates its posterior once on the initial training
window and reuses those draws across every forecast origin. The Whittle
models refit at each origin. Both methods use 10,000 MCMC iterations, 2,000
burn-in iterations, thinning by two, and 900 predictive draws. NHITS fits
for 500 steps per window and horizon, with the aligned covariates supplied
as known future inputs.

## Outputs

Each invocation creates a directory under `results/` with a subdirectory for
each model and order. `--output PATH` sets a specific new output directory.
The top-level `manifest.json` records the run settings, platform, installed
package versions, thread limits, and SHA-256 hashes of the data and source
files. Parallel runs also save a separate log for each configuration.
Each model directory contains:

- `run.json` with model settings, sample sizes, and initial optimizer status for regression models.
- `forecasts.csv` with aligned observations, predictive means, and 80% predictive intervals. `target_row` is the one-based row in the input data, excluding its header.
- `scores.csv` with RMSE and empirical CRPS. Regression models also report negative log-predictive density.
- `initial_posterior_draws.npy` for ARFIMA, containing the draws reused across all forecast origins.

Scores and forecasts use the model remainder scale. See
[data reconstruction](README-data.md) for converting observed demand to
megawatts.

Regenerate the three-panel score plots from the saved results.

```bash
python docs/plot_electricity_results.py results/reference
```

## Comparing with the manuscript

The default local MAP optimizer reproduces the settings of the verification
rerun. Use `--optimizer basin-hopping` to use the global-search method described
in the manuscript. It runs ten basin-hopping steps in full mode and one in
quick mode, using the same starting values and bounds as the local fit.

The GEFCom runner follows the archived scripts and squares lagged Maine
temperature. The manuscript describes squared Vermont demand. The runner also
defaults to the archived implementation's flat prior on the ARTFIMA and
SARTFIMA fractional order. Run the following to use the manuscript's stated
predictor, normal prior on that order, and global search.

```bash
python docs/run_electricity_experiment.py --workers 10 --seed 12345 \
    --optimizer basin-hopping --gefcom-square vermont --fractional-prior-sd 1 \
    --output results/manuscript-settings
```

The archived-code and manuscript settings produce different experiments.
Repeat the same command in the pinned environment to compare reruns. The
historical manuscript scores also depend on the original hardware, optimizer
settings, and posterior draws.

## Verify a repeat run

Run the same configuration twice in the pinned environment and compare the
outputs. GitHub Actions checks the short version on all 15 configurations
with one worker and two workers.

```bash
python docs/run_electricity_experiment.py --quick --workers 1 --output results/check-serial
python docs/run_electricity_experiment.py --quick --workers 2 --output results/check-parallel
python tests/assert_reproducibility.py results/check-serial results/check-parallel
```

The check compares the manifests, ignores the worker count, and requires
byte-identical forecasts, scores, model settings, and saved ARFIMA draws.
Omit `--quick` in both runs to apply the same check to the full experiments.
Comparing with the historical manuscript scores is a separate validation.

## Supplementary simulation

Install the notebook extra with `python -m pip install '.[notebook]'`, then
open the [supplementary notebook](ARTFIMA_supplement_simulations.ipynb) in
JupyterLab and run all cells. It generates its own data and saves figures
and tables under `ARTFIMA_supplement_figures/`. The README preview is the
notebook output `joint_predictive.png`.

## Tests

Install the test extra with `python -m pip install '.[test]'` and run
`python -m pytest -q`.
