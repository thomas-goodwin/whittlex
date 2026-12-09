# DLR-ARTFIMA

Code and cleaned data for *Dynamic linear regression models for forecasting
time series with semi long memory errors* by Thomas Goodwin, Matias Quiroz,
and Robert Kohn. [Read the paper on arXiv](https://arxiv.org/abs/2408.09096).

DLR-ARTFIMA fits Bayesian dynamic linear regression models with ARMA, ARFIMA,
and ARTFIMA errors. It supports frequency-domain inference with the Whittle
likelihood, time-domain likelihood comparisons, and probabilistic forecasts.

## Quick start

Clone the repository and install DLR-ARTFIMA in a Python 3.10+ virtual
environment. The commands below use a macOS or Linux shell.

```bash
git clone https://github.com/thomas-goodwin/dlr_artfima.git
cd dlr_artfima
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Fit a simulated series and check that the MAP optimizer converges and the
posterior draws are finite.

```bash
python docs/simulated_example.py --train-size 1200 --mcmc 200 --burn-in 50 --no-plots
```

### Optional SuperGauss acceleration

With R installed, add the Python bridge and install SuperGauss into an R
library visible to that R installation.

```bash
python -m pip install '.[gaussian]'
Rscript -e 'install.packages("SuperGauss", repos="https://cloud.r-project.org")'
```

The electricity experiment's exact ARFIMA likelihood uses SuperGauss when
available and falls back to the original SciPy implementation otherwise.
It also uses SciPy when the fast positive-definiteness check is inconclusive.
For a project-local R library, set `R_LIBS_USER` to its absolute path before
running Python. SuperGauss source builds require FFTW. To select SciPy
explicitly in Python, use `GaussianARFIMA(data, model, use_supergauss=False)`.

## Reproduce the forecasting experiments

The cleaned New England (GEFCom) and Victoria electricity-demand series are
included. Run a reduced CPU check across the forecast model configurations
from the repository root.

```bash
python docs/run_electricity_experiment.py --quick --accelerator cpu
```

Run the full experiment with the default seed and up to ten workers.

```bash
python docs/run_electricity_experiment.py --workers 10 --seed 12345 --output results/reference
python docs/plot_electricity_results.py results/reference
```

Each run saves forecasts, scores, and a manifest with the settings and hashes
of its inputs and source files. See the [experiment guide](docs/EXPERIMENTS.md)
for the pinned environment, model orders, and reproducibility checks.

| Workflow | Where to start |
| --- | --- |
| Inspect the cleaned series and model inputs | [Data guide](docs/DATA.md) |
| Reconstruct observed demand in megawatts | [Data reconstruction](docs/README-data.md) |
| Explore error covariance, regression estimates, and forecasts | [Supplementary notebook](docs/ARTFIMA_supplement_simulations.ipynb) |
| Run a rolling NHITS forecast on simulated data | [NHITS example](docs/forecasting_neural_models_sliding_window_example.py) |
| Reproduce the sensitivity analyses | [ARFIMA sensitivity](docs/revision/arfima_sensitivity.py) · [Victoria prior sensitivity](docs/revision/vic_prior_sensitivity.py) |

Install the notebook extra with `python -m pip install '.[notebook]'` and open
the supplementary notebook in JupyterLab. Run the simulated NHITS example
with `python docs/forecasting_neural_models_sliding_window_example.py --accelerator cpu`.

### Download the original data

- [New England GEFCom2017 data](https://raw.githubusercontent.com/camroach87/gefcom2017data/master/data/gefcom.rda)
- [Victoria `vic_elec` data](https://raw.githubusercontent.com/tidyverts/tsibbledata/master/data/vic_elec.rda)

### Supplementary simulation

The notebook compares joint predictive distributions under ARTFIMA and ARMA
errors. The contours show 50%, 80%, and 95% probability regions.

![Joint predictive contours for ARTFIMA and ARMA across three simulated datasets and three parameter settings](docs/figures/joint-predictive.png)

## Run the tests

```bash
python -m pip install '.[test]'
python -m pytest -q
```

## Cite this work

Cite the paper when referencing the methods or results. Software citation
metadata is available in [CITATION.cff](CITATION.cff).

## License

Original DLR-ARTFIMA material is available under the [MIT License](LICENSE).
See the [third-party notices](THIRD_PARTY_NOTICES.md) for source attributions.
