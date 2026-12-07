# WhittleX

WhittleX fits Bayesian dynamic linear regression models with ARMA, ARFIMA, and
ARTFIMA errors. It includes frequency-domain inference with the Whittle
likelihood, Gaussian likelihood comparisons, and examples of probabilistic
time-series forecasting.

## Get started

From the repository root, create a virtual environment with Python 3.10 or
later and install the package. Python 3.14 is used in CI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
```

Run the synthetic example for a short MAP fit and posterior sampling check.
The script checks that optimization converges and the posterior draws are finite.

```bash
python docs/simulated_example.py --train-size 1200 --mcmc 200 --burn-in 50 --no-plots
python -m pytest -q
```

## Examples

| Workflow | Entry point | Inputs |
| --- | --- | --- |
| Whittle inference and posterior sampling | [Simulated example](docs/simulated_example.py) | Generated series |
| Rolling probabilistic forecasting with NHITS | [NHITS example](docs/forecasting_neural_models_sliding_window_example.py) | Generated series and known covariates |
| Effect of error covariance on regression and forecasts | [Supplementary notebook](docs/ARTFIMA_supplement_simulations.ipynb) | Generated series |
| ARFIMA sensitivity reconstruction | [Sensitivity script](docs/revision/arfima_sensitivity.py) | Generated series with an optional user-supplied regressor |
| Electricity-demand forecasting | [Experiment commands](docs/EXPERIMENTS.md) | Included cleaned New England and Victorian series |

Run the rolling NHITS example with `python docs/forecasting_neural_models_sliding_window_example.py --accelerator cpu`. It writes forecasts to `results/simulated_neural_forecasts.csv`. Install the notebook extra with `python -m pip install '.[notebook]'` and launch `jupyter lab` to run the supplementary simulation.

See [data reconstruction](docs/README-data.md) to recover observed demand in
megawatts or rebuild the GEFCom training CSV from the legacy files.

## Citation

See [CITATION.cff](CITATION.cff) for software citation metadata. The associated
research manuscript is *Dynamic linear regression models for forecasting time
series with semi-long memory errors* by Thomas Goodwin, Matias Quiroz, and
Robert Kohn.

## License

Original WhittleX material is available under the [MIT License](LICENSE).
See the [third-party notices](THIRD_PARTY_NOTICES.md) for source attributions.
