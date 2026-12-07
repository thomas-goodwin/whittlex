"""Run the electricity-demand forecast models from the paper."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
import torch

from whittlex.data import Data
from whittlex.forecasting import LPDS_rolling_window
from whittlex.likelihoods import GaussianARFIMA, Whittle
from whittlex.models import DLR_ARTFIMA
from whittlex.utils import crps_empirical


DOCS = Path(__file__).resolve().parent


def load_data(dataset, quick, ntest):
    if dataset == "gefcom":
        columns = ["maine_demand", "maine_temp", "vt_demand"]
        series = pd.read_csv(
            DOCS / "gefcom/gefcom_data_cleaned.csv", usecols=columns,
            nrows=1200 if quick else 124200,
        )
        demand, temperature, vermont = series[columns].to_numpy().T
        predictors = [temperature**2, vermont]
    else:
        nrows = 1200 if quick else 50200
        demand, temperature = [
            np.loadtxt(DOCS / "vic_elec" / filename, usecols=1, max_rows=nrows)
            for filename in ("vic_demand_cleaned.txt", "vic_temp_cleaned.txt")
        ]
        predictors = [temperature]
    return Data(y=demand, xs=predictors, lagged_predictors=True, ntest=ntest)


def fit_regression(likelihood_class, data, model, quick):
    likelihood = likelihood_class(data, model)
    initial = np.zeros(model.n_params)
    initial[:model.k] = np.linalg.lstsq(data.xs.T, data.y, rcond=None)[0]
    residuals = data.y - data.xs.T @ initial[:model.k]
    initial[-1] = np.log(np.var(residuals))
    if model.lambda_bool:
        initial[model.k + model.p:model.k + model.p + 2] = [0.1, np.log(0.05)]

    # Bound reflection coefficients to the interior of the stationary/invertible region.
    bounds = [(None, None)] * model.n_params
    ma_start = model.k + model.p + int(model.d_bool) + int(model.lambda_bool)
    for start, count in ((model.k, model.p), (ma_start, model.q + model.P + model.Q)):
        bounds[start:start + count] = [(-0.999, 0.999)] * count
    fit = likelihood.fit(
        x0=initial, print_res=False, save_res=False, bounds=bounds,
        approx_grad=likelihood_class is GaussianARFIMA,
        options={"maxiter": 100 if quick else 1000},
    )
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Regression optimization produced a non-finite fit: {fit.message}")
    if not fit.success:
        print(f"Optimizer reported: {fit.message}", flush=True)
    return fit


def run_nhits(data, horizons, args):
    from neuralforecast.losses.pytorch import DistributionLoss
    from neuralforecast.models import NHITS
    from whittlex.neural_forecasting import sliding_window_NeuralForecast

    covariates = [f"x{i + 1}" for i in range(data.n_predictors)]
    frame = pd.DataFrame(data.xs_full.T, columns=covariates)
    frame["y"] = data.y_full
    frame["ds"] = np.arange(1, len(frame) + 1)
    frame["unique_id"] = 1

    forecasts, _ = sliding_window_NeuralForecast(
        horizons, NHITS, frame, data.ntest, future_exog_list=covariates,
        n_epochs=args.steps,
        model_kwargs={
            "accelerator": "cpu" if args.quick else args.accelerator,
            "devices": 1,
            "input_size": 50,
            "loss": DistributionLoss(distribution="Normal", return_params=True),
            "random_seed": args.seed,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "logger": False,
        },
    )
    means, samples = [], []
    rng = np.random.default_rng(args.seed)
    for horizon in horizons:
        final_steps = pd.DataFrame([forecast.iloc[-1] for forecast in forecasts if len(forecast) == horizon])
        offset = horizon - 1
        np.testing.assert_array_equal(final_steps["y_test_true"], data.y_test[offset:])
        loc = final_steps["NHITS-loc"].to_numpy()
        scale = final_steps["NHITS-scale"].to_numpy()
        means.append(loc)
        samples.append(rng.normal(loc, scale, size=(args.samples, len(loc))))
    return means, samples


def write_forecasts(output, data, horizons, means, samples, log_densities=None):
    forecast_rows, scores = [], []
    for i, horizon in enumerate(horizons):
        offset = horizon - 1
        truth = data.y_test[offset:]
        mean = means[i]
        draws = samples[i]
        if not all(np.isfinite(values).all() for values in (truth, mean, draws)):
            raise RuntimeError(f"Non-finite forecast at horizon {horizon}")
        lower, upper = np.quantile(draws, [0.1, 0.9], axis=0)
        row = {
            "horizon": horizon,
            "n_forecasts": len(truth),
            "rmse": np.sqrt(np.mean((truth - mean)**2)),
            "crps": crps_empirical(torch.as_tensor(draws), torch.as_tensor(truth)).mean().item(),
        }
        if log_densities is not None:
            values = log_densities[i]
            if not np.isfinite(values).all():
                raise RuntimeError(f"Non-finite predictive density at horizon {horizon}")
            row["negative_lpds"] = -np.mean(logsumexp(values, axis=0) - np.log(values.shape[0]))
        scores.append(row)
        forecast_rows.append(pd.DataFrame({
            "horizon": horizon, "origin": np.arange(1, len(truth) + 1),
            "target_row": data.T + 2 + np.arange(offset, data.ntest),
            "observed": truth, "mean": mean, "lower_80": lower, "upper_80": upper,
        }))
    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    pd.concat(forecast_rows, ignore_index=True).to_csv(output / "forecasts.csv", index=False)


MODELS = {
    "gefcom": ("arma", "arfima", "artfima", "nhits"),
    "vic_elec": ("arma", "arfima", "artfima", "sarma", "sartfima", "nhits"),
}


def run_model(output, dataset, model_name, q, data, args):
    np.random.seed(args.seed)
    horizons = np.arange(1, min(data.ntest, 15) + 1)
    suffix = model_name if model_name == "nhits" else f"{model_name}_p{args.p}_q{q}"
    model_output = output / f"{dataset}_{suffix}"
    model_output.mkdir()
    print(f"Running {dataset} {suffix}", flush=True)
    settings = {
        "dataset": dataset, "model": model_name, "quick": args.quick, "seed": args.seed,
        "n_train": data.T, "n_test": data.ntest, "horizons": horizons.tolist(),
        "predictive_samples": args.samples,
    }

    if model_name == "nhits":
        settings.update(training_steps=args.steps, accelerator="cpu" if args.quick else args.accelerator)
        means, samples = run_nhits(data, horizons, args)
        write_forecasts(model_output, data, horizons, means, samples)
    else:
        tempered = model_name in {"artfima", "sartfima"}
        seasonal = model_name in {"sarma", "sartfima"}
        likelihood_class = GaussianARFIMA if model_name == "arfima" else Whittle
        model = DLR_ARTFIMA(
            k=data.n_predictors, p=args.p, q=q, d_bool=tempered or model_name == "arfima",
            lambda_bool=tempered, P=0, Q=int(seasonal), seasonal_lag=48 if seasonal else 0,
        )
        settings.update(
            p=args.p, q=q, seasonal_ma=model.Q, seasonal_lag=model.seasonal_lag,
            likelihood="gaussian" if model_name == "arfima" else "whittle",
            mcmc_iterations=args.iterations, burn_in=args.burn_in, thinning=args.thin,
        )
        fit = fit_regression(likelihood_class, data, model, args.quick)
        settings.update(optimizer_converged=bool(fit.success), map_parameters=fit.x.tolist())
        log_densities, samples, means, _ = LPDS_rolling_window(
            model, data, hs=horizons, x0=fit.x, n_samples=args.samples,
            n_mcmc=args.iterations, burn_in=args.burn_in, thin=args.thin, return_mean_var=True,
            likelihood_class=likelihood_class,
        )
        write_forecasts(
            model_output, data, horizons, [mean.mean(axis=0) for mean in means], samples, log_densities,
        )
    (model_output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=("all", *MODELS), default="all")
    parser.add_argument("--model", choices=("all", *MODELS["vic_elec"]), default="all")
    parser.add_argument("--p", type=int, default=2)
    parser.add_argument("--q", type=int)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu", "mps"), default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Use a data subset and short fits to check execution")
    args = parser.parse_args()
    if args.dataset != "all" and args.model != "all" and args.model not in MODELS[args.dataset]:
        parser.error(f"{args.model} is not a model for {args.dataset}")
    if args.p < 0 or (args.q is not None and args.q < 0):
        parser.error("p and q must be non-negative")

    args.ntest = 2 if args.quick else 100
    args.steps = 5 if args.quick else 500
    args.iterations = 40 if args.quick else 10000
    args.burn_in = 10 if args.quick else 2000
    args.thin = 2
    args.samples = 4 if args.quick else 900
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or Path("results") / f"electricity_{run_id}"
    output.mkdir(parents=True)

    datasets = MODELS if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        data = load_data(dataset, args.quick, args.ntest)
        orders = (args.q,) if args.q is not None else ((0, 1) if dataset == "vic_elec" else (1,))
        for model_name in MODELS[dataset]:
            if args.model not in {"all", model_name}:
                continue
            for q in (None,) if model_name == "nhits" else orders:
                run_model(output, dataset, model_name, q, data, args)
    print(f"Saved forecast results to {output}")


if __name__ == "__main__":
    main()
