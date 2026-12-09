"""Run the electricity-demand forecast models from the paper."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from functools import partial
from hashlib import sha256
from importlib.metadata import distributions
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform

THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
for variable in THREAD_VARIABLES:
    os.environ.setdefault(variable, "1")

from autograd import grad
import numpy as np
import pandas as pd
from scipy.optimize import basinhopping
from scipy.special import logsumexp
import torch

import dlr_artfima
from dlr_artfima.adaptive_mcmc import AdaptiveOptimalScaling_MH
from dlr_artfima.data import Data
from dlr_artfima.forecasting import LPDS_rolling_window, LPDS_rolling_window_no_estimation
from dlr_artfima.likelihoods import GaussianARFIMA, Whittle
from dlr_artfima.models import DLR_ARTFIMA
from dlr_artfima.utils import crps_empirical


DOCS = Path(__file__).resolve().parent
INPUT_FILES = {
    "gefcom": ("gefcom/gefcom_data_cleaned.csv",),
    "vic_elec": (
        "vic_elec/vic_demand_cleaned.txt",
        "vic_elec/vic_temp_cleaned.txt",
        "vic_elec/sum_of_trends_cleaned.txt",
    ),
}


def load_data(dataset, quick, ntest, gefcom_square="temperature"):
    if dataset == "gefcom":
        columns = ["maine_demand", "maine_temp", "vt_demand"]
        series = pd.read_csv(
            DOCS / INPUT_FILES[dataset][0], usecols=columns,
            nrows=1200 if quick else 124200,
        )
        demand, temperature, vermont = series[columns].to_numpy().T
        predictors = [temperature**2, vermont] if gefcom_square == "temperature" else [temperature, vermont**2]
    else:
        nrows = 1200 if quick else 50200
        demand, temperature = [
            np.loadtxt(DOCS / filename, usecols=1, max_rows=nrows)
            for filename in INPUT_FILES[dataset][:2]
        ]
        predictors = [temperature]
    return Data(y=demand, xs=predictors, lagged_predictors=True, ntest=ntest)


class TemperedWhittle(Whittle):
    """Whittle posterior with a normal prior on the tempered fractional order."""

    def __init__(self, data, model, *, fractional_prior_sd):
        super().__init__(data, model)
        self.fractional_prior_sd = fractional_prior_sd

    def logprior(self, params):
        d = params[self.model.k + self.model.p]
        sd = self.fractional_prior_sd
        return super().logprior(params) - 0.5 * (d / sd)**2 - np.log(sd * np.sqrt(2 * np.pi))


def fit_regression(likelihood_class, data, model, args):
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
    numerical_gradient = likelihood_class is GaussianARFIMA
    options = {"maxiter": 100 if args.quick else 1000}
    invalid_objective = 1e100
    if args.optimizer == "basin-hopping":
        if numerical_gradient and model.d_bool:
            # Step outside the near-zero ARMA shortcut after transforming d.
            options["eps"] = np.full(model.n_params, 1e-8)
            options["eps"][model.k + model.p] = 1e-6

        def objective(params):
            if not numerical_gradient:
                return -likelihood.logpost(params)
            # Finite differences need a finite value for invalid Gaussian trials.
            if not np.isfinite(params).all():
                return invalid_objective
            try:
                value = -likelihood.logpost(params)
            except (FloatingPointError, np.linalg.LinAlgError):
                return invalid_objective
            return value if np.isfinite(value) else invalid_objective

        search = basinhopping(
            objective, initial, niter=1 if args.quick else 10,
            minimizer_kwargs={
                "method": "L-BFGS-B", "bounds": bounds, "options": options,
                "jac": None if numerical_gradient else grad(objective),
            },
            seed=args.seed,
        )
        fit = search.lowest_optimization_result
    else:
        fit = likelihood.fit(
            x0=initial, print_res=False, save_res=False, bounds=bounds,
            approx_grad=numerical_gradient, options=options,
        )
    if (
        not np.isfinite(fit.fun) or not np.isfinite(fit.x).all()
        or (args.optimizer == "basin-hopping" and fit.fun >= invalid_objective)
    ):
        raise RuntimeError(f"Regression optimization produced a non-finite fit: {fit.message}")
    if not fit.success:
        print(f"Optimizer reported: {fit.message}", flush=True)
    return fit


def run_nhits(data, horizons, args):
    from neuralforecast.losses.pytorch import DistributionLoss
    from neuralforecast.models import NHITS
    from dlr_artfima.neural_forecasting import sliding_window_NeuralForecast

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
            "deterministic": args.accelerator == "cpu" or args.quick,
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


def model_directory(dataset, model, p, q):
    suffix = model if model == "nhits" else f"{model}_p{p}_q{q}"
    return f"{dataset}_{suffix}"


def run_model(output, dataset, model_name, q, data, args):
    np.random.seed(args.seed)
    horizons = np.arange(1, min(data.ntest, 15) + 1)
    name = model_directory(dataset, model_name, args.p, q)
    model_output = output / name
    model_output.mkdir()
    print(f"Running {name}", flush=True)
    settings = {
        "dataset": dataset, "model": model_name, "quick": args.quick, "seed": args.seed,
        "n_train": data.T, "n_test": data.ntest, "horizons": horizons.tolist(),
        "predictive_samples": args.samples,
    }
    if dataset == "gefcom":
        settings["squared_predictor"] = args.gefcom_square

    if model_name == "nhits":
        settings.update(training_steps=args.steps, accelerator="cpu" if args.quick else args.accelerator)
        means, samples = run_nhits(data, horizons, args)
        write_forecasts(model_output, data, horizons, means, samples)
    else:
        tempered = model_name in {"artfima", "sartfima"}
        seasonal = model_name in {"sarma", "sartfima"}
        likelihood_class = GaussianARFIMA if model_name == "arfima" else Whittle
        if tempered and args.fractional_prior_sd is not None:
            likelihood_class = partial(TemperedWhittle, fractional_prior_sd=args.fractional_prior_sd)
        model = DLR_ARTFIMA(
            k=data.n_predictors, p=args.p, q=q, d_bool=tempered or model_name == "arfima",
            lambda_bool=tempered, P=0, Q=int(seasonal), seasonal_lag=48 if seasonal else 0,
        )
        settings.update(
            p=args.p, q=q, seasonal_ma=model.Q, seasonal_lag=model.seasonal_lag,
            likelihood="gaussian" if model_name == "arfima" else "whittle",
            optimizer=args.optimizer,
            mcmc_iterations=args.iterations, burn_in=args.burn_in, thinning=args.thin,
        )
        if tempered:
            settings["fractional_prior_sd"] = args.fractional_prior_sd
        fit = fit_regression(likelihood_class, data, model, args)
        settings.update(optimizer_converged=bool(fit.success), map_parameters=fit.x.tolist())
        if model_name == "arfima":
            likelihood = likelihood_class(data, model)
            sampler = AdaptiveOptimalScaling_MH(
                likelihood.logpost, dim=model.n_params, x0=fit.x, sigma0=1e-5,
            )
            settings["posterior_fit"] = "initial_window_only"
            (model_output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
            print("Sampling the ARFIMA posterior on the initial training window", flush=True)
            draws = sampler.run(args.iterations, burn_in=args.burn_in, thin=args.thin, n_disp=1000)
            np.save(model_output / "initial_posterior_draws.npy", draws)
            log_densities, samples, means, _ = LPDS_rolling_window_no_estimation(
                model, data, hs=horizons, draws=draws, n_samples=args.samples, return_mean_var=True,
            )
        else:
            settings["posterior_fit"] = "each_window"
            log_densities, samples, means, _ = LPDS_rolling_window(
                model, data, hs=horizons, x0=fit.x, n_samples=args.samples,
                n_mcmc=args.iterations, burn_in=args.burn_in, thin=args.thin, return_mean_var=True,
                likelihood_class=likelihood_class,
            )
        write_forecasts(
            model_output, data, horizons, [mean.mean(axis=0) for mean in means], samples, log_densities,
        )
    (model_output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")


def run_worker(output, dataset, model, q, args):
    name = model_directory(dataset, model, args.p, q)
    with (output / "logs" / f"{name}.log").open("w", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            data = load_data(dataset, args.quick, args.ntest, args.gefcom_square)
            run_model(output, dataset, model, q, data, args)


def write_manifest(output, args, jobs):
    data_files = {
        name: sha256((DOCS / name).read_bytes()).hexdigest()
        for dataset in sorted({dataset for dataset, _, _ in jobs})
        for name in INPUT_FILES[dataset]
    }
    source_files = {
        f"docs/{name}": sha256((DOCS / name).read_bytes()).hexdigest()
        for name in (Path(__file__).name, "plot_electricity_results.py")
    }
    for path in sorted(Path(dlr_artfima.__file__).parent.glob("*.py")):
        source_files[f"dlr_artfima/{path.name}"] = sha256(path.read_bytes()).hexdigest()
    manifest = {
        "settings": {key: value for key, value in vars(args).items() if key != "output"},
        "configurations": [model_directory(dataset, model, args.p, q) for dataset, model, q in jobs],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dict(sorted(
            (dist.metadata["Name"], dist.version) for dist in distributions()
            if dist.metadata["Name"]
        )),
        "numerical_thread_limits": {name: os.environ[name] for name in THREAD_VARIABLES},
        "data_sha256": data_files,
        "source_sha256": source_files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=("all", *MODELS), default="all")
    parser.add_argument("--model", choices=("all", *MODELS["vic_elec"]), default="all")
    parser.add_argument("--p", type=int, default=2)
    parser.add_argument("--q", type=int)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu", "mps"), default="cpu")
    parser.add_argument("--optimizer", choices=("local", "basin-hopping"), default="local")
    parser.add_argument("--gefcom-square", choices=("temperature", "vermont"), default="temperature")
    parser.add_argument("--fractional-prior-sd", type=float, help="Normal prior SD for tempered fractional orders")
    parser.add_argument("--workers", type=int, default=1, help="Number of independent model configurations to run concurrently")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Use a data subset and short fits to check execution")
    args = parser.parse_args()
    if args.dataset != "all" and args.model != "all" and args.model not in MODELS[args.dataset]:
        parser.error(f"{args.model} is not a model for {args.dataset}")
    if args.p < 0 or (args.q is not None and args.q < 0):
        parser.error("p and q must be non-negative")
    if args.workers < 1:
        parser.error("workers must be positive")
    sd = args.fractional_prior_sd
    if sd is not None and (not np.isfinite(sd) or sd <= 0):
        parser.error("fractional prior SD must be finite and positive")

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
    jobs = []
    for dataset in datasets:
        orders = (args.q,) if args.q is not None else ((0, 1) if dataset == "vic_elec" else (1,))
        for model_name in MODELS[dataset]:
            if args.model not in {"all", model_name}:
                continue
            for q in (None,) if model_name == "nhits" else orders:
                jobs.append((dataset, model_name, q))
    write_manifest(output, args, jobs)

    if args.workers == 1:
        data_by_dataset = {}
        for dataset, model, q in jobs:
            if dataset not in data_by_dataset:
                data_by_dataset[dataset] = load_data(dataset, args.quick, args.ntest, args.gefcom_square)
            run_model(output, dataset, model, q, data_by_dataset[dataset], args)
    else:
        (output / "logs").mkdir()
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)), mp_context=get_context("spawn"),
        ) as workers:
            futures = {
                workers.submit(run_worker, output, dataset, model, q, args):
                    model_directory(dataset, model, args.p, q)
                for dataset, model, q in jobs
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                except Exception as error:
                    raise RuntimeError(f"{name} failed. See {output / 'logs' / (name + '.log')}") from error
                print(f"Completed {name}", flush=True)
    print(f"Saved forecast results to {output}")


if __name__ == "__main__":
    main()
