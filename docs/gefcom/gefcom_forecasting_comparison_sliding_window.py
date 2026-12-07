"""Run a Whittle ARMA or ARTFIMA model on the cleaned New England electricity data."""

import argparse
from datetime import datetime
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from whittlex.data import Data
from whittlex.forecasting import LPDS_rolling_window
from whittlex.likelihoods import Whittle
from whittlex.models import DLR_ARTFIMA


DATA_FILE = Path(__file__).with_name("gefcom_data_cleaned.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Fit a short run on a subset of the CSV")
    parser.add_argument("--model", choices=("arma", "artfima"), default="arma")
    args = parser.parse_args()

    np.random.seed(12345)
    nrows = 1200 if args.quick else 124200
    ntest = 2 if args.quick else 100
    horizons = np.arange(1, min(ntest, 15) + 1)
    series = pd.read_csv(
        DATA_FILE, usecols=["maine_demand", "maine_temp", "vt_demand"], nrows=nrows,
    )
    y, temperature, vermont_demand = series[
        ["maine_demand", "maine_temp", "vt_demand"]
    ].to_numpy().T
    data = Data(y=y, xs=[temperature**2, vermont_demand], lagged_predictors=True, ntest=ntest)
    tempered = args.model == "artfima"
    model = DLR_ARTFIMA(
        k=2, p=3, q=2, d_bool=tempered, lambda_bool=tempered, P=0, Q=0, seasonal_lag=0,
    )
    likelihood = Whittle(data, model)
    initial_params = np.zeros(model.n_params)
    initial_params[:2] = np.linalg.lstsq(data.xs.T, data.y, rcond=None)[0]
    if tempered:
        initial_params[model.k + model.p] = 0.1
        initial_params[model.k + model.p + 1] = np.log(0.05)
    residuals = data.y - data.xs.T @ initial_params[:2]
    initial_params[-1] = np.log(np.var(residuals))
    if args.quick:
        fit = likelihood.fit(x0=initial_params, print_res=False, save_res=False)
    else:
        fit = likelihood.fit(
            x0=initial_params, basin_hopping=True, niter=10, print_res=False, save_res=False,
        )
    lpds, _, means, variances = LPDS_rolling_window(
        model, data, hs=horizons, x0=fit.x,
        n_samples=4 if args.quick else 900, n_mcmc=40 if args.quick else 10000,
        burn_in=10 if args.quick else 2000, thin=2, return_mean_var=True,
    )
    if not all(np.isfinite(values).all() for output in (lpds, means, variances) for values in output):
        raise RuntimeError("The rolling forecast produced non-finite results")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path("results") / f"gefcom_whittle_{run_id}"
    output_dir.mkdir(parents=True)
    model_name = model.process.replace(",", "").replace(" ", "_")
    for label, output in (("lpds", lpds), ("y_tilde_means", means), ("y_tilde_vars", variances)):
        with (output_dir / f"{model_name}_{label}.pkl").open("wb") as stream:
            pickle.dump(output, stream)
    print(f"\nSaved forecasts to {output_dir}")


if __name__ == "__main__":
    main()
