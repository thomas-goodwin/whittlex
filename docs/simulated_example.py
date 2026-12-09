"""Fit a dynamic linear regression with ARMA errors to synthetic data."""

import argparse

import numpy as np
from statsmodels.tsa.arima_process import arma_generate_sample

from dlr_artfima.data import Data
from dlr_artfima.likelihoods import Whittle
from dlr_artfima.models import DLR_ARTFIMA
from dlr_artfima.plotting import plot_marginals
from dlr_artfima.utils import RW_MH, reparam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=5000)
    parser.add_argument("--mcmc", type=int, default=10000)
    parser.add_argument("--burn-in", type=int, default=2000)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.train_size < 1002:
        parser.error("train size must be at least 1002 before lag alignment")
    if not 0 <= args.burn_in < args.mcmc:
        parser.error("mcmc must exceed a non-negative burn-in")

    np.random.seed(23423525)
    ntest = 200
    size = args.train_size + ntest
    beta = 3.0
    ar = np.array([0.4, -0.2, 0.1])
    ma = np.array([0.2])
    variance = 2.0
    true_params = np.r_[beta, ar, ma, np.log(variance)]

    predictor_ar, predictor_ma = np.random.uniform(-1, 1, size=2)
    predictor = arma_generate_sample(
        [1.0, -predictor_ar], [1.0, predictor_ma], size, scale=np.sqrt(variance),
    )
    response = arma_generate_sample(
        np.r_[1.0, -reparam(ar)], np.r_[1.0, reparam(ma, MA=True)],
        size, scale=np.sqrt(variance),
    )
    response[1:] += beta * predictor[:-1]

    data = Data(response, [predictor], lagged_predictors=True, ntest=ntest)
    model = DLR_ARTFIMA(
        k=1, p=len(ar), q=len(ma), d_bool=False, lambda_bool=False, P=0, Q=0, seasonal_lag=0,
    )
    likelihood = Whittle(data, model)
    fit = likelihood.fit(true_params)
    if not fit.success:
        raise RuntimeError(f"Whittle optimization failed: {fit.message}")
    draws = RW_MH(
        args.mcmc, x0=fit.x, propcov=likelihood.propcov, logpost=likelihood.logpost,
    )[args.burn_in:]
    if not np.isfinite(draws).all():
        raise RuntimeError("The posterior contains non-finite draws")

    if not args.no_plots:
        plot_marginals(
            [draws], truths=true_params, density_labels=[likelihood.name],
            axis_labels=model.labels, shape=(2, 3), bw_adjust=3,
            title="Marginal posteriors", cmap="inferno",
        )
    print(f"Whittle MAP converged. Retained {len(draws):,} finite posterior draws.")


if __name__ == "__main__":
    main()
