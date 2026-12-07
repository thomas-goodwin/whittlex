import argparse
import numpy as np
import statsmodels.api as sm
from whittlex.data import Data
from whittlex.likelihoods import Whittle
from whittlex.models import DLR_ARTFIMA
import whittlex.utils as utils
from whittlex.forecasting import Forecast
from whittlex.plotting import plot_marginals, plot_time_series_and_acf
import matplotlib.pyplot as plt



parser = argparse.ArgumentParser(description="Simulated DLR inference example")
parser.add_argument("--train-size", type=int, default=5000)
parser.add_argument("--mcmc", type=int, default=10000)
parser.add_argument("--burn-in", type=int, default=2000)
parser.add_argument("--no-plots", action="store_true")
args = parser.parse_args()
if args.mcmc <= args.burn_in or args.burn_in < 0:
    parser.error("mcmc must exceed a non-negative burn-in")
np.random.seed(23423525)

T=args.train_size
ntest=200


beta = np.array([3.])
# rphi = []
rphi = np.array([0.4, -0.2, 0.1])     # np.random.rand(p)
rthe = np.array([0.2])               # np.random.rand(q)

p = len(rphi)
q = len(rthe)

phi = utils.reparam(rphi)
the = utils.reparam(rthe, MA=True)

sigma2  = 2.

params = np.r_[beta, rphi, rthe, np.log(sigma2)]

phi_x   = np.random.rand() * 2 - 1
theta_x = np.random.rand() * 2 - 1
x_full  = sm.tsa.arma_generate_sample(np.r_[1., -phi_x],   np.r_[1.,  theta_x], T + ntest, scale=np.sqrt(sigma2))
eta_full = sm.tsa.arma_generate_sample(np.r_[1., -phi],   np.r_[1.,  the], T + ntest, scale=np.sqrt(sigma2))

y_full = eta_full.copy()
y_full[1:] += beta * x_full[:-1]
# y_full = beta * x_full + eta_full


# preparing data and model
data = Data(y_full, [x_full], lagged_predictors=True, ntest=ntest)

model = DLR_ARTFIMA(k=1, p=p, d_bool=False, lambda_bool=False, q=q,
                    P=0, Q=0, seasonal_lag=0)


# stop



# constructing likelihoods (includes same prior)
whittle = Whittle(data, model)
whittle.fit(params, approx_grad=False)
draws = utils.RW_MH(
    args.mcmc,
    x0=whittle.res.x,
    propcov=whittle.propcov,
    logpost=whittle.logpost,
)[args.burn_in:]
if not whittle.res.success or not np.isfinite(draws).all():
    raise RuntimeError(f"{whittle.name} simulation verification failed")


# stop


density_labels = [whittle.name]
axis_labels = model.labels

if not args.no_plots:
    plot_marginals([draws],
                   truths=params,
                   density_labels=density_labels,
                   axis_labels=axis_labels,
                   shape = (2,3),
                   bw_adjust = 3,
                   title = "Marginal posteriors",
                   cmap = "inferno")



print("PASS: simulated MAP optimization converged and posterior draws are finite")
