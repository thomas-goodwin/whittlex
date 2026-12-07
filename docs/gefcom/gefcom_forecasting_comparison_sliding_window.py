from pathlib import Path
import os
import numpy as np
from numpy import ndarray
import pandas as pd
from whittlex.select_model import Select_Model
from whittlex.data import Data
from whittlex.models import DLR_ARTFIMA
from whittlex.likelihoods import Whittle, Gaussian
from whittlex.forecasting import Forecast, LPDS_rolling_window
from whittlex.adaptive_mcmc import AdaptiveOptimalScaling_MH
import whittlex.utils as utils
from whittlex.plotting import plot_time_series_and_acf, plot_marginals

import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 18.0,
                     "axes.spines.top": False,
                     "axes.spines.right": False})

### Loading data ###

DATA_DIR = Path(__file__).resolve().parent

np.random.seed(12345)
dataset_name = "gefcom"

path  = os.getcwd()
data = pd.read_csv(DATA_DIR / f"{dataset_name}.txt", sep=" ")   # these are remainder
# dates = data.index.to_numpy()

y_decomp, x1_decomp, x2_decomp = data[["maine_demand", "maine_temp", "vt_demand"]].to_numpy().T

dates = pd.to_datetime(pd.read_csv(DATA_DIR / "gefcom_data.csv").dates)
labels = ["Maine electricity demand", "Maine temperature", "Vermont electricity demand"]
# plot_time_series([y_decomp, x1_decomp, x2_decomp], dates, labels, figsize=(14,7))

# stop

cutoff = 124200
y = y_decomp[:cutoff]
xs = [x1_decomp[:cutoff]**2, x2_decomp[:cutoff]]
original_data = {"sum_of_trends": data["maine_demand_sum_of_trends"][:cutoff].to_numpy(), "lamb":0.5}
k = len(xs)

data = Data(y=y, xs = xs, lagged_predictors=True, nlag_predictors=1)

# stop


### selecting best model via DIC ###
# best_models = Select_Model(data)
# best_models.select_DIC("ARTFIMA", max_p=4, max_q=3, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-6)
# best_models.select_DIC("ARFIMA", max_p=4, max_q=3, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-6)
# best_models.select_DIC("ARMA", max_p=4, max_q=3, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-6)

# stop

### best DIC models ###
# DLR ARMA(3, 2)
# DLR ARFIMA(2, L, 2)
# DLR ARTFIMA(3, d, L, 2)

case = 1

### Case 1: p=3, q=2 ###
if case == 1:
    p=3
    q=2
### Case 2: p=2, q=2 ###
else:
    p=2
    q=2



artfima = DLR_ARTFIMA(k=k, p=p,
                      d_bool=True, lambda_bool=True,
                      q=q, P=0, Q=0,
                      seasonal_lag=0)

arfima = DLR_ARTFIMA(k=k, p=p,
                     d_bool=True, lambda_bool=False,
                     q=q, P=0, Q=0,
                     seasonal_lag=0)

arma = DLR_ARTFIMA(k=k, p=p,
                     d_bool=False, lambda_bool=False,
                     q=q, P=0, Q=0,
                     seasonal_lag=0)


whittle_artfima = Whittle(data, artfima)
whittle_arma    = Whittle(data, arma)
whittle_arfima  = Whittle(data, arfima)
gauss_arfima = Gaussian(data, arfima)

models = [
        # artfima,
        # arfima,
        arma
     ]


stop

#### saving results ####

from time import gmtime, strftime
import pickle

save_results = True
cwd = os.getcwd()
date_time = strftime("%d-%m-%Y", gmtime()).replace(" ", "_")
path  = cwd + f"/results_{dataset_name}_{date_time}/"
os.makedirs(path, exist_ok = True)    # make the results folder


### rolling window forecasts ###
hs = np.arange(1,16)
n_mcmc = 10000
n_samples = 900
burn_in = 2000
thin = 2


# TODO: gaussian arfima

niter = 10
for model in models:

    # print(model)

    # fit model via basin-hopping for x0
    whittle_model = Whittle(data, model)
    whittle_model.fit(x0=np.zeros(model.n_params), basin_hopping=True, niter=niter)

    # rolling window forecasts
    lpds, y_tildes, y_tilde_means, y_tilde_vars = LPDS_rolling_window(model,
                                                                      data,
                                                                      hs = hs,
                                                                      x0 = whittle_model.res.x,
                                                                      n_samples = n_samples,
                                                                      n_mcmc = n_mcmc,
                                                                      burn_in = burn_in,
                                                                      thin = thin,
                                                                      return_mean_var = True)


    if save_results:

        model_name = model.process.replace(",", "").replace(" ", "_")

        pickle.dump(lpds, open(path + model_name + "_lpds.pkl", "wb"))
        # pickle.dump(y_tildes, open(path + model_name + "_y_tildes.pkl", "wb"))
        pickle.dump(y_tilde_means, open(path + model_name + "_y_tilde_means.pkl", "wb"))
        pickle.dump(y_tilde_vars, open(path + model_name + "_y_tilde_vars.pkl", "wb"))




stop

### Forecasting ###
artfima_forecast = Forecast(data, model=artfima, convert2original=True, **original_data)
artfima_forecast.predict_hs(whittle_artfima.res.x, hs, levels=level)

arfima_forecast = Forecast(data, model=arfima, convert2original=True, **original_data)
arfima_forecast.predict_hs(whittle_arfima.res.x, hs, levels=level)

arma_forecast = Forecast(data, model=arma, convert2original=True, **original_data)
arma_forecast.predict_hs(whittle_arma.res.x, hs, levels=level)


stop

### MCMC ###
niter=10000
artfima_post = utils.RW_MH(niter, whittle_artfima.res.x, whittle_artfima.propcov, whittle_artfima.logpost)
arfima_post = utils.RW_MH(niter, whittle_arfima.res.x, whittle_arfima.propcov, whittle_arfima.logpost)
# arfima_post = utils.RW_MH(niter, whittle_arfima.res.x, whittle_arfima.propcov, whittle_arfima.logpost)  # TODO: change to whittle!!
arma_post = utils.RW_MH(niter, whittle_arma.res.x, whittle_arma.propcov, whittle_arma.logpost)  # hard to sample?

### posterior predictives (rolling window) ###
n_samples = 300
artfima_pps  = [artfima_forecast.MAP_predictive_rw(h, whittle_artfima.res.x, n_samples = n_samples) for h in hs]

# artfima_pps  = [artfima_forecast.posterior_predictive_rw(h, artfima_post, n_samples = n_samples) for h in hs]
print("done 1")
arfima_pps   = [arfima_forecast.posterior_predictive_rw(h, arfima_post, n_samples = n_samples) for h in hs]
print("done 2")
arma_pps     = [arma_forecast.posterior_predictive_rw(h, arma_post, n_samples = n_samples) for h in hs]


import torch
from whittlex.utils import crps_empirical

artfima_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in artfima_pps])
arfima_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in arfima_pps])
arma_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in arma_pps])



fig,ax = plt.subplots(1,2, figsize=(15,7))
# fig.suptitle("Forecasting comparison", fontsize=20)
ax[0].set_xlabel(r"Forecast horizon ($h$)", fontsize=18)
ax[0].set_title("RMSE", fontsize=20)
ax[0].plot(hs, arfima.rmse_scores, "o-", label="ARFIMA", zorder = 3)
ax[0].plot(hs, artfima.rmse_scores, "o-", label="ARTFIMA", zorder = 4)
# ax[0].plot(hs, sartfima.rmse_scores, "o-", label="SARTFIMA", zorder=2)
ax[0].plot(hs, arma.rmse_scores, "o-", label="ARMA", zorder=1)
ax[0].legend()

ax[1].set_xlabel(r"Forecast horizon ($h$)", fontsize=18)
ax[1].set_title("CRPS", fontsize=20)
ax[1].plot(hs, arfima_crps, "o-", label="ARFIMA", zorder=3)
ax[1].plot(hs, artfima_crps, "o-", label="ARTFIMA", zorder = 4)
# ax[1].plot(hs, sartfima_crps, "o-", label="SARTFIMA", zorder = 2)
ax[1].plot(hs, arma_crps, "o-", label="ARMA", zorder=1)
fig.tight_layout()
plt.show()





### plots for paper ###
plt.rcParams.update({"font.size": 16.0,
                     "axes.spines.top": True,
                     "axes.spines.right": True,
                     # "axes.spines.right": False,
                     # "axes.spines.bottom": False
                     })

import matplotlib.dates as mdates
def plot_forecast(ax, forecasts_mean: ndarray, lower_bound: ndarray, upper_bound: ndarray, y: ndarray, y_test: ndarray, title: str="y forecasts", figsize=(15,7)):
    """lower_bound and upper_bound must be in shape (# of levels, ntest)"""

    # TODO: if want individual plots, uncomment fig lines and remove ax from arguments
    ntest = len(forecasts_mean)
    n = len(y)

    time_ind = np.arange(1, n+ntest+1)
    # print(len(time_ind))
    time_ind = dates

    back = 15
    # fig,ax = plt.subplots(1,1, figsize=figsize)
    ax.set_title(title, fontsize=22)
    ax.plot(time_ind[n-back:n], y[-back:],  c="blue")
    ax.plot(time_ind[n:n+ntest], y_test[:ntest],  c="blue")
    ax.plot(time_ind[n:n+ntest], forecasts_mean, c="orange")
    for i,(lower,upper) in enumerate(zip(lower_bound,upper_bound)):
        ax.fill_between(time_ind[n:n+ntest], lower, upper, color="orange", alpha=0.4/(2**i))
    # fig.legend(fontsize=16)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    # plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.set_xticks(ax.get_xticks()[::2]) # [:-1]
    plt.gcf().autofmt_xdate()
    # fig.tight_layout()
    # plt.show()
    return

hs=[1, 6]
# for h in hs:
#     h_step_rw_mean, lower_bounds, upper_bounds = sartfima_forecast.predict(whittle_sartfima.res.x, h, add_xs=True, levels=0.8)
#     plot_forecast(h_step_rw_mean, lower_bounds, upper_bounds, sartfima_forecast.y_original, sartfima_forecast.y_test_original, title=f"DLR SARTFIMA {h}-step-ahead prediction")

# for h in hs:
#     h_step_rw_mean, lower_bounds, upper_bounds = sarma_forecast.predict(whittle_sarma.res.x, h, add_xs=True, levels=0.8)
#     plot_forecast(h_step_rw_mean, lower_bounds, upper_bounds, sarma_forecast.y_original, sarma_forecast.y_test_original, title=f"DLR SARMA {h}-step-ahead prediction")


fig, axs = plt.subplots(2,3, figsize=(20,7), sharey = True)
for i in range(2):
    h_step_rw_mean, lower_bounds, upper_bounds = artfima_forecast.predict(whittle_artfima.res.x, hs[i], add_xs=True, levels=0.8)
    plot_forecast(axs[i,0], h_step_rw_mean, lower_bounds, upper_bounds, artfima_forecast.y_original, artfima_forecast.y_test_original, title="")

    h_step_rw_mean, lower_bounds, upper_bounds = arfima_forecast.predict(whittle_arfima.res.x, hs[i], add_xs=True, levels=0.8)
    plot_forecast(axs[i,1], h_step_rw_mean, lower_bounds, upper_bounds, arfima_forecast.y_original, arfima_forecast.y_test_original, title="")

    h_step_rw_mean, lower_bounds, upper_bounds = arma_forecast.predict(whittle_arma.res.x, hs[i], add_xs=True, levels=0.8)
    plot_forecast(axs[i,2], h_step_rw_mean, lower_bounds, upper_bounds, arma_forecast.y_original, arma_forecast.y_test_original, title="")

axs[0,0].set_title("ARTFIMA")
axs[0,1].set_title("ARFIMA")
axs[0,2].set_title("ARMA")

fig.tight_layout(h_pad=0.9, w_pad = -1.0)
plt.show()
