from pathlib import Path
import os
import numpy as np
import pandas as pd
from numpy import ndarray
import statsmodels.api as sm
import matplotlib.pyplot as plt
from whittlex.plotting import plot_time_series_and_acf as plot_time_series, plot_forecasts
import whittlex.utils as he
# from whittlex import models
import pickle
from whittlex.plotting import plot_marginals
from whittlex import Data, Whittle, DLR_ARTFIMA, Gaussian
from whittlex.forecasting import Forecast
from whittlex.select_model import Select_Model
from whittlex.forecasting import LPDS_rolling_window
from whittlex.adaptive_mcmc import AdaptiveOptimalScaling_MH

### Loading data

DATA_DIR = Path(__file__).resolve().parent

np.random.seed(12345)
cutoff = 50200

dataset_name = 'vic_elec'

y, x = np.loadtxt(DATA_DIR / 'vic_demand_cleaned.txt', usecols=1)[:cutoff], np.loadtxt(DATA_DIR / 'vic_temp_cleaned.txt', usecols=1)[:cutoff]
plot_time_series([y, x],    labels = ['Victorian electricity demand', 'Temperature'])


sum_of_trends = np.loadtxt(DATA_DIR / 'sum_of_trends_cleaned.txt', usecols=1)
original_data = {'sum_of_trends': sum_of_trends[:cutoff], 'lamb':0.09993089}

dates = pd.date_range(start="2012-01-01", end="2015-01-01", freq='30min')[:-1] # [:cutoff]

# for retrending the data and predictions
# y_full_trends = y_decomp[nlag:cutoff,1:-1].sum(axis=1)
# y_trend,y_test_trend,_ = np.split(y_full_trends, split_idx)

data = Data(y=y, xs = [x], lagged_predictors=True)


### selecting model via DIC ###
# best_models = Select_Model(data)
# best_models.select_DIC('ARTFIMA', max_p=3, max_q=2, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-5)
# best_models.select_DIC('ARFIMA', max_p=3, max_q=2, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-5)
# best_models.select_DIC('ARMA', max_p=3, max_q=2, n_mcmc=10000, optimize = True, optim_niter = 50, sigma0 = 1e-5)

# best_models.select_DIC('ARMA', max_p=3, max_q=2, n_mcmc=20000, optimize = True, optim_niter = 20, sigma0 = 1e-5, Q=1, seasonal_lag = 48)
# best_models.select_DIC('ARTFIMA', max_p=3, max_q=2, n_mcmc=20000, optimize = True, optim_niter = 20, sigma0 = 1e-5, Q=1, seasonal_lag = 48)

# stop

# best_model = best_models.best_ARTFIMA_DIC_model
# best_model = best_models.best_ARMA_DIC_model

# p = best_model.p
# q = best_model.q

p=2
q=1


arma = DLR_ARTFIMA(k=1, p=p,
                      d_bool=False, lambda_bool=False,
                      q=q, P=0, Q=0,
                      seasonal_lag=0)

sarma = DLR_ARTFIMA(k=1, p=p,
                      d_bool=False, lambda_bool=False,
                      q=q, P=0, Q=1,
                      seasonal_lag=48)

arfima = DLR_ARTFIMA(k=1, p=p,
                     d_bool=True, lambda_bool=False,
                     q=q, P=0, Q=0,
                     seasonal_lag=0)


artfima = DLR_ARTFIMA(k=1, p=p,
                      d_bool=True, lambda_bool=True,
                      q=q, P=0, Q=0,
                      seasonal_lag=0)


sartfima = DLR_ARTFIMA(k=1, p=p,
                       d_bool=True, lambda_bool=True,
                       q=q, P=0, Q=1, seasonal_lag=48)



### computing DIC for gaussian ARFIMA ###

# whittle_sarma = Whittle(data, sarma)
# mcmc = AdaptiveOptimalScaling_MH(whittle_sarma.logpost, dim=sarma.n_params, x0 = None, sigma0 = 1e-5)
# draws = mcmc.run(20000, thin = 2, burn_in = 13000, n_disp = 1000)
# whittle_sarma.compute_DIC(draws)

sartfima_x0 = np.array([-0., 0.998, 0.288, 2.645, -0.305, 0.011, 0.904, -9.669])

whittle_sartfima = Whittle(data, sartfima)
mcmc = AdaptiveOptimalScaling_MH(whittle_sartfima.logpost, dim=sartfima.n_params, x0 = sartfima_x0, sigma0 = 1e-5)
draws = mcmc.run(10000, thin = 1, burn_in = 3000, n_disp = 1000)
mcmc = AdaptiveOptimalScaling_MH(whittle_sartfima.logpost, dim=sartfima.n_params, x0 = draws[-1], sigma0 = 1e-5)
draws = mcmc.run(10000, thin = 1, burn_in = 3000, n_disp = 1000)
whittle_sartfima.compute_DIC(draws)


stop

x025, x975 = np.quantile(draws, [0.025, 0.975], axis=0)

# same betas for confidence bands
x025[0] = x975[0] = draws.mean(0)[0]

f025, omegas = sartfima.f(x025, data.idx_range, data.N)
f975, omegas = sartfima.f(x975, data.idx_range, data.N)

f, omegas = sartfima.f(draws.mean(0), data.idx_range, data.N)
I = whittle_sartfima.periodogram(draws.mean(0), data.idx_range)



# gauss_arfima = Gaussian(data, arfima)

# whittle_model = Whittle(data, arfima)
# whittle_model.fit(x0=np.zeros(arfima.n_params), basin_hopping=True, niter=10)

# mcmc = AdaptiveOptimalScaling_MH(gauss_arfima.logpost, dim=arfima.n_params, x0 = whittle_model.res.x, sigma0 = 1e-5)
# draws = mcmc.run(10000, thin = 2, burn_in = 3000, n_disp = 100)



# hs = np.arange(1,16)
# draws = np.load(f'arfima({p},d,{q})_posterior_draws_vic_elec.npy')

# # rolling window forecasts
# lpds, y_tildes, y_tilde_means, y_tilde_vars = LPDS_rolling_window_no_estimation(arfima, data, hs, draws, n_samples = 900, return_mean_var = True)


stop


models = [
     sartfima,
     artfima,
     arfima,
     sarma,
     arma
     ]


#### saving results ####

import os
from time import gmtime, strftime
import pickle


save_results = True
cwd = os.getcwd()
date_time = strftime("%d-%m-%Y", gmtime()).replace(' ', '_')
path  = cwd + f'/results_{dataset_name}_{date_time}/'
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

        model_name = model.process.replace(',', '').replace(' ', '_')

        pickle.dump(lpds, open(path + model_name + '_lpds.pkl', 'wb'))
        # pickle.dump(y_tildes, open(path + model_name + '_y_tildes.pkl', 'wb'))
        pickle.dump(y_tilde_means, open(path + model_name + '_y_tilde_means.pkl', 'wb'))
        pickle.dump(y_tilde_vars, open(path + model_name + '_y_tilde_vars.pkl', 'wb'))





stop



### Fitting models ###
niter = 100   # 1000
whittle_arma.fit(x0 = np.zeros(arma.n_params), basin_hopping=True, niter=niter)
whittle_sarma.fit(x0 = np.zeros(sarma.n_params), basin_hopping=True, niter=niter)
whittle_artfima.fit(x0=np.zeros(artfima.n_params), basin_hopping=True, niter=niter)
whittle_arfima.fit(x0=np.zeros(arfima.n_params), basin_hopping=True, niter=niter)

# sartfima_x0 = np.array([-0., 0.998, 0.288, 2.645, -0.305, 0.011, 0.904, -9.669])
whittle_sartfima.fit(x0 = np.zeros(sartfima.n_params), basin_hopping=True, niter=niter)

### Forecasting ###
arma_forecast = Forecast(data, model=arma, convert2original=True, **original_data)
arma_forecast.predict_hs(whittle_arma.res.x, hs, levels=level)

sarma_forecast = Forecast(data, model=sarma, convert2original=True, **original_data)
sarma_forecast.predict_hs(whittle_sarma.res.x, hs, levels=level)

artfima_forecast = Forecast(data, model=artfima, convert2original=True, **original_data)
artfima_forecast.predict_hs(whittle_artfima.res.x, hs, levels=level)

arfima_forecast = Forecast(data, model=arfima, convert2original=True, **original_data)
arfima_forecast.predict_hs(whittle_arfima.res.x, hs, levels=level)

sartfima_forecast = Forecast(data, model=sartfima, convert2original=True, **original_data)
sartfima_forecast.predict_hs(whittle_sartfima.res.x, hs, levels=level)


stop


### MCMC ###
# TODO: Look at posteriors
niter=10000
# arma_post = he.RW_MH(niter, whittle_arma.res.x, whittle_arma.propcov, whittle_arma.logpost)
arma_post2 = np.tile(whittle_arma.res.x, (niter,1))  # since hard to sample posteriors
# sarma_post = he.RW_MH(niter, whittle_sarma.res.x, whittle_sarma.propcov, whittle_sarma.logpost)
sarma_post2 = np.tile(whittle_sarma.res.x, (niter,1))  # since hard to sample posteriors
artfima_post = he.RW_MH(niter, whittle_artfima.res.x, whittle_artfima.propcov, whittle_artfima.logpost)
arfima_post = he.RW_MH(niter, whittle_arfima.res.x, whittle_arfima.propcov, whittle_arfima.logpost)   # TODO: change to whittle!!
sartfima_post = he.RW_MH(niter, whittle_sartfima.res.x, whittle_sartfima.propcov, whittle_sartfima.logpost)



# n_samples = 300
# arma_pps     = [arma_forecast.posterior_predictive_rw(h, arma_post2, n_samples = n_samples) for h in hs]
# print('done 1')
# sarma_pps     = [sarma_forecast.posterior_predictive_rw(h, sarma_post2, n_samples = n_samples) for h in hs]
# print('done 2')
# artfima_pps  = [artfima_forecast.posterior_predictive_rw(h, artfima_post, n_samples = n_samples) for h in hs]
# print('done 3')
# arfima_pps   = [arfima_forecast.posterior_predictive_rw(h, arfima_post, n_samples = n_samples) for h in hs]
# print('done 4')
# sartfima_pps = [sartfima_forecast.posterior_predictive_rw(h, sartfima_post, n_samples = n_samples) for h in hs]

# MAP predictive
n_samples = 1000
arma_pps     = [arma_forecast.MAP_predictive_rw(h, whittle_arma.res.x, n_samples = n_samples) for h in hs]
print('done 1')
sarma_pps     = [sarma_forecast.MAP_predictive_rw(h, whittle_sarma.res.x, n_samples = n_samples) for h in hs]
print('done 2')
artfima_pps  = [artfima_forecast.MAP_predictive_rw(h, whittle_artfima.res.x, n_samples = n_samples) for h in hs]
print('done 3')
arfima_pps   = [arfima_forecast.MAP_predictive_rw(h, whittle_arfima.res.x, n_samples = n_samples) for h in hs]
print('done 4')
sartfima_pps = [sartfima_forecast.MAP_predictive_rw(h, whittle_sartfima.res.x, n_samples = n_samples) for h in hs]


import torch
from whittlex.utils import crps_empirical

arma_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in arma_pps])
sarma_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in sarma_pps])
artfima_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in artfima_pps])
arfima_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in arfima_pps])
sartfima_crps = np.stack([crps_empirical(torch.from_numpy(post_pred), torch.from_numpy(data.y_test)).sum() for post_pred in sartfima_pps])


# plt.figure(figsize=(10,7))
# plt.title('Forecasting CRPS comparison', fontsize=20)
# # plt.set_title('RMSE', fontsize=15)
# plt.plot(hs, arfima_crps, 'o-', label='ARFIMA')
# plt.plot(hs, artfima_crps, 'o-', label='ARTFIMA')
# plt.plot(hs, sartfima_crps, 'o-', label='SARTFIMA')
# plt.plot(hs, arma_crps, 'o-', label='ARMA')
# plt.xlabel(r'Forecast horizon ($h$)', fontsize=15)
# plt.legend()
# # plt.savefig('rmse_gefcom.png', dpi=300)
# plt.show()

fig,ax = plt.subplots(1,2, figsize=(15,7))
# fig.suptitle('Forecasting comparison', fontsize=20)
ax[0].set_xlabel(r'Forecast horizon ($h$)', fontsize=18)
ax[0].set_title('RMSE', fontsize=20)
ax[0].plot(hs, arfima.rmse_scores, 'o-', label='ARFIMA', zorder = 3)
ax[0].plot(hs, artfima.rmse_scores, 'o-', label='ARTFIMA', zorder = 4)
ax[0].plot(hs, sartfima.rmse_scores, 'o-', label='SARTFIMA', zorder=2)
ax[0].plot(hs, arma.rmse_scores, 'o-', label='ARMA', zorder=1)
ax[0].plot(hs, sarma.rmse_scores, 'o-', label='SARMA', zorder=1)
ax[0].legend()

ax[1].set_xlabel(r'Forecast horizon ($h$)', fontsize=18)
ax[1].set_title('CRPS', fontsize=20)
ax[1].plot(hs, arfima_crps, 'o-', label='ARFIMA', zorder=3)
ax[1].plot(hs, artfima_crps, 'o-', label='ARTFIMA', zorder = 4)
ax[1].plot(hs, sartfima_crps, 'o-', label='SARTFIMA', zorder = 2)
ax[1].plot(hs, arma_crps, 'o-', label='ARMA', zorder=1)
ax[1].plot(hs, sarma_crps, 'o-', label='SARMA', zorder=1)
fig.tight_layout()
plt.show()






### plots for paper ###
plt.rcParams.update({'font.size': 16.0,
                     'axes.spines.top': True,
                     'axes.spines.right': True,
                     # 'axes.spines.right': False,
                     # 'axes.spines.bottom': False
                     })

import matplotlib.dates as mdates
def plot_forecast(ax, forecasts_mean: ndarray, lower_bound: ndarray, upper_bound: ndarray, y: ndarray, y_test: ndarray, title: str='y forecasts', figsize=(15,7)):
    '''lower_bound and upper_bound must be in shape (# of levels, ntest)'''

    # TODO: if want individual plots, uncomment fig lines and remove ax from arguments
    ntest = len(forecasts_mean)
    n = len(y)

    time_ind = np.arange(1, n+ntest+1)
    # print(len(time_ind))
    time_ind = dates

    back = 15
    # fig,ax = plt.subplots(1,1, figsize=figsize)
    ax.set_title(title, fontsize=22)
    ax.plot(time_ind[n-back:n], y[-back:],  c='blue')
    ax.plot(time_ind[n:n+ntest], y_test[:ntest],  c='blue')
    ax.plot(time_ind[n:n+ntest], forecasts_mean, c='orange')
    for i,(lower,upper) in enumerate(zip(lower_bound,upper_bound)):
        ax.fill_between(time_ind[n:n+ntest], lower, upper, color='orange', alpha=0.4/(2**i))
    # fig.legend(fontsize=16)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    # plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.set_xticks(ax.get_xticks()[::2]) # [:-1]
    plt.gcf().autofmt_xdate()
    # fig.tight_layout()
    # plt.show()
    return

hs=[2, 12]
for h in hs:
    h_step_rw_mean, lower_bounds, upper_bounds = sartfima_forecast.predict(whittle_sartfima.res.x, h, add_xs=True, levels=0.8)
    plot_forecast(h_step_rw_mean, lower_bounds, upper_bounds, sartfima_forecast.y_original, sartfima_forecast.y_test_original, title=f'DLR SARTFIMA {h}-step-ahead prediction')

for h in hs:
    h_step_rw_mean, lower_bounds, upper_bounds = sarma_forecast.predict(whittle_sarma.res.x, h, add_xs=True, levels=0.8)
    plot_forecast(h_step_rw_mean, lower_bounds, upper_bounds, sarma_forecast.y_original, sarma_forecast.y_test_original, title=f'DLR SARMA {h}-step-ahead prediction')


fig, axs = plt.subplots(2,2, figsize=(15,7), sharey = True)
for i in range(2):
    h_step_rw_mean, lower_bounds, upper_bounds = sartfima_forecast.predict(whittle_sartfima.res.x, hs[i], add_xs=True, levels=0.8)
    plot_forecast(axs[i,0], h_step_rw_mean, lower_bounds, upper_bounds, sartfima_forecast.y_original, sartfima_forecast.y_test_original, title='')

    h_step_rw_mean, lower_bounds, upper_bounds = sarma_forecast.predict(whittle_sarma.res.x, hs[i], add_xs=True, levels=0.8)
    plot_forecast(axs[i,1], h_step_rw_mean, lower_bounds, upper_bounds, sarma_forecast.y_original, sarma_forecast.y_test_original, title='')

axs[0,0].set_title('SARTFIMA')
axs[0,1].set_title('SARMA')

fig.tight_layout(h_pad=0.9, w_pad = 0.0)
plt.show()
