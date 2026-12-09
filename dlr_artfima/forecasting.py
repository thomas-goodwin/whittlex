"""Rolling predictive densities and forecasts for dynamic linear regression."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scipy import stats
from scipy.stats import norm
from scipy.linalg import toeplitz, solve_toeplitz

from typing import List, Tuple

from dlr_artfima.data import Data
from dlr_artfima.models import TimeSeriesModel
from dlr_artfima.likelihoods import Whittle
import dlr_artfima.utils as utils
from dlr_artfima.adaptive_mcmc import AdaptiveOptimalScaling_MH
from dlr_artfima import plotting


def conditional_normal_parameters(model: TimeSeriesModel, params: np.ndarray, h: int, y: np.ndarray, max_lag: int = 999) -> Tuple[np.ndarray]:
    """
    Computes:
        Sigma_bar = Sigma_11 - Sigma_12 Sigma^-1_22 Sigma21.
        mu_bar = mu_1 + Sigma_12 Sigma^-1_22 (y - 0).
        
    Matrices based on the conditional MV normal:
        https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Conditional_distributions.

    Parameters
    ----------
    params : np.ndarray
        Array of parameters of the time series.
    h : int
        Number of steps ahead.
    max_lag : int, optional
        Maximum lag which we condition the time series on, i.e. the Y_T-max_lag:T observations
        are used to forecast future observations. The default is 999.

    Returns
    -------
    Tuple[np.ndarray]:
        Matrices used to construct the  mean and covariance of the conditional MV normal.
    """
    acf = model.cov_func(params, max_lag + h)
    
    past_covariance = acf[:max_lag + 1]
    
    Sigma_11 = toeplitz(acf[ :h ])
    
    tilde_lags = sliding_window_view(np.arange(max_lag + h, 0, -1), h)[:,::-1].T
    Sigma_12  = acf[tilde_lags]
    
    Sigma_bar = Sigma_11 - Sigma_12 @ solve_toeplitz(past_covariance, Sigma_12.T)
    
    mu_bar = Sigma_12 @ solve_toeplitz(past_covariance, y[-(max_lag + 1):])
    return mu_bar, Sigma_bar


def compute_LPDS(model, data, draws: np.ndarray, hs: List[int], n_samples: int = 400):
    """Computes the LPDS and returns the theoretical mean and variance of forecasts of y_t."""
    
    
    assert len(draws) >= n_samples, "Need more posterior draw"
    
    h_max = max(hs)
    lpds = [[] for h in hs]
    y_tilde_means = []
    y_tilde_covs = []
    for i in range(n_samples):
        
        ii = - (i + 1)
        sample = draws[ii]
        
        beta = sample[:model.k]
        
        eta_full = data.y_full - np.sum(data.xs_full.T * beta, axis=1)
        eta, eta_test = np.split(eta_full, [data.T])
        
        eta_tilde_mean, eta_tilde_cov = conditional_normal_parameters(model, sample, h=h_max, y=eta)
        
        y_tilde_mean = np.sum(data.xs_test.T * beta, axis=1)[:h_max] + eta_tilde_mean
        
        y_tilde_means.append(y_tilde_mean)
        y_tilde_covs.append(eta_tilde_cov)
        
        for j, h in enumerate(hs):
        
            lpds[j].append(
                norm.logpdf(eta_test[h-1], loc = eta_tilde_mean[h-1], scale = np.sqrt(eta_tilde_cov.diagonal()[h-1]))
                )
    return np.stack(lpds, axis=1), np.stack(y_tilde_means), np.stack(y_tilde_covs)


def LPDS_rolling_window(model, data, hs: List[int], x0: np.ndarray, n_samples: int = 400, n_mcmc: int=2000, burn_in: int = 1000, thin: int = 1, return_mean_var: bool = False, likelihood_class=Whittle):
    """
    Computes the rolling window LPDS and posterior predictive of model with re-estimating with MCMC at every time-step.
    
    The posterior predictive is simulated from normal given theoretical means and variances.
    """ 
    
    hs = np.sort(hs)
    ntest = data.ntest
    
    mcmc  = AdaptiveOptimalScaling_MH(likelihood_class(data, model).logpost, dim=model.n_params, x0 = x0, sigma0 = 1e-5)
    draws = mcmc.run(n_mcmc, thin = thin, burn_in = burn_in, n_disp = 1000)
    
    lpds = []
    y_tilde_means = []
    y_tilde_covs = []
    data_roll = Data(data.y_full, data.xs_full, lagged_predictors=False, nlag_predictors=1, ntest = ntest)
    for t in range(ntest):
        print(f"Computing forecasts for origin {t + 1}/{ntest}", flush=True)
        
        likelihood = likelihood_class(data_roll, model)
        
        mcmc  = AdaptiveOptimalScaling_MH(likelihood.logpost, dim=model.n_params, x0 = np.mean(draws, axis=0), sigma0 = np.exp(mcmc.thetas[-1]))
        draws = mcmc.run(n_mcmc, thin = thin, burn_in = burn_in, n_disp = 1000)
                
        for j, h in enumerate(hs[::-1]):
            
            if not (t + h > ntest):
                lpd_h, y_tilde_mean, y_tilde_cov = compute_LPDS(model, data_roll, draws, hs[:len(hs)-j], n_samples = n_samples)
                lpds.append(lpd_h)
                y_tilde_means.append(y_tilde_mean)
                y_tilde_covs.append(y_tilde_cov)
                break
        
        y_full = data_roll.y_full[1:]
        xs_full = data_roll.xs_full[:,1:]
        
        data_roll = Data(y_full, xs_full, lagged_predictors=False, ntest = ntest-t-1)
    
    lpds = [np.stack([lpds[t][:,j] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    y_tilde_means = [np.stack([y_tilde_means[t][:,h-1] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    y_tilde_vars = [np.stack([y_tilde_covs[t].diagonal(axis1=1,axis2=2)[:,h-1] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    
    y_tildes = [norm.rvs(loc = mean, scale = np.sqrt(var)) for mean, var in zip(y_tilde_means, y_tilde_vars)]
    
    if return_mean_var:
        return lpds, y_tildes, y_tilde_means, y_tilde_vars
    
    return lpds, y_tildes


def LPDS_rolling_window_no_estimation(model, data, hs: List[int], draws: np.ndarray, n_samples: int = 400, return_mean_var: bool = False):
    """
    Computes the rolling window LPDS and posterior predictive of model.
    
    Does not sample the posterior after sliding window. Instead the input draws are supplied and used once for every observation in testing set.
    
    The posterior predictive is simulated from normal given theoretical means and variances.
    """ 
    
    hs = np.sort(hs)
    ntest = data.ntest
    
    lpds = []
    y_tilde_means = []
    y_tilde_covs = []
    
    data_roll = Data(data.y_full, data.xs_full, lagged_predictors=False, nlag_predictors=1, ntest = ntest)
    for t in range(ntest):
        print(f"Computing forecasts for origin {t + 1}/{ntest} with fixed posterior draws", flush=True)
        
        for j, h in enumerate(hs[::-1]):
            
            if not (t + h > ntest):
                
                lpd_h, y_tilde_mean, y_tilde_cov = compute_LPDS(model, data_roll, draws, hs[:len(hs)-j], n_samples = n_samples)
                
                lpds.append(lpd_h)
                y_tilde_means.append(y_tilde_mean)
                y_tilde_covs.append(y_tilde_cov)
                break
        
        y_full = data_roll.y_full[1:]
        xs_full = data_roll.xs_full[:,1:]
        
        data_roll = Data(y_full, xs_full, lagged_predictors=False, ntest = ntest-t-1)
    
    lpds = [np.stack([lpds[t][:,j] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    y_tilde_means = [np.stack([y_tilde_means[t][:,h-1] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    y_tilde_vars = [np.stack([y_tilde_covs[t].diagonal(axis1=1,axis2=2)[:,h-1] for t in range(ntest-h+1)], axis=1) for j,h in enumerate(hs)]
    
    y_tildes = [norm.rvs(loc = mean, scale = np.sqrt(var)) for mean, var in zip(y_tilde_means, y_tilde_vars)]
    
    if return_mean_var:
        return lpds, y_tildes, y_tilde_means, y_tilde_vars
    
    return lpds, y_tildes


class Forecast:
    
    def __init__(self, 
                 data: Data,
                 model: TimeSeriesModel,
                 convert2original:bool=False, **original_data):
        
        self.data = data
        self.model = model
            
        if self.d > 0:
            self._y      = self.data.undiff_y
            self._y_test = self.data.undiff_y_test
        else:
            self._y      = self.data.y
            self._y_test = self.data.y_test

        
        self.convert2original = convert2original
        if self.convert2original:
            self.lamb = original_data["lamb"]
            self.sum_of_trends = original_data["sum_of_trends"]
            if self.data.lagged_predictors:
                self.sum_of_trends = self.sum_of_trends[self.data.nlag_predictors:]
            
            if self.d > 0:
                self.SoT_y, self.SoT_y_test, self.SoT_y_full = utils.split_test_train(self.sum_of_trends, self.N + self.data.d * self.data.dlag, ntest=self.ntest, lag=0)
            else:
                self.SoT_y, self.SoT_y_test, self.SoT_y_full = utils.split_test_train(self.sum_of_trends, self.N, ntest=self.ntest, lag=0)
                
            self.y_original = utils.inv_boxcox(self._y+self.SoT_y, self.lamb)
            self.y_test_original = utils.inv_boxcox(self._y_test+self.SoT_y_test, self.lamb)
            
        else:
            self.lamb = None
            self.y_original      = self._y
            self.y_test_original = self._y_test
            
    @property
    def N(self):
        return self.data.N
    
    @property
    def ntest(self):
        return self.data.ntest
    
    @property
    def d(self):
        return self.data.d
            
    def prepare_sigmas_matrices(self, params: np.ndarray, h: int, max_lag: int = 999) -> Tuple[np.ndarray]:
        """
        Computes:
            Sigma_bar = Sigma_11 - Sigma_12 Sigma^-1_22 Sigma21.
            
        Matrices based on the conditional MV normal:
            https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Conditional_distributions.

        Parameters
        ----------
        params : np.ndarray
            Array of parameters of the time series.
        h : int
            Number of steps ahead.
        max_lag : int, optional
            Maximum lag which we condition the time series on, i.e. the Y_T-max_lag:T observations
            are used to forecast future observations. The default is 999.

        Returns
        -------
        Tuple[np.ndarray]:
            Matrices used to construct the  mean and covariance of the conditional MV normal.
        """
        acf = self.model.cov_func(params, max_lag + h)
        
        covMat = toeplitz( acf[ :max_lag + 1 ] )
        
        Sigma_11 = toeplitz(acf[ :h ])
        
        tilde_lags = sliding_window_view(np.arange(max_lag + h, 0, -1), h)[:,::-1].T
        Sigma_12  = acf[tilde_lags]
        
        Sigma_bar = Sigma_11 - Sigma_12 @ solve_toeplitz(acf[ :max_lag + 1 ], Sigma_12.T)


        return Sigma_bar, covMat, Sigma_12


    def compute_mu_bar(self, y: np.ndarray, covMats: Tuple[np.ndarray,...], max_lag: int = 999) -> np.ndarray:
        """
        Computes:
            mu_bar = mu_1 + Sigma_12 Sigma^-1_22 (y - 0).
            
        Mean of multivariate conditional normal: 
            https://en.wikipedia.org/wiki/Multivariate_normal_distribution#Conditional_distributions.
            
        This is also h-step-ahead forecast.
        """
        
        Sigma_bar, covMat, Sigma_12 = covMats
        
        last_term = solve_toeplitz(covMat[0,:max_lag+1], y[-(max_lag+1):])
         
        mu_bar = 0. + Sigma_12 @ last_term
        return mu_bar, Sigma_bar

    def h_step_ahead_rolling_window(self, params: np.ndarray, h: int, y: np.ndarray, beta, max_lag:int=999):
        
        assert max_lag < self.N, "max lag must be > len(y)"

        covMats = self.prepare_sigmas_matrices(params, h, max_lag=max_lag)
        
        h_step_rw_mean, h_step_rw_var = np.zeros(self.ntest), np.zeros(self.ntest)
        for T in range(self.ntest):
            idx = -self.ntest-h+T+1
            mu_bar, Sigma_bar = self.compute_mu_bar(y[:idx], covMats, max_lag)
            
            if self.d>0:
                eta_full_original = self.data.undiff_y_full - np.sum(self.data.undiff_xs_full.T * beta, axis=1)
                lag = self.data.dlag
                order = self.data.d
                start = eta_full_original[:idx][-(lag * order):]
                h_step_rw_mean[T] = utils.undiff(
                    mu_bar, lag=lag, y_start=start, order=order
                )[-1]
                # Map differenced forecast errors back to the final level.
                weights = np.array([
                    utils.undiff(e, lag=lag, y_start=np.zeros(lag * order), order=order)[-1]
                    for e in np.eye(h)
                ])
                h_step_rw_var[T] = weights @ Sigma_bar @ weights
            else:                
                h_step_rw_mean[T] = mu_bar[-1]
                h_step_rw_var[T]  = Sigma_bar[-1,-1]

        return h_step_rw_mean, h_step_rw_var
    

    def predict(self, 
                params: np.ndarray, 
                h: int, 
                add_xs:bool=False, 
                max_lag:int=999, 
                levels: float|list=0.95) -> Tuple[np.ndarray, ...]:
        """Forecast at a given horizon using fixed parameter values."""
        beta = self.model.unpack(params, transform=True)[0]
        residuals = self.data.y_full - np.sum(self.data.xs_full.T * beta, axis=1)
        mean, variance = self.h_step_ahead_rolling_window(
            params, h, residuals, beta=beta, max_lag=max_lag,
        )
        if add_xs:
            predictors = self.data.undiff_xs_test if self.d > 0 else self.data.xs_test
            mean += np.sum(predictors.T * beta, axis=1)
        if self.convert2original:
            mean += self.SoT_y_test
        return forecast_intervals(
            mean, variance, self.lamb, bias_adj=self.convert2original, levels=levels,
        )

    def predict_hs(self, 
                   params: np.ndarray, 
                   hs: tuple = (1,2,3), 
                   plot_forecasts: bool = True, 
                   levels: float | list = 0.95):
            
        n_h = len(hs)
        self.rmse_scores = np.zeros(n_h)
        self.winkler_scores = np.zeros(n_h)
        for i,h in enumerate(hs):
            h_step_rw_mean, lower_bounds, upper_bounds = self.predict(params, h, add_xs=True, levels=levels)

            self.rmse_scores[i] = rmse(h_step_rw_mean[h:], self.y_test_original[h:])
            self.winkler_scores[i] = winkler_score(levels, lower_bounds.flatten()[h:], upper_bounds.flatten()[h:], self.y_test_original[h:])
            print(f"RMSE {h}-step-ahead: {round(self.rmse_scores[i],3)}")
            print(f"Winkler score {h}-step-ahead: {round(self.winkler_scores[i],3)}")

            if plot_forecasts:
                title=f"{self.model} {h}-step-ahead prediction,  RMSE score: {round(self.rmse_scores[i],3)}"
                plotting.plot_forecast(h_step_rw_mean, lower_bounds, upper_bounds, self.y_original, self.y_test_original, title=title)
        
        setattr(self.model, "rmse_scores", self.rmse_scores)
        setattr(self.model, "winkler_scores", self.winkler_scores)
        return
    
    def posterior_predictive_rw(self, h: int, posterior_samples: np.ndarray, n_samples: int = 1000, max_lag: int = 999):
        """Posterior predictive h step ahead rolling window. No convert2original (although possible)."""
        m = len(posterior_samples)
        
        posterior_predictive_h_step_rw = np.zeros((n_samples, self.ntest))
        for i in range(n_samples):
            print(f"\r{i+1} / {n_samples}", end="")
            
            idx = np.random.randint(m)
            params = posterior_samples[idx]
            beta, phi, d, lambda_, theta, var = self.model.unpack(params, transform=True)
            
            eta_full = self.data.y_full - np.sum(self.data.xs_full.T * beta, axis=1)
            h_step_rw_mean, h_step_rw_var = self.h_step_ahead_rolling_window(params, h, eta_full, beta=beta, max_lag=max_lag)
                    
            xs_test = self.data.undiff_xs_test if self.d > 0 else self.data.xs_test
            h_step_rw_mean += np.sum(xs_test.T * beta, axis=1)

            posterior_predictive_h_step_rw[i] = h_step_rw_mean + np.sqrt(h_step_rw_var) * np.random.randn(self.ntest)
            
        return posterior_predictive_h_step_rw
    
    def MAP_predictive_rw(self, h: int, MAP: np.ndarray, n_samples: int = 1000, max_lag: int = 999):
        """MAP predictive h step ahead rolling window. No convert2original (although possible)."""
                
        beta, phi, d, lambda_, theta, var = self.model.unpack(MAP, transform=True)
        
        eta_full = self.data.y_full - np.sum(self.data.xs_full.T * beta, axis=1)
        h_step_rw_mean, h_step_rw_var = self.h_step_ahead_rolling_window(MAP, h, eta_full, beta=beta, max_lag=max_lag)
                
        xs_test = self.data.undiff_xs_test if self.d > 0 else self.data.xs_test
        h_step_rw_mean += np.sum(xs_test.T * beta, axis=1)

        MAP_predictive_h_step_rw = h_step_rw_mean + np.sqrt(h_step_rw_var) * np.random.randn(n_samples, self.ntest)
            
        return MAP_predictive_h_step_rw
    
    
    def log_predictive_density(self, params: np.ndarray, max_lag: int = 999):
        beta, phi, d, lambda_, theta, var = self.model.unpack(params, transform=True)
        
        eta_full = self.data.y_full - np.sum(self.data.xs_full.T*beta, axis=1)
        
        covMats = self.prepare_sigmas_matrices(params, h=self.ntest, max_lag=max_lag)
        mu_bar, Sigma_bar = self.compute_mu_bar(y=eta_full[:-self.ntest], covMats=covMats, max_lag=max_lag)

        pd_score = stats.multivariate_normal.pdf(x=eta_full[-self.ntest:], mean=mu_bar, cov = Sigma_bar)
        return np.log(pd_score)
    
    def log_predictive_density_rolling_window(self, params: np.ndarray, h: int = 1, max_lag: int = 999):
        """Log-predictive density h-steps-ahead rolling window of testing data for one parameter."""
        
        beta, phi, d, lambda_, theta, var = self.model.unpack(params, transform=True)
        
        eta_full = self.data.y_full - np.sum(self.data.xs_full.T*beta, axis=1)        
        covMats = self.prepare_sigmas_matrices(params, h=h, max_lag=max_lag)

        log_predictive_densities = np.zeros(self.ntest)
        for T in range(self.ntest):
            idx = -self.ntest-h+T+1
            eta_train, eta_test = np.split(eta_full, [idx])
            mu_bar, Sigma_bar = self.compute_mu_bar(eta_train, covMats, max_lag) 
            
            log_predictive_densities[T] = stats.multivariate_normal.logpdf(x=eta_test[:h], mean=mu_bar, cov = Sigma_bar)
        return log_predictive_densities
    
    def log_predictive_density_posterior(self, post_draws: np.ndarray, h: int = 1, max_lag: int = 999):
        """Log predictive density h-steps-ahead rolling window of testing data for posterior draws."""
        M = len(post_draws)
        arr = np.zeros((M, self.ntest))
        for i, param in enumerate(post_draws):
            print(f"\riteration {i+1})", end="")
            arr[i] = self.log_predictive_density_rolling_window(param, h=h, max_lag=max_lag)
        print()
        
        log_predictive_density_h_steps_ahead = [-np.log(M) + utils.logsumexp(samps) for samps in arr.T]
        return log_predictive_density_h_steps_ahead


def forecast_intervals(mean: np.ndarray, var: np.ndarray, lamb: None|int|float, bias_adj: bool=False, levels: float|list=0.95):
    """returns the forecasts means and sorted confidence intervals"""
    
    if isinstance(levels, (float, np.floating)):
        levels = [levels]
    lo,hi = stats.norm.interval(np.sort(levels), loc=0., scale=1.)
    
    std = np.sqrt(var)
    lower_bounds = mean + lo[:,None]*std
    upper_bounds = mean + hi[:,None]*std
    
    if bias_adj:
        mean = utils.inv_boxcox(mean, lamb) + 0.5 * var * utils.d2_inv_boxcox(mean, lamb=lamb)
        
        lower_bounds = utils.inv_boxcox(lower_bounds, lamb)
        upper_bounds = utils.inv_boxcox(upper_bounds, lamb)

    return mean, lower_bounds, upper_bounds


def rmse(y: np.ndarray, y_tilde: np.ndarray) -> float:
    return np.sqrt(np.mean((y-y_tilde)**2))


def quantile_score(p:float, quantile_forecasts:np.ndarray, y_test:np.ndarray) -> float:
    """quantile score for forecasts given a probability p """
    mask = y_test < quantile_forecasts
    first  = mask*2*(1-p)*(quantile_forecasts - y_test)
    second = (~mask)*2*p*(y_test - quantile_forecasts)
    return np.sum(first+second)

def winkler_score(level:float, lower_bounds: np.ndarray, upper_bounds: np.ndarray, y_test:np.ndarray) -> float:
    if not isinstance(level, float):
        raise TypeError("level must be float")
    first  = quantile_score(level/2, lower_bounds, y_test)
    second = quantile_score(1-level/2, upper_bounds, y_test)
    return (first+second)/level
