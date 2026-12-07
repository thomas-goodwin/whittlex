import numpy
import autograd.numpy as np
from autograd.numpy.fft import fft, ifft, fftfreq
from scipy.linalg import toeplitz

from whittlex.data import Data
from whittlex.acf_ARTFIMA import acf_ARTFIMA, f_ARTFIMA
from whittlex.utils import reparam, ma_lag_polynomial, ar_lag_polynomial

from abc import ABC, abstractmethod
from typing import Tuple

# insert = lambda _dict, obj, pos: {k: v for k, v in (list(_dict.items())[:pos] +
#                                                     list(obj.items()) +
#                                                     list(_dict.items())[pos:])}

class TimeSeriesModel(ABC):

    def __init__(self,
                 k: int, 
                 p: int, 
                 d_bool: bool, 
                 lambda_bool: bool, 
                 q: int, 
                 P: int,
                 Q: int,
                 seasonal_lag: int=7,
                 ):

        self._model_dict = locals()
        self._model_dict.pop("self")
        self._model_dict.update({"d": 0, "D": 0})
        
        for i, (name, value) in enumerate(self._model_dict.items()):
            # print(name,value)
            setattr(self, name, value)
        
        self.frozen=False    # cannot change or set new attributes
    
    @property
    def process(self):
        if self.d_bool:
            if self.lambda_bool:
                process = "ARTFIMA" + f"({self.p}, d, L, {self.q})"
            else:
                process = "ARFIMA" + f"({self.p}, d, {self.q})"
        else:
            process = "ARIMA" + f"({self.p}, 0, {self.q})"
            
        if self.P + self.Q>0:
            process = "S" + process + f"({self.P}, {0}, {self.Q})_{self.seasonal_lag}"
            
        return process
        
    
    def __repr__(self):
        
        process = self.process
        if self.k > 0:
            process = "DLR " + process + f" with {self.k} predictor(s)"
        return process

    
    @property
    def model_dict(self):
        return self._model_dict
    
    @property
    def model_list(self):
        """list to unpack params"""
        keys = ["k", "p", "d_bool", "lambda_bool", "q", "P", "Q"]
        return [self.model_dict[k] for k in keys]
    
    @property
    def n_params(self):
        return np.sum(self.model_list) + 1   # + 1 for variance parameter
    
    def unpack(self, params: np.ndarray, transform: bool = True) -> Tuple:
        """
        Unpack and (optional) transform parameters from unrestricted to original parameter space.
    
        Parameters
        ----------
        params : np.ndarray
            vector of parameters.
        transform : bool, optional
            Transform parameters to original parameter space. The default is True.
    
        Returns
        -------
        Tuple
            Parameters on original parameters.
    
        """
        if len(params) != self.n_params:
            raise ValueError("params must be same length as model parameters")
            
        beta, rphi, d_, loglambda, rthe, s_rphi, s_rthe, logsigma2 = np.split(params, np.cumsum(self.model_list))
                    
        ar_params = -ar_lag_polynomial(rphi, s_rphi, self.seasonal_lag)[::-1][1:]        # these are PACFs, not necessarily stationary/invertible
        ma_params =  ma_lag_polynomial(rthe, s_rthe, self.seasonal_lag)[::-1][1:]
        
        if not transform:
            return beta, ar_params, d_, loglambda, ma_params, logsigma2
        
        phi     = reparam(ar_params)
        theta   = reparam(ma_params, MA=True)
        
        if len(loglambda) == 0:             # no tempering parameter:
            lambda_ = np.array([0.])
            if len(d_) == 0:
                d = np.array([0.])
            else:            
                d = 0.5 * np.tanh(d_)
        else:
            lambda_ = np.exp(loglambda)
            d = d_
            
        sigma2 = np.exp(logsigma2)
        
        return beta, phi, d, lambda_, theta, sigma2
        
    def cov_func(self, params: np.ndarray, max_lag: int, transform: bool = True) -> Tuple[np.ndarray]:
        """Spectral density for ARTFIMA models."""
        
        beta, phi, d, lambda_, theta, sigma2 = self.unpack(params, transform=transform)
        acf = acf_ARTFIMA(phi, d, lambda_, theta, sigma2, max_lag)
        return acf
    
    def cov_func_from_f(self, params, max_lag: int, N: int, transform: bool = True) -> np.ndarray:
        # TODO: is this approximate? No aliasing.
        """
        Computes covariance function via ifft from the spectral density function. 
        Does not work for ARFIMA models, unstable for extreme values of parameters i.e. phi_1 = 0.999, etc.
        Perhaps because need to solve on a larger grid.
        Testing to match parameters of artfima package in R.
        """
        idx_range = N * fftfreq(N)    # computes f on [-pi, pi] and ifftshifts
        f, omegas = self.f(params, idx_range, N=N, transform = transform)
        acf = 2 * np.pi * np.real( ifft(f) )[ :max_lag+1 ]
        return acf
    
    def f(self, params: np.ndarray, idx_range: np.ndarray, N: int, transform: bool = True) -> Tuple[np.ndarray]:
        """Spectral density for ARTFIMA models."""
        
        beta, phi, d, lambda_, theta, sigma2 = self.unpack(params, transform=transform)
        f, omegas = f_ARTFIMA(idx_range, phi,  d, lambda_, theta, sigma2, N)
        return f, omegas
    
    
    def sim_artfima(self, params: np.ndarray, N: int) -> np.ndarray:
        """
        Simulation of Gaussian ARTFIMA (disturbance) process.
        Input parameters are reparameterized.
        Use circulant embedding for better efficiency.
        """
        acf = self.cov_func(params, N-1)
        covMat = toeplitz(acf)
        L = np.linalg.cholesky(covMat)
        y = L @ np.random.randn(N)
        return y
    
    @property
    def labels(self):
        """Make labels for parameters (for plotting)."""
        k, p, d_, loglambda_, q, P, Q = self.model_list
        
        betas  = [fr"$\beta_{i+1}$" for i in range(k)]
        phis   = [fr"$\phi_{i+1}$" for i in range(p)]
        d     = ["$d$" for i in range(d_)]
        loglambda = [r"log$\lambda$" for i in range(loglambda_)]
        thetas = [fr"$\psi_{i+1}$" for i in range(q)]
        s_phis   = [fr"$\Phi_{i+1}$" for i in range(P)]
        s_thetas = [fr"$\Psi_{i+1}$" for i in range(Q)]
        sigma2 = [r"log$\sigma^2$"]
        return betas + phis + d + loglambda + thetas + s_phis + s_thetas + sigma2


    def __setattr__(self, name, value):
        """Cannot change existing attribute."""
        # TODO: only make model_dict attributes unchangable!
        if getattr(self, "frozen", False) or hasattr(self, name):
            raise AttributeError("Attempt to modify immutable object")
            
        super(TimeSeriesModel, self).__setattr__(name, value)
        
        
class DLR_ARTFIMA(TimeSeriesModel):
    
    """
    General beta * x_t + SARTFIMA(p,d,lambda,q)(P,D,Q)_m  model.
    Differencing is done BEFORE initilization of instance.
    """
    
class ARTFIMA(TimeSeriesModel):
    """Univariate ARTFIMA model."""
    def __init__(self, p: int, d_bool: bool, lambda_bool: bool, q: int, P: int, Q: int, seasonal_lag: int=7):
        return super().__init__(0, p, d_bool, lambda_bool, q, P, Q, seasonal_lag)

