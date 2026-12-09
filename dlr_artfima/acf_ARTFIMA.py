"""
This is an implementation of the theoretical auto-covariance function
of an ARTFIMA model. Based on the R package:
    https://github.com/cran/artfima/blob/master/R/artfimaTACVF.R
    
See papers:
    Parameter Estimation for Tempered
    Fractional Time Series:
    https://www.stt.msu.edu/users/mcubed/tfnsmm.pdf
and 
    Computational Aspects of Maximum Likelihood Estimation of
    Autoregressive Fractionally Integrated Moving Average models:
        https://files.core.ac.uk/download/pdf/7371077.pdf
        
Also includes the spectral density function of an ARTFIMA(p,d,lambda,q)(P,D,Q) model.
"""

import numpy as np
from numpy.fft import fft, ifft
import autograd.numpy as anp

from scipy.special import loggamma, hyp2f1
from scipy.signal import fftconvolve
from statsmodels.tsa.arima_process import arma_acovf

from typing import List
from dlr_artfima.utils import reparam as reparam


def acf_ARTFIMA(phi: np.ndarray, d: float, lambda_: float, theta: np.ndarray, sigma2: float, max_lag: int = 100):
    """
    ACF of ARTFIMA(p, d, lambda, q) model.
    
    Note: for stationary ARTFIMA models, d can be any non-integer and lambda >= 0.
    
    Assumes phi and theta are in the statoinary region.
    
    The ARMA model is defined as:
        [1 - sum(phi_i * L^i)] X_t = [1 + sum(theta_i * L^i)] e_t.
    """
    
    if abs(d) < 1e-8:
        return acf_ARMA(phi, theta, sigma2 = sigma2, max_lag = max_lag)
    
    
    trunc_lag = 2 * max(128, max_lag)
    
    acf_arma = acf_ARMA(phi, theta, sigma2 = 1, max_lag = trunc_lag)
    
    
    if abs(lambda_) < 1e-8:
        acf_frac = acf_FDWN(d, sigma2 = 1, max_lag = trunc_lag)
    else:
        acf_frac = acf_TFDWN(d, lambda_, sigma2 = 1, max_lag = trunc_lag)

        
    if len(phi) + len(theta) == 0:
        return sigma2 * acf_frac[:max_lag + 1]
        
    # convolve two ACFs and take non-negative lags
    acf = ifft(
         fft(symmetric_and_shift(acf_arma)) * fft(symmetric_and_shift(acf_frac))
         ).real[:max_lag + 1]
    
    return sigma2 * acf


def acf_TFDWN(d: float, lambda_: float, sigma2: float = 1., max_lag: int = 100):
    """
    ACF of tempered fractionally differenced white noise: ARTFIMA(0, d, lambda, 0).
    
    This works for ARFIMA but not for ARFIMA with d =< 0. Hence, call function acf_FDWN for ARFIMA d = <0.
    
    Note: for stationary ARTFIMA models, d can be any non-integer and lambda >= 0.
    """
    
    lags = np.arange(0, max_lag + 1)
    
    if lambda_ <= -1e-8:
        raise ValueError("lambda < 0")
        
    elif abs(lambda_) <= 1e-8 and d <= 0:
            raise ValueError("lambda <= 0 and d <= 0, call acf_FDWN instead")
    
    elif d <= 0:
        # this is an approximation from the R package
        acf = np.exp(- lambda_ * lags) * acf_FDWN(max(d, -0.499), sigma2 = 1, max_lag = max_lag)

    else:
        # Equation (2.21) from https://files.core.ac.uk/download/pdf/7371077.pdf
        acf =  np.exp(
            - lambda_ * lags + loggamma(lags + d)
            - loggamma(d) - loggamma(lags + 1)
            ) *  hyp2f1(d, lags + d, lags + 1, np.exp(-2 * lambda_))
        if not np.isfinite(acf).all():
            d = np.asarray(d).item()
            tempering = np.asarray(lambda_).item()
            # Evaluate the covariance from the tempered filter if hyp2f1 fails.
            # Keep enough coefficients to cover the requested lag and the decaying tail.
            end = max_lag + int(np.ceil(40 / tempering))
            if end > 1_000_000:
                raise ValueError("Tempering is too small to evaluate the fractional covariance reliably")
            indexes = np.arange(end + 1)
            weights = np.exp(loggamma(indexes + d) - loggamma(d)
                             - loggamma(indexes + 1) - tempering * indexes)
            acf = fftconvolve(weights, weights[::-1], mode="full")[end:end + max_lag + 1]
    
    return sigma2 * acf


def acf_FDWN(d: float, sigma2: float = 1, max_lag: int = 100):
    """
    ACF of fractionally differenced white noise: ARFIMA(0, d, 0). 
    
    This function ensures that abs(d) < 0.5.
    
    This uses the recursive definition of the ACF below Equation (12) in
        Computational Aspects of Maximum Likelihood Estimation of
        Autoregressive Fractionally Integrated Moving Average models:
            https://files.core.ac.uk/download/pdf/7371077.pdf
    
    Although faster method exists to compute ACF of ARFIMA models (in that same paper).
    """
    
    d = np.asarray(d).item()
    if d > 0.499:
        print(f"{d=}, setting d = 0.499")
        d = 0.499
        
    elif d < -0.499:
        print(f"{d=}, setting d = -0.499")
        d = -0.499


    acf = np.arange(0, max_lag + 1, dtype=float)
    
    acf[0] = np.exp(loggamma(1 - 2 * d) - 2 * loggamma(1 - d))
    for i in range(1, max_lag + 1):
        
        acf[i] = ((i - 1 + d) / (i - d)) * acf[i-1]
        
    return sigma2 * acf
    

def acf_ARMA(phi: List, theta: List, sigma2: float, max_lag: int = 100):
    """
    ACF of ARMA model.
    
    If white noise (p = q = 0):
        returns sigma2 for zeroth lag and zeros elsewhere.
    
    The ARMA model is defined as:
        [1 - sum(phi_i * L^i)] X_t = [1 + sum(theta_i * L^i)] e_t.

    """
        
    phi = np.r_[1, -np.array(phi)]
    theta = np.r_[1, np.array(theta)]
    
    return arma_acovf(phi, theta, sigma2=sigma2, nobs = max_lag + 1)


def symmetric_and_shift(x: np.ndarray):
    """
    Makes the function symmetric 
    and shifts the zero lag to the center (prepare for fft)
    i.e. makes function symmetric then fftshift
    """
    
    return np.r_[x, x[:0:-1]]


def f_ARTFIMA(idx, phi, d, lambda_, theta, sigma2, N):
    """Evaluate the ARTFIMA spectral density using the ARMA convention documented above."""
    
    omegas = (2 * anp.pi * idx / N)
    
    TFI_term = anp.abs(1 - anp.exp(- (lambda_ + 1j * omegas))) ** (-2 * d)
    
    if any(phi): 
        log_arg_phi = anp.outer(-1j * omegas, anp.arange(1, len(phi) + 1))
        vv1 = 1 / (1 - anp.sum(phi * anp.exp(log_arg_phi), axis=1))
    else:
        vv1 = 1

    if any(theta):
        log_arg_theta = np.outer(-1j * omegas, anp.arange(1, len(theta) + 1))
        vv2 = (1 + anp.sum(theta * anp.exp(log_arg_theta), axis=1))         # artfima package in R has MA on LHS
    else: 
        vv2 = 1
                
    f = (sigma2 / (2 * anp.pi)) * TFI_term * (anp.abs(vv1) ** 2) * (anp.abs(vv2) ** 2)

    return f, omegas
