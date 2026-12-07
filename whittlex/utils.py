import autograd.numpy as np
from autograd.scipy import signal
from autograd import elementwise_grad as egrad

from time import time
from typing import Tuple, Callable

# TODO: test module!


def logsumexp(x):
    c = x.max()
    return c + np.log(np.sum(np.exp(x - c)))

def diff(x: np.ndarray, nlag: int, order: int=1) -> np.ndarray:
    if nlag==0:
        return x
    elif nlag<0:
        raise ValueError("nlag but be non-negative")
    for _ in range(order):
        x = x[nlag:] - x[:-nlag]
    return x

def undiff_order1(x: np.ndarray, lag: int, y_start: None | np.ndarray = None):
        n = len(x)+lag
        y = np.zeros(n)
        if y_start is not None:    
            assert lag == len(y_start), "y_test must be same size lag"
            y[:lag] = y_start
            
        for t in range(lag,n):
            y[t] = x[t-lag]+y[t-lag]
            
        return y
    
def undiff(x: int|float|np.ndarray, lag: int, y_start: None|np.ndarray=None, order:int = 1):
    
    assert isinstance(lag, int), "lag must be int"
    
    if lag==0:
        return x
    elif lag<0:
        raise ValueError("lag cannot be negative")
    
    if isinstance(x, (int,float)):
        x = np.array([x])
        
    if isinstance(y_start, (int,float)):
        y_start = np.array([y_start])
        
    assert lag*order == len(y_start), "y_test must be same size lag*order"
    for i in range(order):
        if y_start is not None:
            start = diff(y_start[:(order-i)*lag], lag, order=order-i-1)
        else: 
            start = None
        
        x = undiff_order1(x, lag, start)
        
    return x

def compute_J(x: np.ndarray, I: bool = False):
    """compute fft (J), optional periodogram (I)"""
    n = len(x)
    idx = (n-1)//2 + 1
    J = np.fft.fft(x)[:idx]/np.sqrt(2*np.pi*n) 
    if I:
        return np.abs(J)**2
    return J

def split_test_train(y, N, ntest, lag=0, xs=False):
    "this is changed, works only for DLR, make sure to work on ARMAx"
    if (not isinstance(lag,int)) or (lag<0):
        raise TypeError("lag must be positiive integer")
        
    idx = N+lag
    y_full = y[...,:idx+ntest]
    y_new,y_test = np.split(y_full, [idx])
    if xs:
        return *np.split(y_full, [idx], axis=1), y_full
    return y_new, y_test, y_full


# original one
# def split_test_train(y, N, nlags, ntest, xs=False):
#     if nlags>0:
#         nlags-=1
#     idx = N+nlags
#     y_new  = y[...,:idx]
#     y_test = y[...,idx:idx+ntest]
#     if xs:
#         return y_new, y_new[...,nlags:], y_test
#     return y_new, y_test


def lag_polynomial(params, season=False, MA=False):
    if not MA:
        params = -params
    p = len(params)
    if p==0:
        return np.ones(1)
    elif isinstance(season, bool):
        coefs = np.concatenate([params[::-1], [1.]])        
    else:
        tmp   = np.hstack([params[::-1,None], np.zeros((p,season-1))])
        coefs = np.concatenate([np.ravel(tmp), [1.]])
    return coefs

def polymul(p1,p2):
    return signal.convolve(p1,p2)

def ar_lag_polynomial(phi, s_phi, seasonal_lag):
    ar_coefs   = lag_polynomial(phi)
    s_ar_coefs = lag_polynomial(s_phi, season=seasonal_lag)
    return polymul(ar_coefs, s_ar_coefs)

def ma_lag_polynomial(theta, s_theta, seasonal_lag):
    ma_coefs   = lag_polynomial(theta, MA=True)
    s_ma_coefs = lag_polynomial(s_theta, season=seasonal_lag, MA=True)
    return polymul(ma_coefs, s_ma_coefs)

def make_same_size(arr1: np.ndarray, arr2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n1 = len(arr1)
    n2 = len(arr2)
    npad = abs(n1-n2)
    if n1>n2:
        arr2 = np.pad(arr2 ,(0,npad))
    elif n1<n2:
        arr1 = np.pad(arr1,(0,npad))
    return arr1, arr2

def make_arma_params(phi: np.ndarray, s_phi: np.ndarray, theta: np.ndarray, s_theta: np.ndarray, seasonal_lag: int) -> Tuple[np.ndarray, np.ndarray]:
    ar_params = ar_lag_polynomial(phi, s_phi, seasonal_lag)[::-1]
    ma_params = ma_lag_polynomial(theta, s_theta, seasonal_lag)[::-1]    
    ar_params, ma_params = make_same_size(ar_params, ma_params)
    return ar_params, ma_params

def reparam(params, MA=False):
    """
    Transforms the parameters of an AR or MA process to induce stationarity/invertability.
    Takes as input parameters in the partial auto-correlation parameterization and returns parameters that are on the ordinary parameterization.
    """
    # TODO: write tests!
    newparams = np.array(params, copy=True)
    tmp = np.array(params, copy=True)
    
    for j in range(1, len(params)): 
        if not MA:
            tmp_new = tmp[:j] - np.array([(newparams[j]*newparams[j-k-1]) for k in range(j)])
        else: 
            tmp_new = tmp[:j] + np.array([(newparams[j]*newparams[j-k-1]) for k in range(j)])
            
        tmp = np.hstack([tmp_new, newparams[j:]]) 
        newparams = np.hstack((tmp[:j],newparams[j:]))

    return newparams

def roots(params: np.ndarray, MA: bool = False) -> np.ndarray:
    """
    Compute roots of AR or MA params. 
    If |roots|>1 of AR, model is stationary.
    If |roots|>1 of MA, model is invertible.
    """
    if not MA:
        params = -params
    p = np.poly1d( np.r_[1., params][::-1] )
    return abs(p.roots)

    
def make_labels(model_list: list):
    k,p,d_,loglambda_, q, P,Q = model_list
    betas  = [fr"$\beta_{i+1}$" for i in range(k)]
    phis   = [fr"$\phi_{i+1}$" for i in range(p)]
    d     = ["$d$" for i in range(d_)]
    loglambda = [r"log$\lambda$" for i in range(loglambda_)]
    thetas = [fr"$\psi_{i+1}$" for i in range(q)]
    s_phis   = [fr"$\Phi_{i+1}$" for i in range(P)]
    s_thetas = [fr"$\Psi_{i+1}$" for i in range(Q)]
    sigma2 = [r"log$\sigma^2$"]
    return betas + phis + d + loglambda + thetas + s_phis + s_thetas + sigma2


def RW_MH(niter: int,
          x0: np.ndarray,
          propcov: np.ndarray,
          logpost: Callable,
          acceptance_lag: int = 1000,
          **logpostargs):
    
    n_params  = len(x0)
    h         = 2.38/np.sqrt(n_params)
    
    A         = np.zeros(niter, dtype=np.float64)
    U         = np.random.rand(niter)
    props     = h*np.random.multivariate_normal(np.zeros(len(propcov)), propcov, size=niter)
    post      = np.zeros((niter, n_params))
    
    post[0]   = x0
    crnt_step = x0
    bottom    = logpost(crnt_step, **logpostargs)
    # print(bottom)
    
    print(f'{"initializing RWMH":-^50}')
    t0 = time()
    for i in range(1, niter):
        
        prop_step = crnt_step + props[i]
        top       = logpost(prop_step, **logpostargs)
        # print(top, prop_step)
        
        A[i]      = np.min((1., np.exp(top-bottom)))
        if U[i] < A[i]:
            crnt_step  = prop_step
            bottom     = top
        
        post[i]   = crnt_step
            
        if (i+1) % acceptance_lag == 0:
            print(f"Iteration: {i+1}    Acceptance rate: {A[i-(acceptance_lag-1): (i+1)].mean().round(3)}    Time: {np.round(time()-t0,3)}s")
            
    return post



def boxcox(x: np.ndarray, lamb: int|float) -> np.ndarray:
    if lamb==0:
        return np.log(x)
    return (np.sign(x)*np.abs(x)**lamb -1)/lamb


def inv_boxcox(w: np.ndarray, lamb: int|float) -> np.ndarray:
    if lamb==0:
        return np.exp(w)
    return np.sign(lamb*w+1)*np.abs(lamb*w+1)**(1/lamb)

d_inv_boxcox  = egrad(inv_boxcox)
d2_inv_boxcox = egrad(d_inv_boxcox)


def crps_gaussian(truth: np.ndarray, mean: np.ndarray, sigma2: np.ndarray):
    """
    Compute the exact (negative) continuous rank probability score (CRPS)
    for Gaussian data from (Gneiting and Raftery, 2007).
    """
    from scipy.stats import norm
    z = (truth - mean) / np.sqrt(sigma2)
    crps = np.sqrt(sigma2)* (1 / np.sqrt(np.pi) - 2 * norm.pdf(z) - z * (2 * norm.cdf(z)- 1))
    return -crps

import torch

def crps_empirical(pred, truth):
    """
    Taken from pyro: 
    https://docs.pyro.ai/en/stable/_modules/pyro/ops/stats.html#crps_empirical.
    Computes negative Continuous Ranked Probability Score CRPS* [1] between a
    set of samples ``pred`` and true data ``truth``. This uses an ``n log(n)``
    time algorithm to compute a quantity equal that would naively have
    complexity quadratic in the number of samples ``n``::

        CRPS* = E|pred - truth| - 1/2 E|pred - pred'|
              = (pred - truth).abs().mean(0)
              - (pred - pred.unsqueeze(1)).abs().mean([0, 1]) / 2

    Note that for a single sample this reduces to absolute error.

    **References**

    [1] Tilmann Gneiting, Adrian E. Raftery (2007)
        `Strictly Proper Scoring Rules, Prediction, and Estimation`
        https://www.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf

    :param torch.Tensor pred: A set of sample predictions batched on rightmost dim.
        This should have shape ``(num_samples,) + truth.shape``.
    :param torch.Tensor truth: A tensor of true observations.
    :return: A tensor of shape ``truth.shape``.
    :rtype: torch.Tensor
    """
    if pred.shape[1:] != (1,) * (pred.dim() - truth.dim() - 1) + truth.shape:
        raise ValueError(
            "Expected pred to have one extra sample dim on left. "
            "Actual shapes: {} versus {}".format(pred.shape, truth.shape)
        )
    opts = dict(device=pred.device, dtype=pred.dtype)
    num_samples = pred.size(0)
    if num_samples == 1:
        return (pred[0] - truth).abs()

    pred = pred.sort(dim=0).values
    diff = pred[1:] - pred[:-1]
    weight = torch.arange(1, num_samples, **opts) * torch.arange(
        num_samples - 1, 0, -1, **opts
    )
    weight = weight.reshape(weight.shape + (1,) * (diff.dim() - 1))

    return (pred - truth).abs().mean(0) - (diff * weight).sum(0) / num_samples**2





from autograd import grad, hessian
from numdifftools import Gradient, Hessian


def compute_gradient(func: Callable, 
                     x: np.ndarray, 
                     approx_grad: bool=False,
                     **func_kwargs) -> np.ndarray:
    """
    Computes the gradient of a function evaluated at point x.

    Parameters
    ----------
    func : Callable
        Function for gradient to be computed.
    x : np.ndarray
        Point which gradient is evaluated.
    approx_grad : bool, optional
        Use numerical differentiation. The default is False.
    **func_kwargs :
        Optional keyword arguments for func.

    Returns
    -------
    np.ndarray
        Gradient of func at x.

    """    
    
    if approx_grad:
        grad_f = Gradient(func)(x, **func_kwargs)
    else:
        grad_f = grad(func)(x, **func_kwargs)                 # autodiff
        
        if not np.all(np.isfinite(grad_f)):
            grad_f = -Gradient(func)(x, **func_kwargs)        # fallback to numerical diff

    return grad_f

def compute_hessian(func: Callable, 
                    x: np.ndarray, 
                    approx_grad: bool=False, 
                    inv:bool=False,
                    **func_kwargs) -> np.ndarray:
    """
    Computes the negative Hessian of specified function, usually a 
    log-likelihood or log-posterior.

    Parameters
    ----------
    func : Callable
        Function for Hessian to be computed..
    x : np.ndarray
        Point which Hessian is evaluated.
    approx_grad : bool, optional
        Use numerical differentiation. The default is False.
    inv : bool, optional
        Compute the inverse of the Hessian. For MCMC proposal covariance matrix. The default is False.
    **func_kwargs :
        Optional keyword arguments for func.

    Raises
    ------
    error
        Prints warning if Hessian not invertible.

    Returns
    -------
    np.ndarray
        Hessian of func at x.

    """
    # TODO: test this with compute_propcov_original
    
    if approx_grad:
        hess = -Hessian(func)(x, **func_kwargs)
    else:
        hess = -hessian(func)(x, **func_kwargs)            # autodiff
        
        if not np.all(np.isfinite(hess)):
            hess = -Hessian(func)(x, **func_kwargs)        # fallback to numerical diff
            
    if not inv:
        return hess
        
    try:
        return np.linalg.inv(hess)
    
    except np.linalg.LinAlgError:
        # TODO: raise error?
        print("Singular propcov")
        return False

