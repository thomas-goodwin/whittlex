import numpy
import autograd.numpy as np
from autograd import grad
from autograd.scipy import stats
from scipy.fft import rfft
from scipy.linalg._solve_toeplitz import levinson
from scipy.optimize import minimize, basinhopping

from dlr_artfima import utils
from dlr_artfima.data import Data
from dlr_artfima.models import TimeSeriesModel

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import List, Tuple, Callable

class Likelihood(ABC):
    """
    Base class for different likelihoods for estimation of DLR-ARTFIMA models.
    Prior is also included to enforce stationarity.
    """
    def __init__(self, data: Data, model: TimeSeriesModel):
        self.data  = data
        self.model = model        
    
    @property
    def n_params(self):
        return self.model.n_params
    @property
    def idx_range(self):
        return self.data.idx_range[1:]
    
    @property
    def name(self) -> str:
        return self.__class__.__name__
        
    def __repr__(self):
        return f"{self.name} likelihood for {self.model} and {self.data.name}"
    
    @abstractmethod
    def __call__(self) -> float:
        pass
    
    @property
    def bounds(self) -> List[Tuple]:
        """bounds of parameters for optimizer"""
        bnds = (-1+1e-6, 1-1e-6)
        ar_bounds = [bnds for p in range(self.model.p)]
        ma_bounds = [bnds for q in range(self.model.q)]
        var_bound = [(-np.inf, np.inf)]
        return ar_bounds + ma_bounds + var_bound
    
    
    def fit(self,
            x0: None|np.ndarray = None,
            basin_hopping: bool = False,
            approx_grad: bool = False,
            print_res: bool = True,
            save_res: bool = True,
            loglik_kwargs: None | Callable = None,
            **opt_kwargs):
    
        """
        A general optimizer wrapper, includes optional global optimizer
        func log-posterior
        """
                
        if x0 is None:
            x0 = np.ones(self.n_params)
        
        if loglik_kwargs is None:
            loglik_kwargs = dict()
            
        def obj(x):     return -self.logpost(x, **loglik_kwargs)
            
        gradient = False if approx_grad else grad(obj)
        
        if basin_hopping:
            minimizer_kwargs = {"method": "L-BFGS-B", "jac": gradient}
            res = basinhopping(obj, x0, minimizer_kwargs=minimizer_kwargs, **opt_kwargs)
            success = res.lowest_optimization_result["success"]
        else:            
            res = minimize(x0=x0, fun=obj, jac=gradient, method="L-BFGS-B", **opt_kwargs)
            success = res["success"]
            
        if not success:
            print("Optimizer failed!")
            
        res["type"] = "MAP"
        if print_res:
            print(f"{self.name} MAP:  {res.x.round(3)}")

            
        if save_res:
            setattr(self, "res", res)
            setattr(self, "propcov", utils.compute_hessian(self.logpost, res.x, approx_grad, inv=True))
            
            BIC = self.n_params * np.log(self.data.N) - 2 * self(self.res.x, **loglik_kwargs)  
            setattr(self, "BIC", BIC)
            
        return res
    
    
    def logprior(self, x: np.ndarray) -> float:
        """Prior is used to enforce stationarity, non informatiative for all parameters"""
        
        beta, rphi, d_, loglambda, rthe, logvar = self.model.unpack(x, transform=False)
    
        lpr=0.
        if len(beta):
            k = len(beta)
            lpr+= stats.multivariate_normal.logpdf(beta, np.zeros(k), cov = 100 * np.eye(k))   
            
        if any(np.abs(rphi) > 1) or any(np.abs(rthe) > 1):
            return - np.inf
        else:
            lpr += - (len(rphi) + len(rthe)) * np.log(2)
        
        if len(loglambda):
            lpr += stats.norm.logpdf(loglambda, 0., scale=10.)
        elif len(d_):
            lpr += stats.norm.logpdf(d_, 0., scale=1.)

        lpr += stats.norm.logpdf(logvar, 0., scale=10.)
        return np.squeeze(lpr)
    
    def logpost(self, x: np.ndarray, **loglik_kwargs):
        """"Log-posterior (up to normalising constant)."""
        lpr = self.logprior(x)
        if np.isinf(lpr):
            return lpr
        return self(x, **loglik_kwargs) + lpr
    
    def compute_DIC(self, draws: np.ndarray):
        """Computes DIC based on posterior draws. Lower the better."""
        
        ll = [self(draw) for draw in draws]
        self.DIC = -4 * np.mean(ll) + 2 * self(draws.mean(axis=0))


class Whittle(Likelihood):
    
    
    def periodogram(self, params: np.ndarray, idx_range: np.ndarray) -> np.ndarray:
        
        beta = params[ :self.model.k ]
        
        I = np.abs(
            self.data.y_fft[idx_range] - np.sum(beta * np.array(self.data.xs_fft)[:,idx_range].T, axis=1)
            ) ** 2
        
        return I
    
    
    def __call__(self, params: np.ndarray, idx_range: np.ndarray | None = None, return_sum: bool = True) -> float:
        """Whittle log-likelihood."""
        
        if idx_range is None:
            idx_range = self.idx_range
            
        I = self.periodogram(params, idx_range)
        f, omegas = self.model.f(params, idx_range, self.data.N)
        
        loglik = - ( np.log(f) + I / f )
        
        if return_sum:
            constant = - self.data.N * np.log(2 * np.pi)
            return np.sum(loglik) + constant
        
        return loglik
            

class Gaussian(Likelihood):
    """Legacy placeholder for a generic Gaussian likelihood."""

    def __call__(self, params: np.ndarray):
        raise NotImplementedError("This is not implemented yet!")


@lru_cache(maxsize=1)
def _load_supergauss():
    try:
        from rpy2.rinterface_lib.embedded import RRuntimeError
    except (ImportError, OSError, ValueError, RuntimeError):
        return None
    try:
        from rpy2.robjects.packages import importr
        from rpy2.robjects.vectors import FloatVector

        return importr("SuperGauss").Toeplitz["new"], FloatVector, RRuntimeError
    except (ImportError, OSError, ValueError, RuntimeError, RRuntimeError):
        return None


def _has_positive_circulant_embedding(acf: numpy.ndarray) -> bool:
    # The Toeplitz matrix is a principal submatrix of this symmetric circulant.
    # A positive circulant spectrum certifies positive definiteness in O(n log n).
    circulant = numpy.concatenate((acf, acf[-2:0:-1]))
    eigenvalues = rfft(circulant).real
    tolerance = 8 * numpy.finfo(float).eps * numpy.log2(circulant.size) * numpy.abs(circulant).sum()
    return bool(numpy.all(eigenvalues > tolerance))


class GaussianARFIMA(Likelihood):
    """Exact ARFIMA likelihood, using SuperGauss when available."""

    def __init__(self, data: Data, model: TimeSeriesModel, *, use_supergauss: bool = True):
        super().__init__(data, model)
        self.use_supergauss = use_supergauss

    def __call__(self, params: np.ndarray) -> float:
        beta = params[:self.model.k]
        residuals = numpy.asarray(self.data.y - self.data.xs.T @ beta, dtype=float)
        acf = numpy.asarray(self.model.cov_func(params, max_lag=len(residuals) - 1), dtype=float)
        n = len(residuals)
        if not numpy.isfinite(acf).all() or acf[0] <= 0:
            return -numpy.inf

        # Normalize by the marginal variance for both Toeplitz backends.
        variance = acf[0]
        acf = acf / variance
        if self.use_supergauss and n > 1:
            backend = _load_supergauss()
            if backend is not None and _has_positive_circulant_embedding(acf):
                new_toeplitz, float_vector, r_error = backend
                try:
                    matrix = new_toeplitz(acf=float_vector(acf))
                    log_det = matrix["log_det"]()[0]
                    quadratic = residuals @ numpy.asarray(matrix["solve"](float_vector(residuals))) / variance
                    if numpy.isfinite(log_det) and numpy.isfinite(quadratic) and quadratic >= 0:
                        return -0.5 * (n * numpy.log(2 * numpy.pi * variance) + log_det + quadratic)
                except r_error:
                    pass
        # The Durbin recursion gives the log determinant via innovation variances.
        toeplitz = numpy.concatenate((acf[:0:-1], acf))
        try:
            solved, _ = levinson(toeplitz, residuals)
            if n > 1:
                _, reflection = levinson(toeplitz[1:-1], acf[1:])
                coefficients = reflection[1:]
                if not numpy.isfinite(coefficients).all() or numpy.any(numpy.abs(coefficients) >= 1):
                    return -numpy.inf
                log_det_correlation = numpy.arange(n - 1, 0, -1) @ numpy.log1p(-coefficients**2)
            else:
                log_det_correlation = 0.0
        except (ValueError, numpy.linalg.LinAlgError):
            return -numpy.inf
        quadratic = residuals @ solved / variance
        if not numpy.isfinite(quadratic):
            return -numpy.inf
        return -0.5 * (n * numpy.log(2 * numpy.pi * variance) + log_det_correlation + quadratic)


class KalmanFilter(Likelihood):
    
    def __init__(self, data: Data, model: TimeSeriesModel):
        if model.d_bool or model.lambda_bool:
            raise ValueError("Cannot use exact Kalman Filter for long-memory processes.")
        super().__init__(data, model)
        
    def __call__(self, params):
        """ 
        kalman filter only for DLR with ARMA(p,q) errors, Hamilton ssm
        1. https://faculty.washington.edu/ezivot/econ584/notes/statespacemodels.pdf
        2. http://www-stat.wharton.upenn.edu/~stine/stat910/lectures/14_state_space.pdf
        3. https://stats.stackexchange.com/questions/202903/start-up-values-for-the-kalman-filter
        """
        beta, phi, d_, loglambda, theta, var = self.model.unpack(params)
        
        eta = self.data.y - np.sum(self.data.xs.T*beta, axis=1)
        
        p,q=len(phi), len(theta)
        d = max(p,q+1)
        
        phi_vec = np.concatenate([phi, np.zeros(d-p)])[None,:]
        T   = np.vstack((phi_vec, np.hstack((np.eye(d-1),np.zeros((d-1,1))))))
    
        R = np.concatenate([np.ones(1),np.zeros(d-1)])[:,None]
    
        Z = np.concatenate([np.ones(1), theta, np.zeros(d-q-1)])[None,:]    
        Q = np.array([var])
        
        
        a0 = np.zeros(d)
        P0 = 2*np.eye(d)
            
        ll=0
        for i in range(self.data.N):
            if i==0:
                a_pred = a0
                P_pred = P0
            else:
                a_pred = T @ a_post
                P_pred = T @ P_post @ T.T + Q * R @ R.T
                
            v = eta[i] - Z @ a_pred
            M = P_pred @ Z.T
            f = Z @ M
         
            a_post = a_pred + np.squeeze(M*v/f)
            P_post = P_pred - M@M.T/f
            
            ll += -.5*(np.log(f) + v**2/f)
    
        return np.squeeze(ll)
