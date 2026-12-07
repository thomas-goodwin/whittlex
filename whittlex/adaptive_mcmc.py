import numpy as np
from numpy import ndarray
from numpy.random import rand

from scipy.stats import norm

from time import time
from typing import Callable


def update_mean_and_Sigma(i: int,
                          x: ndarray,
                          x_bar: ndarray,
                          Sigma_hat: ndarray
                          ):
    """
    Updating the mean and covariance of x (as new draws come through). 
    Everything written in terms of (i+1)
    """
    
    assert i != 0, "divide by zero error"
    
    mid = x_bar[None] * x_bar[:,None]
    
    x_bar = (i * x_bar + x) / (i + 1)
    
    Sigma_hat = (
        ((i - 1) / i) * Sigma_hat + mid
        - ((i + 1) / i) * x_bar[None] * x_bar[:, None]
        + (1 / i) * x[None] * x[:, None]
    )

    return x_bar, Sigma_hat


class AdaptiveOptimalScaling_MH:
    """
    An implementation of: 
        Adaptive optimal scaling of Metropolis–Hastings algorithms using the Robbins–Monro process, Garthwaite et al. (2014),
        https://arxiv.org/abs/1006.3690
        
    This is the multivariate case.        
    Based on R code from: https://web.maths.unsw.edu.au/~yanan/RM.html
    
    This also implements the adaptive Metropolis algorithm based on Haario et al. (2001), together with Garthwaite et al. (2014)
    """
    
    def __init__(self, target: Callable, dim: int, pstar: None | float = None, x0: None | ndarray = None, sigma0: float = 1.):
        """
        Parameters
        ----------
        target: Callable
            Log-pdf of the target distribution.
        dim: int
            Dimension of the distribution.
        pstar: 
            The optimal acceptance probability. If None,
            it is chosen as optimal, for multivariate case is 0.234.
        x0:
            Starting position of the chain.
        
        Returns
        -------
        None.
        """
        
        self.target = target
        self.dim = dim
        
        if pstar is None:
            pstar = 0.234
                
        self._pstar = pstar
        
        
        self.alpha = self.compute_alpha(self.pstar)
        self._n0 = round(5 / (self.pstar * (1 - self.pstar)))
        
        if x0 is None:
            x0 = np.ones(dim)
        
        self.x_bar = x0.copy()
        self.Sigma_bar = np.eye(self.dim)    
        
        self.draws  = [x0]
        self.thetas = [np.log(sigma0)]    # log scaling constant for RW-MH, i.e. theta = ln(sigma)
        
    
    @property
    def n0(self):
        return self._n0
        
    @property
    def pstar(self):
        return self._pstar
    
    def compute_alpha(self, pstar: float):
        return - norm.ppf(pstar / 2)
    
    def update_theta(self, theta: float, p: float, i: int):
        """
        Updates theta = exp(sigma).
        pstar is optimal acceptance rate.
        p is acceptance probability of MCMC at iteration i.
        """
        
        c = (1 - 1 / self.dim) * np.sqrt(2 * np.pi) * np.exp(self.alpha ** 2 / 2) / (2 * self.alpha) \
                + 1 / (self.dim * self.pstar / (1 - self.pstar))
                
        eps = max(200, i / self.dim)
            
        theta += c * (p - self.pstar) / eps   
        return theta


    def run(self, niter: int, burn_in: int = 0, thin: int = 1, n_disp: int = 500, **target_kwargs):
        """
        Run MCMC.
        """
        
        x0     = self.draws[-1]
        theta0 = self.thetas[-1]
        
        imax = 100    # max number of iterations before the last restart
        num_big   = 0
        num_small = 0
        
        A = []
        
        i = 0
        num_iter = 0
        
        theta = theta0.copy()
        crnt = x0.copy()
        bottom = self.target(crnt, **target_kwargs)
        
        t0 = time()
        while i < niter:
            
            if (i + 1) % n_disp == 0:
                print(f'Iteration: {i+1}    Acceptance rate: {np.mean(A[i-(n_disp-1): (i+1)]).round(3)}    Time: {np.round(time()-t0,3)}s')
                
            if i <= 100 - 1:
                prop_cov = np.eye(self.dim)
                
            else:
                prop_cov = np.exp(theta) * self.Sigma_bar
                
            prop = np.random.multivariate_normal(crnt, prop_cov)
            
            top = self.target(prop, **target_kwargs)
            
            p = min(1, np.exp(top - bottom))
            if rand() < p:
                crnt = prop
                bottom = top
                
            num_iter += 1
            
            if (i > 1):
                self.x_bar, self.Sigma_bar = update_mean_and_Sigma(i, crnt, self.x_bar, self.Sigma_bar)
                self.Sigma_bar += (1 / i) * np.eye(self.dim) 
                
                
            if i > self.n0:
                theta = self.update_theta(theta, p, i)
                
                if (i <= (imax + self.n0)) and ((num_big < 5) | (num_small < 5)):  
                    too_big   = np.exp(theta) > 3 * np.exp(theta0)
                    too_small = np.exp(theta) < np.exp(theta0) / 3
                    
                    if too_big | too_small:
                        print(f'Restarting algorithm at {num_iter}th iteration')
                        
                        num_big   += too_big
                        num_small += too_small
                        i = self.n0
                        theta0 = theta
            
            
            self.draws.append(crnt)
            self.thetas.append(theta)
            A.append(p)
            
            i += 1
        
        draws = np.stack(self.draws[burn_in:])
        print('optimal p* = 0.234,', f'estimated p*: {round(sum(A) / len(A), 3)}')        
        return draws[::thin]
