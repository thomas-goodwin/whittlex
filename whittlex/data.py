import numpy as np

from whittlex import utils

from functools import cached_property
from typing import Tuple


def split_test_train(x: np.ndarray, T: int, ntest: int, lag: int=0) -> Tuple[np.ndarray]:
    # TODO: this is changed, works only for DLR, make sure to work on ARMAx

    # TODO: move this function to utils
    if (not isinstance(lag,int)) or (lag<0):
        raise TypeError('lag must be positiive integer')

    x = np.array(x)
    idx = T+lag
    x_full = x[...,:idx+ntest]
    if x.ndim==2:
        x_new, x_test  = np.split(x_full, [idx], axis=1)
    else:
        x_new, x_test = np.split(x_full, [idx])
    return x_new, x_test, x_full


class Data:
    # TODO: make individual y and x class!!
    def __init__(self,
                 y:  np.ndarray,
                 xs: list[np.ndarray],
                 lagged_predictors: bool=False,
                 nlag_predictors:   int=1,
                 d: int=0, dlag:  int=0,
                 D: int=0, Dlag:  int=0,
                 ntest: int=100
                 ):

        if not isinstance(d, int) or d < 0:
            raise ValueError("d must be a non-negative integer")
        if d > 0 and (not isinstance(dlag, int) or dlag <= 0):
            raise ValueError("dlag must be a positive integer when differencing")
        if D != 0:
            raise ValueError("Seasonal differencing via D is not implemented; difference the inputs first")

        self.n_predictors = len(xs)

        self.lagged_predictors = lagged_predictors
        self.nlag_predictors   = nlag_predictors

        self.d    = d
        self.dlag = dlag

        self.D    = D       # TODO: not using D or Dlag
        self.Dlag = Dlag

        self.ntest = ntest


        if self.lagged_predictors:
            y  = y[ self.nlag_predictors: ]
            xs = np.array([ x[ :-self.nlag_predictors ] for x in xs ])

        n = len(y) - self.d * self.dlag - self.ntest
        if n<=1000:
            raise ValueError(f'need > {1000 + self.ntest} observations')   # TODO: change this?
        elif n%1000==0:
            n-=1
        else:
            pass

        self.N = (n) - (n%1000) + 1          # len(I)-1 divisible by 1000 for subsampling

        if isinstance(self.d, int) and self.d>0:

            self.undiff_y,  self.undiff_y_test,  self.undiff_y_full  = split_test_train(y,  self.N+self.d*self.dlag, ntest=self.ntest, lag=0)
            self.undiff_xs, self.undiff_xs_test, self.undiff_xs_full = split_test_train(xs, self.N+self.d*self.dlag, ntest=self.ntest, lag=0)

            y  = utils.diff(y, self.dlag, order=self.d)
            xs = np.array([utils.diff(x, self.dlag, order=self.d) for x in xs])

        self.y, self.y_test, self.y_full    = split_test_train(y , self.N, self.ntest, lag=0)
        self.xs, self.xs_test, self.xs_full = split_test_train(xs, self.N, self.ntest, lag=0)

        # self.xs_original = self.xs.copy()    # for ARMAx
        self.frozen = True


    def __setattr__(self, name, value):
        if getattr(self, 'frozen', False):
            raise AttributeError('Attempt to modify immutable object')
        super(Data, self).__setattr__(name, value)

    def __repr__(self):
        return 'Time series data:\n'             + \
            f'N={self.N}, ntest={self.ntest},\n' + \
            f'y: {self.y.round(3)},\n'           + \
            f'xs ({self.n_predictors}):\n {self.xs.round(3)}.'

    @property
    def name(self):
        return f'T = {self.T} and ntest={self.ntest}.'

    @property
    def k(self):
        return len(self.xs)

    @property
    def T(self):
        return self.N

    @property
    def idx_range(self):
        return np.arange(0, len(self.y_fft))

    @cached_property     # compute ffts only once
    def y_fft(self):
        return utils.compute_J(self.y, I=False)

    @cached_property
    def xs_fft(self):
        return np.array([utils.compute_J(x, I=False) for x in self.xs])
