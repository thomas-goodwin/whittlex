import numpy as np
from whittlex import Data, ARTFIMA, DLR_ARTFIMA, Whittle, Gaussian, KalmanFilter
from numpy.testing import assert_allclose, assert_array_almost_equal
import whittlex.utils as he
import matplotlib.pyplot as plt
from autograd import grad, hessian

# TODO: test KalmanFilter!!

def test_idx_range():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]

    data = Data(y, xs, lagged_predictors=False)

    k,p,d_bool,lambda_bool,q,P,Q, = 2, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q,
                      P=P, Q=Q, seasonal_lag=seasonal_lag)

    whittle = Whittle(data, dlr)

    assert_allclose(np.arange(1, len(data.y_fft)), whittle.idx_range )

def test_whittle():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]

    data = Data(y, xs, lagged_predictors=False)

    k,p,d_bool,lambda_bool,q,P,Q, = 2, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q,
                      P=P, Q=Q, seasonal_lag=seasonal_lag)

    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2])

    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499
    rlambda_ = np.random.rand(int(lambda_bool))
    # print(rd, rlambda_)

    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.

    params = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]

    whittle = Whittle(data, dlr)
    assert np.isfinite(whittle.logprior(params))
    assert np.isfinite(whittle(params))
    assert np.isfinite(whittle.logpost(params))
    assert_allclose(whittle.logprior(params) + whittle(params), whittle.logpost(params))

def test_whittle_grad():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]

    data = Data(y, xs, lagged_predictors=False)

    k,p,d_bool,lambda_bool,q,P,Q, = 2, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q,
                      P=P, Q=Q, seasonal_lag=seasonal_lag)

    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2])

    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499
    rlambda_ = np.random.rand(int(lambda_bool))
    # print(rd, rlambda_)

    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.

    params = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]

    whittle = Whittle(data, dlr)

    grad_ll = grad(whittle.logpost)(params)
    hess_ll = hessian(whittle.logpost)(params)
    assert all(np.isfinite(grad_ll))
    assert np.all(np.isfinite(hess_ll))


def test_gaussian():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]

    data = Data(y, xs, lagged_predictors=False)

    k,p,d_bool,lambda_bool,q,P,Q, = 2, 2, True, True, 1, 1, 1
    seasonal_lag = 7
    dlr = DLR_ARTFIMA(k=k, p=p, d_bool=d_bool, lambda_bool=lambda_bool, q=q,
                      P=P, Q=Q, seasonal_lag=seasonal_lag)

    beta = np.random.rand(k)
    rphi = np.random.rand(p) # np.array([0.5,0.2])

    rd   = abs(np.random.rand(int(d_bool))*3)    # np.random.rand(int(d_bool))-0.5  # 0.499
    rlambda_ = np.random.rand(int(lambda_bool))
    # print(rd, rlambda_)

    rtheta = np.random.rand(q) # np.array([0.3])
    s_rphi = np.random.rand(P)
    s_rtheta = np.random.rand(Q)
    logvar = np.random.rand()  # 0.

    params = np.r_[beta, rphi, rd, rlambda_, rtheta, s_rphi, s_rtheta, logvar]

    gauss = Gaussian(data, dlr)

    import pytest
    with pytest.raises(NotImplementedError):
        gauss(params)



if __name__ == "__main__":

    test_idx_range()
    test_whittle()
    test_whittle_grad()
    test_gaussian()


def test_gaussian_arfima_matches_dense_covariance():
    from types import SimpleNamespace

    from scipy.linalg import toeplitz
    from scipy.stats import multivariate_normal

    from whittlex.likelihoods import GaussianARFIMA

    model = DLR_ARTFIMA(k=1, p=1, q=1, d_bool=True, lambda_bool=False, P=0, Q=0, seasonal_lag=0)
    params = np.array([0.2, 0.4, 0.35, -0.1, 0.2])
    data = SimpleNamespace(
        y=np.array([0.25, -0.3, 0.1, 0.8, 0.2]),
        xs=np.array([[0.1, 0.3, 0.5, 0.7, 0.9]]),
    )
    mean = data.xs.T @ params[:model.k]
    covariance = toeplitz(model.cov_func(params, max_lag=len(data.y) - 1))
    expected = multivariate_normal.logpdf(data.y, mean=mean, cov=covariance)
    np.testing.assert_allclose(GaussianARFIMA(data, model)(params), expected, rtol=1e-12)
