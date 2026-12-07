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
