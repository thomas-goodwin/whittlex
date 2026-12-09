import numpy as np
from dlr_artfima import Data
from dlr_artfima.data import split_test_train
from numpy.testing import assert_allclose
import dlr_artfima.utils as he



def test_split_test_train():
    T = 1000
    ntest = 20
    y = np.arange(T+ntest+21)
    xs = np.array([np.arange(T+ntest+41) for _ in range(2)])


    y, y_test,  y_full    = split_test_train(y, 1001, ntest=ntest, lag=0)
    assert_allclose(np.arange(T+1), y)
    assert_allclose(np.arange(T+1, T+ntest+1), y_test)
    assert_allclose(np.arange(0, T+ntest+1), y_full)

    xs_new, xs_test, xs_full  = split_test_train(xs, 1001, ntest=ntest, lag=0)
    assert_allclose(xs[...,:T+1], xs_new)
    assert_allclose(xs[...,T+1:T+ntest+1], xs_test)
    assert_allclose(xs[...,:T+ntest+1], xs_full)


def test_data_N():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]
    data = Data(y, xs, lagged_predictors=False)

    assert_allclose(np.arange(0, 501), data.idx_range)

def test_data_y_xs():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]
    data1 = Data(y, xs, lagged_predictors=False)

    assert_allclose(y[:1001], data1.y)
    assert_allclose(y[1001:1101], data1.y_test)
    assert_allclose(y[:1101], data1.y_full)

    assert_allclose(np.array(xs)[:,:1001], data1.xs)
    assert_allclose(np.array(xs)[:,1001:1101], data1.xs_test)
    assert_allclose(np.array(xs)[:,:1101], data1.xs_full)

    data2 = Data(y, xs, lagged_predictors=True)

    assert_allclose(y[1:1002], data2.y)
    assert_allclose(y[1002:1102], data2.y_test)
    assert_allclose(y[1:1102], data2.y_full)
    assert_allclose(np.array(xs)[:,:1001],     data2.xs)
    assert_allclose(np.array(xs)[:,1001:1101], data2.xs_test)
    assert_allclose(np.array(xs)[:,:1101],     data2.xs_full)



def test_data_y_xs_diff():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]
    data1 = Data(y, xs, lagged_predictors=False, d=1, dlag=1)

    true_y = he.diff(y, 1)
    true_xs = np.array([he.diff(x, 1) for x in xs])

    assert_allclose(true_y[:1001],     data1.y)
    assert_allclose(true_y[1001:1101], data1.y_test)
    assert_allclose(true_y[:1101],     data1.y_full)

    assert_allclose(true_xs[:,:1001], data1.xs)
    assert_allclose(true_xs[:,1001:1101], data1.xs_test)
    assert_allclose(true_xs[:,:1101], data1.xs_full)


    data2 = Data(y, xs, lagged_predictors=True, d=1, dlag=1)

    true_y = he.diff(y[1:], 1)
    true_xs = np.array([he.diff(x, 1) for x in xs])
    assert_allclose(true_y[:1001], data2.y)
    assert_allclose(true_xs[:,:1001], data2.xs)

    assert_allclose(true_y[1001:1101], data2.y_test)
    assert_allclose(true_y[:1101],    data2.y_full)
    assert_allclose(true_xs[:,:1001],     data2.xs)
    assert_allclose(true_xs[:,1001:1101], data2.xs_test)
    assert_allclose(true_xs[:,:1101],     data2.xs_full)


def test_data_fft():
    y = np.arange(1200)
    xs = [np.arange(1221) for _ in range(2)]

    data1 = Data(y, xs, lagged_predictors=False)

    y_fft = he.compute_J(y[:1001], I = False)
    xs_fft = [he.compute_J(x[:1001], I=False) for x in xs]
    assert_allclose(y_fft, data1.y_fft)
    assert_allclose(xs_fft, data1.xs_fft)

    data2 = Data(y, xs, lagged_predictors=True, nlag_predictors=1)

    y_fft = he.compute_J(y[1:1002],  I=False)
    xs_fft = [he.compute_J(x[:1001], I=False) for x in xs]
    assert_allclose(y_fft, data2.y_fft)
    assert_allclose(xs_fft, data2.xs_fft)

    data3 = Data(y, xs, lagged_predictors=False, nlag_predictors=0, d=1, dlag=1)

    true_y = he.diff(y, 1)
    true_xs = np.array([he.diff(x, 1) for x in xs])

    y_fft  = he.compute_J(true_y[:1001], I=False)
    xs_fft = [he.compute_J(x[:1001],     I=False) for x in true_xs]
    assert_allclose(y_fft, data3.y_fft)
    assert_allclose(xs_fft, data3.xs_fft)

    data4 = Data(y, xs, lagged_predictors=True, nlag_predictors=1, d=1, dlag=1)

    true_y = he.diff(y[1:], 1)
    true_xs = np.array([he.diff(x, 1) for x in xs])

    y_fft  = he.compute_J(true_y[:1001], I=False)
    xs_fft = [he.compute_J(x[:1001],     I=False) for x in true_xs]
    assert_allclose(y_fft, data4.y_fft)
    assert_allclose(xs_fft, data4.xs_fft)



if __name__ == "__main__":

    test_split_test_train()
    test_data_N()
    test_data_y_xs()
    test_data_y_xs_diff()
    test_data_fft()
