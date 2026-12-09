"""Regression checks for parameter handling and forecasting alignment."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from dlr_artfima import ARTFIMA, DLR_ARTFIMA, Data, Whittle
from dlr_artfima import forecasting, utils


def test_zero_loglambda_still_means_unit_tempering():
    model = ARTFIMA(0, True, True, 0, 0, 0)
    _, _, d, tempering, _, _ = model.unpack(np.array([0.7, 0., 0.]))
    assert_allclose(d, [0.7])
    assert_allclose(tempering, [1.])


def test_zero_parameters_keep_prior_density():
    model = DLR_ARTFIMA(1, 0, True, True, 0, 0, 0)
    data = Data(np.arange(1200.), [np.arange(1200.)])
    actual = Whittle(data, model).logprior(np.zeros(4))
    expected = norm.logpdf(0., scale=10.) * 3  # beta, loglambda, logvariance
    assert_allclose(actual, expected)


def test_second_order_differencing_and_alignment():
    y = np.arange(1200.) ** 2
    data = Data(y, [y], d=2, dlag=2)
    expected = utils.diff(y, 2, order=2)
    assert_allclose(data.y_full, expected[:data.N + data.ntest])
    assert len(data.undiff_y) == data.N + 4
    assert_allclose(data.undiff_y_test, y[data.N + 4:data.N + 4 + data.ntest])


def test_lpds_uses_normal_standard_deviation(monkeypatch):
    data = Data(np.arange(1200.), [np.zeros(1200)])
    model = DLR_ARTFIMA(1, 0, False, False, 0, 0, 0)
    monkeypatch.setattr(forecasting, 'conditional_normal_parameters',
                        lambda *args, **kwargs: (np.zeros(3), np.eye(3) * 4))
    lpds, means, covs = forecasting.compute_LPDS(
        model, data, np.zeros((2, 2)), [1, 3], n_samples=2)
    assert_allclose(lpds[0], norm.logpdf(data.y_test[[0, 2]], loc=0, scale=2))


@pytest.mark.parametrize('estimate', [False, True])
def test_sparse_forecast_horizons(monkeypatch, estimate):
    data = Data(np.arange(1200.), [np.zeros(1200)], ntest=4)
    def fake_lpds(model, data, draws, hs, n_samples):
        hmax = max(hs)
        means = np.tile(np.arange(1, hmax + 1), (n_samples, 1))
        covs = np.tile(np.diag(np.arange(1, hmax + 1)), (n_samples, 1, 1))
        return np.zeros((n_samples, len(hs))), means, covs
    monkeypatch.setattr(forecasting, 'compute_LPDS', fake_lpds)
    model = DLR_ARTFIMA(1, 0, False, False, 0, 0, 0)
    class FakeMCMC:
        def __init__(self, *args, **kwargs):
            self.thetas = [0.]
        def run(self, *args, **kwargs):
            return np.zeros((2, 2))
    monkeypatch.setattr(forecasting, 'AdaptiveOptimalScaling_MH', FakeMCMC)
    if estimate:
        result = forecasting.LPDS_rolling_window(model, data, [1, 3], np.zeros(2),
                                                n_samples=2, return_mean_var=True)
    else:
        result = forecasting.LPDS_rolling_window_no_estimation(
            model, data, [1, 3], np.zeros((2, 2)), n_samples=2, return_mean_var=True)
    assert_allclose(result[2][1], 3)
    assert_allclose(result[3][1], 3)


@pytest.mark.parametrize('order,lag,h,variance', [(1, 1, 3, 3), (1, 2, 3, 2), (2, 1, 3, 14)])
def test_undifferenced_forecast_mean_and_variance(monkeypatch, order, lag, h, variance):
    y = np.arange(1200.) ** order
    data = Data(y, [np.zeros(1200)], d=order, dlag=lag)
    model = DLR_ARTFIMA(1, 0, False, False, 0, 0, 0)
    forecast = forecasting.Forecast(data, model)
    monkeypatch.setattr(forecast, 'prepare_sigmas_matrices', lambda *a, **k: None)
    monkeypatch.setattr(forecast, 'compute_mu_bar',
                        lambda *a, **k: (np.full(h, lag ** order * (2 if order == 2 else 1)), np.eye(h)))
    means, variances = forecast.h_step_ahead_rolling_window(
        np.zeros(2), h, data.y_full, np.zeros(1), max_lag=2)
    assert_allclose(means, data.undiff_y_test)
    assert_allclose(variances, variance)
