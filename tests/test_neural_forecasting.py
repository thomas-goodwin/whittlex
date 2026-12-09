"""Check neural forecast data boundaries without running expensive training."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def load_forecaster(fake_nf):
    # Load the wrapper alone so these checks need no NeuralForecast installation.
    path = Path(__file__).parents[1] / 'dlr_artfima' / 'neural_forecasting.py'
    tree = ast.parse(path.read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
    namespace = {'np': np, 'pd': pd, 'NeuralForecast': fake_nf}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace['sliding_window_NeuralForecast']


def test_training_excludes_future_and_truth_is_matched_by_timestamp():
    calls = []
    class Model:
        def __init__(self, **kwargs):
            self.h = kwargs['h']
            assert kwargs['futr_exog_list'] == ['x']
    class FakeNF:
        def __init__(self, models, freq):
            self.model = models[0]
        def fit(self, df, **kwargs):
            self.train = df.copy()
        def predict(self, futr_df):
            assert list(futr_df.columns) == ['unique_id', 'ds', 'x']
            assert self.train.ds.max() < futr_df.ds.min()
            assert len(futr_df) == self.model.h
            calls.append((self.train, futr_df))
            return futr_df[['unique_id', 'ds']].iloc[::-1].copy()
    df = pd.DataFrame({'unique_id': ['a'] * 8, 'ds': np.arange(8),
                       'y': np.arange(8) * 10, 'x': np.arange(8) + 100})
    forecast = load_forecaster(FakeNF)
    results, _ = forecast([1, 3], Model, df.iloc[::-1], 3, {}, future_exog_list=['x'])
    assert len(calls) == 4
    assert calls[0][0].ds.tolist() == [0, 1, 2, 3, 4]
    for result in results:
        np.testing.assert_array_equal(result.y_test_true, result.ds * 10)


@pytest.mark.parametrize('ntest,hs', [(0, [1]), (8, [1]), (3, [0]), (3, [4]), (3, [])])
def test_invalid_forecast_inputs(ntest, hs):
    df = pd.DataFrame({'unique_id': ['a'] * 8, 'ds': np.arange(8), 'y': np.arange(8)})
    with pytest.raises(ValueError):
        load_forecaster(None)(hs, None, df, ntest, {})
