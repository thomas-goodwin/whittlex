"""Smoke-check dataset setup and neural covariate wiring without model training."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize('dataset,covariates', [('gefcom', ['x1', 'x2']), ('vic_elec', ['x1'])])
def test_neural_dataset_script(dataset, covariates, monkeypatch, tmp_path):
    path = Path(__file__).parents[1] / 'docs' / dataset / f'{dataset}_forecasting_neural_models.py'
    data_dir = tmp_path / 'inputs'
    data_dir.mkdir()
    values = np.arange(1200, dtype=float)
    if dataset == 'gefcom':
        pd.DataFrame({
            'maine_demand': values,
            'maine_temp': values + 1,
            'vt_demand': values + 2,
            'maine_demand_sum_of_trends': values + 3,
        }).to_csv(data_dir / 'gefcom.txt', sep=' ', index=False)
        pd.DataFrame({
            'dates': pd.date_range('2003-03-01', periods=len(values), freq='h'),
        }).to_csv(data_dir / 'gefcom_data.csv', index=False)
    else:
        for name, offset in [('vic_demand', 0), ('vic_temp', 1), ('sum_of_trends', 2)]:
            np.savetxt(data_dir / f'{name}.txt', np.column_stack((values, values + offset)))
    tree = ast.parse(path.read_text().replace("save_forecasts = True", "save_forecasts = False"))
    # Replace only expensive neural dependencies and plotting; run real data setup.
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and (
            (node.module or '').startswith('neuralforecast')
            or node.module in {'whittlex.neural_forecasting', 'whittlex.plotting'}
        )
    )]
    calls = []
    def fake_forecast(hs, model, df, ntest, **kwargs):
        calls.append(kwargs)
        assert kwargs['historical_exog_list'] is None
        assert kwargs['future_exog_list'] == covariates
        assert set(covariates).issubset(df.columns)
        assert len(df) > ntest
        return [], []
    namespace = {'__file__': str(data_dir / path.name), 'NHITS': object(),
                 'DistributionLoss': lambda **kwargs: None,
                 'sliding_window_NeuralForecast': fake_forecast,
                 'plot_time_series_and_acf': lambda *args, **kwargs: None}
    monkeypatch.chdir(tmp_path)
    exec(compile(tree, str(path), 'exec'), namespace)
    assert len(calls) == 1
