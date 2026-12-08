"""Verify that the experiment runner uses the bundled data with one-step lags."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


DOCS = Path(__file__).resolve().parents[1] / "docs"
runner = runpy.run_path(str(DOCS / "run_electricity_experiment.py"))
load_data = runner["load_data"]


def test_arfima_basin_hopping_steps_outside_near_zero_shortcut(monkeypatch):
    fit_regression = runner["fit_regression"]
    data = load_data("gefcom", quick=True, ntest=2)
    model = runner["DLR_ARTFIMA"](
        k=data.n_predictors, p=2, q=1, d_bool=True, lambda_bool=False, P=0, Q=0,
    )

    def check_step(objective, initial, *, minimizer_kwargs, **kwargs):
        index = model.k + model.p
        steps = minimizer_kwargs["options"]["eps"]
        short_step = initial.copy()
        short_step[index] += 1e-8
        actual_step = initial.copy()
        actual_step[index] += steps[index]
        assert objective(short_step) == objective(initial)
        assert abs(objective(actual_step) - objective(initial)) > 1e-5
        np.testing.assert_array_equal(np.delete(steps, index), np.full(model.n_params - 1, 1e-8))
        return SimpleNamespace(lowest_optimization_result=SimpleNamespace(
            x=initial, fun=objective(initial), success=True,
        ))

    monkeypatch.setitem(fit_regression.__globals__, "basinhopping", check_step)
    args = SimpleNamespace(optimizer="basin-hopping", quick=True, seed=12345)
    fit_regression(runner["GaussianARFIMA"], data, model, args)


@pytest.mark.parametrize("dataset,squared", [
    ("gefcom", "temperature"), ("gefcom", "vermont"), ("vic_elec", "temperature"),
])
def test_aligned_training_inputs(dataset, squared):
    data = load_data(dataset, quick=True, ntest=2, gefcom_square=squared)
    assert data.ntest == 2
    length = len(data.y_full)

    if dataset == "gefcom":
        cleaned = pd.read_csv(DOCS / "gefcom" / "gefcom_data_cleaned.csv", nrows=length + 1)
        demand = cleaned["maine_demand"].to_numpy()
        predictors = cleaned[["maine_temp", "vt_demand"]].to_numpy().T.copy()
        predictors[0 if squared == "temperature" else 1] **= 2
    else:
        folder = DOCS / "vic_elec"
        demand = np.loadtxt(folder / "vic_demand_cleaned.txt", usecols=1, max_rows=length + 1)
        temperature = np.loadtxt(folder / "vic_temp_cleaned.txt", usecols=1, max_rows=length)
        predictors = temperature.reshape(1, -1)

    np.testing.assert_array_equal(data.y_full, demand[1:length + 1])
    np.testing.assert_array_equal(data.xs_full, predictors[:, :length])
    np.testing.assert_array_equal(data.y_test, demand[length - 1:length + 1])
