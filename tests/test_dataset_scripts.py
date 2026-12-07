"""Verify that the experiment runner uses the bundled data with one-step lags."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest


DOCS = Path(__file__).resolve().parents[1] / "docs"
load_data = runpy.run_path(str(DOCS / "run_electricity_experiment.py"))["load_data"]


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
