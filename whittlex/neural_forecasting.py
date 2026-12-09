import numpy as np
import pandas as pd

from neuralforecast import NeuralForecast

from typing import Any, List, Optional, Union, Dict


def sliding_window_NeuralForecast(
        hs: List[int],
        Model: Any,
        df_full: pd.DataFrame,
        ntest: int,
        model_kwargs: Dict,
        historical_exog_list: Optional[List[str]] = None,
        future_exog_list: Optional[List[str]] = None,
        n_epochs: int = 500,
        freq: Union[str, int] = 1,
        save_models: bool = False
        ):
    """Refit and predict on fixed-length windows for each available horizon."""
    if not isinstance(ntest, (int, np.integer)) or not 0 < ntest < len(df_full):
        raise ValueError("ntest must leave non-empty training and testing sets")
    if len(hs) == 0 or any(
        not isinstance(h, (int, np.integer)) or h <= 0 or h > ntest for h in hs
    ):
        raise ValueError("hs must contain positive integer horizons no larger than ntest")
    required = {"unique_id", "ds", "y", *(historical_exog_list or []), *(future_exog_list or [])}
    if not required.issubset(df_full.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df_full.columns))}")
    if df_full["unique_id"].nunique() != 1:
        raise ValueError("Sliding-window forecasting supports exactly one time series")
    df_full = df_full.sort_values("ds").reset_index(drop=True)
    if df_full["ds"].duplicated().any():
        raise ValueError("Timestamps must be unique")

    train_size = len(df_full) - ntest
    horizons = np.sort(hs)
    forecasts = []
    models = []

    for origin in range(ntest):
        train_end = origin + train_size
        training = df_full.iloc[origin:train_end]
        for horizon in horizons:
            if origin + horizon > ntest:
                break

            print(f"Forecasting origin {origin + 1}/{ntest}, horizon {horizon}")
            model = Model(
                h=horizon,
                hist_exog_list=historical_exog_list,
                futr_exog_list=future_exog_list,
                scaler_type="robust",
                max_steps=n_epochs,
                **model_kwargs,
            )
            neural_forecast = NeuralForecast(models=[model], freq=freq)
            neural_forecast.fit(df=training, val_size=0, time_col="ds", target_col="y")

            held_out = df_full.iloc[train_end:train_end + horizon]
            future = None
            if future_exog_list:
                future = held_out[["unique_id", "ds", *future_exog_list]].copy()
            forecast = neural_forecast.predict(futr_df=future)
            if "unique_id" not in forecast.columns:
                forecast = forecast.reset_index()

            truth = held_out[["unique_id", "ds", "y"]].rename(columns={"y": "y_test_true"})
            aligned = forecast.merge(
                truth, on=["unique_id", "ds"], how="left", validate="one_to_one", indicator=True,
            )
            if len(aligned) != horizon or (aligned["_merge"] != "both").any():
                raise ValueError("Forecast timestamps do not match the held-out observations")

            forecasts.append(aligned.drop(columns="_merge").sort_values("ds").reset_index(drop=True))
            if save_models:
                models.append(model)

    return forecasts, models
