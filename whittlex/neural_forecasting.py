import numpy as np
import pandas as pd

from neuralforecast import NeuralForecast
from neuralforecast.models import MLP, NHITS, BiTCN, RNN
from neuralforecast.losses.pytorch import DistributionLoss, MSE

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

    # length of training data
    T = len(df_full) - ntest

    # forecast horizons
    hs = np.sort(hs)



    models = []
    forecasts = []
    for t in range(ntest):

        # rolling window training data
        df_train = df_full[t: t + T]
        # print(df_train)
        # continue

        for j, h in enumerate(hs):


            if not (t + h > ntest):

                # ensure not to go past the number of testing points
                print(f"Forcasting t = {t+1}/{ntest}, h = {int(h)}")

                # construct model: h-steps-ahead
                model = Model(h=h,
                              hist_exog_list = historical_exog_list,
                              futr_exog_list = future_exog_list,
                              scaler_type="robust",
                              max_steps=n_epochs,
                              **model_kwargs
                              )


                # construct NF object
                nf = NeuralForecast(models = [model], freq = freq)     # freq="M"

                # Fit the model to the training set
                nf.fit(df = df_train, val_size = 0, time_col = "ds", target_col = "y")

                # Supply only known covariates for this forecast horizon.
                # Held-out targets are never passed to fit or predict.
                future_df = None
                if future_exog_list:
                    future_df = df_full.iloc[t + T: t + T + h][
                        ["unique_id", "ds", *future_exog_list]
                    ].copy()
                forecast = nf.predict(futr_df = future_df)


                # true testing points
                df_test = df_full[t + T: t + T + h]
                # Match truth by series and timestamp rather than row position.
                if "unique_id" not in forecast.columns:
                    forecast = forecast.reset_index()
                truth = df_test[["unique_id", "ds", "y"]].rename(columns={"y": "y_test_true"})
                forecast = forecast.merge(
                    truth, on=["unique_id", "ds"], how="left", validate="one_to_one", indicator=True
                )
                if len(forecast) != h or (forecast["_merge"] != "both").any():
                    raise ValueError("Forecast timestamps do not match the held-out observations")
                forecast = forecast.drop(columns="_merge").sort_values("ds").reset_index(drop=True)
                print(forecast.ds.values)
                print(df_test.ds.values)

                # append results
                forecasts.append(forecast)
                if save_models:
                    # save_models = False to save memory
                    models.append(model)

            else:
                # skip
                break

    return forecasts, models
