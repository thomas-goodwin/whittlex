from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch

from neuralforecast.models import MLP, NHITS, BiTCN, RNN
from neuralforecast.losses.pytorch import DistributionLoss, MSE

from whittlex.select_model import Select_Model
from whittlex.data import Data
from whittlex.models import DLR_ARTFIMA
from whittlex.likelihoods import Whittle, Gaussian
from whittlex.forecasting import Forecast, LPDS_rolling_window
from whittlex.adaptive_mcmc import AdaptiveOptimalScaling_MH
from whittlex.plotting import plot_time_series_and_acf, plot_marginals, plot_forecasts
from whittlex import utils
from whittlex.neural_forecasting import sliding_window_NeuralForecast

import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 18.0,
                     "axes.spines.top": False,
                     "axes.spines.right": False})

### Loading data ###

DATA_DIR = Path(__file__).resolve().parent

np.random.seed(12345)
dataset_name = "gefcom"

data = pd.read_csv(DATA_DIR / f"{dataset_name}.txt", sep=" ")   # these are remainder
# dates = data.index.to_numpy()

y_decomp, x1_decomp, x2_decomp = data[["maine_demand", "maine_temp", "vt_demand"]].to_numpy().T

dates = pd.to_datetime(pd.read_csv(DATA_DIR / "gefcom_data.csv").dates)
labels = ["Maine electricity demand", "Maine temperature", "Vermont electricity demand"]
# plot_time_series([y_decomp, x1_decomp, x2_decomp], dates, labels, figsize=(14,7))

# stop

cutoff = 124200
y = y_decomp[:cutoff]
xs = [x1_decomp[:cutoff]**2, x2_decomp[:cutoff]]
original_data = {"sum_of_trends": data["maine_demand_sum_of_trends"][:cutoff].to_numpy(), "lamb":0.5}
k = len(xs)


# number of testing points
ntest = 100
# constructing data
data = Data(y=y, xs = xs, lagged_predictors=True, nlag_predictors=1, ntest = ntest)
# number of training observations
T = data.T

# index
dates_full = np.arange(1, T + ntest + 1)


# constructing dataframe for training and testing
df_full = pd.DataFrame(
                data = {"y": data.y_full,
                        "x1": data.xs_full[0],
                        "x2": data.xs_full[1],
                        "ds": dates_full,
                        "unique_id": 1
                        },
                # index = dates_full,
                )



# forecast horizons
hs = np.arange(1,16)
# Configure the model
n_epochs = 500
input_size = 50


hist_exog_list = None
# hist_exog_list = ["x1", "x2"]
# futr_exog_list = None
futr_exog_list = ["x1", "x2"]


model_kwargs = {
    "accelerator": "mps" if torch.backends.mps.is_available() else "auto",
    "devices": 1,
    "input_size": input_size,
    "loss": DistributionLoss(distribution="Normal", return_params = True),
    # put all below to false for silent training
    "enable_progress_bar": True,
    "enable_model_summary": True,
    "logger": True # Disables all logging (e.g., TensorBoard)
}



forecasts, models = sliding_window_NeuralForecast(hs,
                                                  NHITS,
                                                  df_full,
                                                  ntest,
                                                  model_kwargs = model_kwargs,
                                                  historical_exog_list = hist_exog_list,
                                                  future_exog_list = futr_exog_list,
                                                  n_epochs = n_epochs,
                                                  save_models = False)


save_forecasts = True
if save_forecasts:
    # save forecasts
    # TODO: use dictionary h=1, etc.
    horizon_index = {int(h): i for i, h in enumerate(np.sort(hs))}
    f = [[] for _ in hs]
    for forecast in forecasts:

        # append
        idx = horizon_index[len(forecast)]
        f[idx].append(forecast)

    import pickle
    forecast_type = "future_covariates" if futr_exog_list else (
        "historical_covariates" if hist_exog_list else "no_covariates"
    )
    # Keep previous experiment results intact.
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = DATA_DIR / f"{dataset_name}_forecasts_NHITS_model_{forecast_type}_{run_id}.pkl"
    with output_path.open("wb") as output_file:
        pickle.dump(f, output_file)
    print(f"Saved forecasts to {output_path}")
