# Electricity-demand application inputs

The application scripts use the cleaned series included in this repository.
The synthetic examples and test suite generate their own inputs.

| Application | File relative to this directory | Expected format |
| --- | --- | --- |
| New England (GEFCom) | `gefcom/gefcom_data_cleaned.csv` | The original modelling columns `maine_demand`, `maine_temp`, `vt_demand`, and `maine_demand_sum_of_trends`, with their hourly `dates`. |
| Victoria | `vic_elec/vic_demand_cleaned.txt` | Whitespace-delimited numeric data, with the demand remainder in column 2. |
| Victoria | `vic_elec/vic_temp_cleaned.txt` | Whitespace-delimited numeric data, with the temperature remainder in column 2. |
| Victoria | `vic_elec/sum_of_trends_cleaned.txt` | Whitespace-delimited numeric data, with the fitted trend sum in column 2. |

The New England NHITS, ARMA, and ARTFIMA examples all use the original model
inputs from the legacy GEFCom text file, now packaged in the CSV with the
timestamps from the original CSV in matching row order. The target is Maine
demand, with one-hour lags of squared Maine temperature and Vermont demand.
The trend sum is included for reconstruction on the original scale. The Victoria workflows use half-hourly
remainders and fitted trend sums.

See [Reproducing the experiments](EXPERIMENTS.md) for the forecast commands,
model orders, and output formats. See [Reconstructing electricity
demand](README-data.md) for exports in megawatts.
