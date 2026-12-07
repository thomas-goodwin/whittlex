# Electricity-demand application inputs

The application scripts require preprocessed series, supplied locally. The
synthetic examples and test suite run without external datasets.

| Application | File relative to this directory | Expected format |
| --- | --- | --- |
| New England (GEFCom) | `gefcom/gefcom.txt` | Space-delimited table with a header. Required columns are `maine_demand`, `maine_temp`, `vt_demand`, and `maine_demand_sum_of_trends`. |
| New England (GEFCom) | `gefcom/gefcom_data.csv` | CSV with a parseable `dates` column aligned with the series. |
| Victoria | `vic_elec/vic_demand.txt` | Whitespace-delimited numeric data, with the demand remainder in column 2. |
| Victoria | `vic_elec/vic_temp.txt` | Whitespace-delimited numeric data, with the temperature remainder in column 2. |
| Victoria | `vic_elec/sum_of_trends.txt` | Whitespace-delimited numeric data, with the fitted trend sum in column 2. |

The application workflows use detrended series and fitted trend sums. Use the
same preprocessing and observation alignment as the research manuscript for
replication. The study uses hourly data for Maine and Vermont and half-hourly
data for Victoria.

After placing the files, run these commands from the repository root.

```bash
python docs/gefcom/gefcom_forecasting_comparison_sliding_window.py
python docs/gefcom/gefcom_forecasting_neural_models.py
python docs/vic_elec/DIC_sampling.py
python docs/vic_elec/best_models_DIC.py
python docs/vic_elec/vic_elec_forecasting_neural_models.py
python docs/revision/vic_prior_sensitivity.py
```

These scripts perform full model fitting or rolling forecast experiments and
can take substantially longer than the synthetic examples.
