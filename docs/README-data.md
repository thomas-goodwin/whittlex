# Reconstructing electricity demand

The release includes the cleaned inputs used by the forecasting scripts.
For Maine and Victoria, you can recover observed demand in megawatts by
adding back the stored trend and seasonal components on the transformed
scale, then applying the inverse Box–Cox transformation.

| Application | Demand remainder | Fitted component sum | Box–Cox λ |
| --- | --- | --- | --- |
| Maine | `maine_demand` in `gefcom_data_cleaned.csv` | `maine_demand_sum_of_trends` in the same CSV | 0.5 |
| Victoria | Column 2 of `vic_demand_cleaned.txt` | Column 2 of `sum_of_trends_cleaned.txt` | 0.09993089 |

## Export demand on its original scale

Run this Python code from the repository root after installing DLR-ARTFIMA.
The exports preserve row alignment before any lagging, subsetting, or
train/test split. The Victoria export uses one-based observation numbers.

```python
from pathlib import Path

import numpy as np
import pandas as pd

from dlr_artfima.utils import inv_boxcox

output = Path("results/reconstructed_data")
output.mkdir(parents=True, exist_ok=True)

gefcom = pd.read_csv("docs/gefcom/gefcom_data_cleaned.csv")
maine_transformed = gefcom["maine_demand"] + gefcom["maine_demand_sum_of_trends"]
pd.DataFrame({
    "dates": gefcom["dates"],
    "demand_mw": inv_boxcox(maine_transformed.to_numpy(), 0.5),
}).to_csv(output / "maine_demand.csv", index=False)

victoria = Path("docs/vic_elec")
vic_remainder = np.loadtxt(victoria / "vic_demand_cleaned.txt", usecols=1)
vic_trends = np.loadtxt(victoria / "sum_of_trends_cleaned.txt", usecols=1)
pd.DataFrame({
    "observation": np.arange(1, len(vic_remainder) + 1),
    "demand_mw": inv_boxcox(vic_remainder + vic_trends, 0.09993089),
}).to_csv(output / "victoria_demand.csv", index=False)
```

The reconstruction restores all 124,200 Maine and 52,608 Victoria demand
observations in the included files. The Victoria application scripts select
the first 50,200 rows before lag alignment. For forecast means and intervals
on the original scale, see [`Forecast.predict`](../dlr_artfima/forecasting.py).
It applies the inverse transformation to the interval endpoints and a
bias adjustment to the forecast mean.

The cleaned files contain the model remainders for Maine temperature,
Vermont demand, and Victoria temperature. Reconstructing those original
series requires their own fitted components and transformation parameters.

## Rebuild the GEFCom training CSV from the legacy inputs

If you have the legacy files, place `gefcom.txt` and `gefcom_data.csv` in
your working directory. The TXT contains the four model columns and a
one-based row index. The original CSV supplies the hourly timestamps.
Match rows by position, keeping the values from the TXT and the dates
from the original CSV.

```python
import pandas as pd

model_data = pd.read_csv("gefcom.txt", sep=r"\s+")
dates = pd.read_csv("gefcom_data.csv", usecols=["dates"])
if len(model_data) != len(dates) or list(model_data.index) != list(range(1, len(dates) + 1)):
    raise ValueError("The legacy GEFCom files must have matching, ordered rows")

cleaned = pd.concat([dates, model_data.reset_index(drop=True)], axis=1)
cleaned.to_csv("gefcom_data_cleaned.csv", index=False)
```

This rebuild uses the existing preprocessed model values. Repeat the
original seasonal and trend decomposition only when starting from raw
observations, which requires the original preprocessing settings.

See [application inputs and run commands](DATA.md) for the model workflows.
