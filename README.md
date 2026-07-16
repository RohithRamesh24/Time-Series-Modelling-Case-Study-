# Forecasting German Electricity Demand

A single Jupyter notebook that models and forecasts German electricity
demand, comparing simple statistical benchmarks, SARIMA/SARIMAX,
feature-based machine learning, and an LSTM neural network.

The project uses hourly electricity load data from Open Power System
Data, aggregated to weekly average load.

## Project aim

The aim of this project is to forecast weekly German electricity demand
and compare the performance, interpretability, and complexity of
different forecasting approaches.

The main research questions are:

1. How well do simple benchmark methods forecast weekly electricity
   demand?
2. Does a SARIMA/SARIMAX model improve on seasonal benchmarks?
3. Do temperature and holiday covariates improve forecast accuracy?
4. Do feature-based or neural models justify their additional
   complexity?
5. Which model would be most appropriate for an operational
   forecasting setting?

## Data

The target series is German electricity load from Open Power System
Data.

The original data are hourly electricity load observations. These are
cleaned, aggregated to weekly average load, and kept in MW throughout
(not converted to GW).

The main target variable is:

```text
load_mw_mean
```

Covariates used:

```text
temp_mean_c      (Berlin weekly mean temperature, from Open-Meteo)
holiday_days     (count of German public holidays that week)
has_holiday      (1 if the week contains at least one German public holiday)
```

`temp_min_c` and `temp_max_c` are also fetched but not currently used
as model inputs.

Temperature is treated carefully: in a real forecasting setting,
future temperature would not be known exactly and would need to come
from a weather forecast. The SARIMAX model here uses realised future
temperature in the test period, so that forecast is described as a
**conditional forecast**, not a true operational one. Holiday features
are known arbitrarily far in advance and are used directly, without
lagging.

## Repository structure

```text
data/
  time_series_60min_singleindex.csv   <- put the raw data file here
  processed/                          <- cleaned data, created by the notebook

src/
  time_series_modelling_case_study.ipynb   <- the entire project: data prep
                                               through final model comparison

outputs/
  figures/                <- all charts, saved as .png files
  *.csv, *.txt              <- results, metrics, and model summaries

report/                     <- put your write-up here
```

Everything - data loading, EDA, every model, and the final comparison -
lives in one notebook, organised into 27 cells under markdown headers
matching each part of the assignment brief (Part 1 through Part 7).
Running a cell that depends on an earlier one requires that earlier
cell to have already been run in the same kernel session.

## Installation

Create and activate a virtual environment.

Using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

This includes `ipykernel`, needed to run the notebook against this
environment.

## Running the notebook

1. Place the raw data file (see below) at
   `data/time_series_60min_singleindex.csv`.
2. Open `src/time_series_modelling_case_study.ipynb` in VS Code (or
   Jupyter/JupyterLab).
3. Select the `.venv` environment as the kernel (VS Code will prompt
   for this, or use the kernel picker in the top-right of the notebook).
4. Run cells top to bottom (Shift+Enter), or use "Run All."

Plots display inline below each cell and are also saved to
`outputs/figures/`, so the saved-file outputs work the same as before.

**Two cells are slow:**

- The SARIMA cell (Part 3) grid-searches 147 combinations of settings,
  taking roughly 15-35 minutes on a first run. It checkpoints to
  `outputs/sarima_grid_checkpoint.csv`, so re-running that cell after
  an interruption picks up where it left off, and finishes almost
  instantly once the checkpoint is complete.
- The LSTM cell (Part 6) trains for 15 epochs by default, taking
  roughly 10-30 minutes. Lower the `epochs` argument in that cell's
  final line for a quicker sanity check while iterating.

The notebook creates or updates the following outputs as it runs:

```text
outputs/final_metrics_table.csv
outputs/figures/16_all_models_comparison.png
outputs/benchmark_forecasts.csv, sarima_forecast.csv, sarimax_forecast.csv,
  feature_model_forecast.csv, lstm_forecast_weekly.csv
outputs/figures/*.png   (one set per model, numbered in pipeline order)
```

If the raw data file isn't present, download it from
[Open Power System Data](https://data.open-power-system-data.org/time_series/)
(the DE columns of `time_series_60min_singleindex.csv`) and save it as
`data/time_series_60min_singleindex.csv`.

## Models

### Benchmark models

```text
Mean forecast
Naive forecast
Seasonal naive forecast
Drift forecast
```

The seasonal naive model is especially important because weekly
electricity demand has strong annual seasonality - it's the floor
every other model is compared against.

### SARIMA / SARIMAX model

Non-seasonal order is grid-searched exhaustively over p in [0,6],
d in [0,2], q in [0,6] (147 combinations), selected by AIC. The
seasonal order is fixed rather than also searched:

```python
seasonal_order = (1, 1, 1, 52)
```

D=1 is supported by the ADF/KPSS results on the seasonally-differenced
series (Part 1 EDA cell); searching (P,D,Q) too was not tractable on a
single laptop core given the ~10-15s per fit at period 52. This is a
documented limitation, not an oversight.

SARIMAX adds temperature and a holiday flag as exogenous regressors,
passed through the `exog` argument. Because it uses realised future
temperature, its forecast is conditional rather than operational (see
Data section above).

### Feature-based machine-learning model

Uses a supervised learning table containing load lags (1, 2, 52
weeks), a temperature lag, holiday features, and calendar features
(month, cyclically-encoded week-of-year, trend index).

```text
RandomForestRegressor
GradientBoostingRegressor
```

Lag and holiday features are constructed so they only ever use past
(or, for holidays, calendar-certain) information. The 2-year test
horizon is forecast recursively, feeding each step's prediction back
in as the next step's lag input.

### Neural model

```text
LSTM
```

Trained on the hourly series: takes the past 168 hours as input and
predicts the next 24 hours (day-ahead), evaluated walk-forward across
the 2-year test period. This is not the same as one continuous
2-year-ahead recursive forecast.

### Not included in this version

A Bayesian regression model and alternative neural architectures
(N-BEATS, N-HiTS, Temporal Fusion Transformer) were considered but not
implemented, as they weren't required by the assignment brief this
project follows. Worth noting as future work.

## Evaluation

All models are evaluated on the same 104-week test period, using the
same weekly training series as the reference for MASE, so results are
directly comparable across models.

Metrics computed for every model:

```text
MAE
RMSE
MASE
Bias
```

MASE (scaled against an in-sample seasonal-naive forecast) is the
primary ranking metric in the final comparison table, since - unlike
RMSE - it's comparable across series of different scale and volatility.

Also produced:

```text
residual ACF / distribution / Q-Q plots for SARIMA
LSTM training loss curve
```

Not currently computed (possible future work): prediction interval
coverage, and error broken out by season (e.g. Christmas/New Year,
extreme-temperature weeks).

## Train-test split

The test set is the final 104 weeks of the series (a two-year
forecasting evaluation period), matching the assignment brief. This is
a fixed chronological split, not a random one, since this is a
time-series forecasting problem. Rolling-origin evaluation was not
implemented but would be a natural extension.

## Data leakage

Data leakage is avoided as follows:

```text
- All lag features use shift >= 1
- Temperature enters as last week's reading (temp_lag1), never the
  current week's, so it doesn't require a temperature forecast
- Holiday features are NOT lagged, since public holidays are known
  arbitrarily far in advance - using this week's own value isn't leakage
- SARIMAX's use of realised future temperature is explicitly flagged
  as making it a conditional, not operational, forecast
- The 2-year test horizon is forecast recursively (feature-based model)
  or walk-forward with only true past data as input (LSTM) - never by
  peeking at future actuals
- Model selection (SARIMA order) is by AIC on training data, not by
  picking whichever order scores best on the test set
```

## Outputs

```text
outputs/final_metrics_table.csv       <- one row per model: RMSE, MAE, MAPE, MASE, Bias
outputs/figures/16_all_models_comparison.png
outputs/benchmark_forecasts.csv, sarima_forecast.csv, sarimax_forecast.csv,
  feature_model_forecast.csv, lstm_forecast_weekly.csv
outputs/figures/                       <- one numbered figure set per pipeline stage
```

## Report

Per the assignment brief, generative AI shouldn't write the report
itself. The notebook produces all the figures, numbers, and model
outputs needed as raw material for that write-up, but the analysis and
discussion should be your own.

A suggested report structure:

```text
1. Introduction
2. Data and preprocessing
3. Exploratory analysis
4. Forecasting methods
5. Evaluation design
6. Results
7. Error analysis
8. Discussion
9. Limitations
10. Conclusion
```

The report should answer:

1. Which model performs best?
2. Does any complex model meaningfully improve on the seasonal naive
   benchmark?
3. Do temperature and holiday features improve performance?
4. Are the more complex models justified?
5. Which model would be recommended for operational use?
6. What are the main limitations of the analysis?

## Good practice

```text
Clear, part-numbered section headers within the notebook.
Do not commit large raw data files (.gitignore excludes the raw CSV and outputs/).
Random seeds set for RandomForest/GradientBoosting/LSTM.
Every model compared against the Seasonal Naive benchmark in the final cell.
Every covariate documented as to whether it's known at the forecast origin.
```

## GitHub

```bash
git init
git add src/ requirements.txt README.md .gitignore
git commit -m "Time series modelling case study: German electricity demand forecasting notebook"
```

`.gitignore` excludes the raw/processed data and generated outputs,
since the raw CSV is too large (~130MB) to commit.

## Expected submission

```text
README.md
requirements.txt
notebook in src/
generated metrics and figures in outputs/
final report
```
