# Forecasting German Electricity Demand

This repository contains a reproducible time-series forecasting
pipeline for modelling and forecasting German electricity demand.

The project uses hourly electricity load data from Open Power System
Data, aggregates it to weekly average load, and compares a range of
forecasting models, from simple statistical benchmarks to SARIMA/SARIMAX,
feature-based machine learning, and an LSTM neural network.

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
cleaned, aggregated to weekly average load, and kept in MW (not
converted to GW - this project uses MW throughout).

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

`temp_min_c` and `temp_max_c` are also fetched by `fetch_temperature.py`
but not currently used as model inputs.

Temperature features are external covariates and are treated
carefully: in a real forecasting setting, future temperature would not
be known exactly and would need to come from a weather forecast. The
SARIMAX model here uses realised future temperature in the test
period, so that forecast is described as a **conditional forecast**,
not a true operational one.

Holiday features are known arbitrarily far in advance and are used
directly, without lagging, in both the SARIMAX and feature-based
models.

## Repository structure

```text
data/
  time_series_60min_singleindex.csv   <- put the raw data file here
  processed/                          <- cleaned data, created by the scripts

src/
  data_prep.py           <- Part 1: load, clean, resample to hourly/daily/weekly
  eda.py                  <- Part 1: plots, decomposition, ADF/KPSS stationarity tests
  metrics.py               <- shared accuracy metrics: RMSE, MAE, MAPE, MASE, Bias
  holiday_features.py       <- German public holiday features
  benchmarks.py               <- Part 2: Mean, Naive, Seasonal Naive, Drift
  sarima.py                    <- Part 3: SARIMA grid search + forecast
  fetch_temperature.py          <- Part 4: Berlin temperature from Open-Meteo
  sarimax.py                     <- Part 4: SARIMA + temperature/holiday exog
  feature_model.py                <- Part 5: Random Forest / Gradient Boosting
  lstm.py                          <- Part 6: hourly LSTM, day-ahead walk-forward
  evaluate.py                       <- Part 7: final model comparison table
  run_pipeline.py                    <- runs every step above in order, one command

outputs/
  figures/                <- all charts, saved as .png files
  *.csv, *.txt              <- results, metrics, and model summaries

tests/                       <- pytest tests for the code in src/

report/                     <- put your write-up here
```

This is a flat, script-per-part layout rather than an installable
package - each file in `src/` corresponds to one part of the
assignment brief and can also be run on its own.

## Pipeline overview

The main modelling workflow is controlled by:

```text
src/run_pipeline.py
```

This script runs every other script in `src/` in order, as separate
subprocesses, and stops if any step fails.

The pipeline performs the following steps:

1. Load and clean the raw hourly electricity demand data.
2. Aggregate hourly load to daily and weekly averages.
3. Explore the data: plots, seasonal decomposition, stationarity tests.
4. Fit benchmark forecasting models (Mean, Naive, Seasonal Naive, Drift).
5. Grid-search and fit a SARIMA model.
6. Fetch Berlin temperature and build German holiday features.
7. Fit a SARIMAX model with temperature and holiday as exogenous inputs.
8. Build lag/calendar/holiday/temperature features and fit feature-based
   machine-learning models (Random Forest, Gradient Boosting).
9. Train and evaluate an LSTM on the hourly series.
10. Evaluate all forecasts using common metrics and save the final
    comparison table and figures.

The preferred command-line workflow is:

```bash
python src/run_pipeline.py
```

SARIMA and LSTM are the two slow steps (roughly 15-35 minutes and
10-30 minutes respectively). Use `--skip-sarima` and/or `--skip-lstm`
to leave either out, and `--epochs N` to control LSTM training length.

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

(This project only supports `pip install -r requirements.txt` - there
is no `environment.yml`/conda option.)

## Reproducing the analysis

From a fresh clone of the repository, place the raw data file (see
below), then run:

```bash
python src/run_pipeline.py
```

If you'd rather run steps individually (e.g. to inspect output between
steps, or resume partway through), each script also still runs on its
own, in this order:

```bash
python src/data_prep.py          # cleans the raw data
python src/eda.py                # makes exploratory plots
python src/benchmarks.py         # simple baseline forecasts

python src/sarima.py             # SARIMA model
```

`sarima.py` tries 147 different combinations of settings to find the
best one, so it's slow. It saves its progress as it goes
(`outputs/sarima_grid_checkpoint.csv`), so if it gets interrupted you
can just run it again and it'll pick up where it left off.

```bash
python src/fetch_temperature.py  # downloads Berlin temperature

python src/sarimax.py            # SARIMA + temperature/holiday
python src/feature_model.py      # Random Forest / Gradient Boosting
python src/lstm.py --epochs 15   # neural network model
python src/evaluate.py           # builds the final comparison table
```

The pipeline creates or updates the following outputs:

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
series (see `eda.py`); searching (P,D,Q) too was not tractable on a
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
(or, for holidays, calendar-certain) information - see the
"Avoiding data leakage" note in `feature_model.py`'s docstring. The
2-year test horizon is forecast recursively, feeding each step's
prediction back in as the next step's lag input.

### Neural model

```text
LSTM
```

Trained on the hourly series: takes the past 168 hours as input and
predicts the next 24 hours (day-ahead), evaluated walk-forward across
the 2-year test period. This is not the same as one continuous
2-year-ahead recursive forecast - see `lstm.py`'s docstring for why.

### Not included in this version

A Bayesian regression model and alternative neural architectures
(N-BEATS, N-HiTS, Temporal Fusion Transformer) were considered but not
implemented, as they weren't required by the assignment brief this
project follows. Worth noting as future work.

## Evaluation

All models are evaluated on the same 104-week test period, using the
same weekly training series as the reference for MASE, so results are
directly comparable across models.

Metrics computed for every model (`src/metrics.py`):

```text
MAE
RMSE
MASE
Bias
```

MASE (scaled against an in-sample seasonal-naive forecast) is the
primary ranking metric in `evaluate.py`'s final comparison table,
since - unlike RMSE - it's comparable across series of different
scale and volatility.

Also produced:

```text
residual ACF / distribution / Q-Q plots for SARIMA (eda.py, sarima.py)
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
- All lag features use shift >= 1 (feature_model.py)
- Temperature enters as last week's reading (temp_lag1), never the
  current week's, so it doesn't require a temperature forecast
- Holiday features are NOT lagged, since public holidays are known
  arbitrarily far in advance - using this week's own value isn't leakage
- SARIMAX's use of realised future temperature is explicitly flagged
  as making it a conditional, not operational, forecast
- The 2-year test horizon is forecast recursively (feature_model.py) or
  walk-forward with only true past data as input (lstm.py) - never by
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
itself. The scripts here produce all the figures, numbers, and model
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

## Testing

```bash
pytest
```

Tests use small synthetic data (not the real dataset), covering:

```text
forecast lengths match the requested horizon (test_benchmarks.py)
MASE is zero for a perfect forecast (test_metrics.py)
lag features never use future values (test_features.py)
holiday features are well-formed and known in advance (test_features.py)
the cleaned hourly series has no missing target values (test_data_prep.py)
```

## Good practice

```text
Clear, part-numbered function names and file names.
Reusable code (metrics, holiday features) factored out of individual model scripts.
Do not commit large raw data files (.gitignore excludes the raw CSV and outputs/).
Reproducible from a fresh clone via src/run_pipeline.py.
Random seeds set for RandomForest/GradientBoosting/LSTM.
Every model compared against the Seasonal Naive benchmark in evaluate.py.
Every covariate documented as to whether it's known at the forecast origin.
```

## GitHub

```bash
git init
git add src/ requirements.txt README.md .gitignore
git commit -m "Initial pipeline: data prep through evaluation"
```

`.gitignore` excludes the raw/processed data and generated outputs,
since the raw CSV is too large (~130MB) to commit.

## Expected submission

```text
README.md
requirements.txt
source code in src/
tests in tests/
generated metrics and figures in outputs/
final report
```

The repository runs from a fresh clone using the instructions above.
