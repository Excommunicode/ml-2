# Lab 7 — Is the Air Becoming Dangerous?

Environmental monitoring project: hourly air-quality data, pollution episodes, and 24–72 hour PM2.5
forecasts with an early warning for unhealthy air.

**Research question:** can historical environmental and weather patterns predict periods of poor air
quality?

**Short answer:** yes for the next day, marginally for the third day. A day-ahead Random Forest beats
persistence by ~15% MAE, a gradient-boosted warning classifier reaches ROC AUC 0.89, and by +72 h every
model falls back to the climatology level. Weather helps most at short horizons and in detecting
stagnation, not in extending the far horizon.

## Contents

| File | What it is |
|---|---|
| `project_air_quality.py` | The project, in the same `# %%` cell format as `src/project_01…09` |
| `data/air_quality.csv` | 26,304 hourly observations for 2023-01-01 … 2025-12-31 |
| `data/episodes.csv` | Ground-truth pollution episodes injected by the generator (analysis only) |
| `reports/p_air_*.png` | Figures produced by the script |

## Run

From this folder, with the repository virtual environment:

```bash
../.venv/bin/python project_air_quality.py
```

or open `project_air_quality.py` in VS Code / Jupyter, which understands `# %%` cells, and run them one
by one. A full run takes a few minutes on CPU; the figures and both CSVs are regenerated each time
(everything is seeded with `SEED = 42`).

Dependencies: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `torch` — all present in `../.venv`.
No XGBoost/ARIMA dependency was added; gradient boosting (`HistGradientBoostingRegressor`) stands in for
XGBoost, and the lag-based linear models are the AR/ARX family.

## Data

The generator simulates three years of hourly data with the structure that matters physically:

| Column | Unit | How it is produced |
|---|---|---|
| `timestamp` | hour | 2023-01-01 00:00 … 2025-12-31 23:00 |
| `pm25` | µg/m³ | emissions × dispersion × diurnal/night factor × humidity growth × rain washout + episodes |
| `pm10` | µg/m³ | PM2.5 × 1.85 + dust (wind-driven and dust episodes) |
| `no2` | µg/m³ | traffic × dispersion |
| `o3` | µg/m³ | photochemical, daylight × season, suppressed by NO2 |
| `temperature` | °C | seasonal + diurnal cycle + AR(1) synoptic noise |
| `humidity` | % | anti-correlated with temperature, AR(1) noise |
| `wind_speed` | m/s | log-normal, lower at night and during inversions |
| `precipitation` | mm/h | multi-hour storms from a smoothed latent process |
| `pressure` | hPa | slow synoptic AR(1), higher during inversions |
| `aqi` | index | US EPA 24-hour PM2.5 breakpoints |
| `aqi_category` | label | Good … Hazardous |

`episodes.csv` holds 24 injected events in season-specific windows: winter inversions (calm, high
pressure), summer wildfire smoke (transported, independent of local wind) and spring dust (raises PM10
far more than PM2.5). Models never see this file; it is used to shade the history plot and to compare
what an unsupervised health-based episode definition finds.

### Using measured data instead

Point `data/air_quality.csv` at real hourly measurements — [OpenAQ](https://openaq.org),
[EEA air quality e-reporting](https://eeadmz1-downloads-webapp.azurewebsites.net) or US EPA AQS — with
the same columns (`aqi` optional; the breakpoints are in `pm25_to_aqi`). Two places assume the
simulation and need a small edit:

1. the dataset cell — replace `data, episodes = simulate_air_quality()` with a `read_csv` (keep the
   column names and hourly frequency);
2. the episode-shading loop and `focus_episode()` — either provide an `episodes.csv` with known events or
   skip those two decorations. Everything else (features, split, models, evaluation, warning) runs
   unchanged.

## Method

1. **EDA** — three-year series with episodes, seasonal cycle, diurnal profiles of PM2.5/NO2/O3, weather
   relationships, correlation matrix.
2. **Features** — current pollutants and weather, calendar sin/cos terms, PM2.5 lags 1–72 h, rolling mean
   6/24 h, rolling std 24 h. Targets are PM2.5 at +1 … +72 h, as a 72-column matrix.
3. **Split** — chronological 70/15/15% (train ends 2025-02-04, test is 2025-07-18 … 2025-12-28).
   Scalers are fitted on the training part only.
4. **Models** — persistence, seasonal naive, climatology; Ridge AR (lags only) vs ARX (+ weather and
   other pollutants) for the ablation; Random Forest and histogram gradient boosting for 1–24 h; an
   LSTM (72 h × 13 channels → 72 outputs) for the full horizon.
5. **Evaluation** — MAE/RMSE/R² per horizon, error-vs-horizon curves, rolling day-ahead and single 72-hour
   forecasts, error by pollution level.
6. **Episodes** — sustained exceedances (≥ 6 h above 35.5 µg/m³), weather comparison with normal hours,
   episode starts by month.
7. **Early warning** — `max(PM2.5 over next 24 h) ≥ 35.5`, histogram gradient boosting, threshold chosen
   on validation under a 0.70 recall floor, permutation importance.

## Results

Test set, 24-hour horizon (µg/m³):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence | 5.99 | 10.04 | 0.18 |
| Climatology | 6.26 | 9.26 | 0.30 |
| Ridge — AR only | 5.34 | 8.62 | 0.40 |
| Ridge — ARX (weather) | 5.27 | 8.51 | 0.41 |
| Random Forest | **5.11** | **8.48** | **0.41** |
| Gradient boosting | 5.31 | 8.69 | 0.39 |
| LSTM | 5.66 | 8.83 | 0.37 |

At 72 hours: LSTM 6.32, climatology 6.33, Ridge AR 6.43, persistence 7.78 — i.e. no real skill left
beyond the seasonal/daily baseline.

Early warning: ROC AUC 0.89, average precision 0.73, F1 0.62, precision 0.71, recall 0.55, specificity
0.94. Wind speed is the most important feature, followed by the 24-hour PM2.5 mean and the current
value.

Episodes: 84 sustained exceedances in three years, 51 starting in winter. During episode hours the wind
averages 1.4 m/s vs 3.3, humidity 77% vs 64%, temperature 2.6 °C vs 11.8, and rain is almost absent.
Summer smoke events are shorter and more extreme (median peak 104 vs 56 µg/m³).

## Limitations

* The data is simulated, so the models recover the generator's relationships. The numbers are an upper
  bound on real-world skill; the methodology is what transfers.
* No future weather is used (only today's), which is why weather adds most at +3–6 h. A production
  system would feed NWP forecasts.
* Transported smoke cannot be anticipated from local measurements — the third panel of
  `p_air_forecast.png` shows the model picking it up only after the plume arrives.
* Thresholds (35.5 µg/m³, 6-hour minimum episode length, 0.70 recall floor) are policy choices, not
  statistical ones; the script states them explicitly so they can be changed in one place.
