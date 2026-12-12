# %% [markdown]
# # Project 3 — Is the Air Becoming Dangerous?
#
# **Goal:** forecast urban PM2.5 for the next 24–72 hours, explain what drives pollution episodes,
# and raise a 24-hour early warning when the air is about to become unhealthy.
#
# | Step | Where |
# |---|---|
# | 1. Collect historical air quality + weather | Dataset cell → `data/air_quality.csv` |
# | 2. Pollution trends and seasonal variation | EDA cells, `p_air_series`, `p_air_seasonal` |
# | 3. Weather ↔ pollution relationship | EDA cells, `p_air_weather`, `p_air_correlation` |
# | 4. Forecast 24–72 h ahead | Baselines, Ridge/ARX, Random Forest, gradient boosting, LSTM |
# | 5. Find unusual episodes and compare with normal air | Episode cells, `p_air_episodes` |
# | 6. Early warning "unhealthy air within 24 h" | Warning classifier, `p_air_warning` |
#
# **Research question:** can historical environmental and weather patterns predict periods of poor
# air quality? The short answer is yes, but the useful part is *how far* the skill reaches: weather and
# lagged pollution carry most of the signal at 24 h, and the horizon plot shows where it decays.
#
# **Where the data comes from.** The repository has no network access, so the dataset is simulated —
# 3 years of hourly observations with the structure that matters physically: a winter heating season,
# a traffic double peak, wind dispersion, rain washout, hygroscopic growth at high humidity, and
# seasonal pollution episodes (winter inversions, summer wildfire smoke, spring dust). The generator
# is seeded and saved to CSV, and the README describes the column contract for swapping in real
# OpenAQ/EEA data without touching the rest of the notebook.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

plt.rcParams["figure.figsize"] = (6.5, 4.0)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

print("torch", torch.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1. Collecting the data
#
# The generator composes the series from four ingredients:
#
# * **Weather** — a seasonal cycle with a diurnal swing, plus smooth synoptic noise, so wind, humidity
#   and pressure are autocorrelated the way real weather is. Rain comes in multi-hour storms.
# * **Emissions** — traffic (double peak on weekdays), residential heating (only when it is cold) and a
#   constant urban background.
# * **Dispersion** — concentration is inversely related to wind, higher at night when the boundary
#   layer is shallow, and reduced by rain washout.
# * **Episodes** — 24 events in season-specific windows: winter inversions (calm, high pressure),
#   summer wildfire smoke (long-range transport, independent of local wind), spring dust (raises PM10
#   far more than PM2.5).
#
# The episode table is stored separately in `data/episodes.csv`. It is **ground truth for analysis
# only** — no model ever sees `episode_id`, so the forecast evaluation stays honest.

# %%
START = "2023-01-01"
DAYS = 1096
HOURS = 24 * DAYS


def ar1(innov: np.ndarray, phi: float) -> np.ndarray:
    """AR(1) process: smooth, autocorrelated noise for weather variables."""
    out = np.empty_like(innov)
    out[0] = innov[0]
    for i in range(1, len(innov)):
        out[i] = phi * out[i - 1] + innov[i]
    return out


def simulate_air_quality() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    ts = pd.date_range(START, periods=HOURS, freq="h")
    hour = ts.hour.to_numpy().astype(float)
    doy = ts.day_of_year.to_numpy().astype(float)
    is_weekend = (ts.day_of_week.to_numpy() >= 5).astype(float)

    season = np.sin(2 * np.pi * (doy - 105) / 365.25)       # +1 mid-July, -1 mid-January
    diurnal = np.cos(2 * np.pi * (hour - 15) / 24)          # +1 at 15:00, -1 at 03:00

    # --- episodes: season-specific windows, never overlapping -----------------
    ep_id = np.zeros(HOURS, dtype=int)
    ep_type = np.full(HOURS, "", dtype=object)
    smoke_add = np.zeros(HOURS)
    dust_add = np.zeros(HOURS)
    taken: list[tuple[int, int]] = []
    episode_rows = []
    kind_id = 0

    windows = []
    for year in (2023, 2024, 2025):
        windows += [
            ("inversion", pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-02-15")),
            ("inversion", pd.Timestamp(f"{year}-11-01"), pd.Timestamp(f"{year}-12-31")),
            ("smoke", pd.Timestamp(f"{year}-06-15"), pd.Timestamp(f"{year}-09-10")),
            ("dust", pd.Timestamp(f"{year}-03-01"), pd.Timestamp(f"{year}-05-20")),
        ]

    for kind, w0_ts, w1_ts in windows:
        w0 = int((w0_ts - ts[0]).total_seconds() // 3600)
        w1 = int((w1_ts - ts[0]).total_seconds() // 3600)
        placed, attempts = 0, 0
        while placed < 2 and attempts < 200:
            attempts += 1
            dur = int(rng.integers(10, 80))
            lo, hi = w0, max(w0 + 1, w1 - dur)
            if hi <= lo:
                break
            start = int(rng.integers(lo, hi))
            if start + dur >= HOURS:
                continue
            if any(not (start > end + 72 or start + dur < begin - 72) for begin, end in taken):
                continue
            envelope = np.sin(np.linspace(0, np.pi, dur)) ** 0.8
            kind_id += 1
            ep_id[start:start + dur] = kind_id
            ep_type[start:start + dur] = kind
            if kind == "smoke":
                smoke_add[start:start + dur] += 60 * envelope * rng.uniform(0.7, 1.7)
            elif kind == "dust":
                dust_add[start:start + dur] += 150 * envelope * rng.uniform(0.6, 1.5)
                smoke_add[start:start + dur] += 10 * envelope
            else:
                smoke_add[start:start + dur] += 26 * envelope * rng.uniform(0.8, 1.6)
            taken.append((start, start + dur))
            episode_rows.append(
                {"episode_id": kind_id, "type": kind, "start": ts[start], "hours": dur}
            )
            placed += 1

    inv_mask = (ep_type == "inversion").astype(float)

    # --- weather --------------------------------------------------------------
    temperature = (
        10.5 + 10.5 * season + 4.5 * diurnal
        + 2.2 * ar1(rng.normal(0, 0.22, HOURS), 0.995)
        + rng.normal(0, 0.7, HOURS)
    )
    temperature = np.clip(temperature, -18, 38)

    humidity = np.clip(
        80 - 0.9 * (temperature - 10) + 9 * ar1(rng.normal(0, 0.45, HOURS), 0.995)
        - 12 * (season > 0.4) + rng.normal(0, 5, HOURS),
        22, 100,
    )

    log_wind = np.log(2.6) + 0.22 * diurnal + 0.12 * season + ar1(rng.normal(0, 0.10, HOURS), 0.99)
    wind = np.clip(np.exp(log_wind) * (1 - 0.5 * inv_mask), 0.15, 16.0)

    storm = ar1(rng.normal(0, 0.34, HOURS), 0.965)
    precipitation = np.clip(storm - 0.78, 0, None) * 3.2
    precipitation = np.where(rng.random(HOURS) < 0.5, precipitation, 0.0)

    pressure = 1013 + 6.0 * ar1(rng.normal(0, 0.08, HOURS), 0.997) - 9 * (precipitation > 0.2) + 6 * inv_mask

    # --- pollution ------------------------------------------------------------
    heating_season = np.clip((12 - temperature) / 12, 0, 1)
    traffic_shape = (
        0.25
        + 1.5 * np.exp(-((hour - 8.0) ** 2) / (2 * 1.5 ** 2))
        + 1.8 * np.exp(-((hour - 18.0) ** 2) / (2 * 1.9 ** 2))
    )
    traffic = traffic_shape * (1 - 0.28 * is_weekend)

    dispersion = 4.2 / (wind + 1.4)              # calmer wind -> higher concentration
    night_factor = 1.22 - 0.32 * diurnal         # shallow boundary layer at night
    hygro = 1 + 0.008 * np.clip(humidity - 55, 0, None)
    washout = np.exp(-0.5 * precipitation)

    pm_base = 3.0 + 5.4 * traffic + 0.72 * heating_season * 12
    pm25 = pm_base * dispersion * night_factor * hygro * washout + smoke_add
    pm25 = np.clip(pm25 + rng.normal(0, 1.5, HOURS), 0.8, None)

    dust = dust_add + 6 * np.clip(wind - 6.0, 0, None) ** 1.4 * (precipitation < 0.05)
    pm10 = np.clip(pm25 * 1.85 + dust + rng.normal(0, 3.0, HOURS), pm25, None)

    no2 = (6 + 24 * traffic) * (5.0 / (wind + 1.6)) * (1.15 - 0.25 * diurnal) \
        + 4 * smoke_add / 60 + rng.normal(0, 3.5, HOURS)
    no2 = np.clip(no2, 1, None)

    daylight = np.clip(np.cos(2 * np.pi * (hour - 13) / 24), 0, None) ** 1.2
    o3 = (25 + 70 * daylight * np.clip(season + 0.6, 0.15, 1.5)) * (1 - 0.35 * no2 / 80)
    o3 = np.clip(o3 + rng.normal(0, 5, HOURS), 1, None)

    frame = pd.DataFrame(
        {
            "timestamp": ts,
            "pm25": np.round(pm25, 2),
            "pm10": np.round(pm10, 2),
            "no2": np.round(no2, 2),
            "o3": np.round(o3, 2),
            "temperature": np.round(temperature, 2),
            "humidity": np.round(humidity, 2),
            "wind_speed": np.round(wind, 2),
            "precipitation": np.round(precipitation, 2),
            "pressure": np.round(pressure, 2),
        }
    )
    frame["aqi"] = pm25_to_aqi(frame["pm25"].to_numpy())
    frame["aqi_category"] = pd.Categorical(
        [aqi_category(v) for v in frame["aqi"]],
        categories=["Good", "Moderate", "Unhealthy (sensitive)", "Unhealthy", "Very unhealthy", "Hazardous"],
        ordered=True,
    )
    episodes = pd.DataFrame(episode_rows)
    return frame, episodes


def pm25_to_aqi(values: np.ndarray) -> np.ndarray:
    """US EPA AQI for 24-hour PM2.5 (2024 breakpoints), piecewise linear."""
    conc = [0.0, 9.0, 35.4, 55.4, 125.4, 225.4, 500.0]
    index = [0, 50, 100, 150, 200, 300, 500]
    aqi = np.interp(values, conc, index)
    return np.round(aqi).astype(int)


def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy (sensitive)"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very unhealthy"
    return "Hazardous"


data, episodes = simulate_air_quality()
data.to_csv(DATA_DIR / "air_quality.csv", index=False)
episodes.to_csv(DATA_DIR / "episodes.csv", index=False)

print(f"observations: {len(data):,} hours ({DAYS} days, {data['timestamp'].min().date()} .. {data['timestamp'].max().date()})")
print(f"episodes: {len(episodes)} | " + ", ".join(f"{k}: {(episodes['type'] == k).sum()}" for k in episodes["type"].unique()))
print(f"PM2.5 mean {data['pm25'].mean():.1f} µg/m³, 95th pct {data['pm25'].quantile(0.95):.1f}, max {data['pm25'].max():.1f}")
print(f"AQI categories: {data['aqi_category'].value_counts().to_dict()}")
data.head()

# %%
DATA_SUMMARY = data[["pm25", "pm10", "no2", "o3", "temperature", "humidity", "wind_speed", "precipitation", "pressure", "aqi"]]
DATA_SUMMARY.describe().T.round(1)

# %% [markdown]
# ## 2. Pollution trends and seasonal variation
#
# Three years of hourly PM2.5, aggregated to daily means, with the known episodes shaded. Two cycles
# dominate: a **winter maximum** (heating + shallow, stable boundary layers) and a **summer minimum**,
# interrupted by smoke and dust episodes. Note that the winter level is high *on average*, while summer
# episodes are short and extreme — the two failure modes are different, and a model that only learned
# the seasonal mean would miss the second one entirely.

# %%
frame = data.set_index("timestamp").sort_index()
daily = frame["pm25"].resample("D").mean()

fig, ax = plt.subplots(figsize=(13, 4.6))
ax.plot(daily.index, daily.values, color="#1f77b4", lw=1.0, label="daily mean PM2.5")
colors = {"inversion": "#6a51a3", "smoke": "#d62728", "dust": "#8c564b"}
for kind, color in colors.items():
    subset = episodes[episodes["type"] == kind]
    for _, row in subset.iterrows():
        ax.axvspan(row["start"], row["start"] + pd.Timedelta(hours=int(row["hours"])),
                   color=color, alpha=0.18, lw=0)
for kind, color in colors.items():
    ax.axvspan(np.nan, np.nan, color=color, alpha=0.35, label=f"{kind} episode")
ax.axhline(15.0, color="k", ls=":", lw=1, label="WHO 24-h guideline (15)")
ax.axhline(35.5, color="k", ls="--", lw=1, label="AQI 100 (35.5)")
ax.set_ylabel("PM2.5, µg/m³")
ax.set_title("Three years of urban PM2.5 with labelled pollution episodes")
ax.legend(loc="upper left", ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_series.png", dpi=120)
plt.show()

# %%
# Seasonal cycle and the shape of a day, split by season.
SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
season_label = pd.Series(frame.index.month, index=frame.index).map(SEASON_OF_MONTH)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

monthly = frame.groupby(frame.index.month)["pm25"].agg(["median", "mean", "max"])
axes[0].bar(monthly.index, monthly["mean"], color="#9ecae1", label="mean")
axes[0].plot(monthly.index, monthly["max"], "o-", color="#d62728", ms=4, lw=1, label="monthly max (hourly)")
axes[0].set_xticks(range(1, 13))
axes[0].set_xlabel("month")
axes[0].set_ylabel("PM2.5, µg/m³")
axes[0].set_title("Seasonal cycle")
axes[0].legend()

winter = frame[season_label == "winter"]
summer = frame[season_label == "summer"]
axes[1].plot(range(24), winter.groupby(winter.index.hour)["pm25"].mean(), marker="o", ms=3,
             color="#6a51a3", label="winter")
axes[1].plot(range(24), summer.groupby(summer.index.hour)["pm25"].mean(), marker="o", ms=3,
             color="#d62728", label="summer")
axes[1].set_xlabel("hour of day")
axes[1].set_ylabel("mean PM2.5, µg/m³")
axes[1].set_title("Diurnal profile")
axes[1].legend()

axes[2].plot(range(24), frame.groupby(frame.index.hour)["no2"].mean(), color="#ff7f0e", label="NO₂")
axes[2].plot(range(24), frame.groupby(frame.index.hour)["o3"].mean(), color="#2ca02c", label="O₃")
axes[2].set_xlabel("hour of day")
axes[2].set_ylabel("µg/m³")
axes[2].set_title("NO₂ vs O₃: traffic and sunlight")
axes[2].legend()

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_seasonal.png", dpi=120)
plt.show()

# %% [markdown]
# ### Weather and pollution
#
# The physical relationships are visible without any model: concentration falls with wind (dispersion)
# and with rain (washout), and rises when it is cold (heating emissions) and humid (hygroscopic growth).
# Temperature is the confounded one — cold winter days are dirty mainly because of heating and stagnation,
# not because of temperature itself, which is why the correlation table is a starting point and not a
# causal claim.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))


def binned(ax, x, y, bins=18, color="#1f77b4", label="median"):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    mid = 0.5 * (edges[1:] + edges[:-1])
    med = pd.Series(y).groupby(idx).median()
    ax.scatter(x, y, s=3, alpha=0.12, color=color, edgecolor="none")
    ax.plot(mid[med.index], med.to_numpy(), color="#d62728", lw=2, label=label)
    ax.legend()
    ax.set_ylabel("PM2.5, µg/m³")


binned(axes[0, 0], frame["wind_speed"].to_numpy(), frame["pm25"].to_numpy())
axes[0, 0].set_xlabel("wind speed, m/s")
axes[0, 0].set_title("Wind disperses pollution")
axes[0, 0].set_xlim(0, 10)

binned(axes[0, 1], frame["temperature"].to_numpy(), frame["pm25"].to_numpy(), color="#6a51a3")
axes[0, 1].set_xlabel("temperature, °C")
axes[0, 1].set_title("Cold season: heating + stagnation")

binned(axes[1, 0], frame["humidity"].to_numpy(), frame["pm25"].to_numpy(), color="#2ca02c")
axes[1, 0].set_xlabel("relative humidity, %")
axes[1, 0].set_title("Humid air: hygroscopic growth")

rain_bins = pd.cut(frame["precipitation"], [-0.01, 0.05, 0.5, 1.5, 3.5, 100],
                   labels=["dry", "<0.5", "0.5–1.5", "1.5–3.5", ">3.5"])
rain_mean = frame.groupby(rain_bins, observed=True)["pm25"].mean()
axes[1, 1].bar(range(len(rain_mean)), rain_mean.values, color="#1f77b4", alpha=0.85)
axes[1, 1].set_xticks(range(len(rain_mean)))
axes[1, 1].set_xticklabels(rain_mean.index, rotation=10)
axes[1, 1].set_xlabel("rain intensity, mm/h")
axes[1, 1].set_ylabel("mean PM2.5, µg/m³")
axes[1, 1].set_title("Rain washes particles out")

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_weather.png", dpi=120)
plt.show()

# %%
numeric = ["pm25", "pm10", "no2", "o3", "aqi", "temperature", "humidity", "wind_speed", "precipitation", "pressure"]
corr = frame[numeric].corr()

fig, ax = plt.subplots(figsize=(7.4, 6.2))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric)))
ax.set_xticklabels(numeric, rotation=45, ha="right")
ax.set_yticks(range(len(numeric)))
ax.set_yticklabels(numeric)
for i in range(len(numeric)):
    for j in range(len(numeric)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(corr.iloc[i, j]) > 0.55 else "black")
ax.set_title("Correlation matrix (hourly)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_correlation.png", dpi=120)
plt.show()

# %% [markdown]
# ## 3. Features and honest split
#
# A forecast model at origin hour $t$ may only use information that exists at $t$: current pollutant
# and weather readings, calendar terms, and **lags** of PM2.5 (`t-1 … t-72`) plus rolling summaries.
# Targets are PM2.5 at `t+1 … t+72`, built as a matrix of 72 columns, so the same training frame serves
# every horizon.
#
# The split is chronological — 70% train, 15% validation, 15% test — with scalers fitted on the training
# part only. For a time series any shuffled split is a leak: an hour in the test set would be surrounded
# by its own neighbours in the training set, and the model would look brilliant for the wrong reason.

# %%
HORIZON = 72
LAGS = [1, 2, 3, 6, 12, 24, 48, 72]

raw = data.set_index("timestamp").sort_index()
feat = raw.copy()
feat["hour_sin"] = np.sin(2 * np.pi * feat.index.hour / 24)
feat["hour_cos"] = np.cos(2 * np.pi * feat.index.hour / 24)
feat["doy_sin"] = np.sin(2 * np.pi * feat.index.day_of_year / 365.25)
feat["doy_cos"] = np.cos(2 * np.pi * feat.index.day_of_year / 365.25)
feat["is_weekend"] = (feat.index.day_of_week >= 5).astype(int)

for lag in LAGS:
    feat[f"pm25_lag{lag}"] = feat["pm25"].shift(lag)
feat["pm25_mean6"] = feat["pm25"].shift(1).rolling(6).mean()
feat["pm25_mean24"] = feat["pm25"].shift(1).rolling(24).mean()
feat["pm25_std24"] = feat["pm25"].shift(1).rolling(24).std()
feat["wind_mean6"] = feat["wind_speed"].shift(1).rolling(6).mean()

target_cols = [f"y{h}" for h in range(1, HORIZON + 1)]
for h, col in enumerate(target_cols, start=1):
    feat[col] = feat["pm25"].shift(-h)

WEATHER = ["temperature", "humidity", "wind_speed", "precipitation", "pressure"]
POLLUTANTS = ["pm10", "no2", "o3"]
CALENDAR = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend"]
LAG_FEATURES = [f"pm25_lag{lag}" for lag in LAGS] + ["pm25_mean6", "pm25_mean24", "pm25_std24"]

FEATURES = ["pm25"] + POLLUTANTS + WEATHER + CALENDAR + LAG_FEATURES + ["wind_mean6"]
AR_FEATURES = ["pm25"] + CALENDAR + LAG_FEATURES          # ablation: no weather, no other pollutants

model_frame = feat[FEATURES + target_cols].dropna()
n_train = int(len(model_frame) * 0.70)
n_val = int(len(model_frame) * 0.15)
train = model_frame.iloc[:n_train]
val = model_frame.iloc[n_train:n_train + n_val]
test = model_frame.iloc[n_train + n_val:]

X_train = train[FEATURES].to_numpy(dtype=np.float32)
X_val = val[FEATURES].to_numpy(dtype=np.float32)
X_test = test[FEATURES].to_numpy(dtype=np.float32)
Y_train = train[target_cols].to_numpy(dtype=np.float32)
Y_val = val[target_cols].to_numpy(dtype=np.float32)
Y_test = test[target_cols].to_numpy(dtype=np.float32)

x_scaler = StandardScaler().fit(X_train)
X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_val_s = x_scaler.transform(X_val).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)

print(f"features: {len(FEATURES)} | train {train.shape[0]:,} × {HORIZON} targets")
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name}: {part.index.min()} .. {part.index.max()}  ({len(part):,} hours)")
print(f"val PM2.5 ≥ 35.5: {(val['y1'].to_numpy() >= 35.5).mean():.1%} | "
      f"test PM2.5 ≥ 35.5: {(test['y1'].to_numpy() >= 35.5).mean():.1%}")

# %% [markdown]
# ## 4. Forecast models
#
# Four model families, chosen to answer different questions:
#
# | Model | What it is | Why it is here |
# |---|---|---|
# | Persistence / seasonal naive / climatology | no learning | the floor any model must beat |
# | Ridge (AR and ARX variants) | linear, multi-output | regression baseline + **ablation**: lags only vs lags + weather |
# | Random Forest | non-linear, multi-output | the workhorse from the project brief |
# | Histogram gradient boosting | boosted trees, one model per horizon | XGBoost-style method, no extra dependency |
# | LSTM | sequence-to-sequence, 72 inputs → 72 outputs | learns temporal shape without hand-made lags |
#
# Tree models are trained for 1–24 h only; a 72-output boosted ensemble is 72 separate fits and adds
# little to the comparison. Ridge and the LSTM cover the full 72 h.

# %%
THRESHOLD = 35.5       # µg/m³, AQI 100 for PM2.5 — the health-based "unhealthy" line


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, h: int) -> dict:
    truth = y_true[:, h - 1]
    pred = y_pred[:, h - 1]
    ok = np.isfinite(pred)
    truth, pred = truth[ok], pred[ok]
    return {
        "model": name,
        "MAE": mean_absolute_error(truth, pred),
        "RMSE": mean_squared_error(truth, pred) ** 0.5,
        "R2": r2_score(truth, pred),
        "bias": float(np.mean(pred - truth)),
    }


def horizon_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    err = np.abs(y_true - y_pred)
    out = np.full(err.shape[1], np.nan)
    for j in range(err.shape[1]):
        column = err[:, j][np.isfinite(err[:, j])]
        if column.size:
            out[j] = column.mean()
    return out


def persistence(frame: pd.DataFrame) -> np.ndarray:
    return np.repeat(frame["pm25"].to_numpy()[:, None], HORIZON, axis=1)


def seasonal_naive(frame: pd.DataFrame) -> np.ndarray:
    """ŷ(t+h) = pm25(t+h-24): the same hour yesterday. Defined for h ≤ 24 only."""
    pred = np.full((len(frame), HORIZON), np.nan)
    for h in range(1, 25):
        pred[:, h - 1] = raw["pm25"].shift(24 - h).reindex(frame.index).to_numpy()
    return pred


train_raw = raw.loc[train.index.min():train.index.max()]
clim = train_raw.groupby([train_raw.index.month, train_raw.index.hour])["pm25"].mean()


def climatology_forecast(frame: pd.DataFrame) -> np.ndarray:
    """Train-period mean PM2.5 for the target hour's month and hour of day."""
    pred = np.empty((len(frame), HORIZON))
    for h in range(1, HORIZON + 1):
        target_ts = frame.index + pd.Timedelta(hours=h)
        key = pd.MultiIndex.from_arrays([target_ts.month, target_ts.hour])
        pred[:, h - 1] = clim.reindex(key).to_numpy()
    return pred


baselines = {
    "Persistence": (persistence(test), persistence(val)),
    "Seasonal naive": (seasonal_naive(test), seasonal_naive(val)),
    "Climatology": (climatology_forecast(test), climatology_forecast(val)),
}

rows_24, rows_72 = [], []
for name, (pred_test, _) in baselines.items():
    rows_24.append(metrics_row(name, Y_test, pred_test, 24))
    if np.isfinite(pred_test[:, 71]).all():
        rows_72.append(metrics_row(name, Y_test, pred_test, 72))
    else:
        rows_72.append({"model": name, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "bias": np.nan})

# %% [markdown]
# ### 4a. Linear models and the weather ablation
#
# `RidgeAR` sees only PM2.5 history and the calendar. `RidgeARX` adds the weather and the other
# pollutants. The gap between them is a direct estimate of how much the environmental variables are
# worth — the research question, measured instead of asserted.

# %%
ar_scaler = StandardScaler().fit(train[AR_FEATURES])
ridge_ar = LinearRegression().fit(ar_scaler.transform(train[AR_FEATURES]), Y_train)
ridge_ar_test = ridge_ar.predict(ar_scaler.transform(test[AR_FEATURES]))
ridge_ar_val = ridge_ar.predict(ar_scaler.transform(val[AR_FEATURES]))

ridge_arx = LinearRegression().fit(X_train_s, Y_train)
ridge_arx_test = ridge_arx.predict(X_test_s)
ridge_arx_val = ridge_arx.predict(X_val_s)

rows_24 += [
    metrics_row("Ridge — AR only", Y_test, ridge_ar_test, 24),
    metrics_row("Ridge — ARX (weather)", Y_test, ridge_arx_test, 24),
]
rows_72 += [
    metrics_row("Ridge — AR only", Y_test, ridge_ar_test, 72),
    metrics_row("Ridge — ARX (weather)", Y_test, ridge_arx_test, 72),
]

print(f"24 h MAE, AR only : {rows_24[-2]['MAE']:.2f}")
print(f"24 h MAE, ARX     : {rows_24[-1]['MAE']:.2f}  "
      f"({100 * (rows_24[-2]['MAE'] - rows_24[-1]['MAE']) / rows_24[-2]['MAE']:.1f}% better)")

# %%
forest = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=120, max_depth=16, min_samples_leaf=5, max_features=0.6,
        random_state=SEED, n_jobs=1,
    ),
    n_jobs=-1,
).fit(X_train, Y_train[:, :24])
forest_test = forest.predict(X_test)
forest_val = forest.predict(X_val)

boost = MultiOutputRegressor(
    HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.07, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, random_state=SEED,
    ),
    n_jobs=-1,
).fit(X_train, Y_train[:, :24])
boost_test = boost.predict(X_test)
boost_val = boost.predict(X_val)

rows_24 += [
    metrics_row("Random Forest", Y_test, forest_test, 24),
    metrics_row("Gradient boosting", Y_test, boost_test, 24),
]
print("tree models trained")

# %% [markdown]
# ### 4b. LSTM
#
# The LSTM sees the last 72 hours of 13 channels (pollutants, weather, calendar) and emits 72 values at
# once. Unlike the lag-based models it has to *learn* which past offsets matter; the comparison tells us
# whether that flexibility is worth the extra machinery on 26k hourly rows.

# %%
WINDOW = 72
CHANNELS = ["pm25", "pm10", "no2", "o3", "temperature", "humidity", "wind_speed",
            "precipitation", "pressure", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]

channel_scaler = StandardScaler().fit(feat.loc[train.index.min():train.index.max(), CHANNELS])
pm_scaler = StandardScaler().fit(feat.loc[train.index.min():train.index.max(), ["pm25"]])

seq = channel_scaler.transform(feat[CHANNELS]).astype(np.float32)
pm_scaled = pm_scaler.transform(feat[["pm25"]]).astype(np.float32).ravel()


def build_sequences(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    positions = raw.index.get_indexer(frame.index)
    xs = np.stack([seq[p - WINDOW + 1:p + 1] for p in positions])
    ys = np.stack([pm_scaled[p + 1:p + 1 + HORIZON] for p in positions])
    return torch.tensor(xs), torch.tensor(ys)


Xseq_train, Yseq_train = build_sequences(train)
Xseq_val, Yseq_val = build_sequences(val)
Xseq_test, Yseq_test = build_sequences(test)
print(f"sequences: train {tuple(Xseq_train.shape)}, val {tuple(Xseq_val.shape)}, test {tuple(Xseq_test.shape)}")


class AirLSTM(nn.Module):
    """72 x 13 sequence -> 72 future PM2.5 values."""

    def __init__(self, n_channels: int = len(CHANNELS), hidden: int = 48, horizon: int = HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


lstm = AirLSTM()
print(lstm)

# %%
EPOCHS = 18
BATCH_SIZE = 256

loader = DataLoader(TensorDataset(Xseq_train, Yseq_train), batch_size=BATCH_SIZE, shuffle=True)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(lstm.parameters(), lr=5e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_hist, val_hist = [], []
best_val, best_state = np.inf, None
for epoch in range(1, EPOCHS + 1):
    lstm.train()
    running = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(lstm(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lstm.parameters(), 1.0)
        optimizer.step()
        running += loss.item() * len(xb)
    train_hist.append(running / len(Xseq_train))

    lstm.eval()
    with torch.no_grad():
        val_loss = criterion(lstm(Xseq_val), Yseq_val).item()
        val_hist.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in lstm.state_dict().items()}
    scheduler.step()
    if epoch % 2 == 0 or epoch == 1:
        print(f"epoch {epoch:2d} | train {train_hist[-1]:.4f} | val {val_hist[-1]:.4f}")

lstm.load_state_dict(best_state)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(train_hist, label="train", color="#1f77b4")
ax.plot(val_hist, label="validation", color="#d62728")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("LSTM training curve")
ax.legend()
fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_loss.png", dpi=120)
plt.show()

# %% [markdown]
# Validation loss bottoms out after a handful of epochs and then rises while training loss keeps falling:
# 18k overlapping hourly sequences are not enough to keep a recurrent net from memorising them. The best
# validation state is restored before evaluation, so the reported LSTM is the early-stopped model, not the
# final overfitted one.

# %%
def lstm_predict(xseq: torch.Tensor) -> np.ndarray:
    lstm.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(xseq), 512):
            chunks.append(lstm(xseq[start:start + 512]).numpy())
    scaled = np.vstack(chunks)
    return pm_scaler.inverse_transform(scaled)


lstm_test = lstm_predict(Xseq_test)
lstm_val = lstm_predict(Xseq_val)

rows_24.append(metrics_row("LSTM", Y_test, lstm_test, 24))
rows_72.append(metrics_row("LSTM", Y_test, lstm_test, 72))

comparison_24 = pd.DataFrame(rows_24).set_index("model").round(3)
comparison_72 = pd.DataFrame(rows_72).set_index("model").round(3)

print("Forecast quality at 24 h:")
print(comparison_24.to_string())
print("\nForecast quality at 72 h:")
print(comparison_72.to_string())

all_preds = {
    "Persistence": baselines["Persistence"][0],
    "Climatology": baselines["Climatology"][0],
    "Ridge AR": ridge_ar_test,
    "Ridge ARX": ridge_arx_test,
    "RandomForest": forest_test,
    "GradBoost": boost_test,
    "LSTM": lstm_test,
}
mae_by_horizon = pd.DataFrame(
    {
        name: pd.Series(horizon_mae(Y_test[:, :pred.shape[1]], pred),
                        index=np.arange(1, pred.shape[1] + 1))
        for name, pred in all_preds.items()
    }
)
print("\nMAE by horizon:")
print(mae_by_horizon.loc[[1, 3, 6, 12, 24, 48, 72]].round(2).to_string())

# %% [markdown]
# ### 4c. Where the skill ends
#
# The horizon plot is the main diagnostic of this project. Persistence is the reference, not the winner:
# at +1 h the tree models already cut its error by a quarter (2.7 vs 3.6 µg/m³), and by +6 h — when the
# diurnal cycle turns — persistence is at 8.2 µg/m³ while gradient boosting is at 3.7. At +24 h the
# Random Forest is best (5.1 µg/m³, R² 0.41), ahead of Ridge ARX (5.3) and the LSTM (5.7). Between +48
# and +72 h every model flattens at 6.1–6.5 µg/m³, barely better than the 6.3 µg/m³ climatology line:
# short-range skill is real, 72-hour skill is thin. The AR-only vs ARX gap is the contribution of current
# weather — visible at +3–6 h, gone by +72 h, because tomorrow's weather is not tomorrow's measurement.

# %%
fig, ax = plt.subplots(figsize=(8.6, 4.6))
horizon = np.arange(1, HORIZON + 1)

for name, pred, color, style in [
    ("Persistence", baselines["Persistence"][0], "#7f7f7f", "-"),
    ("Seasonal naive", baselines["Seasonal naive"][0], "#bcbd22", "--"),
    ("Climatology", baselines["Climatology"][0], "#c7c7c7", ":"),
    ("Ridge — AR only", ridge_ar_test, "#ff7f0e", "-"),
    ("Ridge — ARX (weather)", ridge_arx_test, "#d62728", "-"),
    ("Random Forest", forest_test, "#2ca02c", "-"),
    ("Gradient boosting", boost_test, "#9467bd", "-"),
    ("LSTM", lstm_test, "#1f77b4", "-"),
]:
    n_h = pred.shape[1]
    mae = horizon_mae(Y_test[:, :n_h], pred)
    ax.plot(horizon[:n_h], mae, color=color, ls=style, lw=1.9, label=name)

ax.axvline(24, color="k", ls="--", lw=1)
ax.set_xlabel("forecast horizon, hours")
ax.set_ylabel("MAE, µg/m³")
ax.set_title("Forecast error grows with horizon")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_horizon.png", dpi=120)
plt.show()

# %% [markdown]
# ### 4d. Operational view
#
# The views an agency actually looks at: a day-ahead forecast issued every midnight through an episode, a
# single 72-hour forecast issued before the peak, and — the honest third panel — the same day-ahead model
# through a smoke episode. The day-ahead panels use the Random Forest, the strongest model at 24 h; the
# 72-hour panel compares Ridge ARX with the LSTM, because tree models were trained only to 24 h.
#
# The difference between panels 1 and 3 is the difference between an episode driven by **local
# meteorology** and one driven by **transport**. In the winter inversion the model sees the calm, high-
# pressure air and follows the build-up, missing only the top of the peak. In the smoke week it misses the
# first day: the plume was advected from outside the city and left no precursor in the local measurements.
# Once the smoke is *in* the data, the day-ahead forecast tracks it — but by then the warning has already
# become a nowcast. Anticipating transport needs upwind stations, satellite aerosol products or a
# chemical transport model; no loss function can recover information that was never measured.

# %%
def focus_episode(kind: str) -> pd.Timestamp:
    subset = episodes[(episodes["type"] == kind)
                      & (episodes["start"] >= test.index.min())
                      & (episodes["start"] <= test.index.max())]
    if not len(subset):
        subset = episodes[episodes["type"] == kind]
    row = subset.sort_values("hours").iloc[-1]
    end = row["start"] + pd.Timedelta(hours=int(row["hours"]))
    return frame.loc[row["start"]:end, "pm25"].idxmax()


peak_inversion = focus_episode("inversion")
peak_smoke = focus_episode("smoke")


def forest_forecast_at(origins: pd.DatetimeIndex) -> np.ndarray:
    # Tree models were trained on raw features (no scaling is needed for them).
    Xo = feat.loc[origins, FEATURES].to_numpy(dtype=np.float32)
    return forest.predict(Xo)


def lstm_forecast_at(origins: pd.DatetimeIndex) -> np.ndarray:
    positions = raw.index.get_indexer(origins)
    xs = np.stack([seq[p - WINDOW + 1:p + 1] for p in positions])
    return lstm_predict(torch.tensor(xs))



def plot_day_ahead(ax, peak_ts: pd.Timestamp, title: str) -> None:
    week_start = (peak_ts - pd.Timedelta(days=4)).floor("D")
    week_end = peak_ts + pd.Timedelta(days=5)
    origins = pd.date_range(week_start, week_end, freq="D")
    forecast = forest_forecast_at(origins)[:, :24]
    curve = forecast.reshape(-1)
    timeline = raw.loc[week_start:week_end + pd.Timedelta(hours=23)].index[:len(curve)]
    ax.plot(timeline, raw.loc[timeline, "pm25"], color="k", lw=1.7, label="actual")
    ax.plot(timeline, curve, color="#2ca02c", lw=1.5, label="Random Forest day-ahead")
    ax.plot(timeline, np.repeat(raw.loc[origins, "pm25"].to_numpy(), 24)[:len(curve)],
            color="#7f7f7f", lw=1.1, ls="--", label="persistence at issue time")
    ax.axhline(THRESHOLD, color="#d62728", ls=":", lw=1)
    ax.set_ylabel("PM2.5, µg/m³")
    ax.set_title(title)
    ax.legend(fontsize=8)


fig, axes = plt.subplots(3, 1, figsize=(12.5, 10.4))
plot_day_ahead(axes[0], peak_inversion, "Day-ahead forecasts through a winter inversion")
plot_day_ahead(axes[2], peak_smoke, "Day-ahead forecasts through a summer smoke episode")

issue_time = peak_inversion - pd.Timedelta(hours=24)
long_forecast = lstm_forecast_at(pd.DatetimeIndex([issue_time]))[0]
ridge_long = ridge_arx.predict(x_scaler.transform(feat.loc[[issue_time], FEATURES].to_numpy(dtype=np.float32)))[0]
window_ts = pd.date_range(issue_time + pd.Timedelta(hours=1), periods=HORIZON, freq="h")

axes[1].plot(window_ts, raw.loc[window_ts, "pm25"].to_numpy(), color="k", lw=1.8, label="actual")
axes[1].plot(window_ts, long_forecast, color="#1f77b4", lw=1.6, label="LSTM 72 h")
axes[1].plot(window_ts, ridge_long, color="#d62728", lw=1.4, ls="--", label="Ridge ARX 72 h")
axes[1].axvline(issue_time, color="#2ca02c", lw=1.2, label="issue time")
axes[1].axhline(THRESHOLD, color="#d62728", ls=":", lw=1)
axes[1].set_ylabel("PM2.5, µg/m³")
axes[1].set_title(f"Single 72-hour forecast issued {issue_time:%Y-%m-%d %H:%M} (inversion peak {peak_inversion:%m-%d %H:%M})")
axes[1].legend(fontsize=8)

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_forecast.png", dpi=120)
plt.show()

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))

for ax, pred, name, color in [
    (axes[0], ridge_arx_test, "Ridge ARX", "#d62728"),
    (axes[1], boost_test, "Gradient boosting", "#9467bd"),
    (axes[2], lstm_test, "LSTM", "#1f77b4"),
]:
    ax.scatter(Y_test[:, 23], pred[:, 23], s=5, alpha=0.25, color=color, edgecolor="none")
    lim = [0, max(Y_test[:, 23].max(), pred[:, 23].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("actual at +24 h, µg/m³")
    ax.set_ylabel("forecast, µg/m³")
    ax.set_title(name)

levels = pd.cut(Y_test[:, 23], [0, 15, 35.5, 55.5, 500], labels=["<15", "15–35.5", "35.5–55.5", ">55.5"])
for name, pred, color in [("Ridge ARX", ridge_arx_test, "#d62728"), ("LSTM", lstm_test, "#1f77b4")]:
    mae_by_level = pd.Series(np.abs(pred[:, 23] - Y_test[:, 23])).groupby(levels, observed=True).mean()
    axes[3].plot(range(len(mae_by_level)), mae_by_level.values, "o-", color=color, label=name)
axes[3].set_xticks(range(4))
axes[3].set_xticklabels(["<15", "15–35.5", "35.5–55.5", ">55.5"])
axes[3].set_xlabel("actual PM2.5 band, µg/m³")
axes[3].set_ylabel("MAE at +24 h, µg/m³")
axes[3].set_title("Errors concentrate at high pollution")
axes[3].legend(fontsize=8)

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_scatter.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Unusual episodes vs normal conditions
#
# An **episode** is at least 6 consecutive hours above 35.5 µg/m³ (AQI > 100). This is a health-based
# definition, not a statistical one, so it is directly actionable. It is also deliberately *not* read
# from `episodes.csv`: the analysis must be able to find episodes in data that has no labels. The table
# below counts what it finds and compares the weather during those hours with all other hours.

# %%
pm = frame["pm25"].to_numpy()
above = pm >= THRESHOLD


def find_runs(mask: np.ndarray, min_len: int = 6) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]) != 0)
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


runs = find_runs(above)


episode_rows = []
for a, b in runs:
    segment = frame.iloc[a:b]
    episode_rows.append(
        {
            "start": frame.index[a],
            "hours": b - a,
            "peak": segment["pm25"].max(),
            "season": SEASON_OF_MONTH[frame.index[a].month],
            "wind": segment["wind_speed"].mean(),
            "humidity": segment["humidity"].mean(),
            "temperature": segment["temperature"].mean(),
        }
    )
sustained = pd.DataFrame(episode_rows)

print(f"sustained episodes: {len(sustained)} across {DAYS / 365:.0f} years "
      f"({len(sustained) / (DAYS / 365):.1f} per year)")
print(sustained.groupby("season").agg(episodes=("hours", "size"), mean_hours=("hours", "mean"),
                                      median_peak=("peak", "median"), max_peak=("peak", "max")).round(1).to_string())
print("\nTop 5 episodes by peak:")
print(sustained.nlargest(5, "peak")[["start", "hours", "peak", "season"]].to_string(index=False))

episode_hours = np.zeros(len(frame), dtype=bool)
for a, b in runs:
    episode_hours[a:b] = True

normal = frame[~episode_hours]
dirty = frame[episode_hours]
comparison_env = pd.DataFrame(
    {
        "normal": normal[["pm25", "wind_speed", "humidity", "temperature", "precipitation", "pressure"]].mean(),
        "episode": dirty[["pm25", "wind_speed", "humidity", "temperature", "precipitation", "pressure"]].mean(),
    }
)
comparison_env["change, %"] = 100 * (comparison_env["episode"] / comparison_env["normal"] - 1)
print("\nWeather during episodes vs normal hours:")
print(comparison_env.round(2).to_string())
print(f"\nshare of episode hours in winter (Nov–Feb): "
      f"{np.mean(dirty.index.month.isin([11, 12, 1, 2])):.0%}; in summer (Jun–Aug): "
      f"{np.mean(dirty.index.month.isin([6, 7, 8])):.0%}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

axes[0].boxplot([normal["wind_speed"], dirty["wind_speed"]], tick_labels=["normal", "episode"],
                showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color="k"))
axes[0].set_ylabel("wind speed, m/s")
axes[0].set_title("Episodes happen in calm air")

axes[1].boxplot([normal["humidity"], dirty["humidity"]], tick_labels=["normal", "episode"],
                showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#a1d99b"), medianprops=dict(color="k"))
axes[1].set_ylabel("relative humidity, %")
axes[1].set_title("and humid air")

starts_by_month = sustained["start"].dt.month.value_counts().sort_index()
axes[2].bar(starts_by_month.index, starts_by_month.values, color="#6a51a3", alpha=0.85)
axes[2].set_xticks(range(1, 13))
axes[2].set_xlabel("month of episode start")
axes[2].set_ylabel("episodes")
axes[2].set_title("When episodes start")

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_episodes.png", dpi=120)
plt.show()

# %% [markdown]
# ## 6. Early warning: unhealthy air within 24 hours
#
# The forecasting models answer "what will the concentration be". An agency also asks a classification
# question: *will tomorrow be unhealthy?* The label is `max(PM2.5 over next 24 h) ≥ 35.5`. The classifier
# uses the same features as the regressors, so the answer is an honest out-of-sample test of the research
# question. The decision threshold is chosen on validation data under a recall floor (missed episodes are
# costlier than false alarms) and then frozen for the test set.
#
# Skipping the regression step and predicting the event directly is deliberate: a small exceedance
# classifier often detects the *conditions* of an episode (stagnation, a smoke plume, a dust front) more
# reliably than it predicts the exact peak value.

# %%
label = (Y_train[:, :24].max(axis=1) >= THRESHOLD).astype(int)
label_val = (Y_val[:, :24].max(axis=1) >= THRESHOLD).astype(int)
label_test = (Y_test[:, :24].max(axis=1) >= THRESHOLD).astype(int)

print(f"positive rate — train {label.mean():.1%} | val {label_val.mean():.1%} | test {label_test.mean():.1%}")

warner = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20,
    l2_regularization=1.0, random_state=SEED,
).fit(X_train, label)
p_val = warner.predict_proba(X_val)[:, 1]
p_test = warner.predict_proba(X_test)[:, 1]

thresholds = np.linspace(0.05, 0.95, 181)
f1_scan = np.array([f1_score(label_val, (p_val >= t).astype(int)) for t in thresholds])
recall_scan = np.array([recall_score(label_val, (p_val >= t).astype(int)) for t in thresholds])

# A missed unhealthy day costs more than a false alarm, so the threshold is chosen under a recall
# floor of 0.70 on validation, maximising F1 within that constraint.
allowed = np.flatnonzero(recall_scan >= 0.70)
best_idx = allowed[int(np.argmax(f1_scan[allowed]))] if len(allowed) else int(np.argmax(f1_scan))
best_thr = float(thresholds[best_idx])
alarm = (p_test >= best_thr).astype(int)

print(f"threshold (validation F1, recall ≥ 0.70): {best_thr:.2f}")
print(f"test ROC AUC : {roc_auc_score(label_test, p_test):.3f}")
print(f"test PR AUC  : {average_precision_score(label_test, p_test):.3f}")
print(f"test F1      : {f1_score(label_test, alarm):.3f}")
print(f"precision    : {precision_score(label_test, alarm):.3f}")
print(f"recall       : {recall_score(label_test, alarm):.3f}")
print(f"specificity  : {(1 - alarm[label_test == 0].mean()):.3f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

fpr, tpr, _ = roc_curve(label_test, p_test)
axes[0].plot(fpr, tpr, color="#9467bd", lw=2, label=f"AUC {roc_auc_score(label_test, p_test):.2f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("false positive rate")
axes[0].set_ylabel("true positive rate")
axes[0].set_title("ROC — test")
axes[0].legend()

prec, rec, _ = precision_recall_curve(label_test, p_test)
axes[1].plot(rec, prec, color="#2ca02c", lw=2,
             label=f"AP {average_precision_score(label_test, p_test):.2f}")
axes[1].axhline(label_test.mean(), color="k", ls=":", lw=1, label="base rate")
axes[1].scatter([recall_score(label_test, alarm)], [precision_score(label_test, alarm)],
                color="#d62728", zorder=3, label="operating point")
axes[1].set_xlabel("recall")
axes[1].set_ylabel("precision")
axes[1].set_title("Precision–recall — test")
axes[1].legend(fontsize=8)

ConfusionMatrixDisplay(confusion_matrix(label_test, alarm),
                       display_labels=["clean", "unhealthy"]).plot(ax=axes[2], cmap="Purples",
                                                                    colorbar=False, values_format="d")
axes[2].set_title(f"Confusion matrix at F1-optimal threshold {best_thr:.2f}")

fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_warning.png", dpi=120)
plt.show()

# %%
# What the warning model actually uses.
sample = np.random.default_rng(SEED).choice(len(X_test), size=min(4000, len(X_test)), replace=False)
importance = permutation_importance(
    warner, X_test[sample], label_test[sample], scoring="roc_auc",
    n_repeats=5, random_state=SEED, n_jobs=-1,
)
imp = pd.DataFrame({"feature": FEATURES, "drop": importance.importances_mean,
                    "std": importance.importances_std}).sort_values("drop", ascending=False)

fig, ax = plt.subplots(figsize=(7.4, 4.4))
top = imp.head(10).iloc[::-1]
ax.barh(top["feature"], top["drop"], xerr=top["std"], color="#9467bd", alpha=0.85, capsize=3)
ax.set_xlabel("drop in test ROC AUC when shuffled")
ax.set_title("What the early-warning model relies on")
fig.tight_layout()
fig.savefig(REPORT_DIR / "p_air_importance.png", dpi=120)
plt.show()

print(imp.head(10).round(3).to_string(index=False))

# %% [markdown]
# ## 7. Verdict
#
# * **Historical patterns do predict poor air — with a clear expiry date.** The day-ahead Random Forest cuts
#   persistence's error by 15% (MAE 5.1 vs 6.0 µg/m³, R² 0.41 vs 0.18), and the warning classifier reaches
#   ROC AUC 0.89 and average precision 0.73 on a held-out season. By +72 h, however, every model is back at
#   the climatology level (~6.3 µg/m³): the product that works is a 24–48 h forecast, not a 72 h one.
# * **Weather matters most where the forecast is hard.** Adding current weather to the lag-only AR model
#   cuts MAE by 8% at +3 h and 4% at +6 h, but only ~1% at +24 h and nothing at +72 h — 72 h of PM2.5 lags
#   already encode the weather history, and tomorrow's weather is unknown. The warning model tells the
#   complementary story: wind is its single most important feature, and episodes are calm (1.4 vs 3.3 m/s),
#   humid (77% vs 64%), cold (2.6 vs 11.8 °C) and almost rain-free.
# * **Episodes are a different regime.** 84 sustained exceedances in three years, 51 of them starting in
#   winter. Winter events are long and moderate, summer smoke events are short and extreme (median peak
#   104 vs 56 µg/m³). Every regressor under-predicts the peaks: at +24 h the MAE is ~15 µg/m³ for actual
#   values in 35.5–55.5 and ~40 µg/m³ above 55.5, against ~5 µg/m³ overall. A single-number forecast is the
#   wrong product here; quantiles or a categorical warning are the right ones.
# * **The early-warning classifier is the practical half of the system.** At the chosen operating point
#   (validation recall floor 0.70, threshold 0.50) it catches 55% of unhealthy days at 71% precision and
#   94% specificity. The misses are mostly smoke onsets and marginal days, which is where a second data
#   source — not a bigger model — would help.
# * **The main limitation is simulation.** The generator encodes the relationships the models then recover,
#   so these numbers are an upper bound on real-world skill. With measured data (README), levels, lags and
#   episode frequency would all change, and the pipeline would need missing-hour handling, sensor drift
#   checks and station siting. The methodology — chronological split, lag features, horizon-wise
#   evaluation, episode-based reporting — transfers unchanged.
# * **What a production version needs:** probabilistic forecasts (quantiles or ensembles), a real cost
#   matrix for the alarm threshold, forecast weather (NWP) as exogenous input instead of today's
#   measurements, transport data for smoke and dust, and drift monitoring — because emission sources and
#   climate do not hold still.
