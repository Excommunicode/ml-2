# %% [markdown]
# # Project 8 — Energy Consumption Forecasting
#
# **Goal:** predict hourly electricity consumption of a building.
#
# | Step | Where |
# |---|---|
# | 1. Time-based dataset | Generation cell |
# | 2. Neural regression network | `EnergyNet` |
# | 3. Train | Training cell |
# | 4. Compare with linear regression | Comparison cell |
# | 5. Visualise prediction results | Plots |
#
# **The split is chronological, and that is the whole point of this project.** Energy data is a time series:
# consecutive hours are correlated. `train_test_split(shuffle=True)` would put 14:00 of Tuesday in train and
# 15:00 of the same Tuesday in test, and the model would look brilliant by interpolating between neighbours
# it has already seen. Splitting by time is the only split that answers the question actually asked —
# "what will consumption be *next week*?"

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

os.makedirs("../reports", exist_ok=True)
plt.rcParams["figure.figsize"] = (6.5, 4.0)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

device = torch.device("cpu")
print("torch", torch.__version__)

# %% [markdown]
# ## 1. Time-based dataset
#
# 240 days of hourly readings. The physics is simple but non-linear on purpose: consumption has a **U-shape
# in temperature** (heating below ~18 °C, cooling above ~24 °C, little in between), which a linear model
# cannot represent with one coefficient. Occupancy and equipment load are fractions between 0 and 1, and
# both follow the working week.

# %%
HOURS = 24 * 240
rng = np.random.default_rng(SEED)

t = np.arange(HOURS)
hour = (t % 24).astype(float)
day = t // 24
weekday = (day % 7).astype(float)
is_working_day = (weekday < 5).astype(float)

# Seasonal drift + daily cycle + noise.
temperature = (
    13.0
    + 9.0 * np.sin(2 * np.pi * day / 365.0)
    + 5.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    + rng.normal(0, 1.2, HOURS)
)
humidity = np.clip(72 - 0.9 * (temperature - 10) + rng.normal(0, 6, HOURS), 20, 100)

# Occupancy: working hours on working days, near zero at night and at weekends.
work_window = np.exp(-((hour - 13) ** 2) / (2 * 4.0 ** 2))
occupancy = np.clip(is_working_day * work_window * 0.95 + rng.normal(0, 0.05, HOURS), 0, 1)
equipment_load = np.clip(0.25 + 0.45 * is_working_day + 0.18 * work_window + rng.normal(0, 0.05, HOURS), 0, 1)

heating = 1.6 * np.maximum(0, 18 - temperature)
cooling = 1.2 * np.maximum(0, temperature - 24)
energy = (
    4.5
    + heating
    + cooling
    + 11.0 * occupancy
    + 17.0 * equipment_load
    + 0.04 * humidity
    + rng.normal(0, 1.4, HOURS)
)

data = pd.DataFrame(
    {
        "timestamp": pd.date_range("2024-01-01", periods=HOURS, freq="h"),
        "temperature": temperature,
        "humidity": humidity,
        "time": hour,
        "occupancy": occupancy,
        "equipment_load": equipment_load,
        "energy_kwh": energy,
    }
)
features = ["temperature", "humidity", "time", "occupancy", "equipment_load"]

print(f"records: {len(data)} hours ({HOURS // 24} days)")
print(f"energy: mean {energy.mean():.1f} kWh, min {energy.min():.1f}, max {energy.max():.1f}")
data.head()

# %%
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
week = data.iloc[24 * 30: 24 * 37]      # one week in February
axes[0].plot(week["timestamp"], week["temperature"], color="#ff7f0e")
axes[0].set_ylabel("temperature, °C")
axes[0].set_title("One week of the dataset")
axes[1].plot(week["timestamp"], week["energy_kwh"], color="#1f77b4")
axes[1].set_ylabel("energy, kWh")
axes[1].set_xlabel("time")
fig.tight_layout()
fig.savefig("../reports/p08_series.png", dpi=120)
plt.show()

# %%
# The shape the linear model will miss: consumption versus outdoor temperature.
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(data["temperature"], data["energy_kwh"], s=4, alpha=0.2, color="#1f77b4")
bins = np.linspace(data["temperature"].min(), data["temperature"].max(), 25)
mid = 0.5 * (bins[1:] + bins[:-1])
bin_idx = np.clip(np.digitize(data["temperature"], bins) - 1, 0, len(bins) - 2)
means = pd.Series(data["energy_kwh"].to_numpy()).groupby(bin_idx).mean()
ax.plot(mid[means.index], means.to_numpy(), color="#d62728", lw=2, label="binned mean")
ax.set_xlabel("outdoor temperature, °C")
ax.set_ylabel("energy, kWh")
ax.set_title("Consumption vs temperature: convex, not linear")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p08_temperature_response.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Chronological split and preprocessing
#
# 80% of the hours for training, the **last** 20% for testing. Nothing from the test period is used to fit
# the scaler either — that is a subtler leak than reordering rows, and just as damaging.

# %%
split = int(len(data) * 0.8)
train_df, test_df = data.iloc[:split], data.iloc[split:]

X_train = train_df[features].to_numpy(dtype=np.float32)
y_train = train_df["energy_kwh"].to_numpy(dtype=np.float32).reshape(-1, 1)
X_test = test_df[features].to_numpy(dtype=np.float32)
y_test = test_df["energy_kwh"].to_numpy(dtype=np.float32).reshape(-1, 1)

x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)

X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)
y_train_s = y_scaler.transform(y_train).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train_s)

print(f"train: {train_df['timestamp'].min()} .. {train_df['timestamp'].max()} "
      f"({len(train_df)} hours)")
print(f"test : {test_df['timestamp'].min()} .. {test_df['timestamp'].max()} "
      f"({len(test_df)} hours)")

# %% [markdown]
# ## 2. Network

# %%
class EnergyNet(nn.Module):
    """5 -> 32 -> 16 -> 1 hourly energy regressor."""

    def __init__(self, n_features: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, 32)
        self.fc2 = nn.Linear(32, 16)
        self.out = nn.Linear(16, 1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.out(x)


model = EnergyNet()
print(model)

# %% [markdown]
# ## 3. Training

# %%
EPOCHS = 120
BATCH_SIZE = 128

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(xb)
    history.append(running / len(X_train_t))
    if epoch % 20 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train MSE (standardised) {history[-1]:.5f}")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(history, color="#1f77b4")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("EnergyNet training loss")
fig.tight_layout()
fig.savefig("../reports/p08_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Neural network vs linear regression

# %%
model.eval()
with torch.no_grad():
    y_nn = y_scaler.inverse_transform(model(torch.tensor(X_test_s)).numpy()).ravel()

lin = LinearRegression().fit(X_train_s, y_train.ravel())
y_lin = lin.predict(X_test_s)

y_obs = y_test.ravel()


def metrics(name: str, y_true, y_pred) -> dict:
    return {
        "model": name,
        "MAE (kWh)": mean_absolute_error(y_true, y_pred),
        "RMSE (kWh)": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAPE (%)": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


comparison = pd.DataFrame([metrics("LinearRegression", y_obs, y_lin), metrics("EnergyNet", y_obs, y_nn)])
comparison.round(3)

# %% [markdown]
# ## 5. Prediction results
#
# The aggregate metrics hide where the models differ. The time plot and the by-hour plot show it: the linear
# model systematically overshoots mild hours and undershoots both cold and hot ones, because it can only fit
# a straight line through a convex relationship.

# %%
test_ts = test_df["timestamp"].to_numpy()

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
window = slice(0, 24 * 7)     # first week of the test period
axes[0].plot(test_ts[window], y_obs[window], color="k", lw=1.6, label="actual")
axes[0].plot(test_ts[window], y_nn[window], color="#1f77b4", lw=1.4, label="EnergyNet")
axes[0].plot(test_ts[window], y_lin[window], color="#d62728", lw=1.4, ls="--", label="LinearRegression")
axes[0].set_ylabel("energy, kWh")
axes[0].set_title("First week of the test period")
axes[0].legend()

axes[1].plot(test_ts, y_obs, color="k", lw=0.8, alpha=0.7, label="actual")
axes[1].plot(test_ts, y_nn, color="#1f77b4", lw=0.8, alpha=0.8, label="EnergyNet")
axes[1].set_ylabel("energy, kWh")
axes[1].set_title("Whole test period (36 days)")
axes[1].legend(loc="upper left")

fig.tight_layout()
fig.savefig("../reports/p08_predictions.png", dpi=120)
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, pred, name, color in [
    (axes[0], y_lin, "LinearRegression", "#d62728"),
    (axes[1], y_nn, "EnergyNet", "#1f77b4"),
]:
    ax.scatter(y_obs, pred, s=6, alpha=0.3, color=color, edgecolor="none")
    lim = [0, max(y_obs.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("actual, kWh")
    ax.set_ylabel("predicted, kWh")
    ax.set_title(name)

err_nn = y_nn - y_obs
err_lin = y_lin - y_obs
axes[2].scatter(test_df["temperature"], err_nn, s=6, alpha=0.4, color="#1f77b4", label="EnergyNet")
axes[2].scatter(test_df["temperature"], err_lin, s=6, alpha=0.4, color="#d62728", label="LinearRegression")
axes[2].axhline(0, color="k", ls="--", lw=1)
axes[2].set_xlabel("temperature, °C")
axes[2].set_ylabel("error, kWh")
axes[2].set_title("Where the linear model bends wrong")
axes[2].legend()

fig.tight_layout()
fig.savefig("../reports/p08_comparison.png", dpi=120)
plt.show()

# %%
# Residuals by hour of day: the daily cycle is where a model tuned for the average hour fails.
fig, ax = plt.subplots(figsize=(7, 4))
hours = test_df["time"].astype(int).to_numpy()
res_nn = pd.Series(err_nn).groupby(hours).mean()
res_lin = pd.Series(err_lin).groupby(hours).mean()
ax.plot(res_nn.index, res_nn.values, marker="o", ms=3, label="EnergyNet", color="#1f77b4")
ax.plot(res_lin.index, res_lin.values, marker="o", ms=3, label="LinearRegression", color="#d62728")
ax.axhline(0, color="k", ls="--", lw=1)
ax.set_xlabel("hour of day")
ax.set_ylabel("mean error, kWh")
ax.set_title("Mean residual by hour of day")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p08_residuals_by_hour.png", dpi=120)
plt.show()

# %% [markdown]
# ## Conclusion
#
# * The network wins on MAE/RMSE/R², and the residual plots show *why*: its errors are flat across
#   temperature, while the linear model has a systematic S-shape — undershooting cold and hot hours,
#   overshooting mild ones. That is the U-shape the linear model cannot bend around.
# * The chronological split is what makes this result trustworthy. A shuffled split would inflate both models
#   dramatically, because neighbouring hours share almost all their information — the model would be
#   interpolating between rows it has already seen. Any "great" result on a shuffled time series is usually
#   that leak.
# * The test period is 36 later days, so the temperature distribution differs from training. Neither model
#   is asked to extrapolate far here, but that is the structural risk: a network trained on winter cannot be
#   trusted in July, and it will not tell you so.
# * What is missing is anything temporal: there is no lag of consumption (`energy[t-1]`, `energy[t-24]`), no
#   rolling mean, no day-of-week indicator. Those features carry most of the signal in real load
#   forecasting, and without them the model is a cross-sectional regressor that happens to receive a
#   timestamp. The `time` column is a raw hour — 23 and 0 are adjacent, but 23 units apart.
# * MAPE is reported alongside RMSE on purpose: the two disagree about which model is best when consumption
#   is near zero, and that disagreement is worth understanding before picking a metric for an SLA.
