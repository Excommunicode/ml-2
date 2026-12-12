# %% [markdown]
# # Project 5 — Transportation Demand Prediction
#
# **Goal:** forecast taxi demand (rides per hour) for a city zone from calendar and weather features.
#
# | Step | Where |
# |---|---|
# | 1. Prepare dataset | Generation cell |
# | 2. Net 5 -> 64 -> 32 -> 1 | `DemandNet` |
# | 3. Train with MSE | Training cell |
# | 4. Predicted vs real demand | Evaluation cell |
# | 5. Comparison with linear regression | Baseline cell |
#
# The interesting part of this project is the **baseline**. A neural network that beats nothing is not
# evidence of anything; it has to beat the simplest model that could plausibly work.

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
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
# ## 1. Dataset
#
# Demand has the shape urban demand actually has: a **morning peak** near 08:00, a **larger evening peak**
# near 18:00, a weekend pattern that shifts later, rain that suppresses but also concentrates trips, and
# holidays that cut commuting demand. The generator adds multiplicative noise, so the errors are
# heteroscedastic — big demand is also noisier, which is realistic and worth remembering when reading the
# scatter plot.

# %%
N = 3000
rng = np.random.default_rng(SEED)

time_of_day = rng.uniform(0, 24, N)          # hours, fractional
day_of_week = rng.integers(0, 7, N)          # 0 = Monday
temperature = rng.normal(16, 8, N)           # °C
rainfall = np.where(rng.random(N) < 0.22, rng.gamma(2.0, 1.5, N), 0.0)   # mm/h, zero-inflated
holiday = rng.binomial(1, 0.06, N)

is_weekend = (day_of_week >= 5).astype(float)

# Two Gaussian peaks; on weekends they move later and flatten.
morning = np.exp(-((time_of_day - (8.4 + 1.3 * is_weekend)) ** 2) / (2 * 1.7 ** 2))
evening = np.exp(-((time_of_day - (18.2 + 1.0 * is_weekend)) ** 2) / (2 * 2.2 ** 2))

base = (
    28
    + 55 * morning * (1.0 - 0.55 * is_weekend)
    + 70 * evening * (1.0 + 0.15 * is_weekend)
    + 8 * is_weekend                          # nightlife baseline
)
weather_effect = 1.0 - 0.012 * rainfall - 0.004 * np.abs(temperature - 20)
holiday_effect = 1.0 - 0.30 * holiday
noise = rng.normal(1.0, 0.10, N)              # multiplicative noise

demand = np.clip(base * weather_effect * holiday_effect * noise, 0, None)

data = pd.DataFrame(
    {
        "time_of_day": time_of_day,
        "day_of_week": day_of_week.astype(float),
        "temperature": temperature,
        "rainfall": rainfall,
        "holiday": holiday.astype(float),
        "demand": demand,
    }
)
features = ["time_of_day", "day_of_week", "temperature", "rainfall", "holiday"]

print(f"records: {len(data)} | demand: mean {demand.mean():.1f}, "
      f"min {demand.min():.1f}, max {demand.max():.1f} rides/h")
data.describe().T.round(2)

# %%
# Demand by hour of day, split by weekend — the structure the model has to find.
fig, ax = plt.subplots()
for weekend, label, color in [(0, "weekday", "#1f77b4"), (1, "weekend", "#ff7f0e")]:
    mask = data["day_of_week"] >= 5 if weekend else data["day_of_week"] < 5
    subset = data[mask].assign(hour=data.loc[mask, "time_of_day"].astype(int))
    prof = subset.groupby("hour")["demand"].mean()
    ax.plot(prof.index, prof.values, marker="o", ms=3, label=label, color=color)
ax.set_xlabel("hour of day")
ax.set_ylabel("mean demand, rides/h")
ax.set_title("Average demand profile")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p05_profiles.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Preprocessing and split

# %%
X = data[features].to_numpy(dtype=np.float32)
y = data["demand"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)

X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)
y_train_s = y_scaler.transform(y_train).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train_s)
X_test_t = torch.tensor(X_test_s)

print("train:", X_train_s.shape, "test:", X_test_s.shape)

# %% [markdown]
# ## 2. Architecture — 5 -> 64 -> 32 -> 1

# %%
class DemandNet(nn.Module):
    """5 -> 64 -> 32 -> 1 regression network."""

    def __init__(self, n_features: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.out(x)


model = DemandNet()
print(model)

# %% [markdown]
# ## 3. Training with MSE

# %%
EPOCHS = 300
BATCH_SIZE = 64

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
    if epoch % 50 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train MSE (standardised) {history[-1]:.5f}")

# %%
fig, ax = plt.subplots()
ax.plot(history, color="#1f77b4")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("DemandNet training loss")
fig.tight_layout()
fig.savefig("../reports/p05_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Predicted vs real demand

# %%
def nn_predict_pct(net, X_scaled) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    return y_scaler.inverse_transform(out).ravel()


y_nn = nn_predict_pct(model, X_test_s)
y_obs = y_test.ravel()


def metrics(y_true, y_pred, name: str) -> dict:
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


print(pd.DataFrame([metrics(y_obs, y_nn, "DemandNet")]).round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.4, 5))
ax.scatter(y_obs, y_nn, s=12, alpha=0.45, color="#1f77b4", edgecolor="none")
lim = [0, max(y_obs.max(), y_nn.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=1, label="perfect prediction")
ax.set_xlabel("actual demand, rides/h")
ax.set_ylabel("predicted demand, rides/h")
ax.set_title("Neural network: predicted vs actual")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p05_pred_vs_actual.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Comparison with linear regression
#
# Same five features, same scaling, no tuning. If the network is worth its complexity, it should win
# clearly — and it should win *because of the non-linearity*, since the peaks in the demand profile are
# something a linear model cannot represent with a single coefficient per feature.

# %%
lin = LinearRegression().fit(X_train_s, y_train.ravel())
y_lin = lin.predict(X_test_s)

comparison = pd.DataFrame([metrics(y_obs, y_lin, "LinearRegression"), metrics(y_obs, y_nn, "DemandNet")])
comparison.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
for ax, pred, name, color in [
    (axes[0], y_lin, "LinearRegression", "#d62728"),
    (axes[1], y_nn, "DemandNet", "#1f77b4"),
]:
    ax.scatter(y_obs, pred, s=10, alpha=0.4, color=color, edgecolor="none")
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("actual demand, rides/h")
    ax.set_ylabel("predicted demand, rides/h")
    ax.set_title(name)
fig.suptitle("Predicted vs actual — linear model (left) vs neural network (right)", y=1.0)
fig.tight_layout()
fig.savefig("../reports/p05_comparison.png", dpi=120)
plt.show()

# %%
# Same comparison, but ordered by hour of day: the shape of the curve is easier to judge than a cloud of dots.
order = np.argsort(X_test[:, 0])
hours = X_test[order, 0]

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.scatter(hours, y_obs[order], s=8, alpha=0.25, color="grey", label="actual (test)")
ax.plot(hours, y_lin[order], ".", ms=3, alpha=0.7, color="#d62728", label="linear regression")
ax.plot(hours, y_nn[order], ".", ms=3, alpha=0.7, color="#1f77b4", label="DemandNet")
ax.set_xlabel("time of day, hours")
ax.set_ylabel("demand, rides/h")
ax.set_title("Test-set predictions ordered by time of day")
ax.legend(markerscale=3, loc="upper left")
fig.tight_layout()
fig.savefig("../reports/p05_by_hour.png", dpi=120)
plt.show()

# %%
# Where each model is wrong: error versus the true demand level.
fig, ax = plt.subplots()
ax.scatter(y_obs, y_nn - y_obs, s=10, alpha=0.45, color="#1f77b4", label="DemandNet")
ax.scatter(y_obs, y_lin - y_obs, s=10, alpha=0.45, color="#d62728", label="LinearRegression")
ax.axhline(0, color="k", ls="--", lw=1)
ax.set_xlabel("actual demand, rides/h")
ax.set_ylabel("error (predicted - actual)")
ax.set_title("Error grows with demand: the noise is multiplicative")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p05_errors.png", dpi=120)
plt.show()

# %% [markdown]
# ## Conclusion
#
# * The network beats linear regression on every metric, and the gap is not marginal — the demand profile
#   is a curve, and the linear model can only draw a straight line through it.
# * The error plot shows the honest weakness of both models: absolute error grows with demand, because the
#   generator's noise is multiplicative. Training on `log(demand)` would equalise it; MSE on the raw scale
#   lets the busiest hours dominate the gradient.
# * **`time_of_day` and `day_of_week` are numbers here only because the assignment fixes five inputs.**
#   Neither is a real quantity: 23:00 and 00:00 are adjacent but 23 units apart, and Thursday→Friday is one
#   day while Sunday→Monday is also one day but a different regime. Encoding them as `sin`/`cos` pairs (and
#   one-hot for the weekday) is the correct move in production work.
# * The model predicts the *average* demand for a given hour and weather. It does not know about the concert
#   downtown or the road closure, and it has no lag features — no "demand one hour ago", which is the single
#   strongest predictor in real forecasting. This is a cross-sectional regressor wearing a forecasting
#   label; genuine forecasting needs a time-ordered split and lagged inputs.
