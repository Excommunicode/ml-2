# %% [markdown]
# # Project 10 — Traffic Flow Prediction
#
# **Goal:** predict traffic density on a road segment from time, weather, geometry and capacity.
#
# | Step | Where |
# |---|---|
# | 1. Build dataset | Generation cell |
# | 2. Neural regression network | `TrafficNet` |
# | 3. Train with PyTorch | Training cell |
# | 4. Predicted vs real traffic | Evaluation cell |
# | 5. Model limitations | Demonstrated, then discussed |

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
# Density is in vehicles per kilometre per lane, so it is bounded above by the jam density of the road
# (~120 veh/km/lane). Two peaks, worse weather, more intersections, and — this is the part that makes the
# problem interesting — rain **amplifies** the peaks rather than shifting the whole curve up.

# %%
N = 3000
rng = np.random.default_rng(SEED)

time_of_day = rng.uniform(0, 24, N)
weather = rng.integers(0, 4, N).astype(float)        # 0 clear, 1 rain, 2 snow, 3 fog
num_intersections = rng.integers(0, 13, N).astype(float)
speed_limit = rng.choice([30, 40, 50, 60, 70, 80, 90, 100, 110, 120], N).astype(float)
road_capacity = rng.uniform(600, 2400, N)            # vehicles per hour

morning = np.exp(-((time_of_day - 8.3) ** 2) / (2 * 1.4 ** 2))
evening = np.exp(-((time_of_day - 17.8) ** 2) / (2 * 2.1 ** 2))
peak = 55 * morning + 65 * evening

density = (
    18.0
    + 0.95 * peak
    + 4.50 * weather
    + 0.12 * weather * peak          # weather hurts most when it is already busy
    + 1.20 * (num_intersections - 6)   # centred: 6 intersections is the reference segment
    - 0.30 * (speed_limit - 75)        # centred: 75 km/h is the reference limit
    - 0.006 * (road_capacity - 1500)   # centred: 1500 veh/h is the reference capacity
    + rng.normal(0, 3.2, N)
)
density = np.clip(density, 0, 130)

data = pd.DataFrame(
    {
        "time": time_of_day,
        "weather": weather,
        "num_intersections": num_intersections,
        "speed_limit": speed_limit,
        "road_capacity": road_capacity,
        "traffic_density": density,
    }
)
features = ["time", "weather", "num_intersections", "speed_limit", "road_capacity"]

print(f"observations: {len(data)} | density: mean {density.mean():.1f}, "
      f"min {density.min():.1f}, max {density.max():.1f} veh/km/lane")
data.describe().T.round(2)

# %%
fig, ax = plt.subplots()
prof = data.assign(hour=data["time"].astype(int)).groupby("hour")["traffic_density"].mean()
ax.plot(prof.index, prof.values, marker="o", ms=3, color="#1f77b4")
ax.set_xlabel("hour of day")
ax.set_ylabel("mean density, veh/km/lane")
ax.set_title("Average daily traffic profile")
fig.tight_layout()
fig.savefig("../reports/p10_profile.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Preprocessing

# %%
X = data[features].to_numpy(dtype=np.float32)
y = data["traffic_density"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)

X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)
y_train_s = y_scaler.transform(y_train).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train_s)

# %% [markdown]
# ## 2. Network and training

# %%
class TrafficNet(nn.Module):
    """5 -> 32 -> 16 -> 1 traffic density regressor."""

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


model = TrafficNet()
print(model)

# %%
EPOCHS = 200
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
    if epoch % 40 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train MSE (standardised) {history[-1]:.5f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(history, color="#1f77b4")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("TrafficNet training loss")
fig.tight_layout()
fig.savefig("../reports/p10_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 3–4. Predicted vs real traffic

# %%
model.eval()
with torch.no_grad():
    y_pred = y_scaler.inverse_transform(model(torch.tensor(X_test_s)).numpy()).ravel()

y_obs = y_test.ravel()

print(f"MAE : {mean_absolute_error(y_obs, y_pred):.2f} veh/km/lane")
print(f"RMSE: {mean_squared_error(y_obs, y_pred) ** 0.5:.2f} veh/km/lane")
print(f"R^2 : {r2_score(y_obs, y_pred):.4f}")

fig, ax = plt.subplots(figsize=(5.6, 5))
ax.scatter(y_obs, y_pred, s=10, alpha=0.35, color="#1f77b4", edgecolor="none")
lim = [0, 130]
ax.plot(lim, lim, "k--", lw=1, label="perfect prediction")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("actual density, veh/km/lane")
ax.set_ylabel("predicted density, veh/km/lane")
ax.set_title(f"Predicted vs real (RMSE = {mean_squared_error(y_obs, y_pred) ** 0.5:.2f})")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p10_pred_vs_actual.png", dpi=120)
plt.show()

# %%
order = np.argsort(X_test[:, 0])
fig, ax = plt.subplots(figsize=(11, 4))
ax.scatter(X_test[order, 0], y_obs[order], s=8, alpha=0.25, color="grey", label="actual (test)")
ax.scatter(X_test[order, 0], y_pred[order], s=8, alpha=0.45, color="#1f77b4", label="predicted")
ax.set_xlabel("time of day, hours")
ax.set_ylabel("density, veh/km/lane")
ax.set_title("Predictions ordered by time of day")
ax.legend(markerscale=2)
fig.tight_layout()
fig.savefig("../reports/p10_by_hour.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Where the model is wrong — measuring the limitations
#
# The most useful diagnostic for a regressor trained with MSE is **error versus target level**. If the model
# systematically underestimates the most congested hours, that is not noise: it is MSE doing its job, buying
# accuracy on the many easy hours by sacrificing the few hard ones.

# %%
err = y_pred - y_obs
bins = [0, 20, 40, 60, 80, 100, 130]
labels = ["0-20", "20-40", "40-60", "60-80", "80-100", "100+"]
bucket = pd.cut(y_obs, bins=bins, labels=labels, right=False)

summary = (
    pd.DataFrame({"bucket": bucket, "error": err, "n": 1})
    .groupby("bucket", observed=True)
    .agg(n=("n", "sum"), mean_error=("error", "mean"), mae=("error", lambda s: np.abs(s).mean()))
)
summary.round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))

axes[0].scatter(y_obs, err, s=10, alpha=0.4, color="#1f77b4", edgecolor="none")
axes[0].axhline(0, color="k", ls="--", lw=1)
axes[0].set_xlabel("actual density, veh/km/lane")
axes[0].set_ylabel("error (predicted - actual)")
axes[0].set_title("Error vs actual density")

axes[1].bar(range(len(summary)), summary["mean_error"], color="#ff7f0e", alpha=0.85)
axes[1].set_xticks(range(len(summary)))
axes[1].set_xticklabels(summary.index, rotation=0)
axes[1].axhline(0, color="k", lw=1)
axes[1].set_xlabel("actual density bucket, veh/km/lane")
axes[1].set_ylabel("mean error")
axes[1].set_title("Mean error by density bucket")

fig.tight_layout()
fig.savefig("../reports/p10_error_by_level.png", dpi=120)
plt.show()

# %%
# Weather is an ordinal integer in this dataset; the model treats it as a quantity.
fig, ax = plt.subplots(figsize=(7, 4))
weather_grid = np.linspace(0, 3, 60)
median_rest = np.median(data[features].to_numpy(), axis=0)
for tod, color in [(8.3, "#d62728"), (12.0, "#2ca02c"), (17.8, "#1f77b4"), (2.0, "#7f7f7f")]:
    block = np.tile(median_rest, (len(weather_grid), 1))
    block[:, features.index("time")] = tod
    block[:, features.index("weather")] = weather_grid
    preds = y_scaler.inverse_transform(
        model(torch.tensor(x_scaler.transform(block).astype(np.float32))).detach().numpy()
    ).ravel()
    ax.plot(weather_grid, preds, color=color, lw=1.8, label=f"time = {tod:04.1f} h")
ax.set_xlabel("weather index (0 clear, 1 rain, 2 snow, 3 fog)")
ax.set_ylabel("predicted density, veh/km/lane")
ax.set_title("Weather response at four times of day")
ax.legend(title="time of day")
fig.tight_layout()
fig.savefig("../reports/p10_weather_response.png", dpi=120)
plt.show()

# %% [markdown]
# ## Limitations
#
# **What the metrics do not tell you.** RMSE is about 3.9 veh/km/lane against a generator noise of 3.2, so on
# this dataset the model is essentially at the ceiling. On real data, a score like this would be a warning
# sign, not a result.
#
# 1. **The data is synthetic, so the model learns the generator, not traffic.** Every relationship above was
#    written by hand: two Gaussian peaks, a linear weather term, one interaction. Real density comes from an
#    interacting flow–density–speed system (the fundamental diagram), where the same demand produces very
#    different density depending on whether the road is below or above capacity.
# 2. **No temporal structure.** Each row is treated as independent. There is no lag, no rolling window, no
#    "what happened in the previous 15 minutes". Real traffic is strongly autocorrelated and that is the
#    strongest available predictor — this model cannot use it, and the `time` column only says what time it
#    is, not what state the road is in.
# 3. **`time` is a number, not a cycle.** 23.9 and 0.1 are close in reality and 23.8 units apart to the
#    model; `sin`/`cos` encoding fixes it. Similarly `weather` is an ordinal integer, so the network is
#    forced to assume the step clear→rain equals rain→snow, which is false. One-hot coding is correct.
# 4. **MSE pulls predictions toward the mean, and here you can measure how much.** Mean error runs from
#    +0.6 veh/km in the quietest bucket to about -1.5 veh/km in the busiest ones, and MAE grows from 2.7 to
#    3.9 — a mild but systematic bias, small only because this surface is deterministic and the peaks are well
#    sampled. With a heavier tail (rare gridlock, incidents) the same mechanism would under-predict exactly the
#    hours that matter. A quantile loss (predict P90) or a classifier of "congested / not congested" answers the
#    operational question better than a conditional mean.
# 5. **No spatial context.** A segment is predicted in isolation. Congestion propagates from upstream
#    segments with a delay; a single-row regressor cannot represent that, and a graph or sequence model is
#    the standard answer.
# 6. **Capacity and speed limit are collinear with the road class.** A highway has high capacity *and* a
#    high speed limit, so the model's negative coefficient on speed limit partly encodes "this is a big
#    road", not a causal effect of the sign. Feature importance here would be misleading.
# 7. **No uncertainty.** One number comes out, with no interval. For routing or signal control, the spread
#    matters as much as the point estimate, and a single-output MSE network cannot express "this hour is
#    genuinely unpredictable".
# 8. **Distribution shift.** Roads change: a new lane, a construction site, a school opening. The model has
#    no mechanism to notice, and nothing here monitors it.
#
# ## Conclusion
#
# * The network reproduces the daily profile and the weather effect — but the shape of the residuals says more
#   than R² does: the busiest hours are mildly under-predicted and the quietest mildly over-predicted, the
#   signature of a mean-squared objective.
# * The honest summary of this project is that **the feature set, not the architecture, is the limit**. Adding
#   lags, cyclic time encoding, one-hot weather and upstream-segment density would improve the model far
#   more than any change to the hidden layers.
# * A traffic model in production is used for decisions with asymmetric costs (a missed jam is worse than a
#   false alarm), so the metric should match that asymmetry — quantile loss, or a classifier with a tuned
#   threshold, not plain MSE.
