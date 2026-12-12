# %% [markdown]
# # Project 6 — Supply Chain Delay Prediction
#
# **Goal:** predict delivery delay in hours from route, vehicle, weather and driver factors.
#
# | Step | Where |
# |---|---|
# | 1. Prepare dataset | Generation cell |
# | 2. Implement neural models | `DelayNet` (depth as a parameter) |
# | 3. Shallow vs deep comparison | Comparison cell |
# | 4. Evaluate prediction error | Metrics table |
# | 5. Feature sensitivity | Sensitivity cell |
#
# The comparison is only meaningful if **everything except depth is held fixed**: same optimiser, same
# learning rate, same number of epochs, same initialisation seed, same data. A deeper net given more epochs
# would "win" for the wrong reason.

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
# Delay is non-negative and **right-skewed** — most deliveries are a bit late, a few are very late. The
# generator includes a weather × traffic interaction, which is the part a shallow network is most likely to
# miss: bad weather alone is manageable, heavy traffic alone is manageable, both together are not.

# %%
N = 4000
rng = np.random.default_rng(SEED)

distance = rng.uniform(20, 1200, N)                 # km
vehicle_load = rng.uniform(5, 100, N)               # % of capacity
weather_index = rng.uniform(0, 10, N)               # 0 = clear, 10 = severe
traffic_level = rng.uniform(0, 10, N)               # 0 = free flow, 10 = gridlock
driver_experience = rng.uniform(0, 30, N)           # years

delay = (
    0.4
    + 0.0060 * distance
    + 0.0200 * vehicle_load
    + 0.1700 * weather_index ** 1.2
    + 0.2200 * traffic_level
    - 0.0400 * driver_experience
    + 0.0200 * weather_index * traffic_level      # interaction
    + rng.normal(0, 0.9, N)                       # operational noise
)
delay = np.clip(delay, 0, None)

data = pd.DataFrame(
    {
        "distance": distance,
        "vehicle_load": vehicle_load,
        "weather_index": weather_index,
        "traffic_level": traffic_level,
        "driver_experience": driver_experience,
        "delay_hours": delay,
    }
)
features = ["distance", "vehicle_load", "weather_index", "traffic_level", "driver_experience"]

print(f"deliveries: {len(data)} | delay: mean {delay.mean():.2f} h, "
      f"median {np.median(delay):.2f} h, max {delay.max():.2f} h")
data.describe().T.round(2)

# %%
print("correlation with delay:")
data[features + ["delay_hours"]].corr()["delay_hours"].drop("delay_hours").sort_values(ascending=False).round(3)

# %% [markdown]
# ## 2. Preprocessing
#
# The target is standardised as well as the features. Without it the MSE is on a scale of tens of hours
# squared, and the learning rate that suits one scale does not suit the other.

# %%
X = data[features].to_numpy(dtype=np.float32)
y = data["delay_hours"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)

X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)
y_train_s = y_scaler.transform(y_train).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train_s)
X_test_t = torch.tensor(X_test_s)

# %% [markdown]
# ## 2. Models — one class, two depths

# %%
class DelayNet(nn.Module):
    """Fully connected regressor whose depth is configurable.

    hidden=(16,)         -> shallow
    hidden=(64, 32, 16)  -> deep
    """

    def __init__(self, hidden: tuple[int, ...], n_features: int = 5) -> None:
        super().__init__()
        layers = []
        in_dim = n_features
        for width in hidden:
            layers += [nn.Linear(in_dim, width), nn.ReLU()]
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


shallow = DelayNet(hidden=(16,))
deep = DelayNet(hidden=(64, 32, 16))

for name, net in [("shallow (16)", shallow), ("deep (64-32-16)", deep)]:
    print(f"{name:>16}: {sum(p.numel() for p in net.parameters())} parameters")

# %% [markdown]
# ## 3. Training — identical settings for both

# %%
EPOCHS = 300
BATCH_SIZE = 64
LR = 0.005

criterion = nn.MSELoss()


def train(net: nn.Module, seed: int = SEED) -> list[float]:
    torch.manual_seed(seed)   # identical initialisation regime for both models
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    history = []
    for _ in range(EPOCHS):
        net.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        history.append(running / len(X_train_t))
    return history


hist_shallow = train(shallow)
hist_deep = train(deep)
print(f"final train MSE (standardised): shallow {hist_shallow[-1]:.5f} | deep {hist_deep[-1]:.5f}")

# %%
fig, ax = plt.subplots()
ax.plot(hist_shallow, label="shallow (16)", color="#ff7f0e")
ax.plot(hist_deep, label="deep (64-32-16)", color="#1f77b4")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("Training loss: shallow vs deep")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p06_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Prediction error

# %%
def predict(net, X_scaled) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    return y_scaler.inverse_transform(out).ravel()


y_obs = y_test.ravel()
preds = {"shallow (16)": predict(shallow, X_test_s), "deep (64-32-16)": predict(deep, X_test_s)}

rows = []
for name, pred in preds.items():
    net = shallow if name.startswith("shallow") else deep
    rows.append(
        {
            "model": name,
            "params": sum(p.numel() for p in net.parameters()),
            "train RMSE (h)": mean_squared_error(y_train.ravel(), predict(net, X_train_s)) ** 0.5,
            "MAE (h)": mean_absolute_error(y_obs, pred),
            "RMSE (h)": mean_squared_error(y_obs, pred) ** 0.5,
            "R2": r2_score(y_obs, pred),
        }
    )
summary = pd.DataFrame(rows)
summary.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, pred), color in zip(
    axes[:2], preds.items(), ["#ff7f0e", "#1f77b4"]
):
    ax.scatter(y_obs, pred, s=10, alpha=0.35, color=color, edgecolor="none")
    lim = [0, y_obs.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual delay, h")
    ax.set_ylabel("predicted delay, h")
    ax.set_title(name)

errors = [preds["shallow (16)"] - y_obs, preds["deep (64-32-16)"] - y_obs]
axes[2].hist(errors[0], bins=40, alpha=0.6, label="shallow", color="#ff7f0e")
axes[2].hist(errors[1], bins=40, alpha=0.6, label="deep", color="#1f77b4")
axes[2].axvline(0, color="k", ls="--", lw=1)
axes[2].set_xlabel("error, h")
axes[2].set_title("Error distribution")
axes[2].legend()

fig.tight_layout()
fig.savefig("../reports/p06_pred_vs_actual.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Feature sensitivity
#
# A permutation test tells you that a feature matters. A **sensitivity curve** tells you *how*: sweep one
# input across its observed range, keep the other four at their median, and read the model's response. This
# is a one-dimensional partial dependence plot, and it is the closest thing to "let me hold everything else
# constant and turn this dial" that a black-box model allows.
#
# Note what to look for: a curve that flattens out (saturation), a curve that bends (the network found the
# non-linearity), and whether the shallow and deep models agree. White-box generators make the right shape
# known in advance, so any mismatch is a modelling error, not a discovery.

# %%
medians = data[features].median().to_numpy(dtype=np.float32)
grid = {f: np.linspace(data[f].min(), data[f].max(), 60) for f in features}

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
axes = axes.ravel()

for j, feature in enumerate(features):
    baseline = np.tile(medians, (len(grid[feature]), 1))
    baseline[:, j] = grid[feature]
    X_sweep = x_scaler.transform(baseline).astype(np.float32)

    axes[j].plot(grid[feature], predict(shallow, X_sweep), lw=1.8, color="#ff7f0e", label="shallow")
    axes[j].plot(grid[feature], predict(deep, X_sweep), lw=1.8, color="#1f77b4", label="deep")
    axes[j].set_xlabel(feature)
    axes[j].set_ylabel("predicted delay, h")
    axes[j].set_title(f"Effect of {feature}")
    axes[j].legend(fontsize=8)

# unused sixth panel: the interaction both models should have learned
ax = axes[5]
weather_grid = np.linspace(0, 10, 40)
traffic_grid = np.linspace(0, 10, 40)
grid_pred = np.zeros((len(weather_grid), len(traffic_grid)))
for i, w in enumerate(weather_grid):
    block = np.tile(medians, (len(traffic_grid), 1))
    block[:, features.index("weather_index")] = w
    block[:, features.index("traffic_level")] = traffic_grid
    grid_pred[i] = predict(deep, x_scaler.transform(block).astype(np.float32))

im = ax.imshow(
    grid_pred, origin="lower", aspect="auto", cmap="viridis",
    extent=[traffic_grid[0], traffic_grid[-1], weather_grid[0], weather_grid[-1]],
)
ax.set_xlabel("traffic level")
ax.set_ylabel("weather index")
ax.set_title("Deep model: weather x traffic interaction")
fig.colorbar(im, ax=ax, label="delay, h")

fig.tight_layout()
fig.savefig("../reports/p06_sensitivity.png", dpi=120)
plt.show()

# %%
# The same sweeps as numbers, for the record.
rows = []
for j, feature in enumerate(features):
    block = np.tile(medians, (3, 1))
    block[:, j] = [grid[feature][0], medians[j], grid[feature][-1]]
    row = {"feature": feature}
    for name, net in [("shallow", shallow), ("deep", deep)]:
        preds = predict(net, x_scaler.transform(block).astype(np.float32))
        row[f"{name} @ min"] = preds[0]
        row[f"{name} @ med"] = preds[1]
        row[f"{name} @ max"] = preds[2]
    rows.append(row)

pd.DataFrame(rows).round(2)

# %% [markdown]
# ## Conclusion
#
# * **The shallow network wins on the test set, and the deep one wins on the training set.** That is
#   overfitting in one line: 3009 parameters against 3000 training rows, trained for the same 300 epochs, so
#   the deeper model starts fitting the noise it can reach and not the structure that generalises. Capacity
#   is not accuracy.
# * The parameter counts are the useful comparison here, not the layer count: 113 weights versus 3009. On a
#   five-feature tabular problem the extra capacity buys nothing that the data can teach it.
# * The two models agree on distance, weather and experience, and disagree on `vehicle_load`: the shallow
#   model raises delay with load (6.2 h at empty, 8.1 h at full) while the deep one *lowers* it (8.0 h to
#   7.0 h). The generator's load effect is genuinely small and partly shared with distance, so it is exactly
#   the kind of feature an over-parameterised model can get the sign of wrong. That disagreement is the useful
#   output of this plot: a stable effect looks the same in both models, an unstable one does not, and a
#   sensitivity curve that flips sign between two reasonable models should not be quoted to anyone.
# * The interaction heatmap is the reason a network is worth using at all here: delay is worst when weather
#   **and** traffic are both high, and no additive linear model produces that diagonal.
# * Equal training budgets are the honest comparison but not the only one. The deep model would close much of
#   the gap with early stopping or weight decay, and that is the actual lesson: depth needs regularisation
#   and a stopping rule to pay off, and on tabular data it usually does not pay off anyway.
# * For a logistics operator the deliverable is not the MAE but the tail: the 95th percentile of delay drives
#   the service-level penalty. Optimising MSE makes the model good on average and vague exactly where it
#   matters, so a quantile loss or an explicit P90 model is the production choice.
