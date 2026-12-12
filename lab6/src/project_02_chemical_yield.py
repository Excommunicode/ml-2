# %% [markdown]
# # Project 2 — Chemical Reaction Yield Prediction
#
# **Goal:** predict the yield (%) of a reaction from five experimental conditions.
#
# | Step | Where |
# |---|---|
# | 1. Dataset of chemical experiments | Generation cell |
# | 2. Normalise numerical variables | Preprocessing cell |
# | 3. Net 5 -> 32 -> 16 -> 1 | `YieldNet` |
# | 4. `tanh` activation | `forward()` |
# | 5. `MSELoss` | Training cell |
# | 6. Train | Training cell |
# | 7. Predicted vs actual yield | Evaluation cell |
# | 8. Learning-rate comparison | Hyperparameter cell |
# | 9. Feature importance | Permutation-importance cell |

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
# The response surface is deliberately **non-linear and non-monotonic**: yield peaks around 62 °C,
# improves with pressure, catalyst and time in a saturating way, and falls off with pH away from ~6.8.
# There is also one interaction term (temperature × catalyst × time), which is exactly the kind of
# structure a linear model cannot capture and an MLP can.

# %%
N = 900
rng = np.random.default_rng(SEED)

temperature = rng.uniform(20, 90, N)          # °C
pressure = rng.uniform(1, 10, N)              # bar
catalyst = rng.uniform(0.05, 2.0, N)          # mol %
reaction_time = rng.uniform(10, 180, N)       # min
ph = rng.uniform(3, 11, N)                    # pH

f_temp = np.exp(-((temperature - 62) ** 2) / (2 * 14 ** 2))     # optimum near 62 °C
f_press = pressure / (pressure + 3.0)                           # saturating
f_cat = 1 - np.exp(-2.2 * catalyst)                             # saturating
f_time = 1 - np.exp(-reaction_time / 45.0)                      # saturating
f_ph = np.exp(-((ph - 6.8) ** 2) / (2 * 1.6 ** 2))              # optimum near pH 6.8

yield_pct = (
    5.0
    + 85.0 * (0.45 * f_temp + 0.15 * f_press + 0.15 * f_cat + 0.10 * f_time + 0.15 * f_ph)
    + 8.0 * f_temp * f_cat * f_time        # three-way interaction
    + rng.normal(0, 2.0, N)                # measurement noise
)
yield_pct = np.clip(yield_pct, 0, 100)

data = pd.DataFrame(
    {
        "temperature": temperature,
        "pressure": pressure,
        "catalyst_concentration": catalyst,
        "reaction_time": reaction_time,
        "ph_level": ph,
        "yield_pct": yield_pct,
    }
)
features = ["temperature", "pressure", "catalyst_concentration", "reaction_time", "ph_level"]

print(f"experiments: {len(data)} | yield range: {yield_pct.min():.1f} – {yield_pct.max():.1f} %")
data.head()

# %%
data.describe().T.round(3)

# %% [markdown]
# ## 2. Preprocessing
#
# Both **X and y** are standardised. Standardising the target is not strictly required, but it puts the
# MSE on a comparable scale for every learning rate we will try later, so the loss curves are readable.

# %%
X = data[features].to_numpy(dtype=np.float32)
y = data["yield_pct"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)

X_train_s = x_scaler.transform(X_train).astype(np.float32)
X_test_s = x_scaler.transform(X_test).astype(np.float32)
y_train_s = y_scaler.transform(y_train).astype(np.float32)
y_test_s = y_scaler.transform(y_test).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train_s)
X_test_t = torch.tensor(X_test_s)
y_test_t = torch.tensor(y_test_s)

print("train:", X_train_s.shape, "test:", X_test_s.shape)

# %% [markdown]
# ## 3–4. Model with `tanh`
#
# `tanh` is centred on zero and bounded in [-1, 1], which suits smooth response surfaces like this one
# better than ReLU: the output here is a *continuous* value, and a smooth activation gives a smooth
# prediction surface. The output layer stays linear — it must be able to produce values outside [-1, 1].

# %%
class YieldNet(nn.Module):
    """5 -> 32 -> 16 -> 1 regression network."""

    def __init__(self, n_features: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, 32)
        self.fc2 = nn.Linear(32, 16)
        self.out = nn.Linear(16, 1)
        self.act = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.out(x)


model = YieldNet()
print(model)

# %% [markdown]
# ## 5–6. Train with MSE and Adam

# %%
criterion = nn.MSELoss()


def train_model(lr: float, epochs: int = 400, seed: int = SEED):
    """Train a fresh YieldNet for a given learning rate and return it with its loss history."""
    torch.manual_seed(seed)
    net = YieldNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    history = []
    for _ in range(epochs):
        net.train()
        optimizer.zero_grad()
        loss = criterion(net(X_train_t), y_train_t)
        loss.backward()
        optimizer.step()
        history.append(loss.item())

    return net, history


model, history = train_model(lr=1e-2)

print("first losses:", [round(h, 4) for h in history[:5]])
print("last losses: ", [round(h, 5) for h in history[-5:]])

# %%
fig, ax = plt.subplots()
ax.plot(history, color="#1f77b4")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (standardised target)")
ax.set_title("Training loss, Adam with lr = 0.01")
fig.tight_layout()
fig.savefig("../reports/p02_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 7. Predicted vs actual yield
#
# The model trains on standardised yields, so predictions are transformed back to % before any metric
# is computed. Reporting RMSE on the scaled target would be unreadable.

# %%
def predict_pct(net, X_scaled) -> np.ndarray:
    """Predict yields in % for standardised features."""
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    return y_scaler.inverse_transform(out).ravel()


y_hat = predict_pct(model, X_test_s)
y_obs = y_test.ravel()

rmse = mean_squared_error(y_obs, y_hat) ** 0.5
mae = mean_absolute_error(y_obs, y_hat)
r2 = r2_score(y_obs, y_hat)

print(f"RMSE: {rmse:.2f} percentage points")
print(f"MAE : {mae:.2f} percentage points")
print(f"R^2 : {r2:.4f}")

fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.scatter(y_obs, y_hat, s=18, alpha=0.6, edgecolor="none", color="#1f77b4")
lim = [0, 100]
ax.plot(lim, lim, "k--", lw=1, label="perfect prediction")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("actual yield, %")
ax.set_ylabel("predicted yield, %")
ax.set_title(f"Predicted vs actual (RMSE = {rmse:.2f} pp, $R^2$ = {r2:.3f})")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p02_pred_vs_actual.png", dpi=120)
plt.show()

# %%
residuals = y_obs - y_hat
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].scatter(y_hat, residuals, s=16, alpha=0.6, color="#2ca02c")
axes[0].axhline(0, color="k", ls="--", lw=1)
axes[0].set_xlabel("predicted yield, %")
axes[0].set_ylabel("residual (actual - predicted)")
axes[0].set_title("Residuals vs prediction")
axes[1].hist(residuals, bins=30, color="#2ca02c", alpha=0.8)
axes[1].set_xlabel("residual, pp")
axes[1].set_ylabel("count")
axes[1].set_title("Residual distribution")
fig.tight_layout()
fig.savefig("../reports/p02_residuals.png", dpi=120)
plt.show()

# %% [markdown]
# ## 8. Hyperparameter experiment — learning rate
#
# Four learning rates are trained from the same initialisation seed. Two failure modes are visible in
# the curves: a learning rate that is too small is still far from converged after 400 epochs, and one
# that is too large either oscillates or diverges.

# %%
learning_rates = [1e-4, 1e-3, 1e-2, 1e-1]
runs = {}

for lr in learning_rates:
    net, hist = train_model(lr=lr)
    pred = predict_pct(net, X_test_s)
    runs[lr] = {
        "history": hist,
        "test_rmse": mean_squared_error(y_obs, pred) ** 0.5,
        "test_mae": mean_absolute_error(y_obs, pred),
        "final_train_loss": hist[-1],
    }
    print(f"lr = {lr:>6}: final train MSE {hist[-1]:.4f} | test RMSE {runs[lr]['test_rmse']:6.2f} pp")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for lr, res in runs.items():
    axes[0].plot(res["history"], label=f"lr = {lr:g}", lw=1.4)
axes[0].set_yscale("log")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("MSE (standardised target)")
axes[0].set_title("Training loss per learning rate")
axes[0].legend()

axes[1].bar(
    [f"{lr:g}" for lr in learning_rates],
    [runs[lr]["test_rmse"] for lr in learning_rates],
    color=["#9ecae1", "#6baed6", "#2171b5", "#08306b"],
)
axes[1].set_xlabel("learning rate")
axes[1].set_ylabel("test RMSE, pp")
axes[1].set_title("Test error after 400 epochs")
for i, lr in enumerate(learning_rates):
    axes[1].text(i, runs[lr]["test_rmse"], f"{runs[lr]['test_rmse']:.2f}", ha="center", va="bottom")

fig.tight_layout()
fig.savefig("../reports/p02_learning_rate.png", dpi=120)
plt.show()

# %% [markdown]
# ## 9. Feature importance
#
# Permutation importance is model-agnostic and cheap: shuffle one column of the test set, keep everything
# else, and measure how much the error grows. If the error does not move, the model does not use that
# column. The shuffle is repeated 20 times to obtain error bars, because a single shuffle is noisy.

# %%
def permutation_importance(net, X_scaled, y_true_pct, feature_names, n_repeats=20, seed=SEED):
    rng_local = np.random.default_rng(seed)
    baseline = mean_squared_error(y_true_pct, predict_pct(net, X_scaled)) ** 0.5
    rows = []
    for j, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_scaled.copy()
            X_perm[:, j] = rng_local.permutation(X_perm[:, j])
            deltas.append(mean_squared_error(y_true_pct, predict_pct(net, X_perm)) ** 0.5 - baseline)
        rows.append({"feature": name, "rmse_increase": float(np.mean(deltas)), "std": float(np.std(deltas))})
    return pd.DataFrame(rows).sort_values("rmse_increase", ascending=False), baseline


imp, baseline = permutation_importance(model, X_test_s, y_obs, features)
print(f"baseline test RMSE: {baseline:.2f} pp")
imp.round(3)

# %%
fig, ax = plt.subplots()
order = imp.iloc[::-1]
ax.barh(order["feature"], order["rmse_increase"], xerr=order["std"],
        color="#2171b5", alpha=0.85, capsize=3)
ax.set_xlabel("increase in test RMSE when the feature is shuffled, pp")
ax.set_title("Permutation feature importance")
fig.tight_layout()
fig.savefig("../reports/p02_importance.png", dpi=120)
plt.show()

# %% [markdown]
# ## Conclusion
#
# * RMSE of roughly 2 pp is essentially the noise floor of the generator (σ = 2 pp), so the network has
#   learned the response surface and not the noise.
# * Learning rate matters more than architecture here: at 1e-4 the model is still far from converged after
#   400 epochs, while 1e-1 ends with a *lower* training loss than 1e-2 but a *worse* test error — the classic
#   signature of a step size that overshoots into a noisier solution. 1e-2 is the sweet spot, which is the
#   usual starting point for Adam.
# * Permutation importance ranks **temperature** first, followed by pH and catalyst — the same ordering as
#   the coefficients of the generator, which is a useful sanity check that the explanation reflects the
#   real drivers rather than an artefact of the training.
# * Permutation importance is measured *with the other features present*: a feature can rank low because
#   another one carries the same information (pressure and catalyst partly overlap in their saturating
#   effect). It is not a statement about physical causality.
# * Extrapolation is the real limitation: outside the sampled ranges the surface is unconstrained, and an
#   MLP will happily return a confident, wrong yield for a condition it has never seen.
