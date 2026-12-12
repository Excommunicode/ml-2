# %% [markdown]
# # Project 3 — Mechanical Failure Prediction
#
# **Goal:** flag a machine that is about to fail, from five sensor channels.
#
# | Step | Where |
# |---|---|
# | 1. Synthetic industrial dataset | Generation cell |
# | 2. Net 5 -> 20 -> 10 -> 1 | `FailureNet` |
# | 3. `ReLU` activation | `forward()` |
# | 4. Training pipeline | Training cell |
# | 5. Loss tracked per epoch | `history` |
# | 6. Training curve | Loss plot |
# | 7. Test on unseen data | Evaluation cell |
# | 8. Precision / recall | Metrics + PR curve |

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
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
# ## 1. Synthetic industrial dataset
#
# Machine failures are **rare events** — a realistic dataset has a few percent positives, not a 50/50
# split. The generator reproduces that: risk grows with vibration and load (and especially with the two
# together), so only a small tail of the operating envelope fails. This imbalance is the whole
# difficulty of the task, and it is why accuracy alone will not be used to evaluate the model.

# %%
N = 5000
rng = np.random.default_rng(SEED)

sensors = pd.DataFrame(
    {
        "vibration": rng.gamma(shape=2.0, scale=1.2, size=N),          # mm/s RMS, right-skewed
        "temperature": rng.normal(72, 12, N),                         # °C
        "pressure": rng.normal(1.2, 0.12, N),                         # bar
        "rotation_speed": rng.normal(2200, 400, N),                   # rpm
        "load": rng.uniform(10, 100, N),                              # % of rated load
    }
).clip(lower=0.0)

Z = (sensors - sensors.mean()) / sensors.std(ddof=0)
risk_logit = (
    -3.2
    + 1.40 * Z["vibration"]
    + 0.90 * Z["temperature"]
    + 0.35 * Z["pressure"]
    + 0.50 * Z["rotation_speed"]
    + 1.00 * Z["load"]
    + 0.80 * Z["vibration"] * Z["load"]   # high vibration under high load is the worst case
)
p_fail = 1.0 / (1.0 + np.exp(-risk_logit))
sensors["failure"] = rng.binomial(1, p_fail.values)

features = ["vibration", "temperature", "pressure", "rotation_speed", "load"]

print(f"samples: {len(sensors)} | failures: {int(sensors['failure'].sum())} "
      f"({sensors['failure'].mean():.2%})")
sensors.describe().T.round(3)

# %%
# Failures should look different in the sensors — if they did not, no model could work.
sensors.groupby("failure")[features].mean().T.round(3)

# %% [markdown]
# ## 2. Preprocessing
#
# The split is **stratified**: with a rare class, an unlucky random split can leave the test set with
# almost no positive examples, and every metric becomes noise.

# %%
X = sensors[features].to_numpy(dtype=np.float32)
y = sensors["failure"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train).astype(np.float32)
X_test_s = scaler.transform(X_test).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test_s)
y_test_t = torch.tensor(y_test)

print(f"train: {X_train_s.shape} ({y_train.mean():.2%} failures)")
print(f"test : {X_test_s.shape} ({y_test.mean():.2%} failures)")

# %% [markdown]
# ## 2–3. Model
#
# Two hidden layers of 20 and 10 units, ReLU, sigmoid output for `BCELoss`.

# %%
class FailureNet(nn.Module):
    """5 -> 20 -> 10 -> 1 failure classifier."""

    def __init__(self, n_features: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, 20)
        self.fc2 = nn.Linear(20, 10)
        self.out = nn.Linear(10, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.sigmoid(self.out(x))


model = FailureNet().to(device)
print(model)

# %% [markdown]
# ## 4–6. Training pipeline with a tracked loss curve
#
# Two losses are recorded per epoch: the training loss and the loss on the held-out test set. Watching
# both is how you tell a model that is still learning from one that has started to memorise.

# %%
EPOCHS = 120
BATCH_SIZE = 64

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True
)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

train_losses, test_losses = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(xb)
    train_losses.append(running / len(X_train_t))

    model.eval()
    with torch.no_grad():
        test_losses.append(criterion(model(X_test_t), y_test_t).item())

    if epoch % 20 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train {train_losses[-1]:.4f} | test {test_losses[-1]:.4f}")

# %%
fig, ax = plt.subplots()
ax.plot(train_losses, label="train", color="#1f77b4")
ax.plot(test_losses, label="test", color="#d62728")
ax.set_xlabel("epoch")
ax.set_ylabel("BCE loss")
ax.set_title("Training curve — MechanicalFailureNet")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p03_training_curve.png", dpi=120)
plt.show()

# %% [markdown]
# ## 7–8. Evaluation on unseen data
#
# With ~13% positives, a model that predicts "no failure" for everything already scores 87% accuracy —
# and is worthless. Precision and recall are the metrics that expose that.

# %%
model.eval()
with torch.no_grad():
    probs = model(X_test_t).numpy().ravel()

y_true = y_test.ravel().astype(int)


def report_at(threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "flagged": int(pred.sum()),
        "missed": int(((y_true == 1) & (pred == 0)).sum()),
    }


baseline_acc = (y_true == 0).mean()
print(f"'always no failure' accuracy : {baseline_acc:.3f}  <-- the trap")
print(f"AUC-PR (average precision)   : {average_precision_score(y_true, probs):.4f}")

pd.DataFrame([report_at(0.5)]).round(3)

# %%
# Choose the threshold from the PR curve instead of assuming 0.5.
prec, rec, thr = precision_recall_curve(y_true, probs)
f1_curve = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
best_idx = int(np.argmax(f1_curve))
best_thr = float(thr[best_idx])
print(f"best F1 threshold: {best_thr:.3f} (F1 = {f1_curve[best_idx]:.3f})")

pd.DataFrame([report_at(0.5), report_at(best_thr)]).round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

axes[0].plot(rec, prec, color="#1f77b4", lw=1.6)
axes[0].scatter([rec[best_idx]], [prec[best_idx]], color="#d62728", zorder=3,
                label=f"best F1 @ {best_thr:.2f}")
axes[0].set_xlabel("recall")
axes[0].set_ylabel("precision")
axes[0].set_title(f"Precision-recall curve (AP = {average_precision_score(y_true, probs):.3f})")
axes[0].legend(loc="upper right")

axes[1].plot(thr, prec[:-1], label="precision")
axes[1].plot(thr, rec[:-1], label="recall")
axes[1].plot(thr, f1_curve, label="F1")
axes[1].axvline(best_thr, color="k", ls=":", lw=1)
axes[1].set_xlabel("decision threshold")
axes[1].set_title("Metrics vs threshold")
axes[1].legend()

cmat = confusion_matrix(y_true, (probs >= best_thr).astype(int))
ConfusionMatrixDisplay(cmat, display_labels=["healthy", "failure"]).plot(
    ax=axes[2], cmap="Reds", colorbar=False, values_format="d"
)
axes[2].set_title(f"Confusion matrix @ {best_thr:.2f}")

fig.tight_layout()
fig.savefig("../reports/p03_precision_recall.png", dpi=120)
plt.show()

# %%
fig, ax = plt.subplots()
ax.hist(probs[y_true == 0], bins=40, alpha=0.7, label="healthy", color="#2ca02c", log=True)
ax.hist(probs[y_true == 1], bins=40, alpha=0.7, label="failure", color="#d62728", log=True)
ax.axvline(best_thr, color="k", ls="--", lw=1.2, label=f"threshold {best_thr:.2f}")
ax.set_xlabel("predicted failure probability")
ax.set_ylabel("machines (log scale)")
ax.set_title("Score distribution: the rare class sits on the right")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p03_score_distribution.png", dpi=120)
plt.show()

# %% [markdown]
# ## New machines — deployment view
#
# A maintenance team does not want a probability, it wants a work order. The table below is what the
# model would hand to the operator: a risk score and an action.

# %%
new_machines = pd.DataFrame(
    [
        [3.1, 70.0, 1.20, 2200, 45.0],   # normal operation
        [5.8, 84.0, 1.25, 2500, 78.0],   # loaded and warm
        [9.4, 96.0, 1.35, 2900, 92.0],   # at the edge of the envelope
        [1.8, 62.0, 1.10, 1800, 25.0],   # light duty
        [7.5, 74.0, 1.18, 2350, 55.0],   # high vibration, moderate load
    ],
    columns=features,
    index=[f"M{i}" for i in range(1, 6)],
)

X_new = scaler.transform(new_machines.to_numpy(dtype=np.float32)).astype(np.float32)
model.eval()
with torch.no_grad():
    p_new = model(torch.tensor(X_new)).numpy().ravel()

actions = np.where(p_new >= 0.60, "STOP — inspect now",
                   np.where(p_new >= 0.20, "schedule inspection", "run normally"))

out = new_machines.copy()
out["P(failure)"] = p_new.round(3)
out["action"] = actions
out

# %% [markdown]
# ## Conclusion
#
# * Accuracy is the wrong headline number here: 88.5% is the score of a model that never predicts a
#   failure. Precision and recall (plus the PR curve) are the honest measures.
# * The default 0.5 threshold misses a large share of real failures. Moving the threshold to the
#   best-F1 point trades precision for much better recall — and in predictive maintenance a missed
#   failure costs far more than an unnecessary inspection, so a lower threshold than best-F1 is often
#   the right call. That is a cost decision, not a modelling one.
# * `BCELoss` on imbalanced data drifts towards the majority class. The standard remedies are
#   `pos_weight` in `BCEWithLogitsLoss`, weighted sampling, or resampling — all of which change the
#   probability calibration, so the threshold has to be re-tuned afterwards.
# * The generator has the answer baked in (vibration × load interaction); the model recovers it, which
#   validates the pipeline but says nothing about a real machine. Real sensor data has drift, missing
#   windows, and failure modes that never appeared during training.
