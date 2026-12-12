# %% [markdown]
# # Project 1 — Student Performance Prediction
#
# **Goal:** predict whether a student will pass a course from academic and behavioural indicators.
#
# | Step | Where |
# |---|---|
# | 1. Dataset with 5 indicators | Generation cell |
# | 2. Normalisation + train/test split | Preprocessing cell |
# | 3. Net: 5 -> 16 -> 8 -> 1 (sigmoid) | `StudentNet` |
# | 4. Custom `nn.Module` | `class StudentNet(nn.Module)` |
# | 5. `nn.Linear` + `ReLU` + `Sigmoid` | `forward()` |
# | 6. Initial experiment | `BCELoss` + `Adam` |
# | 7. Training loop | `zero_grad` / `backward` / `step` |
# | 8. Evaluation | accuracy, confusion matrix |
# | 9. New students | Demo cell |

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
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
print("torch", torch.__version__, "| device:", device)

# %% [markdown]
# ## 1. Dataset
#
# The dataset is simulated because a real student record set is personal data. The generative model is
# transparent: a latent *readiness* score is a weighted sum of the five indicators, pushed through a
# logistic function to obtain a pass probability, and the label is drawn from a Bernoulli distribution.
# The noise is therefore realistic — two students with identical numbers can still end up with
# different outcomes.

# %%
N = 1200
rng = np.random.default_rng(SEED)

data = pd.DataFrame(
    {
        "study_hours": rng.uniform(0, 12, N),              # hours per week
        "attendance_rate": rng.uniform(40, 100, N),         # % of classes attended
        "assignment_completion_rate": rng.uniform(30, 100, N),  # % of assignments submitted
        "previous_gpa": np.clip(rng.normal(3.0, 0.45, N), 1.0, 4.0),
        "online_activity_level": rng.uniform(0, 10, N),     # LMS engagement score
    }
)

features = list(data.columns)

# Standardised indicators -> latent readiness score -> pass probability.
# The weights are scaled so that the signal is strong but not deterministic: the *best possible*
# classifier, one that knows the true probabilities, still caps out near 86% accuracy.
Z = (data[features] - data[features].mean()) / data[features].std(ddof=0)
z = (
    0.00
    + 1.62 * Z["study_hours"]
    + 1.26 * Z["attendance_rate"]
    + 1.08 * Z["assignment_completion_rate"]
    + 1.98 * Z["previous_gpa"]
    + 0.54 * Z["online_activity_level"]
)
p_pass = 1.0 / (1.0 + np.exp(-z))
data["passed"] = rng.binomial(1, p_pass.values)

print(f"pass rate: {data['passed'].mean():.3f}  (1 = passed, 0 = failed)")
data.head()

# %%
data.describe().T.round(3)

# %% [markdown]
# ## 2. Preprocessing
#
# Two rules matter here and are easy to get wrong:
#
# * **Split first, scale second.** The scaler is fitted on the training data only. Fitting on the whole
#   dataset leaks the test set's mean and standard deviation into training.
# * **Stratify the split** so the pass/fail ratio is the same in both parts.

# %%
X = data[features].to_numpy(dtype=np.float32)
y = data["passed"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

print("train:", X_train.shape, " test:", X_test.shape)
print("train pass rate:", y_train.mean().round(3), "| test pass rate:", y_test.mean().round(3))

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

# %% [markdown]
# ## 3–5. Model
#
# `BCELoss` expects **probabilities in [0, 1]**, so the sigmoid belongs inside the model — not
# `BCEWithLogitsLoss`, which expects raw logits. Mixing the two is a classic silent bug.

# %%
class StudentNet(nn.Module):
    """5 -> 16 -> 8 -> 1 binary classifier."""

    def __init__(self, n_features: int = 5, h1: int = 16, h2: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.sigmoid(self.out(x))


model = StudentNet().to(device)
print(model)
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

# %% [markdown]
# ## 6–7. Loss, optimiser, training loop

# %%
EPOCHS = 200
BATCH_SIZE = 32

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True
)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()          # 1. clear old gradients
        probs = model(xb)              # 2. forward
        loss = criterion(probs, yb)    # 3. loss
        loss.backward()                # 4. gradients
        optimizer.step()               # 5. update weights

        running += loss.item() * len(xb)

    epoch_loss = running / len(X_train_t)
    history.append(epoch_loss)

    if epoch % 20 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | BCE loss {epoch_loss:.4f}")

# %%
fig, ax = plt.subplots()
ax.plot(range(1, EPOCHS + 1), history, color="#1f77b4")
ax.set_xlabel("epoch")
ax.set_ylabel("BCE loss")
ax.set_title("Training loss (StudentNet)")
fig.tight_layout()
fig.savefig("../reports/p01_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 8. Evaluation

# %%
model.eval()
with torch.no_grad():
    probs = model(X_test_t).numpy().ravel()

y_pred = (probs >= 0.5).astype(int)
y_true = y_test.ravel().astype(int)

print(f"test accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"mean predicted probability: {probs.mean():.3f} | true pass rate: {y_true.mean():.3f}")

cm = confusion_matrix(y_true, y_pred)
print("\nconfusion matrix (rows = actual, cols = predicted):")
print(cm)

fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(cm, display_labels=["fail", "pass"]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d"
)
ax.set_title("Confusion matrix — test set")
fig.tight_layout()
fig.savefig("../reports/p01_confusion.png", dpi=120)
plt.show()

print(classification_report(y_true, y_pred, target_names=["fail", "pass"], digits=3))

# %%
fig, ax = plt.subplots()
ax.hist(probs[y_true == 0], bins=25, alpha=0.65, label="actually failed", color="#d62728")
ax.hist(probs[y_true == 1], bins=25, alpha=0.65, label="actually passed", color="#2ca02c")
ax.set_xlabel("predicted probability of passing")
ax.set_ylabel("students")
ax.set_title("Separation of the two classes")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p01_probabilities.png", dpi=120)
plt.show()

# %% [markdown]
# ## 9. Predictions for new students
#
# New data goes through **exactly** the same preprocessing as training — the scaler fitted above is
# reused. A fresh `StandardScaler` here would silently destroy the model's inputs.

# %%
new_students = pd.DataFrame(
    [
        [8.0, 95.0, 92.0, 3.80, 7.5],   # strong student
        [5.0, 80.0, 70.0, 3.10, 5.0],   # average
        [2.0, 62.0, 48.0, 2.40, 2.0],   # at risk
        [1.0, 45.0, 35.0, 1.90, 0.5],   # very weak
        [9.5, 55.0, 88.0, 2.70, 8.0],   # studies a lot, rarely attends
    ],
    columns=features,
    index=["S1", "S2", "S3", "S4", "S5"],
)

X_new = scaler.transform(new_students.to_numpy(dtype=np.float32)).astype(np.float32)

model.eval()
with torch.no_grad():
    p_new = model(torch.tensor(X_new)).numpy().ravel()

result = new_students.copy()
result["P(pass)"] = p_new.round(3)
result["prediction"] = np.where(p_new >= 0.5, "PASS", "FAIL")
result

# %% [markdown]
# ## Conclusion
#
# * Test accuracy is about 0.83, and the interesting number is the one it is measured against. The labels
#   were drawn from the generator's own probabilities, so even a classifier that knows those probabilities
#   exactly cannot exceed roughly 0.85 accuracy — the remaining error is irreducible noise, not model error.
#   The net is within a couple of points of that ceiling.
# * The model is slightly under-confident: its mean predicted pass probability (0.43) sits below the true
#   pass rate (0.49). `BCELoss` does not guarantee calibration, so a probability this model outputs should be
#   read as a ranking signal unless it is calibrated afterwards.
# * `previous_gpa` and `study_hours` carry most of the signal by construction.
# * A single 0.5 threshold is a business decision, not a fact: for an early-warning system you would
#   lower it (catch more at-risk students, accept more false alarms), and the probability histogram above
#   shows how much room that choice has.
# * With only 5 inputs and no interaction in the generator, a plain **logistic regression is the correctly
#   specified model** and would match this net, possibly beating it slightly. That is the honest reading of a
#   0.83 against a 0.85 ceiling: the MLP is not extracting anything the linear-in-logit form could not. Its
#   advantage appears only once features interact — for example if low attendance hurt strong students more
#   than weak ones, which is a term a logistic model cannot represent without being told about it.
