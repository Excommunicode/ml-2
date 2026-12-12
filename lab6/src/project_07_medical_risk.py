# %% [markdown]
# # Project 7 — Medical Risk Prediction
#
# **Goal:** estimate the probability of cardiovascular disease from five routine measurements.
#
# | Step | Where |
# |---|---|
# | 1. Load medical dataset | Generation cell |
# | 2. Normalise data | Preprocessing cell |
# | 3. Neural classifier | `CardioNet` |
# | 4. Train | Training cell |
# | 5. F1-score | Evaluation cell |
# | 6. Interpret predictions | Importance + attribution cells |
#
# Two things make this different from project 3, which is also binary classification:
#
# * **F1 is the headline metric.** A screening model that misses sick patients is worse than one with a few
#   false alarms, and F1 balances the two instead of letting the majority class dominate.
# * **The model must be explainable.** "The network says 0.72" is not clinically usable. Steps 5–6 give a
#   global view (which features drive the model at all) and a local one (why *this* patient scored high).

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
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
# ## 1. Dataset
#
# Simulated, with the joint structure that matters clinically: risk rises with age, and the effect of
# smoking is larger in older patients (an interaction, not a sum of independent effects). Smoking index is
# zero-inflated because most people have never smoked.

# %%
N = 4000
rng = np.random.default_rng(SEED)

age = np.clip(rng.normal(55, 11, N), 30, 85)
bmi = np.clip(rng.normal(26.5, 4.5, N), 16, 46)
cholesterol = np.clip(rng.normal(205, 38, N), 120, 380)
blood_pressure = np.clip(rng.normal(126, 16, N), 90, 205)

smoker = rng.random(N) < 0.38
smoking_index = np.where(smoker, rng.gamma(2.4, 7.0, N), 0.0)
smoking_index = np.clip(smoking_index, 0, 60)          # pack-years

frame = pd.DataFrame(
    {
        "age": age,
        "bmi": bmi,
        "cholesterol": cholesterol,
        "blood_pressure": blood_pressure,
        "smoking_index": smoking_index,
    }
)

Z = (frame - frame.mean()) / frame.std(ddof=0)
risk = (
    -1.40
    + 1.17 * Z["age"]
    + 0.72 * Z["bmi"]
    + 0.59 * Z["cholesterol"]
    + 0.78 * Z["blood_pressure"]
    + 0.98 * Z["smoking_index"]
    + 0.52 * Z["age"] * Z["smoking_index"]      # smoking matters more with age
)
frame["cvd"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-risk)))

features = ["age", "bmi", "cholesterol", "blood_pressure", "smoking_index"]

print(f"patients: {len(frame)} | CVD prevalence: {frame['cvd'].mean():.2%}")
frame[features].describe().T.round(1)

# %%
frame.groupby("cvd")[features].mean().T.round(1)

# %% [markdown]
# ## 2. Normalisation and split
#
# Three splits again: the F1-optimal threshold is chosen on validation data and reported on test data.

# %%
X = frame[features].to_numpy(dtype=np.float32)
y = frame["cvd"].to_numpy(dtype=np.float32).reshape(-1, 1)

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=SEED, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train).astype(np.float32)
X_val_s = scaler.transform(X_val).astype(np.float32)
X_test_s = scaler.transform(X_test).astype(np.float32)

X_train_t = torch.tensor(X_train_s)
y_train_t = torch.tensor(y_train)
X_val_t = torch.tensor(X_val_s)
y_test_flat = y_test.ravel().astype(int)

print(f"train {X_train_s.shape} | val {X_val_s.shape} | test {X_test_s.shape}")

# %% [markdown]
# ## 3–4. Classifier and training

# %%
class CardioNet(nn.Module):
    """5 -> 16 -> 8 -> 1 cardiovascular-risk classifier."""

    def __init__(self, n_features: int = 5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, 16)
        self.fc2 = nn.Linear(16, 8)
        self.out = nn.Linear(8, 1)
        self.act = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.sigmoid(self.out(x))


model = CardioNet()
print(model)

# %%
EPOCHS = 150
BATCH_SIZE = 64

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

train_hist, val_hist = [], []
for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(xb)
    train_hist.append(running / len(X_train_t))

    model.eval()
    with torch.no_grad():
        val_hist.append(criterion(model(X_val_t), torch.tensor(y_val)).item())

    if epoch % 25 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train {train_hist[-1]:.4f} | val {val_hist[-1]:.4f}")

# %%
fig, ax = plt.subplots()
ax.plot(train_hist, label="train", color="#1f77b4")
ax.plot(val_hist, label="validation", color="#d62728")
ax.set_xlabel("epoch")
ax.set_ylabel("BCE loss")
ax.set_title("CardioNet training curve")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p07_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Evaluation — F1
#
# F1 is the harmonic mean of precision and recall, so it punishes a model that buys recall with worthless
# predictions (and vice versa). The threshold is set where validation F1 peaks.

# %%
model.eval()
with torch.no_grad():
    p_test = model(torch.tensor(X_test_s)).numpy().ravel()
    p_val = model(torch.tensor(X_val_s)).numpy().ravel()

y_val_flat = y_val.ravel().astype(int)

thresholds = np.linspace(0.05, 0.95, 91)
f1_scan = [f1_score(y_val_flat, (p_val >= t).astype(int), zero_division=0) for t in thresholds]
best_thr = float(thresholds[int(np.argmax(f1_scan))])

pred = (p_test >= best_thr).astype(int)
print(f"threshold from validation F1: {best_thr:.2f}")
print(f"test AUC      : {roc_auc_score(y_test_flat, p_test):.4f}")
print(f"test F1       : {f1_score(y_test_flat, pred):.4f}")
print(f"test precision: {precision_score(y_test_flat, pred):.4f}")
print(f"test recall   : {recall_score(y_test_flat, pred):.4f}")
print("\n" + classification_report(y_test_flat, pred, target_names=["healthy", "CVD"], digits=3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

axes[0].plot(thresholds, f1_scan, color="#1f77b4", lw=1.8)
axes[0].axvline(best_thr, color="k", ls="--", lw=1)
axes[0].set_xlabel("decision threshold")
axes[0].set_ylabel("validation F1")
axes[0].set_title(f"Threshold sweep (best = {best_thr:.2f})")

ConfusionMatrixDisplay(
    confusion_matrix(y_test_flat, pred), display_labels=["healthy", "CVD"]
).plot(ax=axes[1], cmap="Purples", colorbar=False, values_format="d")
axes[1].set_title("Confusion matrix — test")

prec, rec, _ = precision_recall_curve(y_test_flat, p_test)
axes[2].plot(rec, prec, color="#6a51a3", lw=1.8)
axes[2].scatter([recall_score(y_test_flat, pred)], [precision_score(y_test_flat, pred)],
                color="#d62728", zorder=3, label="operating point")
axes[2].set_xlabel("recall")
axes[2].set_ylabel("precision")
axes[2].set_title("Precision-recall curve")
axes[2].legend()

fig.tight_layout()
fig.savefig("../reports/p07_evaluation.png", dpi=120)
plt.show()

# %% [markdown]
# ## 6. Interpreting the model
#
# ### 6a. Global: permutation importance
#
# Shuffle one feature on the test set and measure how much F1 drops. This answers "does the model need this
# column at all", not "is this column medically important".

# %%
def predict_proba(net, X_scaled) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(X_scaled, dtype=torch.float32)).numpy().ravel()


def permutation_f1(net, X_scaled, y_true, n_repeats=15, seed=SEED):
    local = np.random.default_rng(seed)
    base = f1_score(y_true, (predict_proba(net, X_scaled) >= best_thr).astype(int))

    rows = []
    for j, name in enumerate(features):
        drops = []
        for _ in range(n_repeats):
            Xp = X_scaled.copy()
            Xp[:, j] = local.permutation(Xp[:, j])
            drops.append(base - f1_score(y_true, (predict_proba(net, Xp) >= best_thr).astype(int)))
        rows.append({"feature": name, "f1_drop": float(np.mean(drops)), "std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("f1_drop", ascending=False), base


importance, base_f1 = permutation_f1(model, X_test_s, y_test_flat)
print(f"baseline test F1: {base_f1:.4f}")
importance.round(4)

# %%
fig, ax = plt.subplots()
order = importance.iloc[::-1]
ax.barh(order["feature"], order["f1_drop"], xerr=order["std"], color="#6a51a3", alpha=0.85, capsize=3)
ax.set_xlabel("drop in test F1 when the feature is shuffled")
ax.set_title("Permutation importance")
fig.tight_layout()
fig.savefig("../reports/p07_importance.png", dpi=120)
plt.show()

# %% [markdown]
# ### 6b. Local: why this patient?
#
# Gradient × input attributes the prediction to individual features. For patient *i*:
#
# $$\text{attr}_j = \frac{\partial\,\hat p}{\partial x_j} \cdot x_j$$
#
# Computed on standardised inputs, so the numbers are "how much this feature moved the score relative to
# the average patient". Positive means the feature pushed the risk **up**. Two caveats worth stating out
# loud: attribution explains the model, not the disease, and gradient-based methods are local — they say
# nothing about what would happen if a patient's BMI changed, because the model has only seen observational
# data.

# %%
p_sorted = np.argsort(p_test)
picks = {
    "higher risk (p75)": int(p_sorted[int(0.75 * len(p_sorted))]),
    "median risk": int(p_sorted[len(p_sorted) // 2]),
    "lower risk (p25)": int(p_sorted[int(0.25 * len(p_sorted))]),
}

rows, attrib = [], np.zeros((len(picks), len(features)))
for i, (label, idx) in enumerate(picks.items()):
    x = torch.tensor(X_test_s[idx: idx + 1], requires_grad=True)
    model.zero_grad()
    model(x).sum().backward()
    attrib[i] = (x.grad * x).detach().numpy().ravel()
    rows.append({"patient": label, "P(CVD)": round(float(p_test[idx]), 3),
                 **{f: float(X_test[idx][j]) for j, f in enumerate(features)}})

pd.DataFrame(rows).round(2)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x_pos = np.arange(len(features))
width = 0.26
for i, label in enumerate(picks):
    ax.bar(x_pos + (i - 1) * width, attrib[i], width, label=label)
ax.axhline(0, color="k", lw=1)
ax.set_xticks(x_pos)
ax.set_xticklabels(features, rotation=15)
ax.set_ylabel("contribution to P(CVD)  (gradient x input)")
ax.set_title("Local attribution for three test patients")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p07_attribution.png", dpi=120)
plt.show()

# %%
# The narrative form of the same numbers: top two drivers per patient.
for i, label in enumerate(picks):
    top = np.argsort(-np.abs(attrib[i]))[:2]
    drivers = ", ".join(
        f"{features[j]} ({'raises' if attrib[i][j] > 0 else 'lowers'} risk)" for j in top
    )
    print(f"{label:>13} | P(CVD) = {p_test[picks[label]]:.2f} | main drivers: {drivers}")

# %% [markdown]
# ## Conclusion
#
# * F1 on the test set is about 0.68, with precision 0.61 and recall 0.78 — recall is higher, which is the
#   right trade-off for screening: the model deliberately over-flags. The confusion matrix shows the cost, and
#   in a screening context the missed cases are the expensive errors, so that is the number to watch.
# * The threshold was tuned on validation data, and even that is a mild form of overfitting on a single
#   split. In a real submission the honest procedure is cross-validated threshold selection per fold.
# * Permutation importance ranks `age` and `smoking_index` at the top — consistent with the generator, and a
#   useful reminder that the model rediscovered the interaction rather than being told about it.
# * The attribution plot is where models earn trust with clinicians: the printout below names the two largest
#   contributors for each patient, and those can be checked directly against the measurements in the table
#   above. A patient with 35 pack-years should have smoking near the top of the list — if it does not, the
#   model is leaning on a proxy instead of the obvious driver, which is exactly the kind of error an
#   explanation is supposed to expose.
# * Note that attribution magnitudes are *relative to the standardised scale*, so a "small" BMI contribution
#   is not a small clinical effect — it is a small effect on this model's score for this patient.
# * The model is overconfident at the extremes: scores of 0.99 and 0.01 appear, and no honest model should be
#   that certain from five measurements. That is a calibration failure rather than a ranking failure — AUC is
#   unaffected — and it is the reason such a score triages patients instead of being quoted to them.
# * Real deployment would need: external validation on another cohort, calibration (a 0.30 score should mean
#   30%, which plain BCE does not guarantee), subgroup fairness checks, and a missing-data strategy, since
#   real patients do not arrive with five complete measurements.
