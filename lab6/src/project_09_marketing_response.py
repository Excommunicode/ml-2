# %% [markdown]
# # Project 9 — Marketing Response Prediction
#
# **Goal:** predict whether a customer will respond to a campaign, so that budget goes to the customers most
# likely to convert.
#
# | Step | Where |
# |---|---|
# | 1. Build dataset | Generation cell |
# | 2. Neural classifier | `ResponseNet` |
# | 3. Train | Training cell |
# | 4. Accuracy / precision / recall | Evaluation cell |
# | 5. Demonstrate predictions | Demo cell |
#
# Campaign response rates are low — a 20% response is already a good campaign. That means the interesting
# question is not "who responds" but "**which 20% do I contact**", and precision at a fixed budget matters
# more than raw accuracy.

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
# ## 1. Dataset
#
# Simulated campaign history: demographics, engagement and exposure. The generator makes **engagement
# dominate**: campaign exposure and website visits drive response, income barely matters, and exposure only
# pays off for customers who already visit the site (an interaction). That is the structure the model has to
# find, and it is also why a naive "contact everyone with high income" rule loses money.

# %%
N = 8000
rng = np.random.default_rng(SEED)

age = np.clip(rng.normal(41, 13, N), 18, 80)
income = rng.lognormal(mean=np.log(52.0), sigma=0.45, size=N)     # thousands
purchase_frequency = np.clip(rng.gamma(2.2, 2.4, N), 0, 30)        # orders per year
website_visits = np.clip(rng.gamma(2.0, 5.0, N), 0, 60)            # visits per month
campaign_exposure = np.clip(rng.gamma(2.5, 2.0, N), 0, 20)         # previous campaigns received

frame = pd.DataFrame(
    {
        "age": age,
        "income": income,
        "purchase_frequency": purchase_frequency,
        "website_visits": website_visits,
        "campaign_exposure": campaign_exposure,
    }
)

Z = (frame - frame.mean()) / frame.std(ddof=0)
logit = (
    -1.8
    + 0.70 * Z["purchase_frequency"]
    + 0.90 * Z["website_visits"]
    + 0.85 * Z["campaign_exposure"]
    + 0.25 * Z["income"]
    - 0.20 * Z["age"]
    + 0.45 * Z["campaign_exposure"] * Z["website_visits"]
)
frame["responded"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

features = ["age", "income", "purchase_frequency", "website_visits", "campaign_exposure"]

print(f"customers: {len(frame)} | response rate: {frame['responded'].mean():.2%}")
frame.head()

# %%
frame.groupby("responded")[features].mean().T.round(2)

# %% [markdown]
# ## 2. Preprocessing
#
# `income` gets `log1p` treatment as in the credit project. The split is stratified and three-way, so the
# threshold is chosen on validation data.

# %%
X = frame[features].copy()
X["income"] = np.log1p(X["income"])
X = X.to_numpy(dtype=np.float32)
y = frame["responded"].to_numpy(dtype=np.float32).reshape(-1, 1)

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
y_val_flat = y_val.ravel().astype(int)
y_test_flat = y_test.ravel().astype(int)

print(f"train {X_train_s.shape} | val {X_val_s.shape} | test {X_test_s.shape}")

# %% [markdown]
# ## 2. Classifier

# %%
class ResponseNet(nn.Module):
    """5 -> 16 -> 8 -> 1 campaign-response classifier."""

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


model = ResponseNet()
print(model)

# %% [markdown]
# ## 3. Training

# %%
EPOCHS = 150
BATCH_SIZE = 64

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

criterion = nn.BCELoss()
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
    if epoch % 30 == 0 or epoch == 1:
        print(f"epoch {epoch:3d} | train BCE {history[-1]:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(history, color="#1f77b4")
ax.set_xlabel("epoch")
ax.set_ylabel("BCE loss")
ax.set_title("ResponseNet training loss")
fig.tight_layout()
fig.savefig("../reports/p09_loss.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Evaluation
#
# Two operating points are reported:
#
# * **0.5** — the default, and here it is badly mismatched to the problem: it flags only ~200 of 1600
#   customers and misses more than half of the responders, so recall is ~0.45.
# * **validation-optimal** — the threshold that maximises F1 on held-out validation data; it raises recall to
#   ~0.55 at some cost in precision.
#
# Neither is the final answer for a campaign. A campaign has a **budget**: you contact the top N% by score
# and no more. That is a precision-at-k question, shown in the lift curve below.

# %%
model.eval()
with torch.no_grad():
    p_val = model(torch.tensor(X_val_s)).numpy().ravel()
    p_test = model(torch.tensor(X_test_s)).numpy().ravel()

thresholds = np.linspace(0.05, 0.9, 86)
f1_val = [f1_score(y_val_flat, (p_val >= t).astype(int), zero_division=0) for t in thresholds]
best_thr = float(thresholds[int(np.argmax(f1_val))])

rows = []
for label, thr in [("default 0.50", 0.5), (f"validation F1 ({best_thr:.2f})", best_thr)]:
    pred = (p_test >= thr).astype(int)
    rows.append(
        {
            "operating point": label,
            "accuracy": accuracy_score(y_test_flat, pred),
            "precision": precision_score(y_test_flat, pred, zero_division=0),
            "recall": recall_score(y_test_flat, pred, zero_division=0),
            "F1": f1_score(y_test_flat, pred, zero_division=0),
            "contacted": int(pred.sum()),
        }
    )

pd.DataFrame(rows).round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))

ConfusionMatrixDisplay(
    confusion_matrix(y_test_flat, (p_test >= best_thr).astype(int)),
    display_labels=["no response", "responded"],
).plot(ax=axes[0], cmap="Greens", colorbar=False, values_format="d")
axes[0].set_title(f"Confusion matrix @ {best_thr:.2f}")

axes[1].plot(thresholds, f1_val, color="#1f77b4")
axes[1].axvline(best_thr, color="k", ls="--", lw=1)
axes[1].set_xlabel("threshold")
axes[1].set_ylabel("validation F1")
axes[1].set_title("Threshold selection")

prec, rec, _ = precision_recall_curve(y_test_flat, p_test)
axes[2].plot(rec, prec, color="#2ca02c", lw=1.8)
axes[2].axhline(y_test_flat.mean(), color="grey", ls=":", label=f"base rate {y_test_flat.mean():.2f}")
axes[2].set_xlabel("recall")
axes[2].set_ylabel("precision")
axes[2].set_title("Precision-recall curve")
axes[2].legend()

fig.tight_layout()
fig.savefig("../reports/p09_evaluation.png", dpi=120)
plt.show()

# %% [markdown]
# ### Lift — the metric a marketing team actually reads
#
# If you can only afford to contact 20% of the base, the question is: what response rate does that 20%
# achieve, compared with contacting 20% at random?

# %%
order = np.argsort(-p_test)
cum_responses = np.cumsum(y_test_flat[order])
frac_contacted = np.arange(1, len(order) + 1) / len(order)
cum_lift = (cum_responses / np.maximum(np.arange(1, len(order) + 1), 1)) / y_test_flat.mean()

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(100 * frac_contacted, cum_lift, color="#2ca02c", lw=1.8, label="model")
ax.axhline(1.0, color="grey", ls="--", lw=1, label="random contact")
ax.axvline(20, color="k", ls=":", lw=1)
at20 = cum_lift[int(0.2 * len(order)) - 1]
ax.annotate(f"top 20%: {at20:.2f}x", xy=(20, at20), xytext=(26, at20 + 0.12),
            arrowprops={"arrowstyle": "->", "lw": 1})
ax.set_xlabel("% of customers contacted, ranked by score")
ax.set_ylabel("cumulative lift over random")
ax.set_title("Cumulative lift curve — test set")
ax.legend()
fig.tight_layout()
fig.savefig("../reports/p09_lift.png", dpi=120)
plt.show()

print(f"response rate if we contact the top 20%: {y_test_flat[order][: int(0.2 * len(order))].mean():.2%}")
print(f"response rate if we contact 20% at random: {y_test_flat.mean():.2%}")

# %% [markdown]
# ## 5. Predictions for new customers
#
# The last column turns the probability into a decision with an explicit cost model: each contact costs
# $2, and a converted customer is worth $60 in margin. Contact is worth it above `2/60 ≈ 0.033` — far below
# 0.5, which is exactly why the default threshold is the wrong tool for this problem.

# %%
new_customers = pd.DataFrame(
    [
        [34.0, 78.0, 12.0, 28.0, 6.0],   # engaged, frequent buyer
        [45.0, 64.0, 5.0, 12.0, 2.0],    # average
        [29.0, 39.0, 2.0, 3.0, 0.0],     # cold, never contacted
        [58.0, 120.0, 8.0, 9.0, 4.0],    # wealthy but low engagement
        [37.0, 52.0, 18.0, 31.0, 9.0],   # loyal and heavily exposed
    ],
    columns=features,
    index=["C1", "C2", "C3", "C4", "C5"],
)

X_new = new_customers.copy()
X_new["income"] = np.log1p(X_new["income"])
X_new_s = scaler.transform(X_new[features].to_numpy(dtype=np.float32)).astype(np.float32)

model.eval()
with torch.no_grad():
    p_new = model(torch.tensor(X_new_s)).numpy().ravel()

CONTACT_COST, MARGIN = 2.0, 60.0

out = new_customers.copy()
out["P(respond)"] = p_new.round(3)
out["expected margin, $"] = (p_new * MARGIN - CONTACT_COST).round(2)
out["decision"] = np.where(p_new * MARGIN > CONTACT_COST, "contact", "skip")
out

# %% [markdown]
# ## Conclusion
#
# * Accuracy is a misleading headline: predicting "nobody responds" scores ~80% here. Precision, recall and
#   above all the **lift curve** describe whether the model is useful.
# * At the default 0.5 threshold the model is far too conservative — it contacts only about 12% of the base and
#   misses more than half the responders. Lowering the threshold raises recall at some cost in precision, and
#   the right point depends on the economics, not on the model.
# * The lift curve is the business-facing result: contacting the top 20% by score yields roughly two to three
#   times the response rate of random targeting. That is the number a campaign owner can act on.
# * `campaign_exposure` is a double-edged feature. In this simulated data it is a genuine driver, but in a
#   real dataset it is often *caused* by past responses ("we contacted the people who responded"), which
#   turns it into a proxy for the label and makes the model look far better than it will be on fresh
#   prospects. This is the classic target-leakage trap in marketing models.
# * Nothing here accounts for the **cost of a false positive** beyond a flat $2 per contact, nor for the
#   saturation effect: contacting a customer for the tenth time has a different effect than the first, and
#   an uplift model (who responds *because* we contacted them) is the correct tool for that question. A
#   response model answers "who is likely to buy", which is not the same as "who is worth contacting".
