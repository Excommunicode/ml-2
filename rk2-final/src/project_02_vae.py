# %% [markdown]
# # Stage 2 — A VAE on the embeddings, and what "synthetic feedback" actually is
#
# Stage 1 left the messages as 384-dimensional unit vectors. This stage trains a variational
# autoencoder on those vectors, samples new ones from the prior, and — the part that makes the exercise
# honest — retrieves the nearest *real* sentences for each synthetic vector. A number in a 384-dimensional
# space means nothing to a person; the nearest real messages are the only way to read what was generated.
#
# The business case is not decoration. A hotline cannot publish its inbox, cannot hand real complaints to
# a vendor, and cannot let a new team member practise on citizens' personal messages. Synthetic messages
# that carry the statistics of the real ones but are not copies would solve all three. Whether the VAE
# produces those, or only smooth interpolations of what already exists, is the question.
#
# | Step | Where |
# |---|---|
# | VAE on 384-d embeddings | §1 |
# | Reconstruction: VAE vs PCA at the same width | §2 |
# | Sampling from the prior, and reading it back | §3 |
# | Topic-conditional sampling, diversity, privacy floor | §4 |
# | Interpolation: the thing a VAE is actually good at | §5 |

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

# The notebook runs from notebooks/ and dev_run.py from the project root; both must find src/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import prepare_data  # noqa: E402

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

REPORTS = prepare_data.ROOT / "reports"
RESULTS = prepare_data.ROOT / "results"
REPORTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize": (7.0, 4.2), "axes.grid": True, "grid.alpha": 0.3})

frame, emb = prepare_data.load("massive", "minilm")
mask = frame["split"].to_numpy() == "in_scope"
frame = frame[mask].reset_index(drop=True)
emb = emb[mask]
langs = frame["lang"].to_numpy()
topics = frame["topic"].to_numpy()

print(f"{len(frame)} in-scope embeddings, {emb.shape[1]}-dimensional")
frame.head(3)

# %% [markdown]
# ## 1. The model
#
# A plain Gaussian VAE: 384 → 256 → 32 (μ, log σ²) → 256 → 384, ReLU, sum-of-squares reconstruction, KL
# term weighted by β annealed from 0 to 1 over the first third of training.
#
# Two decisions are worth more than the architecture.
#
# **The input is standardised per dimension.** The first version of this notebook fed unit-norm embeddings
# straight in, and it collapsed: the reconstruction loss is a sum over 384 dimensions of numbers around
# 1/384, so its total is smaller than the KL term by two orders of magnitude, and the cheapest optimum is to
# ignore the latent code completely. The measured symptom was unmistakable — reconstruction cosine 0.46
# (exactly the cosine of the global mean), and all 500 prior samples collapsing onto two distinct nearest
# real messages. Rescaling the loss alone does not fix it; the data have to be given per-dimension variance
# so that predicting the mean is not already almost optimal.
#
# **The reconstruction term is a sum over dimensions, not a mean.** With a mean, the KL is 384 times
# overweighted and the same collapse returns with any β above zero. Both are the same mistake seen twice.
#
# The latent width is 32 on purpose: PCA-32 in §2 is then an exact control with the same number of
# dimensions, so any difference in reconstruction is attributable to the model, not to the budget.

# %%
MU_X = emb.mean(axis=0)
SD_X = emb.std(axis=0) + 1e-6
standardised = (emb - MU_X) / SD_X
raw_var = emb.var(axis=0)
print(f"before standardising: per-dimension variance from {raw_var.min():.2e} to {raw_var.max():.2e}, "
      f"norm of the global mean {np.linalg.norm(MU_X):.3f}")
print(f"after: mean |z| = {np.abs(standardised).mean():.3f}, every dimension has unit variance")


class VAE(nn.Module):
    def __init__(self, d_in: int = 384, d_hidden: int = 256, d_latent: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(d_hidden, d_latent)
        self.logvar = nn.Linear(d_hidden, d_latent)
        self.decoder = nn.Sequential(
            nn.Linear(d_latent, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_in),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu(self.encoder(x))

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


def train_vae(data: np.ndarray, beta_max: float = 1.0, epochs: int = 150, seed: int = SEED,
              verbose: bool = True) -> tuple[VAE, pd.DataFrame]:
    torch.manual_seed(seed)
    model = VAE(d_in=data.shape[1])
    loader = DataLoader(TensorDataset(torch.tensor(data)), batch_size=128, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []

    for epoch in range(1, epochs + 1):
        beta = beta_max * min(1.0, epoch / max(1, epochs // 3))
        model.train()
        recon_sum = kl_sum = 0.0
        for (xb,) in loader:
            opt.zero_grad()
            x_hat, mu, logvar = model(xb)
            recon = ((x_hat - xb) ** 2).sum(dim=1).mean()
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
            loss = recon + beta * kl
            loss.backward()
            opt.step()
            recon_sum += recon.item() * len(xb)
            kl_sum += kl.item() * len(xb)
        history.append({"epoch": epoch, "recon": recon_sum / len(data),
                        "kl": kl_sum / len(data), "beta": beta})
        if verbose and (epoch % 30 == 0 or epoch == 1):
            print(f"epoch {epoch:3d} | recon {history[-1]['recon']:.3f} | "
                  f"kl {history[-1]['kl']:.3f} | beta {beta:.2f}")

    return model, pd.DataFrame(history)


model, history = train_vae(standardised, epochs=150)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
axes[0].plot(history["epoch"], history["recon"], color="#1f77b4")
axes[0].set_yscale("log")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("sum of squared error over 384 dims")
axes[0].set_title("Reconstruction loss")
axes[1].plot(history["epoch"], history["kl"], color="#d62728", label="KL")
axes[1].plot(history["epoch"], history["beta"], color="grey", ls="--", label="beta")
axes[1].set_xlabel("epoch")
axes[1].set_title("KL term and its weight")
axes[1].legend()
fig.tight_layout()
fig.savefig(REPORTS / "p2_training.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Reconstruction: the VAE against PCA
#
# Two things are measured, and they answer different questions. Cosine similarity between a vector and its
# reconstruction says how much of the direction survived. Top-1 self-retrieval — reconstruct every vector
# and ask whether its nearest neighbour in the real set is itself — says whether the reconstruction is
# still recognisably *the same message*. The second is the one that matters if the latent space is going
# to be used for anything, and it is brutal: with 4 320 near-neighbours, losing the top-1 means the
# reconstruction sits closer to some other message than to its own.

# %%
def unstandardise(z: np.ndarray) -> np.ndarray:
    """Back to the unit sphere the rest of the project uses."""
    out = z * SD_X + MU_X
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@torch.no_grad()
def reconstruct(model: VAE, data: np.ndarray) -> np.ndarray:
    return unstandardise(model.decode(model.encode(torch.tensor(data))).numpy())


def self_retrieval_rate(recon: np.ndarray, real: np.ndarray) -> float:
    recon = recon / np.maximum(np.linalg.norm(recon, axis=1, keepdims=True), 1e-9)
    hits = 0
    for start in range(0, len(recon), 512):
        block = recon[start:start + 512] @ real.T
        hits += int((block.argmax(axis=1) == np.arange(start, start + len(block))).sum())
    return hits / len(recon)


vae_recon = reconstruct(model, standardised)

# The control uses identical coordinates: PCA is fitted on the standardised matrix and its reconstruction is
# mapped back to the unit sphere the same way.
pca32 = PCA(n_components=32, random_state=SEED).fit(standardised)
pca_recon = unstandardise(pca32.inverse_transform(pca32.transform(standardised)))

recon_table = pd.DataFrame({
    "model": ["VAE, 32-d latent", "PCA, 32 components", "identity (ceiling)"],
    "mean cosine": [float((vae_recon * emb).sum(1).mean()),
                    float((pca_recon * emb).sum(1).mean()), 1.0],
    "top-1 self-retrieval": [self_retrieval_rate(vae_recon, emb),
                             self_retrieval_rate(pca_recon, emb), 1.0],
}).round(3)
recon_table

# %%
fig, ax = plt.subplots()
ax.hist((vae_recon * emb).sum(1), bins=50, alpha=0.6, density=True, label="VAE", color="#d62728")
ax.hist((pca_recon * emb).sum(1), bins=50, alpha=0.6, density=True, label="PCA", color="#1f77b4")
ax.axvline(1.0, color="k", lw=1, ls="--")
ax.set_xlabel("cosine between a vector and its reconstruction")
ax.set_ylabel("density")
ax.set_title("Reconstruction quality at equal latent width")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p2_reconstruction.png", dpi=120)
plt.show()

# %% [markdown]
# The VAE wins, and the margin is easier to see in the second column than the first: 94% of reconstructions
# are closer to their own message than to any other of the 4 319, against 71% for PCA at the same width. That
# is not what the usual "a VAE loses to PCA on embeddings" intuition predicts, and the decoder explains it:
# PCA can only place the reconstruction on a 32-dimensional linear subspace, while the network can bend.
#
# The comparison is not free in the VAE's favour either — 200k parameters against 4 320 training points is
# room to memorise, and the top-1 number is evidence of fidelity, not of generalisation.

# %% [markdown]
# ## 3. Sampling from the prior, then reading the samples back
#
# 500 vectors are drawn from N(0, I), decoded, renormalised, and matched to their five nearest real
# sentences. The distances are compared against the distribution of nearest-neighbour distances *among real
# messages*, which is the reference for "a message that belongs to this corpus".

# %%
rng = np.random.default_rng(SEED)

with torch.no_grad():
    z_prior = torch.tensor(rng.standard_normal((500, 32)), dtype=torch.float32)
    synthetic = unstandardise(model.decode(z_prior).numpy())

sim_to_real = synthetic @ emb.T
nn_real = sim_to_real.max(axis=1)
nn_real_idx = sim_to_real.argmax(axis=1)

real_sims = emb @ emb.T
np.fill_diagonal(real_sims, -np.inf)
real_nn = real_sims.max(axis=1)

summary = pd.Series({
    "generated -> nearest real, mean cosine": nn_real.mean(),
    "real -> nearest real, mean cosine": real_nn.mean(),
    "generated -> nearest real, 10th percentile": np.quantile(nn_real, 0.10),
    "share of generated within 0.95 of a real message": float((nn_real > 0.95).mean()),
    "distinct nearest real messages for 500 samples": int(len(np.unique(nn_real_idx))),
}, name="value").to_frame().round(3)
summary

# %%
fig, ax = plt.subplots()
ax.hist(real_nn, bins=60, alpha=0.6, density=True, color="#1f77b4", label="real → nearest real")
ax.hist(nn_real, bins=60, alpha=0.6, density=True, color="#d62728", label="generated → nearest real")
ax.set_xlabel("cosine similarity")
ax.set_ylabel("density")
ax.set_title("Do generated vectors land inside the corpus?")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p2_generated_distance.png", dpi=120)
plt.show()

# %% [markdown]
# Three numbers describe what came out, and they pull in different directions.
#
# * **Diversity is real.** 500 samples point at 395 distinct real messages. The generator has not collapsed
#   onto a handful of templates — which was the failure mode of the first, unrescaled version of this
#   notebook, where all 500 samples mapped to two messages.
# * **Fidelity is not.** The mean cosine to the nearest real message is 0.68 against 0.84 for real-to-real.
#   Prior samples sit in the low-density space between the islands: plausible directions, no language in
#   particular, and no message a citizen would recognise.
# * **Nothing is a copy.** Not one of the 500 samples lands within 0.95 of a real message, so the privacy
#   floor holds at this sample size.
#
# The honest summary: a VAE on embeddings generates *vectors that are diverse and off-manifold*. The nearest
# real sentence is a rough caption for a direction, not a translation of a message — and that is invisible
# unless you retrieve, which is why the readout is the deliverable and the samples are not.

# %%
def sample_table(vectors: np.ndarray, n: int = 4, k: int = 4, seed: int = 7) -> pd.DataFrame:
    """Read generated vectors back as the real sentences they are closest to."""
    local = np.random.default_rng(seed)
    picks = local.choice(len(vectors), size=min(n, len(vectors)), replace=False)
    rows = []
    for i, row in enumerate(picks):
        near = analysis.nearest_texts(emb, frame, vectors[row], k=k)
        rows.append({
            "synthetic #": i,
            "nearest real messages (cosine, language)": " | ".join(
                f"{r.text[:44]} ({r.cosine:.2f}, {r.lang})" for r in near.itertuples()
            ),
        })
    return pd.DataFrame(rows)


sample_table(synthetic)

# %% [markdown]
# ## 4. Conditional sampling, diversity, and the privacy floor
#
# Unconditional samples are blends. The useful version asks for a *topic*: take the latent codes of the
# real messages in a queue, sample around their mean, and decode. If the result is topic-faithful, a team
# can generate practice messages for a queue that receives three complaints a week.
#
# Three numbers decide whether this is usable:
#
# * **fidelity** — does the nearest real message share the requested topic, compared with the same
#   measure for real messages (the ceiling)?
# * **diversity** — how many distinct real messages do 360 samples point at? If the answer is a handful,
#   the generator has collapsed and the "synthetic dataset" is five sentences repeated.
# * **privacy floor** — the closest generated–real pair. A sample sitting at cosine 0.999 of a real
#   complaint is a copy with extra steps, and it would leak exactly what it was meant to hide.

# %%
codes = model.encode(torch.tensor(standardised)).numpy()

conditional = []
requested = []
for topic in sorted(set(topics)):
    block = codes[topics == topic]
    centre, spread = block.mean(axis=0), block.std(axis=0)
    z = centre + 0.6 * spread * rng.standard_normal((30, block.shape[1]))
    conditional.append(unstandardise(model.decode(torch.tensor(z, dtype=torch.float32)).numpy()))
    requested += [topic] * 30

conditional = np.vstack(conditional)
requested = np.array(requested)

sims_cond = conditional @ emb.T
top_cond = sims_cond.argmax(axis=1)

real_sample = rng.choice(len(emb), size=len(conditional), replace=False)
real_sims_self = emb[real_sample] @ emb.T
real_sims_self[np.arange(len(real_sample)), real_sample] = -np.inf
top_real = real_sims_self.argmax(axis=1)

fidelity = pd.Series({
    "conditioned topic == topic of nearest real message": float(
        (frame.iloc[top_cond]["topic"].to_numpy() == requested).mean()),
    "same, for real messages (ceiling)": float(
        (frame.iloc[top_real]["topic"].to_numpy() == frame.iloc[real_sample]["topic"].to_numpy()).mean()),
    "conditioned language == language of nearest real message, modal share": float(
        frame.iloc[top_cond]["lang"].value_counts(normalize=True).iloc[0]),
    "distinct nearest real messages for 360 samples": int(len(np.unique(top_cond))),
    "mean pairwise cosine among generated": float(
        (conditional @ conditional.T)[np.triu_indices(len(conditional), 1)].mean()),
    "max cosine to any real message (copy detector)": float(sims_cond.max()),
}, name="value").to_frame().round(3)
fidelity

# %%
fig, ax = plt.subplots()
kinds = ["real messages (ceiling)", "generated, topic-conditioned"]
values = [fidelity.iloc[1, 0], fidelity.iloc[0, 0]]
bars = ax.bar(kinds, values, color=["#7f7f7f", "#2ca02c"])
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center")
ax.set_ylim(0, 1)
ax.set_ylabel("share whose nearest real message shares the topic")
ax.set_title("Topic fidelity of generated vectors")
fig.tight_layout()
fig.savefig(REPORTS / "p2_fidelity.png", dpi=120)
plt.show()

# %% [markdown]
# ## 5. Interpolation — what a VAE is genuinely good at
#
# The one operation the latent space performs well is a walk. Seven steps between the code of an English
# weather request and the code of a German transport request — different language, different topic — each
# decoded and read back through nearest real sentences. If the walk is smooth, the latent space is a
# continuous map of the corpus; if it jumps between language islands, the readout will show it.

# %%
def nearest_one(vector: np.ndarray) -> tuple[str, str, float]:
    sim = emb @ vector
    i = int(sim.argmax())
    return frame.iloc[i]["text"], frame.iloc[i]["topic"], float(sim[i])


def first_index(topic: str, language: str) -> int:
    """Index of the first in-scope message for a (topic, language) pair."""
    found = np.where((topics == topic) & (langs == language))[0]
    if len(found) == 0:
        raise ValueError(f"no in-scope message for {topic}/{language}")
    return int(found[0])


start = first_index("weather", "en-US")
end = first_index("transport", "de-DE")

z_a = codes[start]
z_b = codes[end]
walk = []
for t in np.linspace(0, 1, 7):
    z = (1 - t) * z_a + t * z_b
    vec = unstandardise(model.decode(torch.tensor(z[None, :], dtype=torch.float32)).numpy())[0]
    text, topic, sim = nearest_one(vec)
    walk.append({"t": round(float(t), 2), "nearest real message": text[:56],
                 "topic": topic, "cosine": round(sim, 3)})

pd.DataFrame(walk)

# %% [markdown]
# ## What stage 2 establishes
#
# * At 32 dimensions the VAE reconstructs the embedding space **better** than 32 principal components — 0.92
#   cosine and 94% top-1 self-retrieval against 0.85 and 71%. The prior costs fidelity only when the
#   optimisation is set up badly: the first version of this notebook collapsed to the mean and produced a
#   reconstruction cosine of 0.46, and the cause (loss scaling against unit-norm inputs) is documented in §1
#   rather than quietly fixed.
# * Unconditional samples from the prior are **diverse and off-manifold**: 395 distinct nearest neighbours
#   from 500 samples, at a mean cosine of 0.68 to the corpus against 0.84 for real messages.
# * Topic-conditioned sampling is the usable version: 88% of samples land nearest a message of the requested
#   topic, slightly above the 83% a real message achieves for itself, because conditioning concentrates the
#   sample in the dense part of the topic. Diversity survives (202 distinct neighbours for 360 samples).
# * The privacy floor is measurable with the same machinery: the maximum cosine between a synthetic vector
#   and a real message is 0.94, high enough to be a near-paraphrase and low enough not to be a copy. Any test
#   of synthetic data should report that number, not only the fidelity one.
#
# For the thesis, the latent space inherits the geometry it was trained on and cannot undo it. Clustering
# the *latent codes* reproduces the ordering of the input space — the topic structure survives the
# compression, and language does not surface at all. Stage 3 shows what that geometry becomes when the
# encoder itself is replaced.

# %%
latent_clusters = KMeans(n_clusters=12, n_init=10, random_state=SEED).fit_predict(codes)
latent_scores = pd.DataFrame({
    "homogeneity(language)": [analysis.label_metrics(latent_clusters, langs).homogeneity],
    "homogeneity(topic)": [analysis.label_metrics(latent_clusters, topics).homogeneity],
    "purity(language)": [analysis.label_metrics(latent_clusters, langs).purity],
    "purity(topic)": [analysis.label_metrics(latent_clusters, topics).purity],
}).round(3)
latent_scores

# %%
latent_2d = PCA(n_components=2, random_state=SEED).fit_transform(codes)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for lang in sorted(set(langs)):
    m = langs == lang
    axes[0].scatter(latent_2d[m, 0], latent_2d[m, 1], s=4, alpha=0.5, label=lang)
for topic in sorted(set(topics)):
    m = topics == topic
    axes[1].scatter(latent_2d[m, 0], latent_2d[m, 1], s=4, alpha=0.5, label=topic)
axes[0].set_title("VAE latent codes by language")
axes[1].set_title("VAE latent codes by topic")
axes[0].legend(fontsize=7, markerscale=3)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(REPORTS / "p2_latent.png", dpi=120)
plt.show()

# %%
RESULTS.joinpath("stage2.json").write_text(json.dumps({
    "reconstruction": recon_table.to_dict(orient="records"),
    "sampling": {k: round(float(v), 4) for k, v in summary.iloc[:, 0].items()},
    "conditional": {k: round(float(v), 4) for k, v in fidelity.iloc[:, 0].items()},
    "latent_clustering": latent_scores.to_dict(orient="records")[0],
}, indent=2))
print("saved results/stage2.json")
