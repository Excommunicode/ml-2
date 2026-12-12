# %% [markdown]
# # Stage 1 — Topics from sentence embeddings
#
# **Thesis under test:** *in multilingual text, clusters capture language before meaning.*
#
# A hotline receives messages in six languages and nobody can read them all. The plan is the obvious one:
# embed every message with a multilingual sentence encoder, cluster the vectors, call each cluster a topic,
# route the traffic to the team that owns it. This notebook builds that pipeline and stops before the
# verdict — stage 3 runs the controlled test. What stage 1 does is put a number on how the vectors are laid
# out, and on what PCA and UMAP each do to that layout before clustering.
#
# One thing worth saying before the first result: the encoder below is
# `paraphrase-multilingual-MiniLM-L12-v2`, a *sentence-tuned* model trained on parallel translations. The
# thesis is about multilingual text in general, so it should not depend on that choice — and stage 3 shows
# that it depends on it decisively. This notebook reports what this encoder does and does not assume the
# answer the thesis wants.
#
# | Step | Where |
# |---|---|
# | Corpus and embeddings | below |
# | Geometry of the space | §1–§2 |
# | PCA and UMAP, side by side | §3 |
# | Clustering on raw / PCA / UMAP | §4 |
# | Choosing k, naming the discovered topics | §5 |
#
# ## The corpus
#
# Two public corpora are used in this project, for two different jobs.
#
# **MASSIVE** (AmazonScience/massive, v1.1) — 51 locales of parallel utterances with an *intent* and a
# *scenario* label, collected for voice assistants. Here it stands in for the hotline inbox: short
# requests, twelve in-scope scenarios (`calendar`, `transport`, `weather`, …) treated as topics, and six
# languages: English, German, Spanish, French, Russian, Japanese. Because the corpus is **parallel** — the
# same sentence exists in every language — it is the only way to ask "language or meaning?" without
# confounding the two. Six scenarios are held out entirely (`cooking`, `iot`, `news`, `play`, `takeaway`,
# `general`); they never appear in this notebook and become the "new topic" of stage 4.
#
# **MLSUM** (the `mteb` mirror) — real news articles in German, Spanish, French and Russian with four coarse
# categories. Not parallel, so it cannot separate language from meaning by construction; it is the external
# check in stage 3 that the effect is not an artefact of one corpus.
#
# Sampling is balanced: the same number of messages per (topic, language), so nothing below can be explained
# by one language simply being more frequent.

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The notebook runs from notebooks/ and dev_run.py from the project root; both must find src/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import prepare_data  # noqa: E402

SEED = 42
np.random.seed(SEED)

REPORTS = prepare_data.ROOT / "reports"
RESULTS = prepare_data.ROOT / "results"
REPORTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

plt.rcParams.update({"figure.figsize": (7.0, 4.2), "axes.grid": True, "grid.alpha": 0.3})
LANG_COLORS = {
    "en-US": "#1f77b4", "de-DE": "#ff7f0e", "es-ES": "#2ca02c",
    "fr-FR": "#d62728", "ru-RU": "#9467bd", "ja-JP": "#8c564b",
}

frame, emb = prepare_data.load("massive", "minilm")
print("vectors:", emb.shape, "| unit norm:", bool(np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-4)))
frame.head()

# %%
in_scope = frame[frame["split"] == "in_scope"].reset_index(drop=True)
emb_scope = emb[frame["split"].to_numpy() == "in_scope"]

print(f"{len(in_scope)} in-scope messages | {in_scope['lang'].nunique()} languages | "
      f"{in_scope['topic'].nunique()} topics | {in_scope['intent'].nunique()} intents")
pd.crosstab(in_scope["topic"], in_scope["language"])

# %% [markdown]
# ## 1. What the encoder produced
#
# `paraphrase-multilingual-MiniLM-L12-v2` maps a sentence to a 384-dimensional unit vector. It was trained
# to put translations of the same sentence near each other, which is exactly the property a multilingual
# hotline needs.
#
# First question: how close is a message's nearest neighbour, and who is it? If the space were organised by
# language, the nearest neighbour would be a message in the source language about something else. If it were
# organised by meaning, the nearest neighbour would be the same request phrased in another language — and in
# a parallel corpus, that neighbour exists.

# %%
sims = emb_scope @ emb_scope.T
np.fill_diagonal(sims, -np.inf)
nn_idx = sims.argmax(axis=1)
nn_sim = sims.max(axis=1)

dst = in_scope.iloc[nn_idx].reset_index(drop=True)
same_lang = in_scope["lang"].to_numpy() == dst["lang"].to_numpy()
same_topic = in_scope["topic"].to_numpy() == dst["topic"].to_numpy()
translation = (~same_lang) & (in_scope["intent"].to_numpy() == dst["intent"].to_numpy())

print(f"mean cosine to nearest neighbour : {nn_sim.mean():.3f}")
print(f"nearest neighbour same topic     : {same_topic.mean():.1%}")
print(f"nearest neighbour is a translation: {translation.mean():.1%}")
print(f"nearest neighbour in same language: {same_lang.mean():.1%}")

fig, ax = plt.subplots()
ax.hist(nn_sim[same_lang], bins=40, alpha=0.65, label="same language", color="#d62728", density=True)
ax.hist(nn_sim[~same_lang], bins=40, alpha=0.65, label="other language", color="#1f77b4", density=True)
ax.set_xlabel("cosine similarity to nearest neighbour")
ax.set_ylabel("density")
ax.set_title("Nearest neighbour of a hotline message")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p1_nn_similarity.png", dpi=120)
plt.show()

# %% [markdown]
# Read those numbers against the thesis. The nearest neighbour of a message is a **translation** 55% of the
# time and shares its topic 87% of the time; it is in the same language only 31% of the time. For this
# encoder, on this corpus, the space is organised by meaning and the language is largely factored out.
#
# That is a result, not a mistake, and stage 3 shows how fragile it is: swap this encoder for a multilingual
# BERT that was never sentence-tuned, and 98% of nearest neighbours are in the same language. Everything
# below is the pipeline *given* a well-aligned encoder.
#
# ## 2. Where the languages sit
#
# If language were a large offset in the space, the six language centroids would point in six different
# directions. The matrix below measures that directly: one cosine per pair of languages, 1.0 meaning the two
# languages occupy the same region.

# %%
langs = sorted(in_scope["lang"].unique())
means = np.vstack([emb_scope[in_scope["lang"].to_numpy() == l].mean(axis=0) for l in langs])
means /= np.linalg.norm(means, axis=1, keepdims=True)
cos_means = means @ means.T

fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(cos_means, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(len(langs)))
ax.set_xticklabels(langs, rotation=45, ha="right")
ax.set_yticks(range(len(langs)))
ax.set_yticklabels(langs)
for i in range(len(langs)):
    for j in range(len(langs)):
        ax.text(j, i, f"{cos_means[i, j]:.2f}", ha="center", va="center",
                color="white" if cos_means[i, j] < 0.75 else "black", fontsize=8)
ax.set_title("Cosine between language centroids")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(REPORTS / "p1_language_means.png", dpi=120)
plt.show()

off_diagonal = cos_means[~np.eye(len(langs), dtype=bool)]
print(f"off-diagonal centroid cosine: min {off_diagonal.min():.3f}, max {off_diagonal.max():.3f}, "
      f"mean {off_diagonal.mean():.3f}")

# %% [markdown]
# Every pair sits between 0.85 and 0.99: the six languages point almost the same way. German is the most
# distinct, English the next, and the Romance languages are nearly indistinguishable. This is what alignment
# training buys — and, in stage 3, it is exactly what an unaligned encoder fails to buy.
#
# ## 3. PCA and UMAP before clustering
#
# Both are dimensionality reductions and they are not interchangeable. PCA keeps global distances: the
# projection is a rotation chosen to preserve variance, so a group that looks separate in 50 components is
# separate in the 384-dimensional space too. UMAP keeps local neighbourhoods and is free to tear distant
# groups apart; its axes carry no units, and the gaps it draws between islands are not metric.
#
# That difference matters for clustering. A tighter-looking picture is easy to mistake for a better
# partition, and §4 is designed to catch exactly that mistake.

# %%
from sklearn.decomposition import PCA

pca = PCA(n_components=50, random_state=SEED).fit(emb_scope)
pca50 = pca.transform(emb_scope)
explained = np.cumsum(pca.explained_variance_ratio_)

print(f"50 components keep {explained[-1]:.1%} of the variance "
      f"(2 keep {explained[1]:.1%}, 10 keep {explained[9]:.1%})")

fig, ax = plt.subplots()
ax.plot(np.arange(1, len(explained) + 1), explained, marker="o", ms=3)
ax.axhline(0.8, color="grey", ls="--", lw=1)
ax.set_xlabel("number of components")
ax.set_ylabel("cumulative explained variance")
ax.set_title("PCA spectrum of the embedding space")
fig.tight_layout()
fig.savefig(REPORTS / "p1_pca_variance.png", dpi=120)
plt.show()

# %%
import umap

reducer2 = umap.UMAP(n_neighbors=15, min_dist=0.10, n_components=2, metric="cosine",
                     random_state=SEED)
umap2 = reducer2.fit_transform(emb_scope)

reducer10 = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=10, metric="cosine",
                      random_state=SEED)
umap10 = reducer10.fit_transform(emb_scope)
print("umap:", umap2.shape, umap10.shape)

# %%
def scatter_by(ax, coords, labels, palette, title, legend=False):
    for label in sorted(pd.unique(labels)):
        mask = labels == label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=4, alpha=0.55, linewidths=0,
                   color=palette.get(label, None), label=label)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if legend:
        ax.legend(markerscale=3, fontsize=7, loc="best", frameon=True)


topic_palette = dict(zip(sorted(in_scope["topic"].unique()), plt.get_cmap("tab20").colors))
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
scatter_by(axes[0, 0], pca50, in_scope["lang"].to_numpy(), LANG_COLORS, "PCA-50 by language", True)
scatter_by(axes[0, 1], pca50, in_scope["topic"].to_numpy(), topic_palette, "PCA-50 by topic")
scatter_by(axes[1, 0], umap2, in_scope["lang"].to_numpy(), LANG_COLORS, "UMAP-2 by language")
scatter_by(axes[1, 1], umap2, in_scope["topic"].to_numpy(), topic_palette, "UMAP-2 by topic")
fig.suptitle("The same 4 320 messages, four ways of looking at them", y=0.995)
fig.tight_layout()
fig.savefig(REPORTS / "p1_pca_umap.png", dpi=120)
plt.show()

# %% [markdown]
# The two right-hand panels are the picture that matters: whether the axes come from PCA or from UMAP, the
# messages form islands by **topic**, and the six languages are so thoroughly mixed inside each island that
# the left-hand panels look like confetti. UMAP draws the islands more crisply because separating them is
# what it optimises for, and its 2-D picture is prettier — which is precisely the trap §4 quantifies.
#
# A picture is not evidence. Section 4 replaces it with numbers at four different points of the pipeline.

# %% [markdown]
# ## 4. Clustering on raw, PCA and UMAP features
#
# Twelve scenarios are in scope, so `k = 12` is the number a well-behaved pipeline should recover. Every
# representation is clustered with the same algorithm and the same `k`, then scored against both label sets.
# `homogeneity` is the share of a label's entropy the clustering explains — unlike raw mutual information it
# does not reward a label merely for having more categories, which matters because there are twelve topics
# and six languages.
#
# The language-centred row is a diagnostic: subtract each language's mean vector and renormalise. If the
# space were language-dominated, this would change everything.

# %%
from sklearn.cluster import HDBSCAN, KMeans


def kmeans(coords, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(coords)


representations = {
    "raw 384-d": emb_scope,
    "PCA-50": pca50,
    "UMAP-10": umap10,
    "UMAP-2": umap2,
    "PCA-50, language-centred": analysis.language_centering(emb_scope, in_scope["lang"].to_numpy()),
}

rows = []
for name, coords in representations.items():
    clusters = kmeans(coords, 12)
    topic = analysis.label_metrics(clusters, in_scope["topic"].to_numpy())
    lang = analysis.label_metrics(clusters, in_scope["lang"].to_numpy())
    lang_purity = analysis.purity_table(clusters, in_scope["lang"].to_numpy())
    topic_purity = analysis.purity_table(clusters, in_scope["topic"].to_numpy())
    rows.append({
        "representation": name,
        "k": 12,
        "silhouette": round(analysis.silhouette(coords, clusters), 3),
        "homog(topic)": round(topic.homogeneity, 3),
        "homog(lang)": round(lang.homogeneity, 3),
        "purity(topic)": round(topic.purity, 3),
        "purity(lang)": round(lang.purity, 3),
        "clusters >=80% one language": f"{lang_purity['n_pure_80']}/{lang_purity['n_clusters']}",
        "clusters >=80% one topic": f"{topic_purity['n_pure_80']}/{topic_purity['n_clusters']}",
    })

hdb = HDBSCAN(min_cluster_size=40, metric="euclidean").fit_predict(umap10)
hdb_topic = analysis.label_metrics(hdb, in_scope["topic"].to_numpy())
hdb_lang = analysis.label_metrics(hdb, in_scope["lang"].to_numpy())
hdb_lang_purity = analysis.purity_table(hdb, in_scope["lang"].to_numpy())
hdb_topic_purity = analysis.purity_table(hdb, in_scope["topic"].to_numpy())
rows.append({
    "representation": "UMAP-10 + HDBSCAN",
    "k": int(len(set(hdb)) - (1 if (hdb < 0).any() else 0)),
    "silhouette": round(analysis.silhouette(umap10, hdb), 3),
    "homog(topic)": round(hdb_topic.homogeneity, 3),
    "homog(lang)": round(hdb_lang.homogeneity, 3),
    "purity(topic)": round(hdb_topic.purity, 3),
    "purity(lang)": round(hdb_lang.purity, 3),
    "clusters >=80% one language": f"{hdb_lang_purity['n_pure_80']}/{hdb_lang_purity['n_clusters']}",
    "clusters >=80% one topic": f"{hdb_topic_purity['n_pure_80']}/{hdb_topic_purity['n_clusters']}",
})

comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
comparison

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.2))
x = np.arange(len(comparison))
ax.bar(x - 0.2, comparison["homog(lang)"], width=0.4, label="language", color="#d62728")
ax.bar(x + 0.2, comparison["homog(topic)"], width=0.4, label="topic", color="#1f77b4")
ax.set_xticks(x)
ax.set_xticklabels(comparison["representation"], rotation=20, ha="right")
ax.set_ylabel("homogeneity (share of label entropy explained)")
ax.set_ylim(0, 1)
ax.set_title("What the clusters explain, k = 12, MiniLM embeddings")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p1_representation_comparison.png", dpi=120)
plt.show()

# %% [markdown]
# The table reads the same way in every row: whatever representation is clustered, the partition matches the
# **topic** labels and is blind to the language labels — homogeneity on language is at the level of noise
# (0.006–0.025 against a null that is close to zero by construction).
#
# Two traps are worth pointing at:
#
# * **Silhouette is not comparable across representations.** UMAP-10 reports 0.69 where PCA-50 reports 0.23,
#   while the topic agreement is slightly *worse* (0.60 against 0.64). UMAP optimises for the separation it
#   then scores highly on. Choosing a representation by silhouette would pick the one that learns the least.
# * **The language-centred row changes nothing** (0.639 against 0.635). In a language-dominated space that
#   transformation is the standard fix; here there is no language offset left to remove, which is
#   independent confirmation of §2.
#
# HDBSCAN on UMAP-10 is the best configuration for discovery — 28 clusters, 84% topic purity, and 24 of them
# more than 80% one topic — and it needed no `k`. That is the configuration this project would ship if the
# goal were exploration rather than routing.
#
# ## 5. How many topics are there, and what are they?
#
# `k` was fixed at 12 because the ground truth has 12 scenarios. A real hotline has no such number, so the
# usual search is a silhouette sweep. Here it is on PCA-50, with the language-centred representation plotted
# for comparison.

# %%
ks = list(range(4, 25))
sweep = {"PCA-50": [], "PCA-50, language-centred": []}
for name, coords in (("PCA-50", pca50),
                     ("PCA-50, language-centred", representations["PCA-50, language-centred"])):
    for k in ks:
        sweep[name].append(analysis.silhouette(coords, kmeans(coords, k)))

fig, ax = plt.subplots()
for name, values in sweep.items():
    ax.plot(ks, values, marker="o", ms=3, label=name)
ax.axvline(12, color="grey", ls="--", lw=1)
ax.set_xlabel("k")
ax.set_ylabel("silhouette (cosine)")
ax.set_title("Choosing k by silhouette")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p1_silhouette_vs_k.png", dpi=120)
plt.show()

print("best k on PCA-50:", ks[int(np.argmax(sweep["PCA-50"]))],
      f"(silhouette {max(sweep['PCA-50']):.3f})")

# %% [markdown]
# The curve rises to about 0.23 at twelve clusters and then wanders between 0.23 and 0.25 all the way to
# twenty-four, with a nominal maximum at 17 (0.246) that means nothing: neighbouring values of `k` differ by
# less than 0.01, and the whole span from `k = 8` to `k = 20` is 0.186 to 0.246. There is no elbow to find. A
# silhouette ranks 17 a hair above 12 while both describe partitions of the same quality, which is the second
# reason to fix `k` from domain knowledge — twelve queues the hotline staffs — rather than from a score.
#
# The language-centred curve lying on top of the original is the same statement as the language-centred row in
# §4, and it is the reason stage 3 tests other encoders instead of other preprocessing.
#
# Finally, the discovered topics themselves. Each cluster below is named by its three medoid messages — the
# sentences closest to the cluster centre — because that is what an analyst would read.

# %%
clusters = kmeans(pca50, 12)
centroids = np.vstack([pca50[clusters == c].mean(axis=0) for c in range(12)])

discovered = []
for c in range(12):
    members = np.where(clusters == c)[0]
    distances = np.linalg.norm(pca50[members] - centroids[c], axis=1)
    medoids = members[np.argsort(distances)[:3]]
    langs_c = in_scope.iloc[members]["language"].value_counts()
    topics_c = in_scope.iloc[members]["topic"].value_counts()
    discovered.append({
        "cluster": c,
        "size": len(members),
        "dominant language": f"{langs_c.index[0]} ({langs_c.iloc[0] / len(members):.0%})",
        "dominant topic": f"{topics_c.index[0]} ({topics_c.iloc[0] / len(members):.0%})",
        "medoid 1": in_scope.iloc[medoids[0]]["text"][:48],
        "medoid 2": in_scope.iloc[medoids[1]]["text"][:48],
        "medoid 3": in_scope.iloc[medoids[2]]["text"][:48],
    })

discovered_frame = pd.DataFrame(discovered).set_index("cluster")
print(discovered_frame[["size", "dominant language", "dominant topic"]].to_string())
discovered_frame

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
composition = pd.crosstab(clusters, in_scope["lang"])
bottom = np.zeros(len(composition))
for lang in langs:
    if lang in composition:
        ax.bar(composition.index, composition[lang], bottom=bottom,
               color=LANG_COLORS[lang], label=lang)
        bottom += composition[lang].to_numpy()
ax.set_xlabel("cluster")
ax.set_ylabel("messages")
ax.set_title("Cluster composition by language (k = 12, PCA-50)")
ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(REPORTS / "p1_cluster_composition.png", dpi=120)
plt.show()

# %% [markdown]
# Every bar has the same six-colour recipe, close to the one-sixth each language would get under balanced
# sampling. A topic cluster here is a *topic in six languages at once*, which is what a routing system wants
# and precisely what the thesis denies is possible.
#
# ## What stage 1 establishes
#
# * The nearest neighbour of a message is a translation 55% of the time and shares its topic 87% of the time;
#   it is in the same language 31% of the time.
# * The six language centroids are nearly parallel (cosine 0.85–0.99), so language behaves like a small
#   perturbation rather than an offset. Removing it changes nothing.
# * PCA and UMAP produce the same partition. UMAP's much higher silhouette reflects what UMAP optimises for,
#   not a better clustering; at `k = 12` it agrees with the topics slightly *less* than plain PCA does.
# * At the ground-truth `k`, the clustering explains the topics (homogeneity 0.64) and is blind to language
#   (0.015), with 8 of 12 clusters more than 80% one topic and none more than 80% one language.
#
# So for this encoder the thesis is **false**, and it is false in the most complete way available: not by a
# small margin, but with the language signal at noise level. That makes the thesis an empirical question
# about the encoder rather than a fact about multilingual text, and stage 3 settles it: the same pipeline on
# an encoder that was never sentence-tuned puts 98% of nearest neighbours in the same language and returns
# six clusters that are exactly the six languages. The claim is true — for a different model.
#
# The rest of the project therefore treats the aligned encoder as the deployed one (it is the one that makes
# the hotline work) and keeps asking the operational questions: does everyone get routed equally well, and
# what happens when the city changes.

# %%
RESULTS.joinpath("stage1.json").write_text(json.dumps({
    "n_messages": int(len(in_scope)),
    "nn": {
        "mean_cosine": round(float(nn_sim.mean()), 4),
        "same_language": round(float(same_lang.mean()), 4),
        "same_topic": round(float(same_topic.mean()), 4),
        "translation": round(float(translation.mean()), 4),
    },
    "pca50_explained": round(float(explained[-1]), 4),
    "language_centroid_offdiag": {"min": round(float(off_diagonal.min()), 4),
                                  "max": round(float(off_diagonal.max()), 4),
                                  "mean": round(float(off_diagonal.mean()), 4)},
    "comparison": comparison.to_dict(orient="records"),
    "best_k_by_silhouette": int(ks[int(np.argmax(sweep["PCA-50"]))]),
}, indent=2))
print("saved results/stage1.json")
