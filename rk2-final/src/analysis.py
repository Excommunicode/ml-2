"""Shared measurements for the rk2-final notebooks.

Kept out of the notebooks because two of them compute the same numbers and a divergence between them
would be a bug nobody notices. Everything here is pure numpy/pandas/sklearn.

The important design decision is *which* score answers "do clusters follow language or meaning?".

* **Purity** (majority vote inside each cluster) is readable but grows with the number of clusters, so
  it can only compare clusterings with the same ``k``.
* **Homogeneity** ``1 - H(label | cluster) / H(label)`` is the fraction of a label's entropy the
  clustering explains. Unlike raw mutual information it does not reward a label for simply having more
  categories, which matters here because there are twice as many topics as languages.
* **ARI** is chance-corrected but still favours many small clusters.

So a claim like "language wins" has to hold on all three, at the same ``k``, and survive a permutation
null. :func:`label_metrics` returns all of them together, on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score, completeness_score, homogeneity_score,
                             normalized_mutual_info_score, silhouette_score, v_measure_score)
from sklearn.metrics.pairwise import cosine_distances


@dataclass
class LabelScore:
    ari: float
    homogeneity: float
    completeness: float
    v_measure: float
    nmi: float
    purity: float
    matched_accuracy: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def label_metrics(clusters: np.ndarray, labels: np.ndarray) -> LabelScore:
    """Every label-agreement score a claim might need, so the claim can be checked three ways."""
    clusters = np.asarray(clusters)
    labels = np.asarray(labels)
    mask = clusters >= 0  # HDBSCAN marks noise with -1; drop it rather than counting it as a cluster
    clusters, labels = clusters[mask], labels[mask]

    table = pd.crosstab(clusters, labels)
    counts = table.to_numpy()
    purity = float(counts.max(axis=1).sum() / counts.sum())

    # Optimal one-to-one assignment, which is the strongest possible reading of the clustering.
    rows, cols = linear_sum_assignment(-counts)
    matched = float(counts[rows, cols].sum() / counts.sum())

    return LabelScore(
        ari=adjusted_rand_score(labels, clusters),
        homogeneity=homogeneity_score(labels, clusters),
        completeness=completeness_score(labels, clusters),
        v_measure=v_measure_score(labels, clusters),
        nmi=normalized_mutual_info_score(labels, clusters),
        purity=purity,
        matched_accuracy=matched,
    )


def silhouette(emb: np.ndarray, clusters: np.ndarray, sample: int = 2000, seed: int = 42) -> float:
    mask = clusters >= 0
    if mask.sum() < 3 or len(np.unique(clusters[mask])) < 2:
        return float("nan")
    return float(silhouette_score(emb[mask], clusters[mask], metric="cosine",
                                  sample_size=min(sample, int(mask.sum())), random_state=seed))


def purity_table(clusters: np.ndarray, labels: np.ndarray, threshold: float = 0.8) -> dict:
    """How many clusters are dominated by a single label, and how unevenly sizes are distributed."""
    frame = pd.DataFrame({"cluster": clusters, "label": labels})
    frame = frame[frame["cluster"] >= 0]
    shares = frame.groupby("cluster")["label"].value_counts(normalize=True).rename("share")
    best = shares.groupby(level=0).max()
    dominant = shares.groupby(level=0).idxmax()
    return {
        "n_clusters": int(best.size),
        "share_pure": float((best >= threshold).mean()),
        f"n_pure_{int(threshold * 100)}": int((best >= threshold).sum()),
        "mean_dominance": float(best.mean()),
        "dominant_labels": [label for _, label in dominant],
        "sizes": frame["cluster"].value_counts().sort_index().tolist(),
    }


def permutation_null(clusters: np.ndarray, labels: np.ndarray, metric: str = "homogeneity",
                     n_perm: int = 200, seed: int = 42) -> np.ndarray:
    """Null distribution of a label metric under shuffled labels, for a z-score on the real value."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    out = []
    for _ in range(n_perm):
        shuffled = rng.permutation(labels)
        score = label_metrics(clusters, shuffled)
        out.append(getattr(score, metric))
    return np.asarray(out)


def language_centering(emb: np.ndarray, langs: np.ndarray) -> np.ndarray:
    """Remove each language's mean vector and re-normalise.

    A crude but honest diagnostic: if subtracting six vectors (one per language) makes topics appear,
    then those six vectors were holding most of the structure. It uses the language label, which a
    deployed system gets for free from a language identifier — but it is still a label, so this is
    presented as evidence about the geometry, not as a method.
    """
    out = np.empty_like(emb)
    for lang in np.unique(langs):
        mask = langs == lang
        centred = emb[mask] - emb[mask].mean(axis=0, keepdims=True)
        out[mask] = centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-9)
    return out


def neighbour_report(emb: np.ndarray, frame: pd.DataFrame, sample: int = 500, exclude_self: bool = True,
                     seed: int = 42) -> dict:
    """For a random sample, where do the nearest neighbours come from: same language or same topic?"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), size=min(sample, len(emb)), replace=False)
    sims = emb[idx] @ emb.T
    if exclude_self:
        sims[np.arange(len(idx)), idx] = -np.inf
    top = sims.argmax(axis=1)

    src = frame.iloc[idx].reset_index(drop=True)
    dst = frame.iloc[top].reset_index(drop=True)
    return {
        "same_language": float((src["lang"] == dst["lang"]).mean()),
        "same_topic": float((src["topic"] == dst["topic"]).mean()),
        "translation": float(((src["lang"] != dst["lang"]) & (src["intent"] == dst["intent"])).mean()),
        "mean_similarity": float(sims.max(axis=1).mean()),
    }


def top_k_translation_share(emb: np.ndarray, frame: pd.DataFrame, sample: int = 400, k: int = 10,
                            seed: int = 42) -> np.ndarray:
    """For each sampled sentence, the share of its k nearest neighbours that are translations."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), size=min(sample, len(emb)), replace=False)
    sims = emb[idx] @ emb.T
    sims[np.arange(len(idx)), idx] = -np.inf
    order = np.argpartition(-sims, k, axis=1)[:, :k]

    shares = []
    for i, row in enumerate(order):
        src = frame.iloc[idx[i]]
        near = frame.iloc[row]
        shares.append(float(((near["lang"] != src["lang"]) & (near["intent"] == src["intent"])).mean()))
    return np.asarray(shares)


def nearest_texts(emb: np.ndarray, frame: pd.DataFrame, query: np.ndarray, k: int = 5) -> pd.DataFrame:
    sims = query @ emb.T
    order = np.argsort(-sims)[:k]
    out = frame.iloc[order][["lang", "topic", "intent", "text"]].copy()
    out["cosine"] = sims[order]
    return out.reset_index(drop=True)


def contrast(emb: np.ndarray, frame: pd.DataFrame, sample: int = 400, seed: int = 42) -> dict:
    """The core comparison: is same-language-different-topic closer than same-topic-different-language?

    Both groups are drawn from the same corpus with the same marginals, so the comparison is not
    confounded by class frequency. If the first mean distance is smaller, the embedding space orders
    messages by language before meaning.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), size=min(sample, len(emb)), replace=False)
    d = cosine_distances(emb[idx], emb)

    lang = frame["lang"].to_numpy()
    topic = frame["topic"].to_numpy()
    src_lang, src_topic = lang[idx], topic[idx]

    same_lang_other_topic, same_topic_other_lang, other_both = [], [], []
    for i, row in enumerate(idx):
        same_l = lang == src_lang[i]
        same_t = topic == src_topic[i]
        same_l[row] = False
        same_t[row] = False
        m1 = same_l & ~same_t
        m2 = same_t & ~same_l
        if m1.any():
            same_lang_other_topic.append(d[i, m1].mean())
        if m2.any():
            same_topic_other_lang.append(d[i, m2].mean())
        m3 = ~same_l & ~same_t
        other_both.append(d[i, m3].mean())

    return {
        "dist_same_language_other_topic": float(np.mean(same_lang_other_topic)),
        "dist_same_topic_other_language": float(np.mean(same_topic_other_lang)),
        "dist_unrelated": float(np.mean(other_both)),
    }
