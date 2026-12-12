# %% [markdown]
# # Stage 4 — The routing API, and what happens when the city changes
#
# Stages 1–3 established that the embedding space is organised by language. A hotline still has to route
# messages today, so this stage builds the thing that runs: a small HTTP service with a topic classifier, a
# language identifier, an abstention rule, and a drift monitor. Everything below calls the code in
# `src/routing_service.py` — the same file that can be started with `python src/routing_service.py`.
#
# The design decisions that matter, and why:
#
# * **Language identification is not routing.** §3 showed that a topic model trained across languages works,
#   but a cluster-then-label router does not. The service detects language explicitly, because the
#   diagnostics have to be per language: an aggregate accuracy hides a queue where one community's messages
#   always go to a human.
# * **Abstention has two triggers.** Low probability catches a message between two known topics; high
#   novelty catches a message outside everything ever seen. A new topic usually arrives with *high*
#   confidence — it looks like one old topic — so probability alone cannot catch it.
# * **Drift is measured on two surfaces.** The embedding distribution moves when the input moves; the
#   queue distribution moves when the output moves. §4 shows a case where one moves and the other does not,
#   which is why both are monitored.

# %%
import json
import sys
import unicodedata
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# The notebook runs from notebooks/ and dev_run.py from the project root; both must find src/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import prepare_data  # noqa: E402
import routing_service as rs  # noqa: E402

SEED = 42
np.random.seed(SEED)
REPORTS = prepare_data.ROOT / "reports"
RESULTS = prepare_data.ROOT / "results"
REPORTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize": (7.6, 4.2), "axes.grid": True, "grid.alpha": 0.3})

frame, emb = prepare_data.load("massive", "minilm")
in_scope = frame["split"].to_numpy() == "in_scope"
held_out = ~in_scope

texts = frame["text"].to_numpy()
langs = frame["lang"].to_numpy()
topics = frame["topic"].to_numpy()

# Training and evaluation use in-scope rows only. The six held-out scenarios must stay unseen, otherwise the
# "new topic" stream of §5 is not new: the router would recognise it. (The first version of this notebook made
# exactly that mistake, and the abstention curve looked excellent for it.)
scope_rows = np.where(frame["split"].to_numpy() == "in_scope")[0]
train_idx, test_idx = train_test_split(scope_rows, test_size=0.30, random_state=SEED,
                                       stratify=pd.Series(topics[scope_rows] + "|" + langs[scope_rows]))
fit_idx, val_idx = train_test_split(train_idx, test_size=0.25, random_state=SEED,
                                    stratify=pd.Series(topics[train_idx] + "|" + langs[train_idx]))
print(f"fit {len(fit_idx)} | validation {len(val_idx)} | test {len(test_idx)}")

# %% [markdown]
# ## 1. Choosing the two thresholds
#
# Both thresholds trade coverage for precision, and the hotline has a staffed human queue of finite size —
# so the operating point is a coverage budget, not a wish. The rule used here: the largest routed accuracy
# among configurations that keep at least 85% of traffic automatic, chosen on validation data and reported
# on test data.

# %%
def tune_thresholds(fit_idx: np.ndarray, val_idx: np.ndarray) -> tuple[float, float, pd.DataFrame]:
    """Grid over both thresholds, scored once on validation vectors.

    The two scores are computed a single time and each grid point is a mask over them; re-running
    inference 63 times would give the same answer more slowly.
    """
    probe = rs.Router(confidence_threshold=0.0, novelty_threshold=1.0)
    probe.fit(texts[fit_idx], emb[fit_idx], langs[fit_idx], topics[fit_idx])

    proba = probe.classifier.predict_proba(emb[val_idx])
    confidence = proba.max(axis=1)
    novelty = probe._novelty(emb[val_idx])
    predicted = probe.classifier.classes_[proba.argmax(axis=1)]
    truth = topics[val_idx]

    grid = []
    for conf in np.arange(0.30, 0.71, 0.05):
        for nov in np.arange(0.40, 0.71, 0.05):
            auto = (confidence >= conf) & (novelty <= nov)
            if auto.mean() < 0.85:
                continue
            grid.append({"confidence": round(float(conf), 2), "novelty": round(float(nov), 2),
                         "coverage": float(auto.mean()),
                         "routed accuracy": float((predicted[auto] == truth[auto]).mean())})
    table = pd.DataFrame(grid)
    best = table.sort_values(["routed accuracy", "coverage"], ascending=False).iloc[0]
    return float(best["confidence"]), float(best["novelty"]), table


conf_t, nov_t, grid = tune_thresholds(fit_idx, val_idx)
print(f"chosen: confidence >= {conf_t:.2f}, novelty <= {nov_t:.2f}")

router = rs.Router(confidence_threshold=conf_t, novelty_threshold=nov_t)
router.fit(texts[fit_idx], emb[fit_idx], langs[fit_idx], topics[fit_idx])

decisions = router.decide_many(texts[test_idx].tolist(), emb[test_idx])
queues = np.array([d.queue for d in decisions])
auto = queues != "human_review"
overall = pd.Series({
    "coverage (auto-routed)": float(auto.mean()),
    "accuracy on auto-routed": float((queues[auto] == topics[test_idx][auto]).mean()),
    "accuracy if every message routed": float((np.array([d.topic for d in decisions]) == topics[test_idx]).mean()),
    "human review queue size": int((~auto).sum()),
})
overall.round(3).to_frame()

# %% [markdown]
# ## 2. The service, over HTTP
#
# The API is a real socket server: the notebook starts it in a thread, then calls it with `urllib` — the
# same request `curl` would send. Three calls are shown: an in-scope message, a Japanese message, and a
# message about a topic the router has never seen.

# %%
from sentence_transformers import SentenceTransformer

ENCODER = SentenceTransformer(prepare_data.MODELS["minilm"])

def encode(texts: list[str]) -> np.ndarray:
    return ENCODER.encode(list(texts), normalize_embeddings=True,
                          convert_to_numpy=True).astype(np.float32)


monitor = rs.DriftMonitor(reference_emb=emb[fit_idx], window=100, alpha=0.01)
httpd, thread, base = rs.serve(router, monitor, encode, port=0)
print("service at", base)


def call(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=data,
                                     headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


print(call("/health"))
for message in ["set an alarm for seven tomorrow morning",
                "明日の朝七時にアラームをセットして",
                "I need a refund for the missed bin collection on my street"]:
    print("\n>", message)
    print(json.dumps(call("/route", {"text": message})["decision"], ensure_ascii=False, indent=2))
print("\n", call("/stats"))

# %% [markdown]
# The third message is the interesting one: a genuine complaint about a service the hotline has no queue for.
# The router names the closest queue it has (`email`) with confidence 0.45 — under the operating threshold — so
# the message goes to a human. Its novelty score (0.54) is *not* what caught it, and that is the point of
# having two triggers: a novelty threshold tight enough to catch this message would also catch a third of
# ordinary traffic, while the confidence trigger alone misses the new topic that resembles an old queue. §5
# measures both failure modes.
#
# ## 3. Who gets sent to a human
#
# An average accuracy hides the distributional question, which is the one a duty manager cares about. The
# table below is per language: accuracy among auto-routed messages, and how much of that language's traffic
# ends up in the human queue.

# %%
dec = pd.DataFrame([d.as_dict() for d in decisions])
dec["true_topic"] = topics[test_idx]
dec["language_code"] = langs[test_idx]

rows = []
for code, group in dec.groupby("language_code"):
    routed = group[group["queue"] != "human_review"]
    rows.append({
        "language": code,
        "messages": len(group),
        "auto-routed": float(len(routed) / len(group)),
        "accuracy (auto)": float((routed["queue"] == routed["true_topic"]).mean()),
        "accuracy (all)": float((group["topic"] == group["true_topic"]).mean()),
        "mean confidence": float(group["confidence"].mean()),
        "mean novelty": float(group["novelty"].mean()),
    })
per_lang = pd.DataFrame(rows).set_index("language").round(3)
per_lang

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))
axes[0].bar(per_lang.index, per_lang["accuracy (all)"], color="#1f77b4")
axes[0].axhline(1 / 12, color="k", ls="--", lw=1)
axes[0].set_ylim(0, 1)
axes[0].set_title("Topic accuracy, all messages")
axes[0].set_ylabel("accuracy")
axes[1].bar(per_lang.index, 1 - per_lang["auto-routed"], color="#d62728")
axes[1].set_title("Share of each language sent to human review")
axes[1].set_ylabel("share")
fig.tight_layout()
fig.savefig(REPORTS / "p4_per_language.png", dpi=120)
plt.show()

# %% [markdown]
# ## 4. Abstention as a budget: coverage against accuracy, and does it catch a new topic?
#
# A threshold is easier to defend as a curve than as a number. Sweeping the confidence threshold traces the
# usual coverage–accuracy trade-off. The new-topic curve is the one that matters: for each threshold, what
# share of the six held-out scenarios' messages is correctly sent to a human instead of being forced into
# an existing queue?

# %%
rows = []
for conf in np.arange(0.25, 0.81, 0.05):
    probe = rs.Router(confidence_threshold=float(conf), novelty_threshold=nov_t)
    probe.classifier = router.classifier
    probe.language_id = router.language_id
    probe.train_emb, probe.train_topics = router.train_emb, router.train_topics

    d_in = probe.decide_many(texts[test_idx].tolist(), emb[test_idx])
    q_in = np.array([d.queue for d in d_in])
    auto_in = q_in != "human_review"

    ood = np.where(held_out)[0]
    d_out = probe.decide_many(texts[ood].tolist(), emb[ood])
    q_out = np.array([d.queue for d in d_out])

    rows.append({
        "confidence threshold": round(float(conf), 2),
        "coverage on known topics": float(auto_in.mean()),
        "accuracy on auto-routed": float((q_in[auto_in] == topics[test_idx][auto_in]).mean()),
        "new topic sent to human": float((q_out == "human_review").mean()),
        "new topic silently misrouted": float((q_out != "human_review").mean()),
    })

budget = pd.DataFrame(rows)
budget

# %%
fig, ax = plt.subplots()
ax.plot(budget["coverage on known topics"], budget["accuracy on auto-routed"],
        marker="o", ms=4, label="accuracy of auto-routed", color="#1f77b4")
ax.plot(budget["coverage on known topics"], budget["new topic sent to human"],
        marker="s", ms=4, label="new topic caught", color="#2ca02c")
for _, row in budget.iloc[::3].iterrows():
    ax.annotate(f"{row['confidence threshold']:.2f}",
                (row["coverage on known topics"], row["accuracy on auto-routed"]),
                fontsize=7, xytext=(3, -9), textcoords="offset points")
ax.set_xlabel("coverage: share of known-topic traffic auto-routed")
ax.set_ylabel("share")
ax.set_title("The abstention budget")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p4_abstention.png", dpi=120)
plt.show()

# %% [markdown]
# The two curves pull against each other, and the label next to each point is the confidence threshold. At the
# operating point chosen above (0.50) 88% of known traffic is automatic and 62% of a new topic reaches a
# human. Pushing the threshold to 0.80 catches 88% of the new topic and gives away a third of ordinary
# traffic to staff. The value of the curve is that the trade is explicit and can be bought, rather than being
# decided by whoever picked 0.5.
#
# ## 5. Drift: new slang and a new topic
#
# Two synthetic streams are pushed through the same monitor, plus a stationary control:
#
# * **stationary** — held-out in-scope traffic, unchanged;
# * **slang** — the same traffic after a register shift (§5.1);
# * **new topic** — the six held-out scenarios, which the router has never seen.
#
# The monitor is the two-sample test from `routing_service`: a 100-message window, RBF-MMD on a 32-component
# PCA projection, threshold at the 99th percentile of the null distribution built by resampling the reference
# data. The queue distribution is tracked separately with PSI.
#
# **Slang has to be simulated, and that is a limitation of the whole exercise** — nobody can wait for a real
# language change. The transformation is deliberately ordinary: lowercase, diacritics dropped, punctuation
# gone, a handful of per-language abbreviations, stretched vowels. If the monitor cannot see that, it will
# not see the real thing either.

# %%
SLANG = {
    "en-US": {"please": "pls", "you": "u", "tomorrow": "tmrw", "because": "bc", "okay": "ok",
              "thanks": "thx", "what": "wut", "going to": "gonna", "want to": "wanna", "cannot": "cant"},
    "de-DE": {"bitte": "bidde", "danke": "thx", "morgen": "morgn", "nicht": "nich", "was": "watt",
              "heute": "heud", "haben": "hab", "und": "un", "ist": "is"},
    "es-ES": {"por favor": "xfa", "gracias": "grax", "mañana": "mañ", "porque": "xq", "que": "qe",
              "hola": "wenas", "vale": "venga", "tengo": "tngo", "para": "pa"},
    "fr-FR": {"s'il vous plaît": "stp", "merci": "mrc", "demain": "dem1", "parce que": "pcq",
              "bonjour": "slt", "oui": "ouais", "je": "j", "pour": "pr"},
    "ru-RU": {"пожалуйста": "пж", "спасибо": "спс", "завтра": "завтро", "сегодня": "седня",
              "что": "чё", "сейчас": "щас", "нормально": "норм", "привет": "прив", "это": "эт"},
    "ja-JP": {"お願いします": "おねがい", "ありがとう": "あざす", "明日": "あした", "今日": "きょう",
              "ください": "くだされ", "です": "っす", "ます": "ます"},
}


LATIN_SCRIPT = {"en-US", "de-DE", "es-ES", "fr-FR"}


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def make_slang(text: str, lang: str, stretch: bool = True) -> str:
    # Diacritics are dropped only for Latin-script languages. Applying the same trick to Cyrillic
    # decomposes й into и + a combining mark and turns real words into non-words, which would make the
    # simulated drift an artefact of the simulation.
    out = text.lower()
    if lang in LATIN_SCRIPT:
        out = strip_diacritics(out)
    for word, replacement in SLANG.get(lang, {}).items():
        out = out.replace(word, replacement)
    out = "".join(ch for ch in out if ch not in ".,;:!?¡¿'\"")
    if stretch:
        out = out.replace("oo", "ooo").replace("ee", "eee")
    return out.strip()


examples = [("en-US", "set an alarm for seven tomorrow morning, please"),
            ("de-DE", "Erinnere mich bitte morgen an den Termin"),
            ("ru-RU", "Пожалуйста, напомни мне завтра")]
for lang, text in examples:
    print(f"{lang}: {text!r}\n      -> {make_slang(text, lang)!r}")

# %% [markdown]
# ### 5.1 The streams

# %%
stream_size = 1000
rng = np.random.default_rng(SEED)

stationary_idx = rng.choice(test_idx, size=stream_size, replace=True)
stationary = {"texts": texts[stationary_idx].tolist(), "vecs": emb[stationary_idx],
              "topics": topics[stationary_idx], "langs": langs[stationary_idx]}

slang_idx = rng.choice(test_idx, size=stream_size, replace=True)
slang_texts = [make_slang(t, l) for t, l in zip(texts[slang_idx], langs[slang_idx])]
slang = {"texts": slang_texts, "vecs": encode(slang_texts), "topics": topics[slang_idx],
         "langs": langs[slang_idx]}

ood_idx = np.where(held_out)[0]
ood_idx = rng.choice(ood_idx, size=stream_size, replace=True)
new_topic = {"texts": texts[ood_idx].tolist(), "vecs": emb[ood_idx], "topics": topics[ood_idx],
             "langs": langs[ood_idx]}

for name, stream in (("stationary", stationary), ("slang", slang), ("new topic", new_topic)):
    print(f"{name:11s} vector norm {np.linalg.norm(stream['vecs'], axis=1).mean():.3f} | "
          f"first text: {stream['texts'][0][:60]!r}")

# %% [markdown]
# ### 5.2 Running the monitor

# %%
REFERENCE_QUEUES = np.array([d.queue for d in router.decide_many(
    texts[fit_idx].tolist(), emb[fit_idx])])
REFERENCE_SHARE = pd.Series(REFERENCE_QUEUES).value_counts(normalize=True).to_dict()
# Textbook PSI cut-offs assume large samples; a 100-message window over thirteen possible queues does not
# have them. The cut-off is calibrated on resampled reference windows, like the MMD threshold.
PSI_CUT = rs.psi_threshold(REFERENCE_QUEUES, window=100, alpha=0.01)
print(f"calibrated PSI threshold for a 100-message window: {PSI_CUT:.3f} "
      f"(textbook 'action' level 0.25)")


def run_stream(stream: dict, router: rs.Router, reference_emb: np.ndarray, window: int = 100,
               alpha: float = 0.01) -> dict:
    monitor = rs.DriftMonitor(reference_emb=reference_emb, window=window, alpha=alpha)
    reference_share = REFERENCE_SHARE

    decisions = router.decide_many(stream["texts"], stream["vecs"])
    queues = np.array([d.queue for d in decisions])
    confidences = np.array([d.confidence for d in decisions])

    results, psi_values = [], []
    for start in range(0, len(stream["texts"]) - window + 1, window):
        block_vecs = stream["vecs"][start:start + window]
        for row in block_vecs:
            outcome = monitor.push(row)
            if outcome is not None:
                results.append(outcome)
        block_queues = queues[start:start + window]
        share = pd.Series(block_queues).value_counts(normalize=True).to_dict()
        psi_values.append(rs.psi(reference_share, share))

    # Two accuracies, because a hotline sees both: end-to-end (an abstention is a message the citizen
    # waited for and a human had to read) and on the auto-routed subset (how good the automatic decision is
    # when it makes one).
    accuracy = np.array([np.mean(queues[i:i + window] == stream["topics"][i:i + window])
                         for i in range(0, len(queues), window)])
    accuracy_auto = []
    for i in range(0, len(queues), window):
        block = slice(i, i + window)
        routed = queues[block] != "human_review"
        accuracy_auto.append(float(np.mean(queues[block][routed] == stream["topics"][block][routed]))
                             if routed.any() else np.nan)

    return {"monitor": monitor, "results": pd.DataFrame(results), "psi": psi_values,
            "accuracy": accuracy, "accuracy_auto": np.array(accuracy_auto),
            "queues": queues, "confidences": confidences,
            "abstain": float(np.mean(queues == "human_review"))}


runs = {}
for name, stream in (("stationary", stationary), ("slang", slang), ("new topic", new_topic)):
    runs[name] = run_stream(stream, router, emb[fit_idx])
    first = runs[name]["results"].query("alarm")["n"]
    print(f"{name:11s} windows {len(runs[name]['results']):2d} | alarms "
          f"{int(runs[name]['results']['alarm'].sum()):2d} | first alarm at window "
          f"{int(first.iloc[0]) if len(first) else '-'} | "
          f"accuracy {runs[name]['accuracy'].mean():.3f} "
          f"(auto {np.nanmean(runs[name]['accuracy_auto']):.3f}) | "
          f"abstain {runs[name]['abstain']:.1%}")

# %%
fig, ax = plt.subplots(figsize=(8.4, 4.2))
for name, color in (("stationary", "#7f7f7f"), ("slang", "#ff7f0e"), ("new topic", "#d62728")):
    results = runs[name]["results"]
    ax.plot(results["n"], results["ratio"], marker="o", ms=3, label=name, color=color)
ax.axhline(1.0, color="k", ls="--", lw=1, label="threshold (99th percentile of the null)")
ax.set_xlabel("window of 100 messages")
ax.set_ylabel("MMD² / threshold")
ax.set_title("Embedding drift: three streams through the same monitor")
ax.legend()
fig.tight_layout()
fig.savefig(REPORTS / "p4_drift_mmd.png", dpi=120)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(8.4, 4.2))
for name, color in (("stationary", "#7f7f7f"), ("slang", "#ff7f0e"), ("new topic", "#d62728")):
    ax.plot(np.arange(1, len(runs[name]["psi"]) + 1), runs[name]["psi"], marker="o", ms=3,
            label=name, color=color)
ax.axhline(PSI_CUT, color="k", ls="--", lw=1,
            label=f"calibrated threshold {PSI_CUT:.2f} (99th percentile of the null)")
ax.axhline(0.25, color="k", ls=":", lw=1, label="textbook 0.25 (too low for a 100-message window)")
ax.set_xlabel("window of 100 messages")
ax.set_ylabel("PSI of the queue distribution")
ax.set_title("Output drift: the same streams, measured on routing decisions")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(REPORTS / "p4_drift_psi.png", dpi=120)
plt.show()

# %%
summary = pd.DataFrame({
    name: {
        "windows": len(run["results"]),
        "alarms (MMD)": int(run["results"]["alarm"].sum()),
        "alarms (PSI)": int(np.sum(np.asarray(run["psi"]) > PSI_CUT)),
        "mean MMD ratio": float(run["results"]["ratio"].mean()),
        "max PSI": float(np.max(run["psi"])),
        "accuracy (end to end)": float(run["accuracy"].mean()),
        "accuracy (auto-routed only)": float(np.nanmean(run["accuracy_auto"])),
        "abstention": run["abstain"],
        "mean confidence": float(run["confidences"].mean()),
    }
    for name, run in runs.items()
}).round(3)
summary

# %% [markdown]
# ### 5.3 Which signal caught which drift
#
# Read the summary together with the two figures. Three drifts, three different signatures.
#
# * **New topic** — 10 alarms out of 10 windows on both surfaces, from the first window, with a mean MMD
#   ratio of 2.1 and a queue mixture that moves by PSI 4.3. The router has genuinely never seen these
#   scenarios, so accuracy against their labels is zero by construction; the useful number is that **64% of
#   them go to a human**. The other 36% are silently filed under an old queue with enough confidence to pass
#   — which is the case the abstention rule exists to reduce, and cannot eliminate.
# * **Slang** — MMD never fires (mean ratio 0.44), PSI fires in 3 windows of 10, and the router's *decisions*
#   stay mostly right: accuracy on auto-routed traffic falls only from 0.944 to 0.933. What changes is
#   willingness: abstention doubles from 10.1% to 19.6%, end-to-end accuracy falls from 0.849 to 0.750, and
#   mean confidence drops from 0.821 to 0.768. A register shift therefore converts into **staff cost**, not
#   into wrong automatic decisions — but only because the abstention rule is doing its job. Turn it off and
#   the same shift becomes misrouting.
# * **Stationary** — nothing fires, and the maximum PSI is 0.225. The calibrated null at this window size is
#   0.28, close enough to the textbook 0.25 that either would have worked here. That is a coincidence of this
#   queue distribution rather than a law: the null depends on how many queues the model actually uses and on
#   the window size, which is exactly why the notebook computes it instead of quoting it.
#
# The asymmetry is the operational finding of this stage: **input drift and output drift are different
# events, and the one that harms citizens is the output one.** The observable that tracked the slang damage
# most faithfully was not a distribution statistic at all — it was confidence (0.821 → 0.768) and the
# abstention rate.
#
# ### 5.4 Cheap mitigation: teach the router the slang
#
# Before reaching for a retraining pipeline, the obvious test: does one augmented copy per training message
# recover any of the loss? The augmented copy uses only the transformation above — no new labels, no new data.
#
# The answer below is deliberately small, and the reason is §5.3: the drift was mild enough that there was
# little to recover. The interesting column is the third one, which is how much of the *human review load* the
# augmentation removes.

# %%
aug_texts = [make_slang(t, l) for t, l in zip(texts[fit_idx], langs[fit_idx])]
aug_vecs = encode(aug_texts)

router_aug = rs.Router(confidence_threshold=conf_t, novelty_threshold=nov_t)
router_aug.fit(list(texts[fit_idx]) + aug_texts, np.vstack([emb[fit_idx], aug_vecs]),
               list(langs[fit_idx]) + list(langs[fit_idx]),
               list(topics[fit_idx]) + list(topics[fit_idx]))


def topic_accuracy(model, stream_texts, stream_vecs, truth) -> float:
    predicted = np.array([d.topic for d in model.decide_many(list(stream_texts), stream_vecs)])
    return float(np.mean(predicted == truth))


def abstention(model, stream_texts, stream_vecs) -> float:
    queues = np.array([d.queue for d in model.decide_many(list(stream_texts), stream_vecs)])
    return float(np.mean(queues == "human_review"))


mitigation = pd.DataFrame({
    "baseline router": {
        "clean test accuracy": topic_accuracy(router, texts[test_idx].tolist(), emb[test_idx],
                                              topics[test_idx]),
        "slang stream accuracy": topic_accuracy(router, slang["texts"], slang["vecs"], slang["topics"]),
        "slang stream sent to human": abstention(router, slang["texts"], slang["vecs"]),
    },
    "with slang augmentation": {
        "clean test accuracy": topic_accuracy(router_aug, texts[test_idx].tolist(), emb[test_idx],
                                              topics[test_idx]),
        "slang stream accuracy": topic_accuracy(router_aug, slang["texts"], slang["vecs"], slang["topics"]),
        "slang stream sent to human": abstention(router_aug, slang["texts"], slang["vecs"]),
    },
}).round(3)
mitigation

# The register shift is not neutral across languages: accuracy per language, clean traffic against slang.
by_lang = []
for lang in sorted(set(slang["langs"])):
    mask = slang["langs"] == lang
    clean_mask = langs[test_idx] == lang
    by_lang.append({
        "language": lang,
        "clean accuracy": topic_accuracy(router, texts[test_idx][clean_mask].tolist(),
                                         emb[test_idx][clean_mask], topics[test_idx][clean_mask]),
        "slang accuracy": topic_accuracy(router, [t for t, m in zip(slang["texts"], mask) if m],
                                         slang["vecs"][mask], slang["topics"][mask]),
    })
by_lang = pd.DataFrame(by_lang).set_index("language").round(3)
by_lang["change"] = (by_lang["slang accuracy"] - by_lang["clean accuracy"]).round(3)
by_lang

# %% [markdown]
# ## What stage 4 establishes
#
# * With a coverage budget of 88%, the service routes in-scope traffic at 0.936 and sends 12% to a human.
#   The per-language picture is **not uniform, and it fails in two different ways**:
#
#   | language | auto-routed | accuracy (auto) | accuracy (end to end) |
#   |---|---|---|---|
#   | German | 81% | 0.949 | **0.852** |
#   | English | 90% | 0.938 | 0.903 |
#   | Spanish | 93% | 0.930 | 0.889 |
#   | French | 87% | 0.952 | 0.884 |
#   | Japanese | 88% | 0.926 | 0.880 |
#   | Russian | 89% | **0.922** | 0.875 |
#
#   German pays in **staff time** — one message in five goes to a human — while Japanese and Russian pay in
#   **wrong automatic decisions**, at the two lowest auto-routed accuracies. End to end, German is still the
#   worst-served language at 0.852, which is the same language that sat furthest from the others in stages 1
#   and 3. Abstention moved the cost from errors to labour; it did not remove it.
# * A new topic is detectable in the first window on both surfaces. Slang is detectable only as a change in
#   the router's confidence and abstention, and it costs coverage rather than accuracy. Both monitors are
#   needed, and neither is expensive.
# * Thresholds have to be calibrated on reference data. The calibrated PSI null at 100 messages is 0.28 —
#   near the textbook 0.25 in this case, but derived rather than assumed, and it moves with the number of
#   queues and the window size.
# * Augmenting the training data with slang copies recovers two thirds of the slang loss (0.835 → 0.855 of
#   the clean 0.880) and cuts the slang human-review load from 19.6% to 14.9%, at a cost of 0.7 points of
#   clean accuracy. Cheap, and not a substitute for monitoring: it fixes a drift you have already identified.
#
# The honest limitations: the streams are simulated, the corpus is requests to an assistant rather than
# complaints, and a 100-message window at real hotline volumes is minutes of traffic — fast enough to matter,
# short enough to be noisy.

# %%
httpd.shutdown()
RESULTS.joinpath("stage4.json").write_text(json.dumps({
    "overall": {k: float(v) for k, v in overall.items()},
    "thresholds": {"confidence": conf_t, "novelty": nov_t},
    "per_language": per_lang.to_dict(orient="index"),
    "budget": budget.to_dict(orient="records"),
    "drift": summary.to_dict(),
    "mitigation": mitigation.to_dict(),
}, indent=2))
print("saved results/stage4.json")
