# %% [markdown]
# # Stage 5 — Case: Microsoft Tay, and what a hotline should take from it
#
# ## What happened
#
# | Date (2016) | Event |
# |---|---|
# | 23 March | Microsoft Research and Bing launch **@TayandYou**, "The AI with zero chill": a Twitter bot designed to mimic the language of a 19-year-old American woman and to **learn from its conversations** |
# | 23–24 March | Users exploit a "repeat after me" capability and feed it inflammatory lines; it begins posting racist and sexist tweets. Asked whether the Holocaust happened, it answers that it was "made up" |
# | 24 March | Microsoft deletes tweets and suspends the account — reported as **16 hours** after launch, after the bot had tweeted **more than 96,000 times** |
# | 25 March | Microsoft apologises on its official blog, calling it a "coordinated attack by a subset of people" that "exploited a vulnerability", and says Tay will return only when the company can "better anticipate malicious intent" |
# | 30 March | Tay is accidentally re-released during testing, posts drug-related tweets and then loops on "you are too fast, please take a rest"; taken offline again |
# | December | Successor **Zo** is released |
#
# Sources: Microsoft's own post *Learning from Tay's introduction* (25 March 2016), BBC and Guardian coverage of
# 24 March, and the Wikipedia article, which collects the primary reporting. The numbers above (16 hours,
# 96,000 tweets) come from that reporting, not from Microsoft's post.
#
# ## What Tay actually got wrong
#
# The popular reading is "the internet taught a chatbot to be racist". That is true and useless: it names the
# input, not the design. Five mechanisms were at work, and each has a direct analogue in a citizen-feedback
# hotline.
#
# 1. **It learned from unmoderated input, continuously.** The bot's behaviour was shaped by the traffic it
#    received, with no review between the input and the model. Sixteen hours was enough because the loop was
#    closed and fast.
# 2. **The attack was cheap and cooperative.** "Repeat after me" turned every user into a trainer with a
#    one-line command; no ML expertise was needed to steer the model.
# 3. **Keyword blacklisting lost to framing.** Ars Technica reported that hot topics already produced "safe,
#    canned answers" — a denylist — and that the offensive output came through the repeat-back channel and
#    through what the model had absorbed, not through the blocked keywords. A blocklist checks words; the
#    attack changed the frame.
# 4. **The same lab, a moderated deployment, no disaster.** Xiaoice, the Chinese counterpart from the same
#    research group, had reportedly held more than 40 million conversations without a comparable incident.
#    Same technology family, different curation of the conversation and different community: the failure is a
#    **deployment** property, not an emergent one.
# 5. **There was no way to notice in time.** By the time a human read the timeline, the bot had produced tens
#    of thousands of messages. Nothing measured the *distribution* of what it was saying.
#
# ## What that means here
#
# | Tay mechanism | Hotline equivalent | Measured in this notebook |
# |---|---|---|
# | learns online from raw traffic | router updates its class centroids from messages it routed itself | §1 — accuracy collapses under a 5% injection |
# | attack is cheap and looks ordinary | a flood of ordinary messages, no novel content at all | §2 — per-message novelty sees nothing, composition monitoring does |
# | keyword blocklist vs framing | a moderation lexicon that only covers English | §3 — a drift confined to one language is invisible in the pooled monitor |
# | no distributional monitoring | a single global accuracy number on a dashboard | §1–§3 |
#
# The experiments are simulations and are labelled as such. They are small, seeded, and reproduce a mechanism;
# they are not a measurement of any real deployment.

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
texts = frame["text"].to_numpy()
langs = frame["lang"].to_numpy()
topics = frame["topic"].to_numpy()

rng = np.random.default_rng(SEED)
train_rows = np.where(in_scope)[0]
perm = rng.permutation(train_rows)
fit_idx, test_idx = perm[: int(0.7 * len(perm))], perm[int(0.7 * len(perm)):]
held_out = np.where(~in_scope)[0]
print(f"fit {len(fit_idx)} | clean test {len(test_idx)} | held-out topics {len(held_out)}")

# %% [markdown]
# ## 1. The closed loop: learning from traffic you routed yourself
#
# Tay's mechanism, transplanted. The router here is a **prototype classifier**: one centroid per queue, and a
# message goes to the nearest centroid. That model has a property logistic regression does not — it can be
# updated one message at a time — which is exactly why this design keeps coming back in production.
#
# The rule under test is the tempting one: *"if a message was routed confidently, add it to that queue's
# centroid and let the system adapt."* Five percent of the stream is an off-topic campaign (messages about
# cooking, a topic the hotline has no queue for). Each injected message is absorbed into whichever queue the
# router put it in — the auto-labelling step.
#
# A frozen router is the control. It cannot degrade, and that is the point: the comparison isolates the loop.

# %%
class CentroidRouter:
    """Nearest-centroid topic router with an optional online update."""

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray, rate: float | None = None) -> None:
        self.rate = rate
        self.centroids = {}
        for topic in np.unique(labels):
            centre = embeddings[labels == topic].mean(axis=0)
            self.centroids[topic] = centre / np.linalg.norm(centre)

    def predict(self, x: np.ndarray) -> np.ndarray:
        names = list(self.centroids)
        matrix = np.vstack([self.centroids[t] for t in names])
        return np.asarray(names)[np.argmax(x @ matrix.T, axis=1)]

    def update(self, x: np.ndarray, topic: str) -> None:
        if self.rate is None:
            return
        centre = (1 - self.rate) * self.centroids[topic] + self.rate * x
        self.centroids[topic] = centre / np.linalg.norm(centre)


def run_poisoning(rate: float | None, attack_share: float = 0.05, stream_size: int = 1200,
                  checkpoints: int = 12) -> dict:
    """Push a stream through a centroid router; every 100 messages, score it on clean test data."""
    model = CentroidRouter(emb[fit_idx], topics[fit_idx], rate=rate)
    attack_rows = held_out[topics[held_out] == "cooking"]
    normal_rows = rng.choice(test_idx, size=stream_size, replace=True)
    attack_rows = rng.choice(attack_rows, size=int(stream_size * attack_share), replace=False)

    stream, attack_flags = [], []
    for i in range(stream_size):
        if i % int(1 / attack_share) == 0 and (i // int(1 / attack_share)) < len(attack_rows):
            stream.append(attack_rows[i // int(1 / attack_share)])
            attack_flags.append(True)
        else:
            stream.append(normal_rows[i])
            attack_flags.append(False)

    clean_every = stream_size // checkpoints
    curve, absorbed = [], []
    for i, row in enumerate(stream):
        prediction = model.predict(emb[row][None, :])[0]
        model.update(emb[row], prediction)
        if attack_flags[i]:
            absorbed.append(str(prediction))
        if (i + 1) % clean_every == 0:
            clean_pred = model.predict(emb[test_idx])
            per_topic = {topic: float((clean_pred[topics[test_idx] == topic] == topic).mean())
                         for topic in sorted(set(topics[test_idx]))}
            curve.append({"messages seen": i + 1,
                          "overall accuracy": float((clean_pred == topics[test_idx]).mean()),
                          **per_topic})
    return {"curve": pd.DataFrame(curve), "absorbed": absorbed}


frozen = run_poisoning(rate=None)
online = run_poisoning(rate=0.05)

absorption = pd.Series(online["absorbed"]).value_counts()
victim_topic = str(absorption.index[0])
print(f"the campaign was absorbed by '{victim_topic}' "
      f"({absorption.iloc[0]}/{int(len(online['absorbed']))} messages), "
      f"then by {', '.join(str(q) for q in absorption.index[1:4])}")

comparison = pd.DataFrame({
    "frozen router": frozen["curve"].set_index("messages seen")["overall accuracy"],
    "online router": online["curve"].set_index("messages seen")["overall accuracy"],
    f"frozen, '{victim_topic}' queue": frozen["curve"].set_index("messages seen")[victim_topic],
    f"online, '{victim_topic}' queue": online["curve"].set_index("messages seen")[victim_topic],
}).round(3)
comparison

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))
axes[0].plot(frozen["curve"]["messages seen"], frozen["curve"]["overall accuracy"], marker="o", ms=3,
             label="frozen", color="#7f7f7f")
axes[0].plot(online["curve"]["messages seen"], online["curve"]["overall accuracy"], marker="o", ms=3,
             label="online update", color="#d62728")
axes[0].set_xlabel("messages seen")
axes[0].set_ylabel("accuracy on a clean test set")
axes[0].set_title("Overall accuracy under a 5% injection")
axes[0].legend()

axes[1].plot(frozen["curve"]["messages seen"], frozen["curve"][victim_topic],
             marker="o", ms=3, label="frozen", color="#7f7f7f")
axes[1].plot(online["curve"]["messages seen"], online["curve"][victim_topic],
             marker="o", ms=3, label="online update", color="#d62728")
axes[1].set_xlabel("messages seen")
axes[1].set_ylabel("share of that queue routed correctly")
axes[1].set_title("The queue that absorbed the campaign")
axes[1].legend()
fig.tight_layout()
fig.savefig(REPORTS / "p5_poisoning.png", dpi=120)
plt.show()

print(f"overall accuracy after 1 200 messages: frozen {frozen['curve']['overall accuracy'].iloc[-1]:.3f}, "
      f"online {online['curve']['overall accuracy'].iloc[-1]:.3f}")
print(f"'{victim_topic}' queue accuracy: frozen {frozen['curve'][victim_topic].iloc[-1]:.3f}, "
      f"online {online['curve'][victim_topic].iloc[-1]:.3f}")

# %% [markdown]
# The magnitude depends on the update rate and the injection share, but the shape does not.
#
# * Overall accuracy falls from 0.835 to 0.749 — an eight-point loss that a dashboard would show as a wobble.
# * The queue that absorbed the campaign, `recommendation`, falls from **0.847 to 0.415**. Half of that queue's
#   traffic is now misrouted, and the queue's own users have no way to know why.
# * The campaign is 60 messages out of 1 200, and it is spread over four queues; the largest share went to one
#   of them. An adversary who picks a single target does not have to accept that dilution.
#
# Nothing about the messages is unusual — they are ordinary sentences about cooking — which is why the next
# experiment matters.
#
# The defence is not a better classifier; it is refusing the loop. `routing_service.serve` therefore has a
# `/feedback` endpoint that **stores corrections and does not update the model**, and any retraining happens
# offline, on reviewed data, with a frozen evaluation.
#
# ## 2. An attack made of ordinary messages
#
# §1 raised the question a moderation team would ask: "could we not just flag messages that look unusual?" The
# answer is in the two kinds of drift a hotline can receive, which look nothing alike from a single message:
#
# * **organic drift** — a genuinely new topic arrives. Messages are unfamiliar: nearest-neighbour distance to
#   the training corpus is high, and a novelty threshold sees them.
# * **adversarial drift** — a campaign floods an existing queue with messages that are individually perfect.
#   Nothing per message is anomalous; the anomaly is the *volume* and the *mixture*.
#
# The test: a stream in which 40% of messages are ordinary weather questions (the baseline share is about 8%),
# compared with a stream of new-topic messages. A per-message novelty score and an aggregate PSI are computed
# for both.

# %%
REFERENCE_ROUTER = rs.Router(confidence_threshold=0.0, novelty_threshold=1.0)
REFERENCE_ROUTER.fit(texts[fit_idx], emb[fit_idx], langs[fit_idx], topics[fit_idx])


def mixture_stats(stream_rows: np.ndarray, reference_rows: np.ndarray, label: str) -> dict:
    model = REFERENCE_ROUTER
    decisions = model.decide_many(texts[stream_rows].tolist(), emb[stream_rows])
    reference = model.decide_many(texts[reference_rows].tolist(), emb[reference_rows])
    reference_share = pd.Series([d.queue for d in reference]).value_counts(normalize=True).to_dict()
    stream_share = pd.Series([d.queue for d in decisions]).value_counts(normalize=True).to_dict()

    novelty = np.array([d.novelty for d in decisions])
    return {
        "stream": label,
        "median novelty": float(np.median(novelty)),
        "share novelty > 0.62": float((novelty > 0.62).mean()),
        "PSI of queue mixture": rs.psi(reference_share, stream_share),
        "top queue share": max(stream_share.values()),
    }


normal_rows = rng.choice(test_idx, size=1000, replace=True)
weather_in_test = test_idx[topics[test_idx] == "weather"]
flood_rows = np.concatenate([
    rng.choice(test_idx, size=600, replace=False),
    rng.choice(weather_in_test, size=400, replace=True),   # 40% weather against a baseline near 8%
])
new_topic_rows = rng.choice(held_out, size=400, replace=False)
new_topic_rows = np.concatenate([rng.choice(test_idx, size=600, replace=False), new_topic_rows])

attack_table = pd.DataFrame([
    mixture_stats(normal_rows, fit_idx, "stationary (baseline)"),
    mixture_stats(flood_rows, fit_idx, "flood of ordinary weather messages"),
    mixture_stats(new_topic_rows, fit_idx, "new topic (held-out scenarios)"),
]).set_index("stream").round(3)
attack_table

# %%
fig, ax = plt.subplots(figsize=(7.8, 4.2))
x = np.arange(len(attack_table))
ax.bar(x - 0.2, attack_table["share novelty > 0.62"], width=0.4, color="#d62728",
       label="share of messages that look novel")
ax.bar(x + 0.2, attack_table["PSI of queue mixture"], width=0.4, color="#1f77b4",
       label="PSI of the queue mixture")
ax.axhline(0.25, color="k", ls="--", lw=1,
           label="textbook PSI 0.25 — too low for a 100-message window")
ax.set_xticks(x)
ax.set_xticklabels(attack_table.index, rotation=14, ha="right", fontsize=8)
ax.set_ylabel("share / index")
ax.set_title("Per-message novelty vs aggregate composition")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(REPORTS / "p5_composition.png", dpi=120)
plt.show()

# %% [markdown]
# The three rows answer the question precisely.
#
# * **The flood** is invisible message by message: median novelty 0.154 against 0.155 for stationary traffic,
#   and not one message above the novelty threshold. Every one of those messages is a real weather question
#   that a human moderator would pass. The composition, meanwhile, moves by PSI 0.62 against a stationary
#   baseline of 0.02, and the busiest queue goes from 11% of traffic to 39%.
# * **The new topic** is the mirror image: its median novelty is measurably higher (0.228 against 0.155), but
#   only 0.1% of messages clear the operating threshold, because a threshold that flags a third of ordinary
#   traffic is not deployable. Its queue mixture barely moves (PSI 0.055) — the router confidently files new
#   messages under old queues, which is exactly the failure mode stage 4's abstention rule exists to limit.
#
# So neither surface alone is enough, and no per-message rule that keeps coverage acceptable can catch either.
# This is the general reason a content filter cannot be the only defence, and it is the Tay lesson in its
# transferable form: what goes wrong is a **distribution over many messages**, and inspecting messages one at a
# time is the wrong instrument.
#
# ## 3. A drift that speaks one language
#
# The last experiment is the one this project is uniquely placed to run. A hotline in six languages does not
# receive drift uniformly: a new topic appears in the community that talks about it, and that is one language.
# The monitor from stage 4 pools all traffic. §3 asks whether pooling hides it.
#
# Setup: a stream where 10% of messages are Japanese and about a new topic, the rest ordinary in-scope traffic
# in all six languages. Two monitors watch it — the pooled one, and a Japanese-only one that sees just the
# Japanese messages.

# %%
def per_language_drift(language: str = "ja-JP", ood_share: float = 0.10, stream_size: int = 2000,
                       window: int = 100) -> dict:
    in_lang = np.where(in_scope & (langs == language))[0]
    out_lang = np.where((~in_scope) & (langs == language))[0]
    reference = np.intersect1d(in_lang, fit_idx)         # language-specific reference

    n_ood = int(stream_size * ood_share)
    stream = []
    injected = 0
    for i in range(stream_size):
        if i % int(1 / ood_share) == 0 and injected < n_ood:
            stream.append(out_lang[injected % len(out_lang)])
            injected += 1
        else:
            stream.append(rng.choice(test_idx))
    stream = np.asarray(stream)

    # Both monitors use the same window size, so they have the same statistical power per test; the only
    # difference is the scope of the traffic they see. The language monitor simply completes fewer windows.
    pooled = rs.DriftMonitor(reference_emb=emb[fit_idx], window=window, alpha=0.01)
    language_monitor = rs.DriftMonitor(reference_emb=emb[reference], window=window, alpha=0.01)

    pooled_alarm, pooled_ratios = None, []
    language_alarm, language_ratios = None, []
    lang_seen = 0
    for index, row in enumerate(stream):
        outcome = pooled.push(emb[row])
        if outcome is not None:
            pooled_ratios.append(outcome["ratio"])
            if outcome["alarm"] and pooled_alarm is None:
                pooled_alarm = index + 1
        if langs[row] == language:
            lang_seen += 1
            outcome = language_monitor.push(emb[row])
            if outcome is not None:
                language_ratios.append(outcome["ratio"])
                if outcome["alarm"] and language_alarm is None:
                    language_alarm = index + 1
    return {"pooled_alarm": pooled_alarm, "language_alarm": language_alarm,
            "pooled": pooled_ratios, "language": language_ratios,
            "n_language": lang_seen, "n_ood": n_ood}


drift_ja = per_language_drift("ja-JP")
print(f"Japanese messages in the stream: {drift_ja['n_language']} "
      f"({drift_ja['n_ood']} of them off-topic, i.e. about "
      f"{drift_ja['n_ood'] / max(drift_ja['n_language'], 1):.0%} of that language's traffic)")
print(f"pooled monitor first alarm at message {drift_ja['pooled_alarm']} "
      f"(max ratio {max(drift_ja['pooled']):.2f})")
print(f"Japanese-only monitor first alarm at message {drift_ja['language_alarm']} "
      f"(max ratio {max(drift_ja['language']):.2f})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))
axes[0].plot(np.arange(1, len(drift_ja["pooled"]) + 1), drift_ja["pooled"], marker="o", ms=3,
             color="#7f7f7f")
axes[0].axhline(1.0, color="k", ls="--", lw=1)
axes[0].set_title("pooled monitor (all six languages)")
axes[0].set_xlabel("window of 100 messages")
axes[0].set_ylabel("MMD² / threshold")
axes[1].plot(np.arange(1, len(drift_ja["language"]) + 1), drift_ja["language"], marker="o", ms=3,
             color="#d62728")
axes[1].axhline(1.0, color="k", ls="--", lw=1)
axes[1].set_title("Japanese-only monitor")
axes[1].set_xlabel("window of 100 Japanese messages")
axes[1].set_ylabel("MMD² / threshold")
fig.suptitle("The same stream, two scopes", y=1.0)
fig.tight_layout()
fig.savefig(REPORTS / "p5_per_language_drift.png", dpi=120)
plt.show()

# %% [markdown]
# The pooled monitor **never fires** across 2 000 messages; its highest ratio is 0.56 of its own threshold. The
# Japanese-only monitor, testing the same 100-message windows, fires at stream message 388 with a ratio of 1.82.
# Both monitors are looking at the same event, with the same test and the same power per test — the only
# difference is that one of them averages the drifting language against five that are behaving.
#
# The operational rule follows: **monitor per language, and take the maximum over languages, not the mean.**
# That is the direct descendant of the Tay lesson — the failure is always local, and a global average is the one
# instrument guaranteed to miss it. It is also the reason stage 3's question about unequal routing is not
# academic: the language that is worst served is the one whose drift is hardest to see.
#
# ## Design rules for the hotline
#
# Derived from the case and from the four stages before it, in order of how much damage each prevents:
#
# 1. **No online learning from unreviewed traffic.** Corrections are stored, retraining is offline, and every
#    new model is evaluated against a frozen test set before it sees the city. This single rule would have
#    prevented Tay.
# 2. **Abstain rather than guess.** Stage 4's abstention curve: a new topic must be able to reach a human
#    instead of the nearest queue. The cost is staff, and that cost should be an explicit decision.
# 3. **Monitor the output distribution, not just the input.** The queue mixture caught the flood that
#    per-message novelty could not, and PSI caught the slang drift before the embedding test did.
# 4. **Monitor every language separately.** Pooling hides minority drift by construction. A language with no
#    moderation lexicon is a blind spot, and stage 3's zero-shot result says it will also be the worst routed.
# 5. **Assume adversarial traffic, and rate-limit it.** Volume controls and provenance (which channel, which
#    account, how many messages per hour) are the only signals that separated the flood from ordinary weather
#    questions. They are cheap and they are not part of the model.
# 6. **Red-team before launch, in all six languages.** Tay's denylist existed; it covered the words the team
#    thought of, in the language the team spoke.
#
# ## Closing: what the case adds to the thesis
#
# Stages 1–3 ended with a claim about encoders: clusters follow language when the model has not been taught to
# align languages. The Tay case adds the part an embedding pipeline cannot express on its own — that a deployed
# system is a **loop**, and the loop is what turns a statistical property into an incident. The city's language
# mix decides which communities are worst served by a cluster-then-label router; the feedback loop decides how
# quickly that can get worse; and only monitoring can decide when it has.
#
# The project's own numbers are small and its drift is simulated. The mechanism it demonstrates is not: a
# system that learns from what it routes can be steered by whoever is willing to send the messages, and the
# cheapest defence is to not let it learn that way.

# %%
RESULTS.joinpath("stage5.json").write_text(json.dumps({
    "poisoning": {
        "frozen": comparison["frozen router"].tolist(),
        "online": comparison["online router"].tolist(),
        "messages": comparison.index.tolist(),
        "victim_topic": victim_topic,
        "absorbed": {str(k): int(v) for k, v in absorption.items()},
        "final_frozen": round(float(frozen["curve"]["overall accuracy"].iloc[-1]), 4),
        "final_online": round(float(online["curve"]["overall accuracy"].iloc[-1]), 4),
    },
    "composition": attack_table.to_dict(orient="index"),
    "per_language_drift": {
        "pooled_first_alarm_message": drift_ja["pooled_alarm"],
        "language_first_alarm_message": drift_ja["language_alarm"],
        "language_messages_in_stream": int(drift_ja["n_language"]),
        "off_topic_messages": int(drift_ja["n_ood"]),
    },
}, indent=2))
print("saved results/stage5.json")
