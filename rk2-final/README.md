# Project 3 — Voices of the City

**Thesis under test:** *in multilingual text, clusters capture language before meaning.*

A hotline receives thousands of messages in six languages and the staff cannot read them all. The plan is the
obvious one — embed every message, cluster the vectors, call each cluster a topic, route the traffic — and this
project builds it, breaks it, and measures where it breaks.

The short answer, in advance: **the thesis is true for a multilingual encoder that was never trained to align
languages, and false for one that was.** With a vanilla mBERT, six clusters *are* the six languages and 98% of
nearest neighbours are in the same language. With a sentence-tuned encoder, 0/6 clusters are language-pure and
the best translation is the single nearest neighbour of a message among 4 319. The project defends the sharpened
version — clusters follow language **to exactly the extent that the encoder has not been taught otherwise** — and
then asks the operational questions that survive either answer: who gets routed badly, and how does a hotline
notice when the city changes.

## Layout

```
src/                    sources: cell-marked Python (# %% / # %% [markdown]) + three modules
notebooks/              the deliverable: five executed .ipynb files
reports/                26 figures the notebooks produce
results/                stage*.json — the numbers quoted in the text, machine-readable
data/                   cached corpus samples and embeddings (rebuilt by src/prepare_data.py)
build_notebooks.py      src/ -> notebooks/ (and optionally executes them)
dev_run.py              run a source's code cells without building a notebook
requirements.txt        pinned environment
```

`src/` is the source of truth; the notebooks are generated from it.

| Notebook | Stage | What it does |
|---|---|---|
| `01_topics.ipynb` | 1 | corpus, embeddings, PCA vs UMAP, clustering, discovered topics |
| `02_vae.ipynb` | 2 | VAE on the embeddings, synthetic vectors, nearest real sentences |
| `03_language_vs_topic.ipynb` | 3 | the thesis test: three encoders, six measurements |
| `04_routing_drift.ipynb` | 4 | routing API, abstention budget, drift on three streams |
| `05_case_tay.ipynb` | 5 | Microsoft Tay: online learning, poisoning, per-language monitoring |

Reusable code lives beside the sources: `prepare_data.py` (corpora and embeddings), `analysis.py` (label-agreement
metrics), `routing_service.py` (the actual HTTP service — `python src/routing_service.py --port 8080`).

## Quick start

```bash
cd rk2-final
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# first run only: downloads the corpora and embeds them (~20-30 min, then cached under data/)
python src/prepare_data.py

# a Jupyter frontend is not in requirements.txt
uv pip install jupyterlab
python -m ipykernel install --prefix .venv --name ml2 --display-name "ML2 (venv)"
jupyter lab notebooks/
```

The notebooks load `data/*.npz` and never touch the network. To rebuild everything from scratch, delete `data/`
and rerun `prepare_data.py`.

Rebuild the notebooks after editing a source:

```bash
python build_notebooks.py             # regenerate .ipynb from src/
python build_notebooks.py --execute   # regenerate and run all of them in place
```

## The data

| Corpus | Used for | Why this one |
|---|---|---|
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) (CC BY 4.0) | stages 1–5 | 51 locales of **parallel** utterances with intent and scenario labels. Parallel means the same sentence exists in every language, which is the only way to ask "language or meaning?" without confounding the two |
| [MLSUM](https://huggingface.co/datasets/mteb/mlsum) (see the dataset card) | stage 3, external check | real news in German, Spanish, French, Russian — long, culturally specific, never translated. The opposite regime to MASSIVE |

Six languages (English, German, Spanish, French, Russian, Japanese), twelve in-scope scenarios treated as topics,
six scenarios **held out entirely** and used only as the "new topic" in stages 4 and 5. Sampling is balanced —
the same number of messages per (topic, language) — so nothing can be explained by one language being more
frequent. 4 320 in-scope messages, 1 080 held out, 4 000 news articles.

## Headline results

### The thesis, measured three ways

| | mBERT (no alignment) | MiniLM (sentence-tuned) | LaBSE (6B translation pairs) |
|---|---|---|---|
| nearest neighbour in the same language | **98.0%** | 30.9% | 26.3% |
| nearest neighbour is a translation | 1.6% | **55.2%** | **64.3%** |
| median rank of the best translation (of 4 319) | **158** | 1 | 1 |
| six clusters ≈ six languages | **yes** (purity 0.99) | no (0.21) | no (0.18) |
| homogeneity at k=12: language / topic | **0.94 / 0.04** | 0.015 / **0.64** | 0.005 / **0.51** |
| distance: same-language-other-topic vs same-topic-other-language | **0.47 < 0.57** | 0.80 > **0.61** | 0.67 > **0.57** |
| MLSUM news: four clusters = four languages | **yes** (1.00) | no (0.13) | no (0.22) |

Same corpus, same projection, same algorithm, same `k`. The only thing that changes is what the encoder was
trained to make similar, and it flips every single measurement. The within-language control closes the argument:
for mBERT, topic homogeneity is 0.04 across languages and 0.26–0.37 inside any one of them — the topics were
always there, buried under the language dimension.

### What that costs at the desk

Routing accuracy on held-out messages, per language:

| Router | de | en | es | fr | ja | ru |
|---|---|---|---|---|---|---|
| mBERT, cluster-then-label | 0.13 | 0.16 | 0.10 | 0.15 | 0.13 | 0.15 |
| mBERT, supervised | 0.75 | 0.81 | 0.77 | 0.76 | 0.81 | 0.75 |
| MiniLM, cluster-then-label | 0.63 | 0.75 | 0.74 | 0.73 | 0.75 | 0.69 |
| MiniLM, supervised | 0.85 | 0.90 | 0.89 | 0.88 | 0.88 | 0.88 |

Chance is 0.083. The unsupervised pipeline is at chance for every language when the encoder is unaligned — and
this is the pipeline the thesis describes. German is the worst-routed language under every supervised router,
which is not an accident: German is also the language whose centroid sits furthest from the others (its cosine
to English is 0.85, the lowest pair in stage 1's matrix).

### Running it

* 88% of traffic auto-routed at 0.936; 12% to a human. The per-language split fails in two different ways:
  **German** sends 19% of its traffic to staff (against 7% for Spanish) but keeps the highest auto-routed
  accuracy, 0.949; **Japanese and Russian** abstain less and pay in wrong decisions instead (0.926 and 0.922,
  the two lowest). End to end German is still the worst served at 0.852.
* A **new topic** is caught in the first 100-message window, 10 windows out of 10; at the chosen operating
  point 64% of it reaches a human and 36% is confidently misfiled.
* **Slang** is not caught: the embedding test never fires and the queue-mixture test fires in 3 of 10
  windows. Its damage arrives as staff load rather than errors — abstention doubles from 10% to 20% and
  end-to-end accuracy slides from 0.849 to 0.750, while auto-routed accuracy barely moves (0.944 to 0.933).
* A drift confined to **Japanese** is invisible to the pooled monitor across 2 000 messages (highest ratio 0.56 of
  threshold) and caught at message 388 by a Japanese-only monitor with the same window size.

### The Tay simulation

| | frozen router | online router |
|---|---|---|
| overall accuracy after 1 200 messages | 0.835 | 0.749 |
| the queue that absorbed the campaign | 0.847 | **0.415** |

A 5% injection of ordinary messages about a topic the hotline has no queue for halves one queue's accuracy, while
the headline number moves eight points. `routing_service` therefore stores corrections and does not learn from
them; retraining is offline, on reviewed data, against a frozen test set.

## Method notes

* **Every comparison is at the same `k`, on the same projection, with permutation nulls.** `homogeneity`
  (the share of a label's entropy the clustering explains) is used instead of raw mutual information precisely
  because there are twice as many topics as languages; ARI and purity are reported alongside it so a claim has to
  hold three ways.
* **Silhouette is not comparable across representations.** UMAP-10 scores 0.69 where PCA-50 scores 0.23 while
  agreeing with the topic labels slightly *less* (0.60 against 0.64). UMAP is used for looking and for HDBSCAN,
  never as the basis for a claim about cluster quality.
* **Thresholds are calibrated, not quoted.** Both the MMD drift test and the PSI test take their cut-off from
  the 1st/99th percentile of a null distribution built by resampling the reference data, so the false-alarm rate
  is the one advertised. The textbook PSI levels were meant for large samples; the calibrated null here is 0.28
  rather than 0.25, and it moves with the number of queues the model actually uses and with the window size.
* **Balanced, labelled, held-out.** Six scenarios never appear in stages 1–3 at all; "new topic" in stage 4 and
  the per-language drift in stage 5 are those scenarios, not relabelled old ones.
* **Drift is simulated and says so.** Slang is a deterministic register shift (lowercase, diacritics dropped for
  Latin scripts only — stripping them from Cyrillic turns й into и and would corrupt the data — a per-language
  abbreviation table, stretched vowels). Nobody can wait for a real language change, so the transformation is
  documented and its strength is reported rather than tuned until the monitor looks good.

## Honest results

Three things did not go the way the outline expected, and they are the most useful parts of the project.

1. **The thesis failed on the first encoder.** Stage 1 was written expecting language-dominated clusters and
   found topic-pure ones. Rather than hunt for a corpus that would confirm the claim, stage 3 was rebuilt around
   three encoders — and that is what turned a confirmation exercise into a result.
2. **The VAE collapsed the first time.** With unit-norm embeddings and a mean-squared reconstruction term, the KL
   divergence outweighs the reconstruction loss by two orders of magnitude and the decoder learns to output the
   global mean: reconstruction cosine 0.46, and all 500 prior samples mapping to two real messages. The fix
   (standardise per dimension, sum the reconstruction over dimensions) is documented in the notebook instead of
   being quietly applied.
3. **Stage 4 trained the router on the held-out topics.** The first version split the whole corpus into
   train/test, which put the six "new" scenarios into training, and the new-topic experiment looked excellent
   because the model recognised them. The tell was an abstention curve that caught 100% of a topic it had never
   seen. Restricting training to in-scope rows changed every number in the stage, including the direction of the
   per-language story.

Also stated plainly: MASSIVE is a corpus of requests to a voice assistant, not citizen complaints; 4 320 messages
is small; topology of six high-resource languages is not the world; and a 100-message window is minutes of real
traffic, fast enough to matter and short enough to be noisy.
