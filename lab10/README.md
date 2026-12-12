# Lab 10 — Project 7: Fake News and Toxic Text Shield

A Russian toxicity detector built from TF-IDF features, attacked with typos, slang and Latin
transliteration, then repaired and re-measured.

**Research question.** How much F1 does a cheap, TF-IDF-based Russian toxicity detector lose when the
text stops looking like its training data — and can one cheap fix buy that robustness back?

## The short answer

| | clean | typos | slang | translit | all three |
|---|---|---|---|---|---|
| linear (word TF-IDF) | **0.824** | 0.754 | 0.820 | 0.034 | 0.038 |
| tree ensemble (300 extra trees) | 0.800 | 0.736 | 0.801 | 0.014 | 0.014 |
| stack (linear + tree) | **0.827** | 0.757 | 0.827 | 0.018 | 0.017 |
| **shield** (norm + word&char n-grams + noise augmentation) | **0.889** | **0.838** | **0.888** | **0.882** | **0.848** |

F1 is for the toxic class; toxic is 21.4% of the test set, so "flag everything" scores F1 0.35.

* **Model choice barely matters.** The stack beats the linear model by 0.003 F1 and the tree loses 0.024,
  while costing 8× (tree) and 7× (stack) the inference time. With one shared word vocabulary there is
  almost nothing for a second model family to disagree about.
* **The attack is about vocabulary, not meaning.** Typos push 40% of test unigrams out of vocabulary
  (F1 −0.070) and slang barely moves it (25.4% vs 25.2%, F1 −0.005); transliteration pushes 83% out
  (F1 −0.790, ROC-AUC 0.95 → 0.52). Under transliteration the model scores *below* the always-flag
  baseline and no decision threshold can save it — sweeping the threshold over 0.02–0.90 tops out at
  0.356.
* **No single fix covers every attack.** Character n-grams repair in-script damage (+0.061 clean,
  +0.087 typos) and do nothing across scripts (0.002 under transliteration). Noise augmentation is the
  mirror image: −0.008 on clean text, +0.770 under transliteration, because transliteration is a
  deterministic map the model can learn from augmented copies of the training set.
* **Together they hold.** 0.889 clean, 0.848 under the combined attack — +81 pp, 95% of the loss
  recovered — for ~10× the inference cost of the bare word model.
* **The remaining weak spot is typos**: 5 F1 points still lost, because typos destroy the characters
  that character n-grams rely on.

Inference, end-to-end (normalization + vectorization + predict), best of 7 runs on this laptop:

| model | ms / 1,000 texts | texts / s |
|---|---|---|
| linear (word) | 18.4 | 54,400 |
| tree (word) | 150.1 | 6,700 |
| stack (word) | 132.1 | 7,600 |
| shield (word + char + norm + aug) | 176.2 | 5,700 |

Absolute timings on a laptop move by 2–5× between runs under load; the ordering and the ~7–10× ratio
between the linear model and the rest were stable.

## What is here

```
lab10/
├── README.md                        this file
├── requirements.txt
├── build_notebooks.py               src/*.py (cell-marked) -> notebooks/*.ipynb
├── dev_run.py                       run the marked cells headless, for fast iteration
├── data/
│   ├── ru_toxic_train.csv           48,000 comments (43,200 fit / 4,800 threshold tuning)
│   └── ru_toxic_test.csv            16,000 comments, never used before §4
├── src/
│   ├── prepare_data.py              download + clean + stratified sample from Hugging Face
│   ├── text_perturb.py              normalization and the three attacks
│   └── project_toxicity_shield.py   the whole study, cell-marked (source of the notebook)
├── notebooks/toxicity_shield.ipynb  executed notebook with all outputs
├── reports/                         8 figures (see below)
└── results/
    ├── attack_scores.csv            model × condition scores
    ├── fix_ablation.csv             fix × condition scores + fit seconds
    ├── inference_time.csv           latency per 1,000 texts
    └── summary.json                 everything above, machine-readable
```

## Data

[Russian Language Toxic Comments](https://www.kaggle.com/datasets/blackmoon2639/russian-language-toxic-comments)
(the Russian counterpart of Jigsaw Toxic Comments), mirrored on Hugging Face as
[`Mnwa/russian-toxic`](https://huggingface.co/datasets/Mnwa/russian-toxic): ~278k VK comments labelled
by crowd workers. `src/prepare_data.py` downloads the parquet shards, flips the source convention
(`0` = toxic there, we predict `toxic = 1`), drops 6.8k duplicate/empty train rows, forces test to be
text-disjoint from train, and writes stratified samples of 48k / 16k.

Scope note: the brief allows Russian, Kazakh or English. Russian was chosen because it is the largest
labelled corpus of the three *and* because it makes the transliteration attack meaningful — the same
pipeline transfers to Kazakh or English unchanged, which is stated as future work rather than claimed
as a result.

## Models

All three read the **same** 1–2-gram word TF-IDF matrix (min_df 2, sublinear TF, 200k features):

* **Linear** — L2 logistic regression, balanced class weights (`alpha=0.05`, i.e. C=20).
* **Tree** — 300 extremely randomised trees on the sparse matrix, `max_features="sqrt"`,
  `min_samples_leaf=2`, balanced weights. (Gradient boosting on a 256–512-component SVD was tried
  first and was clearly worse: 0.61–0.65 F1, because the SVD discards too much of the signal.)
* **Stack** — 5-fold out-of-fold logits of both base models → logistic meta-learner, so it can learn
  *when* to trust the tree.

Every model's decision threshold is tuned for F1 on a 4.8k held-out slice of train and then frozen;
test is only touched in the attack section.

## The attack

`src/text_perturb.py` implements label-preserving surface noise, seeded per test index, so every model
and every fix is scored on literally the same corrupted strings:

| corruption | mechanism | imitation |
|---|---|---|
| typos | 5% of letters: delete, swap with neighbour, or substitute a ЙЦУКЕН keyboard neighbour | phone typing, failed autocorrect |
| slang | word-level shorthand (`что→чо`, `сейчас→щас`, `пожалуйста→пж`) | comment-section register |
| translit | full Cyrillic → Latin (`привет → privet`) | wrong keyboard layout |
| all | slang, then translit, then typos | a determined evader |

## Fixes

| fix | mechanism | cost |
|---|---|---|
| normalization | lowercase, HTML/URL strip, homoglyph (`a→а`) and leet (`4→ч`) mapping, repeated-char squeeze | µs per text |
| character n-grams | add `char_wb` 3–5 grams to word features | 2× features, ~8× fit |
| noise augmentation | original rows + one `corrupt_all` copy of each | 2× rows, ~7× fit |

Ablation with the linear classifier held fixed (F1 toxic):

| variant | clean | typos | slang | translit | all |
|---|---|---|---|---|---|
| word (baseline) | 0.824 | 0.754 | 0.820 | 0.034 | 0.038 |
| + normalization | 0.823 | 0.751 | 0.822 | 0.017 | 0.023 |
| + char n-grams | 0.885 | 0.841 | 0.888 | 0.002 | 0.003 |
| + augmentation | 0.816 | 0.744 | 0.809 | 0.804 | 0.755 |
| + char + aug (no norm) | 0.883 | 0.840 | 0.882 | 0.871 | 0.852 |
| **+ all three (shield)** | **0.889** | **0.838** | **0.888** | **0.882** | **0.848** |

Recovery, shield versus the frozen word model: typos +8.4 pp (28% of that loss eliminated), slang
+6.8 pp, transliteration +84.8 pp (99%), combined +81.0 pp (95%). Normalization on its own is not a fix
— it half-converts Latin back into mixed script (`golovoy → gоlоvоy`) and makes transliteration
slightly worse; it earns its place only as hygiene once character features exist, where it is worth
0.006–0.011 (noise) but shrinks the feature space.

## Figures (`reports/`)

| file | what it shows |
|---|---|
| `p10_data_overview.png` | class balance and comment length by class |
| `p10_top_terms.png` | strongest word 1–2-grams (the signal is individual stems) |
| `p10_models_clean.png` | clean-test comparison and precision-recall curves |
| `p10_attack_drop.png` | frozen models under each corruption |
| `p10_oov_vs_drop.png` | the vocabulary cliff, and the probability collapse |
| `p10_fix_ablation.png` | F1 heatmap: fix × corruption |
| `p10_recovery.png` | what the shield recovers under each attack |
| `p10_latency.png` | inference cost per 1,000 texts |

## Limitations

* Labels are crowd annotations of VK comments: "toxic" includes political invective a given platform
  may not want to moderate, and the 21% base rate is far above a typical production stream.
* The transliteration attack is *deterministic*, i.e. the easiest version of it. An evader who randomises
  the map or mixes scripts per letter would cost more than the 0.01 F1 shown here.
* One language, one dataset, one seed. Subset numbers are stable to ±0.01 F1; the model ranking is far
  more robust than the absolute values.
* The shield's own clean F1 (0.889) comes mostly from character n-grams; a production system would also
  want context (reply threads, user history), which no bag-of-words model has.

## Reproduce

```bash
# from the repository root, with the shared venv (.venv)
cd lab10
../.venv/bin/python src/prepare_data.py          # ~45 MB download, writes data/*.csv
../.venv/bin/python dev_run.py src/project_toxicity_shield.py   # headless, ~5 min
../.venv/bin/python build_notebooks.py --execute # rebuilds + runs notebooks/*.ipynb
```

The notebook needs a Jupyter kernel named `ml2` pointing at the venv
(`.venv/bin/python -m ipykernel install --user --name ml2 --display-name "ML2 (venv)"`).
