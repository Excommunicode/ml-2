# Machine Learning II — Homework 6

Ten small PyTorch projects: classification and regression on tabular data, each written as a Jupyter
notebook with its outputs already committed.

Every project follows the steps of the assignment it belongs to, and the notebook text explains the
decisions rather than only reporting numbers.

## Layout

```
src/                    sources: readable Python with cell markers (# %% / # %% [markdown])
notebooks/              the deliverable: 10 executed .ipynb files
reports/                every figure the notebooks produce, as PNG
build_notebooks.py      src/ -> notebooks/ (and optionally executes them)
requirements.txt        pinned environment
```

`src/` is the source of truth. The notebooks are generated from it, so editing a notebook by hand and
then rebuilding would lose the change — edit the matching file in `src/` instead.

## Quick start

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# a Jupyter frontend is not in requirements.txt — the notebooks open in any of them
uv pip install jupyterlab        # or open notebooks/ in VS Code
python -m ipykernel install --prefix .venv --name ml2 --display-name "ML2 (venv)"

jupyter lab notebooks/
```

Without `uv`, any Python 3.11+ with the packages from `requirements.txt` works; the code does not use
anything newer than `str.removeprefix`.

## Rebuilding the notebooks

```bash
python build_notebooks.py             # regenerate .ipynb from src/
python build_notebooks.py --execute   # regenerate and run all of them in place
```

`--execute` runs each notebook top to bottom with the `ml2` kernel and writes the outputs back, which is
how the committed notebooks were produced. Everything is seeded (`SEED = 42`), so the numbers in the
text match the numbers in the cells — except for the last few digits, which vary across platforms and
PyTorch versions.

## The ten projects

| # | Project | Task | Architecture | Loss | Headline metric |
|---|---|---|---|---|---|
| 1 | Student Performance | pass/fail | 5-16-8-1, ReLU + Sigmoid | BCE | accuracy 0.83, confusion matrix |
| 2 | Chemical Yield | regression | 5-32-16-1, tanh | MSE | RMSE 2.2 pp, R² 0.98, permutation importance |
| 3 | Mechanical Failure | rare-event classification | 5-20-10-1, ReLU + Sigmoid | BCE | precision 0.71 / recall 0.56, PR curve |
| 4 | Credit Scoring | default risk | 5-32-16-1, Sigmoid | BCE | ROC, AUC 0.86 |
| 5 | Transport Demand | regression | 5-64-32-1, ReLU | MSE | MAE 4.9 vs 16.1 for linear regression |
| 6 | Supply Chain Delay | regression | 16 vs 64-32-16 | MSE | MAE 0.73 h (shallow) vs 0.91 h (deep) |
| 7 | Medical Risk | classification | 5-16-8-1, Sigmoid | BCE | F1 0.68, AUC 0.86, gradient × input attribution |
| 8 | Energy Forecasting | time-series regression | 5-32-16-1, ReLU | MSE | MAE 1.2 vs 5.9 kWh for linear regression |
| 9 | Marketing Response | classification | 5-16-8-1, Sigmoid | BCE | accuracy 0.86, precision 0.75, recall 0.45, lift 2.9× |
| 10 | Traffic Flow | regression | 5-32-16-1, ReLU | MSE | RMSE 3.9 veh/km, limitations |

## Method notes that apply across the projects

* **All data is synthetic and generated in the notebook**, with `numpy.random.default_rng(SEED)`. No
  file has to be downloaded and the generator is visible, so every result can be checked against the
  mechanism that produced it. The generators are deliberately imperfect: labels are sampled from
  probabilities, so no model can reach 100%, and the ceiling is stated where it matters.
* **Scaling is fitted on training data only.** Leaking the test set into `StandardScaler` is the most
  common silent error in this kind of exercise.
* **Three-way splits (60/20/20) wherever a decision threshold is tuned** — projects 4, 7, 9 — so the
  threshold is chosen on validation data and reported on test data. Projects with a fixed 0.5 threshold
  use a plain two-way split.
* **Project 8 splits by time, not at random.** Shuffling a time series puts neighbouring hours in both
  halves and inflates every metric.
* **Baselines are included.** A neural network that is not compared with something simpler is not
  evidence of anything, so projects 5 and 8 train a linear regression on the same features, and project 6
  compares two depths under identical budgets.
* **Imbalanced problems are evaluated with precision/recall/AUC-PR, not accuracy.** In project 3 a
  do-nothing model scores 88.5% accuracy.

## Honest results

Two of the outcomes are negative, and they are left in rather than tuned away:

* In project 6 the **deep** network wins on training error and loses on test error. With 3009 parameters
  and 3000 training rows it over-fits; the notebook shows the train/test gap instead of hiding it.
* In project 2 the learning-rate sweep shows `1e-1` reaching a lower *training* loss than `1e-2` and a
  worse *test* error, which is what an oversized step looks like.
