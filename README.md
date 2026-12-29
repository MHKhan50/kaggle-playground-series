# Kaggle Playground Series: daily experiments

[![tests](https://github.com/MHKhan50/kaggle-playground-series/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/kaggle-playground-series/actions/workflows/tests.yml)

Code for my entries in the Kaggle Tabular Playground Series. Each day the notebook runs one experiment that makes a
single, real change over the day before, scores it with 5-fold cross-validation and writes `submission.csv` and an
experiment log, so every submission is a fair step and the log shows what helped.

| Day | Experiment |
|---|---|
| 1 | LightGBM |
| 2 | + XGBoost (mean of the two) |
| 3 | + CatBoost (mean of three) |
| 4 | + frequency features for every non-binary column |
| 5 | + blend weights chosen on out-of-fold predictions (rank blend for AUC) |
| 6 | + lower learning rate, more trees |
| 7 | + two seeds; afterwards the full recipe with new seeds each day |

The task (binary or regression), target and ID columns are read from `sample_submission.csv`, so the same code runs
for each monthly episode. Notebook: `notebooks/playground_daily.ipynb` (import from GitHub into Kaggle, add the
competition as input).

## Repository layout

| Path | What it is |
|---|---|
| `src/playground.py` | the experiment schedule, features, models, out-of-fold blend and submission writer |
| `notebooks/playground_daily.ipynb` | the notebook to import into Kaggle |
| `tests/` | unit tests for the schedule, features, scoring and data loading (no boosting libraries needed) |
| root `*.ipynb` and `Playground S6E12: Daily Experiments` | copies that Kaggle's GitHub sync saves on each run, for this competition and for notebooks of my other projects; each project's maintained notebook lives in that project's own repository |

## Run the tests

```bash
pip install numpy pandas scikit-learn pytest
python -m pytest -q
```

## Limitations

- One change per day makes each step easy to judge, but a step that helps on cross-validation can still lose on the
  public leaderboard; the experiment log records cross-validation scores only.
- One fixed, hand-chosen set of hyperparameters per model (plus the learning-rate step); no tuning search.
- Early stopping watches the validation fold, so out-of-fold scores are slightly optimistic.
- Frequency features are counted on train and test together, as is common in Playground competitions; they would
  need care on data where the test set is not available in advance.

## Licence

MIT.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
