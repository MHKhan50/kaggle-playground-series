# Kaggle Playground Series: daily experiments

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

Author: Muzammal Hussain · Licence: MIT

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
