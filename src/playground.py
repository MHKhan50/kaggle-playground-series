"""Daily experiments for Kaggle Tabular Playground Series competitions.

One experiment per day, each a single, real change over the last (model, features, blend, seeds), scored with
5-fold stratified cross-validation, so every submission is a fair step and the log shows what helped.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

START = dt.date(2026, 11, 29)
EXPERIMENTS = [
    {"name": "lgbm", "models": ["lgbm"], "freq": False, "blend": "mean", "seeds": [0], "slow": False},
    {"name": "lgbm+xgb", "models": ["lgbm", "xgb"], "freq": False, "blend": "mean", "seeds": [0], "slow": False},
    {"name": "lgbm+xgb+cat", "models": ["lgbm", "xgb", "cat"], "freq": False, "blend": "mean", "seeds": [0], "slow": False},
    {"name": "+frequency features", "models": ["lgbm", "xgb", "cat"], "freq": True, "blend": "mean", "seeds": [0], "slow": False},
    {"name": "+weighted rank blend", "models": ["lgbm", "xgb", "cat"], "freq": True, "blend": "weights", "seeds": [0], "slow": False},
    {"name": "+lower learning rate", "models": ["lgbm", "xgb", "cat"], "freq": True, "blend": "weights", "seeds": [0], "slow": True},
    {"name": "+2 seeds", "models": ["lgbm", "xgb", "cat"], "freq": True, "blend": "weights", "seeds": [0, 1], "slow": True},
]


def experiment_for(day: dt.date | None = None) -> tuple[int, dict]:
    """Day 1 on 29 Nov 2026; after the list ends, the full recipe again with new seeds (a genuinely new run)."""
    n = ((day or dt.datetime.utcnow().date()) - START).days
    if n < len(EXPERIMENTS):
        return n + 1, EXPERIMENTS[max(n, 0)]
    exp = dict(EXPERIMENTS[-1])
    base = 2 * (n - len(EXPERIMENTS) + 1)
    exp.update(name=f"+2 new seeds ({base}, {base + 1})", seeds=[base, base + 1])
    return n + 1, exp


def load(input_dir: str = "/kaggle/input"):
    sub_path = sorted(glob.glob(f"{input_dir}/**/sample_submission.csv", recursive=True))[0]
    folder = os.path.dirname(sub_path)
    train, test, sub = (pd.read_csv(os.path.join(folder, f)) for f in ("train.csv", "test.csv", "sample_submission.csv"))
    id_col, target = sub.columns[0], sub.columns[1]
    return train, test, sub, id_col, target, Path(folder).name


def features(train: pd.DataFrame, test: pd.DataFrame, id_col: str, target: str, freq: bool):
    cols = [c for c in train.columns if c not in (id_col, target)]
    both = pd.concat([train[cols], test[cols]], axis=0, ignore_index=True)
    cats = [c for c in cols if not pd.api.types.is_numeric_dtype(both[c]) or pd.api.types.is_bool_dtype(both[c])]
    for c in cats:
        both[c] = both[c].astype(str).astype("category").cat.codes.astype("int32")
    if freq:  # how common each value is: helps trees with high-cardinality columns
        for c in cols:
            if both[c].nunique() > 2:
                both[f"{c}_freq"] = both[c].map(both[c].value_counts()).astype("float32")
    return both.iloc[: len(train)].reset_index(drop=True), both.iloc[len(train):].reset_index(drop=True), cats


def fit_predict(name, task, xtr, ytr, xva, xte, seed, slow, cats):
    lr, n = (0.02, 6000) if slow else (0.05, 3000)
    if name == "lgbm":
        import lightgbm as lgb
        m = (lgb.LGBMClassifier if task == "binary" else lgb.LGBMRegressor)(
            n_estimators=n, learning_rate=lr, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            random_state=seed, verbose=-1)
        m.fit(xtr, ytr, eval_set=[(xva[0], xva[1])], callbacks=[lgb.early_stopping(200, verbose=False)])
    elif name == "xgb":
        import xgboost as xgb
        m = (xgb.XGBClassifier if task == "binary" else xgb.XGBRegressor)(
            n_estimators=n, learning_rate=lr, max_depth=7, subsample=0.8, colsample_bytree=0.7, tree_method="hist",
            early_stopping_rounds=200, random_state=seed, eval_metric="auc" if task == "binary" else "rmse")
        m.fit(xtr, ytr, eval_set=[(xva[0], xva[1])], verbose=False)
    else:
        from catboost import CatBoostClassifier, CatBoostRegressor
        m = (CatBoostClassifier if task == "binary" else CatBoostRegressor)(
            iterations=n, learning_rate=lr * 2, depth=7, random_seed=seed, verbose=False, od_type="Iter", od_wait=200,
            eval_metric="AUC" if task == "binary" else "RMSE", cat_features=cats or None)
        m.fit(xtr, ytr, eval_set=(xva[0], xva[1]))
    if task == "binary":
        return m.predict_proba(xva[0])[:, 1], m.predict_proba(xte)[:, 1]
    return m.predict(xva[0]), m.predict(xte)


def score(task, y, p):
    return roc_auc_score(y, p) if task == "binary" else float(np.sqrt(mean_squared_error(y, p)))


def rank(p):
    return pd.Series(p).rank(pct=True).to_numpy()


def run(out_dir: str = "/kaggle/working", input_dir: str = "/kaggle/input", day: dt.date | None = None) -> pd.DataFrame:
    day_no, exp = experiment_for(day)
    train, test, sub, id_col, target, comp = load(input_dir)
    y = train[target].to_numpy()
    task = "binary" if set(np.unique(y)) <= {0, 1} else "regression"
    xtr, xte, cats = features(train, test, id_col, target, exp["freq"])
    print(f"{comp} | day {day_no}: {exp['name']} | {task} | {len(xtr):,} train rows, {xtr.shape[1]} features", flush=True)
    folds = (StratifiedKFold if task == "binary" else KFold)(5, shuffle=True, random_state=42)
    oof = {m: np.zeros(len(xtr)) for m in exp["models"]}
    pred = {m: np.zeros(len(xte)) for m in exp["models"]}
    for seed in exp["seeds"]:
        for k, (tr, va) in enumerate(folds.split(xtr, y)):
            for m in exp["models"]:
                o, t = fit_predict(m, task, xtr.iloc[tr], y[tr], (xtr.iloc[va], y[va]), xte, seed, exp["slow"], cats)
                oof[m][va] += o / len(exp["seeds"])
                pred[m] += t / (5 * len(exp["seeds"]))
            print(f"  seed {seed} fold {k + 1}: " + ", ".join(f"{m} {score(task, y[va], oof[m][va] * len(exp['seeds'])):.5f}"
                                                         for m in exp["models"]) if len(exp["seeds"]) == 1 else
                  f"  seed {seed} fold {k + 1} done", flush=True)
    per_model = {m: score(task, y, oof[m]) for m in exp["models"]}
    tf = rank if task == "binary" else (lambda p: p)
    if exp["blend"] == "weights" and len(exp["models"]) > 1:  # weights chosen on out-of-fold predictions, grid of 0.1
        best = (None, -np.inf if task == "binary" else np.inf)
        grid = [w for w in np.ndindex(*(11,) * len(exp["models"])) if sum(w) == 10]
        for w in grid:
            s = score(task, y, sum(wi / 10 * tf(oof[m]) for wi, m in zip(w, exp["models"])))
            if (s > best[1]) if task == "binary" else (s < best[1]):
                best = (w, s)
        weights = [wi / 10 for wi in best[0]]
    else:
        weights = [1 / len(exp["models"])] * len(exp["models"])
    blend_oof = sum(w * tf(oof[m]) for w, m in zip(weights, exp["models"]))
    blend_test = sum(w * tf(pred[m]) for w, m in zip(weights, exp["models"]))
    cv = score(task, y, blend_oof)
    sub[target] = blend_test
    sub.to_csv(Path(out_dir) / "submission.csv", index=False)
    row = {"date": str(day or dt.datetime.utcnow().date()), "competition": comp, "day": day_no, "experiment": exp["name"],
           "cv": round(cv, 6), "metric": "auc" if task == "binary" else "rmse",
           "weights": json.dumps(dict(zip(exp["models"], weights))), **{f"cv_{m}": round(s, 6) for m, s in per_model.items()}}
    log = Path(out_dir) / "experiment_log.csv"
    old = pd.read_csv(log) if log.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
    print(f"\nCV {row['metric'].upper()} {cv:.5f}  (per model: " + ", ".join(f"{m} {s:.5f}" for m, s in per_model.items())
          + f"; weights {row['weights']})\nsubmission.csv written: {len(sub):,} rows", flush=True)
    return pd.DataFrame([row])
