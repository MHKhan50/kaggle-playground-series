import datetime as dt

import numpy as np
import pandas as pd

from playground import EXPERIMENTS, START, experiment_for, features, load, rank, score


def test_schedule_walks_the_list_then_uses_new_seeds():
    assert experiment_for(START) == (1, EXPERIMENTS[0])
    last_day = START + dt.timedelta(days=len(EXPERIMENTS) - 1)
    assert experiment_for(last_day)[1] == EXPERIMENTS[-1]
    day, after = experiment_for(last_day + dt.timedelta(days=1))
    assert day == len(EXPERIMENTS) + 1
    assert after["seeds"] == [2, 3] and after["models"] == EXPERIMENTS[-1]["models"]
    assert experiment_for(last_day + dt.timedelta(days=2))[1]["seeds"] == [4, 5]


def test_features_encode_categories_and_add_frequency_columns():
    train = pd.DataFrame({"id": [1, 2, 3], "colour": ["red", "blue", "red"], "x": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
    test = pd.DataFrame({"id": [4], "colour": ["green"], "x": [9.0]})
    xtr, xte, cats = features(train, test, "id", "y", freq=True)
    assert cats == ["colour"]
    assert "id" not in xtr and "y" not in xtr
    assert len(xtr) == 3 and len(xte) == 1
    assert xtr["colour"].dtype == "int32"
    assert list(xtr["x_freq"]) == [1.0, 1.0, 1.0]
    assert "colour_freq" in xtr
    plain, _, _ = features(train, test, "id", "y", freq=False)
    assert not any(c.endswith("_freq") for c in plain)


def test_score_and_rank():
    y = np.array([0, 0, 1, 1])
    assert score("binary", y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert score("regression", np.array([1.0, 3.0]), np.array([1.0, 1.0])) == np.sqrt(2.0)
    assert list(rank([10, 30, 20])) == [1 / 3, 1.0, 2 / 3]


def test_load_reads_target_and_id_from_sample_submission(tmp_path):
    comp = tmp_path / "playground-series-s6e12"
    comp.mkdir()
    pd.DataFrame({"id": [1, 2], "f": [0.5, 0.7], "label": [0, 1]}).to_csv(comp / "train.csv", index=False)
    pd.DataFrame({"id": [3], "f": [0.1]}).to_csv(comp / "test.csv", index=False)
    pd.DataFrame({"id": [3], "label": [0.5]}).to_csv(comp / "sample_submission.csv", index=False)
    train, test, sub, id_col, target, name = load(str(tmp_path))
    assert (id_col, target, name) == ("id", "label", "playground-series-s6e12")
    assert len(train) == 2 and len(test) == 1
