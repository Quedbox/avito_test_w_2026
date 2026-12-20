import numpy as np
import pandas as pd
import pytest

from avito_rank.features.tabular import normalize, text_pair
from avito_rank.metrics import align, ndcg, normalized_labels


def test_metric_and_ties():
    d = pd.DataFrame(
        {
            "search_id": ["s"] * 3 + ["z"],
            "item_id": ["c", "a", "b", "a"],
            "target": [0, 3, 1, 0],
            "score": [0, 1, 1, 0],
        }
    )
    assert ndcg(d) == pytest.approx(1)
    d["score"] = [1, 0, 0, 0]
    assert ndcg(d) == pytest.approx((3 / np.log2(3) + 1 / 2) / (3 + 1 / np.log2(3)))
    y = normalized_labels(d)
    assert y[1] / y[2] == pytest.approx(3)
    assert y[-1] == 0


def test_top10():
    d = pd.DataFrame(
        {
            "search_id": ["s"] * 11,
            "item_id": [str(i) for i in range(11)],
            "target": [0] * 10 + [3],
            "score": list(range(10, -1, -1)),
        }
    )
    assert ndcg(d) == 0


def test_keys():
    a = pd.DataFrame({"search_id": ["x", "x"], "item_id": ["01", "02"]})
    b = a.iloc[::-1].assign(score=[2.0, 1.0])
    assert align(a, b, ["score"]).score.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        align(a, b.assign(item_id=["02", "03"]), ["score"])


def test_lexical():
    assert normalize("ЁЖ  12 [скрыто]") == "еж 12"
    f = text_pair("iphone 13", "iphone 12")
    assert f[2] == 0.5 and f[7] == 1


def test_day_splits():
    from avito_rank.config import DEV, FINAL, HOLDOUT, TEST_DAYS

    for train, val in [*DEV.values(), HOLDOUT]:
        assert max(train) <= min(val) - 2
    assert max(FINAL) <= min(TEST_DAYS) - 2


def test_repeated_metric_matches_reference():
    from avito_rank.metrics import ExactNDCG

    rng = np.random.default_rng(123)
    d = (
        pd.DataFrame(
            {
                "search_id": np.repeat(["z", "a", "b", "c"], [35, 20, 7, 11]),
                "item_id": [f"{i:04x}" for i in range(73)],
                "target": rng.choice([0, 1, 3], 73),
                "score": rng.integers(0, 5, 73).astype(float),
            }
        )
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    d.loc[d.search_id.eq("a"), "target"] = 0
    for k in [1, 10, 30]:
        evaluator = ExactNDCG(d, k)
        assert evaluator(d.score) == pytest.approx(ndcg(d, k=k), abs=1e-14)
    with pytest.raises(ValueError):
        evaluator(np.full(len(d), np.nan))
