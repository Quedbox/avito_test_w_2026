"""Ranking/output interoperability checks for the unchanged organizer packer."""

import base64
import runpy
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from avito_rank.models import prepare

PACK = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "pack_submission.py")
)


def test_packed_top10_ties_and_positions():
    frame = pd.DataFrame(
        {
            "search_id": ["s"] * 12,
            "item_id": [f"{i:02}" for i in range(12)],
            "score": [1.0] * 12,
        }
    )
    frame.loc[11, "score"] = 2.0
    packed = PACK["pack_submission"](frame.sample(frac=1, random_state=5))
    header, identifier, payload = packed.strip().splitlines()
    assert header == "BOOTCAMP-TOP10-1"
    assert len(identifier) == 64
    positions = np.frombuffer(zlib.decompress(base64.b64decode(payload)), dtype="u1")
    assert positions.tolist() == [11, *range(9)]


def test_submission_rejects_missing_or_nonfinite_scores():
    keys = pd.DataFrame({"search_id": ["s", "s"], "item_id": ["a", "b"]})
    predictions = keys.assign(score=[1.0, np.nan])
    with pytest.raises(ValueError):
        PACK["align_predictions"](keys, predictions)
    with pytest.raises(ValueError):
        PACK["align_predictions"](keys, predictions.iloc[:1].fillna(0))


def test_feature_contract_excludes_labels_identifiers_day_and_raw_text():
    frame = pd.DataFrame(
        {
            "search_id": ["s"],
            "item_id": ["a"],
            "target": [3],
            "day": [4],
            "query": ["private"],
            "title": ["private"],
            "pctr": [0.1],
        }
    )
    x, columns, _, _ = prepare(frame, "cat_norm")
    assert columns == ["pctr"]
    with pytest.raises(ValueError):
        prepare(frame, "cat_norm", columns=["target"])
    assert x.pctr.iloc[0] == 0.1


def test_residual_prediction_keeps_pctr_offset():
    from avito_rank.models import predict

    class ZeroResidual:
        def predict(self, frame, **kwargs):
            assert kwargs["prediction_type"] == "RawFormulaVal"
            return np.zeros(len(frame))

    frame = pd.DataFrame({"pctr_share": [0.1, 0.8, 0.0]})
    bundle = {
        "model": ZeroResidual(),
        "columns": ["pctr_share"],
        "categories": None,
        "kind": "cat_log_offset",
    }
    assert predict(bundle, frame) == pytest.approx([0.1, 0.8, 1e-5])
    bundle["kind"] = "cat_poisson"
    assert predict(bundle, frame) == pytest.approx(np.log([0.1, 0.8, 1e-5]))


def test_temporal_guard_rejects_label_window_overlap():
    from avito_rank.splits import validate_days

    validate_days([0, 1], [3])
    with pytest.raises(ValueError):
        validate_days([0, 1], [2])


def test_zero_pctr_query_has_uniform_finite_offset():
    from avito_rank.models import pctr_prior

    frame = pd.DataFrame(
        {
            "pctr_share": pd.Series([np.nan, np.nan, 0.0], dtype="float32"),
            "query_size": [4, 4, 4],
        }
    )
    assert pctr_prior(frame) == pytest.approx([0.25, 0.25, 1e-5])
    assert str(pctr_prior(frame).dtype) == "float32"


def test_blend_transforms_and_zero_weight_pruning_keep_ties():
    from avito_rank.metrics import ndcg
    from avito_rank.train import score_transform, weighted_scores

    frame = pd.DataFrame(
        {
            "search_id": ["s"] * 4 + ["z"],
            "item_id": ["c", "a", "b", "d", "a"],
            "target": [0, 3, 1, 0, 1],
            "score": [-1.0, 2.0, 2.0, 0.0, 10.0],
        }
    )
    original = ndcg(frame)
    for mode in ["rank", "z", "rrf"]:
        transformed = frame.assign(score=score_transform(frame, "score", mode))
        assert ndcg(transformed) == pytest.approx(original)
        assert transformed.score.iloc[1] == transformed.score.iloc[2]
    matrix = np.array([[1.0, 3.0, 100.0], [2.0, 1.0, -100.0]])
    assert np.array_equal(
        weighted_scores(matrix, [0.75, 0.25, 0]),
        weighted_scores(matrix[:, :2], [0.75, 0.25]),
    )
