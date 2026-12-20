"""Optional historical residual score: strictly past labels, warm items only."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import raw_day
from avito_rank.metrics import ndcg, normalized_labels


def read(split, days):
    cols = [*C.KEYS, "pctr"] + (["target"] if split == "train" else [])
    return pd.concat([raw_day(split, d, cols) for d in days], ignore_index=True)


def predict(train_days, split, eval_days, alpha=10):
    assert max(train_days) <= min(eval_days) - 2
    tr = read("train", train_days)
    ev = read(split, eval_days)
    active = tr.groupby("search_id")["target"].transform("max").gt(0)
    tr = tr.loc[active].copy()
    tr["gain"] = normalized_labels(tr)
    tr["pbin"] = pd.qcut(tr["pctr"], 30, duplicates="drop")
    tr["residual"] = tr["gain"] - tr.groupby("pbin", observed=True)["gain"].transform(
        "mean"
    )
    prior = max(float(tr["gain"].mean()), 1e-8)
    stats = tr.groupby("item_id")["residual"].agg(["sum", "count"])
    residual = (stats["sum"] / (stats["count"] + alpha)) / prior
    warm = ev["item_id"].isin(stats.index)
    print("warm active-history rows", warm.mean())
    correction = ev["item_id"].map(residual).fillna(0).clip(-1, 1)
    ev["score"] = np.log(ev["pctr"].clip(lower=1e-12)) + correction
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "holdout", "final"])
    p.add_argument("--name", default="item_prior")
    p.add_argument("--alpha", type=float, default=10)
    a = p.parse_args()
    path = C.RUNS / a.name
    path.mkdir(parents=True, exist_ok=True)
    spec = {
        "kind": "item_prior",
        "block": "past_item_residual",
        "alpha": a.alpha,
        "iterations": 0,
        "seed": C.SEED,
    }
    (path / "best.json").write_text(json.dumps(spec, indent=2))
    stages = {f"oof_{f}": (tr, "train", va) for f, (tr, va) in C.DEV.items()}
    if a.stage == "holdout":
        stages = {"holdout": (C.HOLDOUT[0], "train", C.HOLDOUT[1])}
    elif a.stage == "final":
        stages = {"final": (C.FINAL, "test", C.TEST_DAYS)}
    rows = []
    for name, (tr, split, va) in stages.items():
        started = time.monotonic()
        pred = predict(tr, split, va, a.alpha)
        pred.to_parquet(path / f"{name}.parquet", index=False)
        if split == "train":
            value, baseline = ndcg(pred), ndcg(pred, "pctr")
            print(name, "prior", value, "pctr", baseline)
            rows.append(
                {
                    "run": a.name,
                    "fold": name.removeprefix("oof_"),
                    "trees": 0,
                    "ndcg": value,
                    "pctr": baseline,
                    "delta": value - baseline,
                    "features": "past_item_residual",
                    "objective": "item_prior",
                    "seed": C.SEED,
                    "seconds": time.monotonic() - started,
                }
            )
    if a.stage == "dev":
        pd.DataFrame(rows).to_csv(path / "cv.csv", index=False)


if __name__ == "__main__":
    main()
