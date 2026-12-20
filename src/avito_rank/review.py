"""Optional diagnostics; never prioritize these above final inference."""

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import raw_day
from avito_rank.metrics import ExactNDCG, align, ndcg_per_query


def adversarial():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    parts = []
    for split, days in [("train", C.FINAL), ("test", C.TEST_DAYS)]:
        for d in days:
            x = raw_day(split, d, [*C.KEYS, *C.NUM])
            ids = (
                x["search_id"]
                .drop_duplicates()
                .sample(min(1000, x["search_id"].nunique()), random_state=C.SEED)
            )
            x = x[x["search_id"].isin(ids)].copy()
            x["is_test"] = int(split == "test")
            parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    x = d[C.NUM].replace([np.inf, -np.inf], np.nan)
    y = d["is_test"]
    tr, va = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=C.SEED).split(
            x, y, d["search_id"]
        )
    )
    m = HistGradientBoostingClassifier(max_iter=100, random_state=C.SEED)
    m.fit(x.iloc[tr], y.iloc[tr])
    print(
        "Adversarial ROC-AUC (numeric, no day/ID):",
        roc_auc_score(y.iloc[va], m.predict_proba(x.iloc[va])[:, 1]),
    )


def experiment_summary():
    import json

    files = list(C.RUNS.glob("*/cv.csv"))
    if files:
        pieces = []
        for p in files:
            r = pd.read_csv(p)
            spec_path = p.parent / "best.json"
            if not spec_path.exists():
                continue
            spec = json.loads(spec_path.read_text())
            r["selected"] = r.trees.eq(spec["iterations"])
            r["params"] = json.dumps(spec, sort_keys=True)
            pieces.append(r)
        results = pd.concat(pieces, ignore_index=True)
        results.to_csv(C.REPORTS / "experiments.csv", index=False)
        chosen = results[results.selected].pivot(
            index="run", columns="fold", values="ndcg"
        )
        chosen["mean"] = chosen.mean(axis=1)
        chosen = chosen.sort_values("mean", ascending=False)
        best_run = str(chosen.index[0])
        receipt = {
            "run": best_run,
            "dev": {k: float(v) for k, v in chosen.iloc[0].items()},
            "specification": json.loads((C.RUNS / best_run / "best.json").read_text()),
        }
        (C.METADATA / "best.json").write_text(json.dumps(receipt, indent=2))
        selected_specs = {
            run: json.loads((C.RUNS / run / "best.json").read_text())
            for run in chosen.index
        }
        chosen["trees"] = [selected_specs[run]["iterations"] for run in chosen.index]
        chosen["features"] = [selected_specs[run]["block"] for run in chosen.index]
        chosen["objective"] = [selected_specs[run]["kind"] for run in chosen.index]
        chosen["uses_pretrained"] = chosen.features.isin(
            {"e5", "semantic", "rich_semantic", "bge", "e5_bge", "rich_all", "rich_bge"}
        )
        chosen.to_csv(C.REPORTS / "selected_models.csv")
        print(chosen.head(15))
    blends, trials = [], []
    for path in sorted(C.RUNS.glob("*/blend.json")):
        spec = json.loads(path.read_text())
        blends.append(
            {
                "run": path.parent.name,
                "d2": spec["folds"][0],
                "d3": spec["folds"][1],
                "mean": spec["ndcg"],
                "mode": spec["mode"],
                "members": json.dumps(spec["members"]),
                "weights": json.dumps(spec["weights"]),
            }
        )
        trial_path = path.parent / "blend_trials.json"
        if trial_path.exists():
            for i, trial in enumerate(json.loads(trial_path.read_text())):
                trials.append(
                    {
                        "run": path.parent.name,
                        "trial": i,
                        **{
                            key: json.dumps(value)
                            if isinstance(value, (list, dict))
                            else value
                            for key, value in trial.items()
                        },
                    }
                )
    if blends:
        pd.DataFrame(blends).sort_values("mean", ascending=False).to_csv(
            C.REPORTS / "blends.csv", index=False
        )
    if trials:
        pd.DataFrame(trials).to_csv(C.REPORTS / "blend_trials.csv", index=False)


def paired_comparison(name, reference="pctr", source_prefix="oof", repeats=2000):
    """Paired query bootstrap; intervals are descriptive after dev selection."""
    rows = []
    rng = np.random.default_rng(C.SEED)
    for fold in C.DEV:
        x = pd.read_parquet(C.RUNS / name / f"{source_prefix}_{fold}.parquet")
        if reference != "pctr":
            r = pd.read_parquet(C.RUNS / reference / f"{source_prefix}_{fold}.parquet")
            x = align(x, r.rename(columns={"score": "reference"}), ["reference"])
            col = "reference"
        else:
            col = "pctr"
        evaluate = ExactNDCG(x)
        delta = (evaluate.per_query(x.score) - evaluate.per_query(x[col])).to_numpy()
        draws = []
        for _ in range(0, repeats, 100):
            ix = rng.integers(
                0, len(delta), size=(min(100, repeats - len(draws)), len(delta))
            )
            draws.extend(delta[ix].mean(axis=1))
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "model": name,
                "reference": reference,
                "fold": fold,
                "active_queries": len(delta),
                "delta": delta.mean(),
                "lower_95": lo,
                "upper_95": hi,
                "bootstrap_repeats": repeats,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(C.REPORTS / f"paired_{name}_vs_{reference}.csv", index=False)
    print(result.to_string(index=False))
    return result


def segment_analysis(name, fold="d3"):
    pred = pd.read_parquet(C.RUNS / name / f"oof_{fold}.parquet")
    day = C.DEV[fold][1][0]
    raw = raw_day("train", day, [*C.KEYS, "category", "user_history_present"])
    x = align(pred, raw, ["category", "user_history_present"])
    z = x.groupby("search_id").agg(
        category=("category", "first"),
        history=("user_history_present", "first"),
        size=("item_id", "size"),
        max_target=("target", "max"),
    )
    z["baseline"] = ndcg_per_query(x, "pctr")
    z["model"] = ndcg_per_query(x)
    z["delta"] = z.model - z.baseline
    z["size_bin"] = pd.cut(z["size"], [0, 10, 30, 50, np.inf])
    for c in ["category", "history", "size_bin", "max_target"]:
        print(
            z.groupby(c, dropna=False, observed=True)["delta"]
            .agg(["count", "mean"])
            .sort_values("count", ascending=False)
            .head(20)
        )


if __name__ == "__main__":
    experiment_summary()
