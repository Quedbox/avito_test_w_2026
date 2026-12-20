"""CLI: development, one holdout check, final refit, submission."""

import argparse
import gc
import json
import time
from datetime import UTC

import joblib
import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import load_features
from avito_rank.metrics import ExactNDCG, align, ndcg
from avito_rank.models import fit, predict
from avito_rank.splits import validate_days
from avito_rank.submission import pack, pctr_fallback

MODELS = [
    "cat",
    "cat_active",
    "cat_norm",
    "cat_multi",
    "lgb_rank",
    "cat_rank",
    "lgb_norm",
    "cat_two",
    "cat_log",
    "cat_log_offset",
    "cat_poisson",
    "xgb_norm",
    "xgb_rank",
    "xgb_poisson",
    "nn_poisson",
]
BLOCKS = [
    "tab",
    "lex",
    "tfidf",
    "semantic",
    "e5",
    "rich_v2",
    "rich_tfidf",
    "rich_semantic",
    "bge",
    "e5_bge",
    "rich_all",
    "rich_bge",
    "lex_cat_v3",
]


def run_dir(name):
    p = C.RUNS / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def dev(args):
    path = run_dir(args.name)
    if (path / "best.json").exists():
        raise ValueError("Completed run exists; use a distinct experiment name")
    spec = {
        "kind": args.model,
        "block": args.block,
        "depth": args.depth,
        "gpu": args.gpu,
        "no_history": args.no_history,
        "drop_recency": args.drop_recency,
        "seed": args.seed,
        "options": {
            key: value
            for key, value in {
                "seed": args.seed,
                "learning_rate": args.learning_rate,
                "l2": args.l2,
                "min_child_samples": args.min_child_samples,
            }.items()
            if value is not None
        },
        "cache_version": "v1",
        "iteration_unit": "full_pass_updates"
        if args.model.startswith("nn_")
        else "trees",
    }
    (path / "params.json").write_text(json.dumps(spec, indent=2))
    rows = []
    limits = sorted(
        {min(args.iterations, i) for i in (25, 50, 100, 250, 500, 800, args.iterations)}
    )
    for fold, (tr_days, va_days) in C.DEV.items():
        t = time.monotonic()
        validate_days(tr_days, va_days)
        tr = load_features(
            "train",
            tr_days,
            args.block,
            tr_days,
            active_only=args.model != "cat",
            no_history=args.no_history,
            drop_recency=args.drop_recency,
        )
        va = load_features(
            "train",
            va_days,
            args.block,
            tr_days,
            no_history=args.no_history,
            drop_recency=args.drop_recency,
        )
        print(f"FOLD {fold}: train={tr.shape}, validation={va.shape}", flush=True)
        assert (
            not pd.Index(tr.search_id.unique()).intersection(va.search_id.unique()).size
        )
        bundle = fit(
            tr, args.model, args.iterations, args.depth, args.gpu, spec["options"]
        )
        del tr
        gc.collect()
        base = va[C.KEYS + ["target", "pctr"]].copy()
        evaluator = ExactNDCG(base)
        base_score = evaluator(base.pctr)
        for n in limits:
            pred = base.assign(score=predict(bundle, va, n))
            value = evaluator(pred.score)
            pred.to_parquet(path / f"{fold}_{n}.parquet", index=False)
            row = {
                "run": args.name,
                "fold": fold,
                "trees": n,
                "ndcg": value,
                "pctr": base_score,
                "delta": value - base_score,
                "seconds": time.monotonic() - t,
                "features": args.block,
                "objective": args.model,
                "seed": args.seed,
                "no_history": args.no_history,
                "params": json.dumps(spec, sort_keys=True),
            }
            print({k: v for k, v in row.items() if k != "params"}, flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(path / "cv.csv", index=False)
        del va, bundle, base, pred
        gc.collect()
    result = pd.DataFrame(rows)
    result.to_csv(path / "cv.csv", index=False)
    # Equal fold average; optionally compare weighted active-query mean.
    chosen = int(result.groupby("trees")["ndcg"].mean().idxmax())
    spec["iterations"] = chosen
    for fold in C.DEV:
        pd.read_parquet(path / f"{fold}_{chosen}.parquet").to_parquet(
            path / f"oof_{fold}.parquet", index=False
        )
    (path / "best.json").write_text(json.dumps(spec, indent=2))
    print("DEV selection:", result.groupby("trees")["ndcg"].mean(), flush=True)


def one_prediction(name, mode):
    started = time.monotonic()
    path = run_dir(name)
    if mode == "holdout":
        selection_path = C.CHAMPION_CONFIG
        if not selection_path.exists():
            raise ValueError("Freeze DEV selection before opening holdout")
        selection = json.loads(selection_path.read_text())
        if name not in selection["members"]:
            raise ValueError("Run is outside the frozen holdout selection")
        if (path / "holdout.parquet").exists():
            print("Reusing the existing holdout prediction", name, flush=True)
            return pd.read_parquet(path / "holdout.parquet")
    spec = json.loads((path / "best.json").read_text())
    if mode == "holdout" and spec != selection["member_specs"][name]:
        raise ValueError(
            "Model specification differs from the frozen holdout selection"
        )
    tr_days, eval_days = C.HOLDOUT if mode == "holdout" else (C.FINAL, C.TEST_DAYS)
    split = "train" if mode == "holdout" else "test"
    if mode == "infer":
        bundle = joblib.load(path / "model.joblib")
        if bundle.get("training_spec", spec) != spec:
            raise ValueError("saved model specification differs from best.json")
    else:
        tr = load_features(
            "train",
            tr_days,
            spec["block"],
            tr_days,
            active_only=spec["kind"] != "cat",
            no_history=spec.get("no_history", False),
            drop_recency=spec.get("drop_recency", False),
        )
        bundle = fit(
            tr,
            spec["kind"],
            spec["iterations"],
            spec["depth"],
            spec["gpu"],
            spec.get("options"),
        )
        del tr
        gc.collect()
    if mode == "final":
        bundle["training_spec"] = spec
        temporary_model = path / "model.tmp.joblib"
        joblib.dump(bundle, temporary_model, compress=0)
        temporary_model.replace(path / "model.joblib")
    parts = []
    for d in eval_days:
        va = load_features(
            split,
            [d],
            spec["block"],
            tr_days,
            no_history=spec.get("no_history", False),
            drop_recency=spec.get("drop_recency", False),
        )
        keep = C.KEYS + ["pctr"] + (["target"] if mode == "holdout" else [])
        pred = va[keep].copy()
        pred["score"] = predict(bundle, va)
        parts.append(pred)
        del va
        gc.collect()
    pred = pd.concat(parts, ignore_index=True)
    target = path / f"{'final' if mode == 'infer' else mode}.parquet"
    temporary_prediction = target.with_suffix(".tmp.parquet")
    pred.to_parquet(temporary_prediction, index=False)
    temporary_prediction.replace(target)
    if mode == "holdout":
        print("HOLDOUT", name, ndcg(pred), "pctr", ndcg(pred, "pctr"))
    metadata = {
        "run": name,
        "stage": mode,
        "specification": spec,
        "train_days": tr_days,
        "evaluation_days": eval_days,
        "rows": len(pred),
        "queries": pred.search_id.nunique(),
        "seconds": time.monotonic() - started,
    }
    if mode == "holdout":
        metadata.update(ndcg=ndcg(pred), pctr=ndcg(pred, "pctr"))
    (path / f"{mode}_metadata.json").write_text(json.dumps(metadata, indent=2))
    return pred


def score_transform(df, col, mode):
    g = df.groupby("search_id", sort=False)[col]
    if mode == "raw":
        return df[col]
    if mode == "rank":
        return g.rank(method="average", pct=True)
    if mode == "rrf":
        return 1 / (10 + g.rank(method="average", ascending=False))
    if mode != "z":
        raise ValueError(f"unknown score transform: {mode}")
    return (
        (df[col] - g.transform("mean")) / g.transform("std").clip(lower=1e-12)
    ).fillna(0)


def blend_frame(names, source):
    names = list(names)

    def read(name):
        path = C.RUNS / name / f"{source}.parquet"
        return pd.read_parquet(path)

    out = read(names[0]).rename(columns={"score": names[0]})
    for name in names[1:]:
        p = read(name).rename(columns={"score": name})
        out = align(out, p, [name])
    return out


def weighted_scores(matrix, weights):
    """Use a fixed accumulation order for search, OOF and final inference."""
    matrix = np.asarray(matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(weights):
        raise ValueError("blend dimensions differ")
    result = np.zeros(len(matrix), dtype=float)
    for column, weight in enumerate(weights):
        if weight:
            result += weight * matrix[:, column]
    return result


def choose_blend(args):
    names = list(args.members or [])
    if (
        not names
        or len(set(names)) != len(names)
        or set(names).intersection([*C.KEYS, "target", "pctr", "score"])
    ):
        raise ValueError("unique non-reserved member names required")
    cols = ["pctr", *names]
    data = [blend_frame(names, f"oof_{fold}") for fold in C.DEV]
    evaluators = [ExactNDCG(d) for d in data]
    rng = np.random.default_rng(C.SEED)
    weights = [np.eye(len(cols))[i] for i in range(len(cols))]
    weights += [np.full(len(cols), 1 / len(cols))]
    for first in range(len(cols)):
        for second in range(first + 1, len(cols)):
            for w in (0.1, 0.25, 0.5, 0.75, 0.9):
                vector = np.zeros(len(cols))
                vector[first], vector[second] = w, 1 - w
                weights.append(vector)
    weights += list(rng.dirichlet(np.ones(len(cols)), size=args.trials))
    scores = []
    for mode in ("rank", "z", "rrf"):
        matrices = [
            np.column_stack([score_transform(d, c, mode) for c in cols]) for d in data
        ]
        for w in weights:
            vals = [
                evaluate(weighted_scores(m, w))
                for evaluate, m in zip(evaluators, matrices)
            ]
            scores.append(
                {
                    "mode": mode,
                    "weights": w.tolist(),
                    "ndcg": float(np.mean(vals)),
                    "folds": vals,
                }
            )
    selected = max(scores, key=lambda trial: trial["ndcg"])
    active = np.flatnonzero(np.asarray(selected["weights"]) > 0)
    active_columns = [cols[i] for i in active]
    active_members = [name for name in names if name in active_columns]
    best = {
        **selected,
        "members": active_members or names[:1],
        "columns": active_columns,
        "weights": [selected["weights"][i] for i in active],
        "candidate_members": names,
        "candidate_columns": cols,
        "original_weights": selected["weights"],
        "accumulation": "ordered_sum",
    }
    path = run_dir(args.name)
    (path / "blend_trials.json").write_text(json.dumps(scores, indent=2))
    verified = []
    for fold, frame, evaluate in zip(C.DEV, data, evaluators):
        matrix = np.column_stack(
            [score_transform(frame, col, best["mode"]) for col in active_columns]
        )
        prediction = weighted_scores(matrix, best["weights"])
        verified.append(evaluate(prediction))
        out = frame[C.KEYS + ["target", "pctr"]].assign(score=prediction)
        out.to_parquet(path / f"oof_{fold}.parquet", index=False)
    if not np.allclose(verified, best["folds"], rtol=0, atol=1e-14):
        raise ValueError("pruned blend differs from evaluated predictions")
    (path / "blend.json").write_text(json.dumps(best, indent=2))
    print(best, flush=True)


def apply_blend(name, stage):
    path = run_dir(name)
    spec = json.loads((path / "blend.json").read_text())
    if stage == "holdout":
        frozen = json.loads(C.CHAMPION_CONFIG.read_text())
        if name != frozen["champion"] or spec != frozen["specification"]:
            raise ValueError("Blend differs from the frozen holdout selection")
        if (path / "holdout_metadata.json").exists():
            print("Reusing existing holdout blend", name, flush=True)
            return
    d = blend_frame(spec["members"], stage)
    mat = np.column_stack(
        [score_transform(d, c, spec["mode"]) for c in spec["columns"]]
    )
    d["score"] = (
        weighted_scores(mat, spec["weights"])
        if spec.get("accumulation") == "ordered_sum"
        else mat @ np.asarray(spec["weights"])
    )
    keep = C.KEYS + ["pctr", "score"] + (["target"] if stage == "holdout" else [])
    d[keep].to_parquet(path / f"{stage}.parquet", index=False)
    if stage == "holdout":
        print("HOLDOUT blend", ndcg(d), "pctr", ndcg(d, "pctr"))
    metadata = {
        "run": name,
        "stage": stage,
        "rows": len(d),
        "queries": d.search_id.nunique(),
        "specification": spec,
    }
    if stage == "holdout":
        metadata.update(ndcg=ndcg(d), pctr=ndcg(d, "pctr"))
    (path / f"{stage}_metadata.json").write_text(json.dumps(metadata, indent=2))


def freeze_selection(name):
    import hashlib
    from datetime import datetime

    path = run_dir(name)
    blend = path / "blend.json"
    spec = json.loads((blend if blend.exists() else path / "best.json").read_text())
    members = spec["members"] if blend.exists() else [name]
    receipt = {
        "champion": name,
        "members": members,
        "specification": spec,
        "member_specs": {
            m: json.loads((C.RUNS / m / "best.json").read_text()) for m in members
        },
        "frozen_utc": datetime.now(UTC).isoformat(),
        "packer_sha256": hashlib.sha256(C.PACK_SCRIPT.read_bytes()).hexdigest(),
        "holdout_policy": "Evaluate once; do not tune models or blend weights on day 4",
    }
    target = C.CHAMPION_CONFIG
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError("A holdout selection is already frozen")
    target.write_text(json.dumps(receipt, indent=2))
    print("FROZEN", name, members, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "dev",
            "holdout",
            "final",
            "infer",
            "pctr",
            "blend",
            "blend-holdout",
            "blend-final",
            "pack",
            "freeze",
        ],
    )
    p.add_argument("--name", required=True)
    p.add_argument("--model", choices=MODELS, default="cat_norm")
    p.add_argument("--block", choices=BLOCKS, default="tab")
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--no-history", action="store_true")
    p.add_argument("--drop-recency", action="store_true")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--l2", type=float)
    p.add_argument("--min-child-samples", type=int)
    p.add_argument("--members", nargs="+")
    p.add_argument("--trials", type=int, default=6)
    a = p.parse_args()
    if a.action == "dev":
        dev(a)
    elif a.action == "freeze":
        freeze_selection(a.name)
    elif a.action in ("holdout", "final", "infer"):
        one_prediction(a.name, a.action)
    elif a.action == "blend":
        choose_blend(a)
    elif a.action.startswith("blend-"):
        apply_blend(a.name, a.action.split("-")[1])
    elif a.action == "pctr":
        pctr_fallback(a.name)
    else:
        pack(a.name)


if __name__ == "__main__":
    main()
