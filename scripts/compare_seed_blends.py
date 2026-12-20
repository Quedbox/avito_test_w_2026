"""Small constrained ensemble search: equal-weight seed bag plus distinct losses."""

import argparse
import json
import time

import numpy as np

from avito_rank import config as C
from avito_rank.metrics import ExactNDCG
from avito_rank.train import blend_frame, run_dir, score_transform, weighted_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    names = [
        "poisson_bge_norec",
        "poisson_bge_seed73",
        "poisson_bge_seed2026",
        "poisson_bge_d6",
        "multi_bge",
    ]
    if args.rich:
        names[3] = "poisson_rich_bge"
    frames = [blend_frame(names, f"oof_{fold}") for fold in C.DEV]
    evaluators = [ExactNDCG(frame) for frame in frames]
    weights = []
    if args.rich:
        for multi in [0.15, 0.25, 0.35]:
            for rich in [0.0, 0.15, 0.25]:
                weights.append(np.array([(1 - multi - rich) / 3] * 3 + [rich, multi]))
    else:
        for seed_bag in [0.0, 0.5, 0.75, 1.0]:
            for deep in [0.0, 0.1, 0.25, 0.5, 1.0]:
                if seed_bag + deep > 1:
                    continue
                weights.append(
                    np.array([seed_bag / 3] * 3 + [deep, 1 - seed_bag - deep])
                )
    trials = []
    for mode in ["z", "rank", "rrf"] if args.rich else ["raw", "z", "rank", "rrf"]:
        matrices = [
            np.column_stack([score_transform(frame, col, mode) for col in names])
            for frame in frames
        ]
        for vector in weights:
            if mode == "raw" and vector[-1] > 0:
                continue
            scores = [
                metric(weighted_scores(matrix, vector))
                for metric, matrix in zip(evaluators, matrices)
            ]
            trials.append(
                {
                    "mode": mode,
                    "weights": vector.tolist(),
                    "folds": scores,
                    "ndcg": float(np.mean(scores)),
                }
            )
    best = max(trials, key=lambda r: r["ndcg"])
    active = np.flatnonzero(np.asarray(best["weights"]) > 0)
    best = {
        **best,
        "members": [names[i] for i in active],
        "columns": [names[i] for i in active],
        "weights": [best["weights"][i] for i in active],
        "accumulation": "ordered_sum",
        "candidate_members": names,
        "constraint": "three Poisson seeds have equal weights",
        "seconds": time.monotonic() - started,
        "trials": len(trials),
    }
    path = run_dir("champion_richmix" if args.rich else "champion_seedmix")
    for fold, frame, metric in zip(C.DEV, frames, evaluators):
        matrix = np.column_stack(
            [score_transform(frame, col, best["mode"]) for col in best["columns"]]
        )
        score = weighted_scores(matrix, best["weights"])
        expected = best["folds"][list(C.DEV).index(fold)]
        assert abs(metric(score) - expected) < 1e-14
        frame[C.KEYS + ["target", "pctr"]].assign(score=score).to_parquet(
            path / f"oof_{fold}.parquet", index=False
        )
    (path / "blend.json").write_text(json.dumps(best, indent=2))
    (path / "blend_trials.json").write_text(json.dumps(trials, indent=2))
    print(json.dumps(best, indent=2), flush=True)


if __name__ == "__main__":
    main()
