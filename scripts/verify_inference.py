"""Replay saved-model inference and verify the exact delivered ranking."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.metrics import align


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", default=str(C.CHAMPION_CONFIG))
    parser.add_argument("--stem", default="submission")
    args = parser.parse_args()
    selection = json.loads(Path(args.selection).read_text())
    name = selection["champion"]
    path = C.RUNS / name
    before = pd.read_parquet(path / "final.parquet")[[*C.KEYS, "score"]].rename(
        columns={"score": "previous_score"}
    )
    packed = (C.ARTIFACTS / "final" / f"{args.stem}-top10.txt").read_bytes()
    subprocess.run(
        [
            sys.executable,
            str(C.ROOT / "scripts" / "predict_champion.py"),
            "--selection",
            args.selection,
            "--stem",
            args.stem,
        ],
        check=True,
    )
    after = pd.read_parquet(path / "final.parquet")[[*C.KEYS, "score"]]
    comparison = align(before, after, ["score"])
    current = (C.ARTIFACTS / "final" / f"{args.stem}-top10.txt").read_bytes()
    ranking_exact = packed == current
    if not ranking_exact:
        raise ValueError("saved-model replay changed the packed ranking")
    result = {
        "run": name,
        "rows": len(comparison),
        "score_bitwise_equal": bool(
            np.array_equal(comparison.previous_score, comparison.score)
        ),
        "maximum_absolute_score_difference": float(
            np.abs(comparison.previous_score - comparison.score).max()
        ),
        "packed_ranking_exact": ranking_exact,
        "packed_sha256": hashlib.sha256(current).hexdigest(),
    }
    receipt = (
        "inference_verification.json"
        if args.stem == "submission"
        else f"{args.stem}_inference_verification.json"
    )
    (C.METADATA / receipt).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
