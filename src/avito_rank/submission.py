"""Submission export using the unchanged official organizer packer."""

import hashlib
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.metrics import align


def pack(name):
    path = C.RUNS / name
    path.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(path / "final.parquet")
    sample = pd.read_csv(
        C.RAW / "sample_submission.csv", dtype={k: "string" for k in C.KEYS}
    )
    test = pd.read_csv(
        C.RAW / "test.csv.gz", usecols=C.KEYS, dtype={k: "string" for k in C.KEYS}
    )
    align(sample[C.KEYS], test, [])
    sub = align(sample[C.KEYS], pred, ["score"])
    assert np.isfinite(sub["score"]).all()
    assert list(sub) == [*C.KEYS, "score"]
    suffix = time.strftime("%Y%m%d_%H%M%S")
    csv = path / f"submission_{suffix}.csv"
    output = path / f"submission-top10_{suffix}.txt"
    sub.to_csv(csv, index=False, mode="x")
    subprocess.run(
        [
            sys.executable,
            str(C.ROOT / "scripts" / "pack_submission.py"),
            str(csv),
            "--candidates",
            str(C.RAW / "test.csv.gz"),
            "--output",
            str(output),
        ],
        check=True,
    )
    with output.open(encoding="ascii") as f:
        assert f.readline().strip() == "BOOTCAMP-TOP10-1"
    print("READY:", output, "rows", len(sub), flush=True)
    manifest = {
        "run": name,
        "rows": len(sub),
        "queries": sub.search_id.nunique(),
        "csv": str(csv),
        "packed": str(output),
        "packer_exit_code": 0,
        "header": "BOOTCAMP-TOP10-1",
        "finite_scores": True,
        "test_sample_keys_equal": True,
    }
    (path / "submission_manifest.json").write_text(json.dumps(manifest, indent=2))


def pctr_fallback(name):
    path = C.RUNS / name
    path.mkdir(parents=True, exist_ok=True)
    x = pd.read_csv(
        C.RAW / "test.csv.gz",
        usecols=[*C.KEYS, "pctr"],
        dtype={k: "string" for k in C.KEYS},
        float_precision="round_trip",
    )
    x = x.rename(columns={"pctr": "score"})
    x.to_parquet(path / "final.parquet", index=False)
    pack(name)


def stage_submission(name, stem="submission"):
    """Copy a verified local pack into the final delivery directory atomically."""
    source = C.RUNS / name
    manifest = json.loads((source / "submission_manifest.json").read_text())
    expected = json.loads((C.METADATA / "data_contract.json").read_text())["test"][
        "rows"
    ]
    if manifest["rows"] != expected or manifest["packer_exit_code"] != 0:
        raise ValueError("unverified submission manifest")
    final = C.ARTIFACTS / "final"
    final.mkdir(parents=True, exist_ok=True)
    for kind, filename in [("csv", f"{stem}.csv"), ("packed", f"{stem}-top10.txt")]:
        target = final / filename
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(manifest[kind], temporary)
        temporary.replace(target)
        manifest[kind] = str(target)
    with open(manifest["packed"], "rb") as handle:
        manifest["packed_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    (final / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("FINAL ARTIFACT", manifest["packed"], flush=True)
    return manifest
