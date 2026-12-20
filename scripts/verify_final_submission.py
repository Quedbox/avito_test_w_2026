"""End-to-end validation of the actual final CSV and packed payload."""

import argparse
import base64
import hashlib
import json
import runpy
import zipfile
import zlib

import numpy as np
import pandas as pd

from avito_rank import config as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stem", default="submission")
    args = parser.parse_args()
    final = C.ARTIFACTS / "final"
    manifest = json.loads((final / f"{args.stem}_manifest.json").read_text())
    csv = manifest["csv"]
    packed = manifest["packed"]
    module = runpy.run_path(str(C.PACK_SCRIPT))
    keys = pd.read_csv(
        C.TEST_RAW,
        usecols=C.KEYS,
        dtype={k: "string" for k in C.KEYS},
        keep_default_na=False,
    )
    predictions = pd.read_csv(
        csv, dtype={k: "string" for k in C.KEYS}, float_precision="round_trip"
    )
    aligned = module["align_predictions"](keys, predictions)
    expected = module["pack_submission"](aligned)
    with open(packed, encoding="ascii") as handle:
        actual = handle.read()
    if actual != expected:
        raise ValueError("packed payload differs from the final CSV")
    header, fingerprint, payload = actual.strip().splitlines()
    sizes = keys.sort_values(C.KEYS).groupby("search_id", sort=False).size().to_numpy()
    dtype = module["INDEX_DTYPES"][module["index_format"](sizes.max())]
    indices = np.frombuffer(
        zlib.decompress(base64.b64decode(payload, validate=True)), dtype=dtype
    )
    assert len(indices) == int(np.minimum(sizes, 10).sum())
    start = 0
    for size in sizes:
        count = min(int(size), 10)
        part = indices[start : start + count]
        assert len(np.unique(part)) == count and (part < size).all()
        start += count
    packer_hash = hashlib.sha256(C.PACK_SCRIPT.read_bytes()).hexdigest()
    frozen = json.loads(C.CHAMPION_CONFIG.read_text())
    assert packer_hash == frozen["packer_sha256"]
    snapshots = sorted(C.ARTIFACTS.glob("initial_snapshot_*/previous_work.zip"))
    if snapshots:
        with zipfile.ZipFile(snapshots[0]) as archive:
            assert (
                archive.read("scripts/pack_submission.py") == C.PACK_SCRIPT.read_bytes()
            )
    with open(packed, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    result = {
        "rows": len(aligned),
        "queries": len(sizes),
        "header": header,
        "fingerprint": fingerprint,
        "top10_indices": len(indices),
        "finite_scores": bool(np.isfinite(aligned.score).all()),
        "packed_matches_csv": True,
        "indices_unique_and_in_bounds": True,
        "organizer_packer_unchanged": True,
        "packer_sha256": packer_hash,
        "packed_sha256": digest,
    }
    (C.METADATA / f"{args.stem}_verification.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
