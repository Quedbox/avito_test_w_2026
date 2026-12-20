"""Optional local E5 inference. Run a timing probe before full extraction."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import group_relative, raw_day


def encode_safely(model, texts, batch_size):
    import torch

    size = min(batch_size, getattr(model, "_avito_batch_size", batch_size))
    while True:
        try:
            result = model.encode(
                texts,
                batch_size=size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            model._avito_batch_size = size
            return result
        except torch.cuda.OutOfMemoryError:
            if size <= 16:
                raise
            size //= 2
            torch.cuda.empty_cache()
            print(f"CUDA batch reduced to {size}", flush=True)


def encode_day(model, split, day, batch_size=128, probe=0):
    path = C.CACHE / f"e5_{split}_d{day}.parquet"
    provenance = {
        "model": C.E5_MODEL,
        "revision": C.E5_REVISION,
        "max_seq_length": C.E5_MAX_LENGTH,
        "normalized": True,
    }
    if path.exists() and not probe:
        receipt = json.loads(path.with_suffix(".json").read_text())
        if any(receipt.get(k) != v for k, v in provenance.items()):
            raise ValueError("semantic cache provenance mismatch")
        return
    df = raw_day(split, day, [*C.KEYS, "query", "title"])
    if probe:
        ids = (
            df["search_id"]
            .drop_duplicates()
            .sample(min(probe, df["search_id"].nunique()), random_state=C.SEED)
        )
        df = df[df["search_id"].isin(ids)].reset_index(drop=True)
    start = time.monotonic()
    pieces = []
    for lo in range(0, len(df), 20_000):
        part = df.iloc[lo : lo + 20_000]
        # Explicitly deduplicate within manageable chunks. Never build all-pairs.
        q = part["query"].fillna("").astype(str)
        t = part["title"].fillna("").astype(str)
        qc, uq = pd.factorize(q)
        tc, ut = pd.factorize(t)
        qe = encode_safely(
            model,
            ["query: " + s for s in uq],
            batch_size=batch_size,
        )
        te = encode_safely(
            model,
            ["passage: " + s for s in ut],
            batch_size=batch_size,
        )
        scores = np.einsum(
            "ij,ij->i", qe[qc].astype("float32"), te[tc].astype("float32")
        )
        scores[(q.eq("") | t.eq("")).to_numpy()] = np.nan
        pieces.append(scores)
        if lo % 100_000 == 0:
            print(
                f"E5 {split} day {day}: {min(lo + len(part), len(df))}/{len(df)}, "
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
    result = df[C.KEYS].copy()
    result["e5_cos"] = np.concatenate(pieces)
    group_relative(result, "e5_cos")
    print(split, day, len(result), "elapsed", time.monotonic() - start, flush=True)
    if probe:
        path = C.CACHE / f"e5_probe_{split}_d{day}.parquet"
        result.to_parquet(path, index=False)
    else:
        tmp = path.with_suffix(".tmp.parquet")
        result.to_parquet(tmp, index=False)
        tmp.replace(path)
    provenance.update(
        split=split,
        day=day,
        rows=len(result),
        seconds=time.monotonic() - start,
        batch_size=batch_size,
        missing_scores=int(result.e5_cos.isna().sum()),
    )
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "test"], required=True)
    p.add_argument("--days", nargs="+", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--probe", type=int, default=0, help="number of whole queries")
    p.add_argument("--model-path")
    a = p.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(C.THREADS)
    model_path = a.model_path
    if not model_path:
        metadata = json.loads((C.ARTIFACTS / "semantic_model.json").read_text())
        model_path = metadata["local_path"]
    model = SentenceTransformer(
        model_path, device=a.device, local_files_only=True, trust_remote_code=False
    )
    model.max_seq_length = C.E5_MAX_LENGTH
    if a.device == "cuda":
        model.half()
    for d in a.days:
        encode_day(model, a.split, d, a.batch_size, a.probe)


if __name__ == "__main__":
    main()
