"""Frozen local multilingual cross-encoder scores; full candidate coverage."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import group_relative, raw_day


def score_pairs(model, tokenizer, pairs, device, batch_size):
    import torch

    # Length buckets reduce padding; restore the original pair order afterwards.
    order = np.argsort([len(q) + len(t) for q, t in pairs], kind="stable")
    result = np.empty(len(pairs), dtype=np.float32)
    start = 0
    size = batch_size
    while start < len(order):
        indices = order[start : start + size]
        part = [pairs[int(i)] for i in indices]
        inputs = tokenizer(
            [p[0] for p in part],
            [p[1] for p in part],
            padding=True,
            truncation=True,
            max_length=C.BGE_MAX_LENGTH,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        try:
            with torch.inference_mode():
                inputs = {k: v.to(device) for k, v in inputs.items()}
                scores = model(**inputs).logits[:, 0].float().cpu().numpy()
            result[indices] = scores
            start += len(indices)
        except torch.cuda.OutOfMemoryError:
            del inputs
            torch.cuda.empty_cache()
            if size <= 8:
                raise
            size //= 2
            print("Cross-encoder batch reduced to", size, flush=True)
    return result


def encode_day(model, tokenizer, split, day, device, batch_size, probe):
    suffix = "_probe" if probe else ""
    path = C.CACHE / f"bge96{suffix}_{split}_d{day}.parquet"
    provenance = {
        "model": C.BGE_MODEL,
        "revision": C.BGE_REVISION,
        "max_length": C.BGE_MAX_LENGTH,
        "precision": "float16",
        "coverage": "full queries",
    }
    if path.exists() and not probe:
        receipt = json.loads(path.with_suffix(".json").read_text())
        if any(receipt.get(k) != v for k, v in provenance.items()):
            raise ValueError("cross-encoder cache provenance mismatch")
        return
    df = raw_day(split, day, [*C.KEYS, "query", "title"])
    if probe:
        ids = df.search_id.drop_duplicates().sample(
            min(probe, df.search_id.nunique()), random_state=C.SEED
        )
        df = df[df.search_id.isin(ids)].reset_index(drop=True)
    start = time.monotonic()
    pieces = []
    for lo in range(0, len(df), 20_000):
        part = df.iloc[lo : lo + 20_000]
        q = part["query"].fillna("").astype(str)
        t = part["title"].fillna("").astype(str)
        codes, pairs = pd.factorize(pd.MultiIndex.from_arrays([q, t]), sort=False)
        scores = score_pairs(model, tokenizer, list(pairs), device, batch_size)[codes]
        scores[(q.eq("") | t.eq("")).to_numpy()] = np.nan
        pieces.append(scores)
        if lo % 100_000 == 0:
            print(
                f"BGE {split} day {day}: {min(lo + len(part), len(df))}/{len(df)}, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    out = df[C.KEYS].copy()
    out["bge_score"] = np.concatenate(pieces)
    group_relative(out, "bge_score")
    temporary = path.with_suffix(".tmp.parquet")
    out.to_parquet(temporary, index=False)
    temporary.replace(path)
    provenance.update(
        rows=len(out),
        seconds=time.monotonic() - start,
        batch_size=batch_size,
        split=split,
        day=day,
        missing_scores=int(out.bge_score.isna().sum()),
    )
    path.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    print("BGE COMPLETE", json.dumps(provenance), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--days", nargs="+", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probe", type=int, default=0)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(C.THREADS)
    receipt = json.loads((C.ARTIFACTS / "reranker_model.json").read_text())
    if receipt["revision"] != C.BGE_REVISION:
        raise ValueError("reranker revision differs from configuration")
    path = receipt["local_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float16 if args.device == "cuda" else torch.float32,
    )
    model.to(args.device).eval()
    for day in args.days:
        encode_day(
            model, tokenizer, args.split, day, args.device, args.batch_size, args.probe
        )


if __name__ == "__main__":
    main()
