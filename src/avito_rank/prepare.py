"""Verify the supplied data contract without materializing raw text."""

import argparse
import gc
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from avito_rank import config as C
from avito_rank.io import check_same_keys, csv_to_parquet


def verify():
    report = {}
    for split, days in [("train", C.FINAL), ("test", C.TEST_DAYS)]:
        path = C.INTERIM / f"{split}.parquet"
        schema = pq.read_schema(path)
        assert ("target" in schema.names) == (split == "train")
        assert str(schema.field("pctr").type) == "double"
        columns = [*C.KEYS, "day", "pctr", *C.HISTORY]
        if split == "train":
            columns += ["target"]
        frame = pd.read_parquet(path, columns=columns)
        assert not frame[C.KEYS].isna().any().any()
        assert not frame.duplicated(C.KEYS).any()
        assert frame.groupby("search_id").day.nunique().eq(1).all()
        assert sorted(frame.day.unique().astype(int)) == days
        assert np.isfinite(frame.pctr).all()
        assert frame.pctr.between(0, 1).all()
        if split == "train":
            assert frame.target.isin([0, 1, 3]).all()
        report[split] = {
            "rows": len(frame),
            "queries": frame.search_id.nunique(),
            "days": days,
            "missing_user_known": int(frame.user_known.isna().sum()),
            "missing_user_history": int(frame.user_history_present.isna().sum()),
            "pctr_dtype": str(frame.pctr.dtype),
            "global_keys_unique": True,
            "search_within_one_day": True,
        }
        if split == "test":
            sample = pd.read_csv(
                C.SAMPLE_SUBMISSION, dtype={k: "string" for k in C.KEYS}
            )
            check_same_keys(frame, sample)
            report[split]["sample_keys_equal"] = True
        del frame
        gc.collect()
    (C.METADATA / "data_contract.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--convert", action="store_true")
    args = parser.parse_args()
    if args.convert:
        for source, destination in [
            (C.TRAIN_RAW, C.TRAIN_PARQUET),
            (C.TEST_RAW, C.TEST_PARQUET),
        ]:
            if not destination.exists():
                csv_to_parquet(source, destination)
    verify()


if __name__ == "__main__":
    main()
