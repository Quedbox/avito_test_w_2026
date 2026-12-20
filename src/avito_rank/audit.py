"""Compact, executable post-audit EDA. Results are aggregate only."""

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.features.tabular import build_tabular, raw_day
from avito_rank.metrics import dcg_by_query, ndcg_per_query


def query_report():
    summary, segments, calibration, groups, lexical = [], [], [], [], []
    for d in [0, 1, 2, 3]:
        x = raw_day("train", d)
        g = x.groupby("search_id", sort=False)
        z = g.agg(
            size=("item_id", "size"),
            max_target=("target", "max"),
            category=("category", "first"),
            mean_pctr=("pctr", "mean"),
            known=("user_known", "first"),
            history=("user_history_present", "first"),
        )
        z["positive"] = x["target"].gt(0).groupby(x["search_id"]).sum()
        z["contacts"] = x["target"].eq(3).groupby(x["search_id"]).sum()
        z["idcg"] = dcg_by_query(x, "target")
        z["ndcg_pctr"] = ndcg_per_query(x, "pctr")
        z["size_bin"] = pd.cut(z["size"], [0, 10, 30, 50, np.inf])
        z["day"] = d
        summary.append(
            {
                "day": d,
                "rows": len(x),
                "queries": len(z),
                "active": int(z.positive.gt(0).sum()),
                "contacts": int(z.contacts.sum()),
                "mean_size": z["size"].mean(),
                "pctr_ndcg": z.ndcg_pctr.mean(),
            }
        )
        for col in ["category", "size_bin", "known", "history"]:
            agg = (
                z.groupby(col, observed=True, dropna=False)["ndcg_pctr"]
                .agg(["size", "count", "mean"])
                .reset_index()
            )
            agg = agg.rename(
                columns={
                    col: "segment",
                    "size": "queries",
                    "count": "active",
                    "mean": "ndcg",
                }
            )
            agg["column"], agg["day"] = col, d
            segments.append(agg)
        x["pctr_bin"] = pd.qcut(x["pctr"], 10, duplicates="drop")
        x["any"] = x["target"].gt(0)
        x["contact"] = x["target"].eq(3)
        cal = (
            x.groupby("pctr_bin", observed=True)
            .agg(
                rows=("target", "size"),
                pctr_mean=("pctr", "mean"),
                any_rate=("any", "mean"),
                contact_rate=("contact", "mean"),
                gain=("target", "mean"),
            )
            .reset_index()
        )
        cal["pctr_bin"] = cal["pctr_bin"].astype(str)
        cal["day"] = d
        calibration.append(cal)
        # Parquet does not support pandas Interval categoricals portably.
        z["size_bin"] = z["size_bin"].astype(str)
        groups.append(z.reset_index())
        # Lexical probe: whole queries, not random candidates.
        ids = z.sample(min(2_000, len(z)), random_state=C.SEED).index
        sample = x[x["search_id"].isin(ids)].reset_index(drop=True)
        f = build_tabular(sample, lexical=True)
        for col in ["pctr", "coverage", "jaccard", "digit_coverage"]:
            lexical.append(
                {"day": d, "feature": col, "ndcg": ndcg_per_query(f, col).mean()}
            )
    pd.DataFrame(summary).to_csv(C.REPORTS / "query_summary.csv", index=False)
    pd.concat(segments).to_csv(C.REPORTS / "segments.csv", index=False)
    pd.concat(calibration).to_csv(C.REPORTS / "calibration.csv", index=False)
    pd.DataFrame(lexical).to_csv(C.REPORTS / "lexical_probe.csv", index=False)
    pd.concat(groups).to_parquet(C.CACHE / "query_audit.parquet", index=False)


def history_drift():
    profiles, user_rows = [], []
    sets = {"train": set(), "test": set()}
    test_known, test_rows = 0, 0
    for split, days in [("train", C.FINAL), ("test", C.TEST_DAYS)]:
        for d in days:
            x = raw_day(split, d)
            sets[split].update(x["item_id"].unique())
            if split == "test":
                test_rows += len(x)
                test_known += int(x["item_id"].isin(sets["train"]).sum())
            for col in C.NUM:
                v = pd.to_numeric(x[col], errors="raise")
                profiles.append(
                    {
                        "split": split,
                        "day": d,
                        "column": col,
                        "missing": v.isna().mean(),
                        "median": v.median(),
                        "p05": v.quantile(0.05),
                        "p95": v.quantile(0.95),
                        "zeros": v.eq(0).mean(),
                    }
                )
            agg = (
                x.groupby(["user_known", "user_history_present"], dropna=False)
                .size()
                .rename("rows")
                .reset_index()
            )
            agg["split"], agg["day"] = split, d
            user_rows.append(agg)
    overlap = len(sets["train"] & sets["test"])
    print(
        "warm unique test",
        overlap / len(sets["test"]),
        "warm test rows",
        test_known / test_rows,
    )
    pd.DataFrame(profiles).to_csv(C.REPORTS / "drift.csv", index=False)
    pd.concat(user_rows).to_csv(C.REPORTS / "user_flags.csv", index=False)
    pd.DataFrame(
        [
            {
                "overlap_items": overlap,
                "unique_test": len(sets["test"]),
                "warm_test_rows": test_known,
                "test_rows": test_rows,
            }
        ]
    ).to_csv(C.REPORTS / "overlap.csv", index=False)


if __name__ == "__main__":
    query_report()
    history_drift()
