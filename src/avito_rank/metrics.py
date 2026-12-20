"""Exact metric for the task, independent of library ranking metrics."""

import numpy as np
import pandas as pd

KEYS = ["search_id", "item_id"]


def dcg_by_query(df, order, k=10):
    if k < 1:
        raise ValueError("k must be >= 1")
    x = df[KEYS + list(dict.fromkeys(["target", order]))].copy()
    if x[KEYS].isna().any().any() or x.duplicated(KEYS).any():
        raise ValueError("null or duplicate keys")
    x["item_id"] = x["item_id"].astype(str)
    if not np.isfinite(x[order].to_numpy(dtype=float)).all():
        raise ValueError("non-finite scores")
    if not x["target"].isin([0, 1, 3]).all():
        raise ValueError("invalid target")
    x = x.sort_values(["search_id", order, "item_id"], ascending=[True, False, True])
    rank = x.groupby("search_id", sort=False).cumcount().to_numpy()
    x["gain"] = x["target"].to_numpy(dtype=float) / np.log2(rank + 2)
    return x.loc[rank < k].groupby("search_id", sort=False)["gain"].sum()


def ndcg_per_query(df, score="score", k=10):
    ideal = dcg_by_query(df, "target", k)
    actual = dcg_by_query(df, score, k)
    ideal = ideal[ideal > 0]
    return (actual.reindex(ideal.index) / ideal).rename("ndcg")


def ndcg(df, score="score", k=10):
    return float(ndcg_per_query(df, score, k).mean())


def normalized_labels(df):
    ideal = dcg_by_query(df, "target")
    denom = df["search_id"].map(ideal).to_numpy()
    y = df["target"].to_numpy(dtype=float)
    return np.divide(y, denom, out=np.zeros_like(y), where=denom > 0)


def align(left, right, columns):
    """Preserve left order; never use position to match candidate rows."""
    if left[KEYS].isna().any().any() or right[KEYS].isna().any().any():
        raise ValueError("null join keys")
    if len(left) != len(right):
        raise ValueError("different candidate counts")
    result = left.merge(
        right[KEYS + list(columns)],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if not result["_merge"].eq("both").all():
        raise ValueError("candidate sets differ")
    return result.drop(columns="_merge")


def within_query_rank(df, col):
    # Largest score has largest percentile; tied scores remain tied.
    return df.groupby("search_id", sort=False)[col].rank(pct=True)


class ExactNDCG:
    """Reusable exact linear-gain evaluator, including lexical item tie breaks.

    Label-dependent work is cached for repeated tree/blend selection. Inactive
    groups are excluded only inside the metric, never from validation data.
    """

    def __init__(self, df, k=10):
        if k < 1:
            raise ValueError("k must be positive")
        if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
            raise ValueError("null or duplicate keys")
        if not df.target.isin([0, 1, 3]).all():
            raise ValueError("invalid target")
        self.length = len(df)
        active = df.groupby("search_id", sort=False).target.transform("max").gt(0)
        self.rows = np.flatnonzero(active.to_numpy())
        selected = df.iloc[self.rows]
        self.group, self.names = pd.factorize(selected.search_id, sort=False)
        self.target = selected.target.to_numpy(dtype=float)
        lexical = np.lexsort((selected.item_id.astype(str).to_numpy(), self.group))
        self.tie = np.empty(len(lexical), dtype=np.int64)
        self.tie[lexical] = np.arange(len(lexical))
        counts = np.bincount(self.group, minlength=len(self.names))
        starts = np.cumsum(counts) - counts
        rank = np.arange(len(self.rows)) - np.repeat(starts, counts)
        self.discount = np.where(rank < k, 1 / np.log2(rank + 2), 0)
        self.ideal = self._dcg(self.target)

    def _dcg(self, scores):
        order = np.lexsort((self.tie, -scores, self.group))
        return np.bincount(
            self.group[order],
            weights=self.target[order] * self.discount,
            minlength=len(self.names),
        )

    def per_query(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (self.length,) or not np.isfinite(scores).all():
            raise ValueError("invalid prediction")
        return pd.Series(
            self._dcg(scores[self.rows]) / self.ideal, index=self.names, name="ndcg"
        )

    def __call__(self, scores):
        return float(self.per_query(scores).mean())
