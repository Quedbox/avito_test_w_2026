"""Additional query context and numeric-token text features (version 2)."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from avito_rank.features.tabular import group_relative, normalize

NUMBER = re.compile(r"\d+")


@lru_cache(maxsize=100_000)
def describe(text):
    words = text.split()
    return set(words), set(NUMBER.findall(text)), words


def enrich_features(raw, base):
    out = base.copy()
    q = raw["query"].fillna("").map(normalize)
    t = raw["title"].fillna("").map(normalize)
    values = []
    for query, title in zip(q, t):
        qw, qn, ql = describe(query)
        tw, tn, tl = describe(title)
        common = qw & tw
        positions = [i for i, w in enumerate(tl) if w in qw]
        cursor = 0
        for w in tl:
            if cursor < len(ql) and w == ql[cursor]:
                cursor += 1
        values.append(
            (
                len(qn),
                len(tn),
                len(qn & tn) / max(len(qn), 1),
                len(qn - tn),
                len(tn - qn),
                float(bool(qn) and qn <= tn),
                sum(map(len, common)) / max(sum(map(len, qw)), 1),
                float(bool(ql) and bool(tl) and ql[0] == tl[0]),
                positions[0] if positions else -1,
                cursor / max(len(ql), 1),
            )
        )
    names = [
        "number_query_count",
        "number_title_count",
        "number_coverage",
        "number_missing_count",
        "number_extra_count",
        "number_all_match",
        "char_weighted_word_coverage",
        "first_token_match",
        "first_match_position",
        "ordered_query_coverage",
    ]
    arr = np.asarray(values, dtype=np.float32)
    for i, name in enumerate(names):
        out[name] = arr[:, i]
    for col in [
        "number_coverage",
        "char_weighted_word_coverage",
        "ordered_query_coverage",
    ]:
        group_relative(out, col)
    p = out.pctr.clip(lower=1e-12)
    g = out.groupby("search_id", sort=False)
    out["pctr_entropy_term"] = (-p * np.log(p)).astype("float32")
    out["query_pctr_entropy"] = (
        g.pctr_entropy_term.transform("sum") / out.pctr_sum.clip(lower=1e-12)
        + np.log(out.pctr_sum.clip(lower=1e-12))
    ).astype("float32")
    out["query_price_iqr"] = (
        g.log_price.transform("quantile", q=0.75)
        - g.log_price.transform("quantile", q=0.25)
    ).astype("float32")
    out["query_price_span"] = (
        g.log_price.transform("max") - g.log_price.transform("min")
    ).astype("float32")
    out["query_pctr_cv"] = (out.pctr_std / out.pctr_mean.clip(lower=1e-12)).astype(
        "float32"
    )
    byloc = out.groupby(["search_id", "location_id"], sort=False)
    out["location_pctr_pct"] = byloc.pctr.rank(pct=True).astype("float32")
    out["location_price_delta"] = (
        out.log_price - byloc.log_price.transform("median")
    ).astype("float32")
    same = pd.DataFrame({"search_id": out.search_id, "title": t, "pctr": p})
    out["same_title_pctr_pct"] = (
        same.groupby(["search_id", "title"], sort=False)
        .pctr.rank(pct=True)
        .astype("float32")
    )
    out["user_item_share"] = (out.user_item_views_7d / (out.user_views_7d + 1)).astype(
        "float32"
    )
    out["user_logcat_repeat_share"] = (
        out.user_item_views_7d / (out.user_logcat_views_7d + 1)
    ).astype("float32")
    out["user_recency_weight"] = np.exp(
        -out.user_item_hours_since_view.clip(lower=0) / 48
    ).astype("float32")
    out["user_recency_pctr"] = (p * out.user_recency_weight).astype("float32")
    out["user_price_fit_pctr"] = (
        p * np.exp(-out.price_vs_user_logcat_median_7d.abs())
    ).astype("float32")
    return out


def add_text_categories(raw, base):
    """Fold-trained token categories; no external vocabulary or pretrained model."""
    out = base.copy()
    query = raw["query"].fillna("").map(normalize)
    title = raw["title"].fillna("").map(normalize)
    out["query_head"] = query.map(lambda s: s.partition(" ")[0] or "__MISSING__")
    out["title_head"] = title.map(lambda s: s.partition(" ")[0] or "__MISSING__")
    out["head_pair"] = out["query_head"] + "|" + out["title_head"]
    return out
