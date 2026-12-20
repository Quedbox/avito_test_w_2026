"""Row-aligned, cached features. All group transforms use full queries."""

import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from avito_rank import config as C
from avito_rank.metrics import align

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(maxsize=150_000)
def normalize(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold().replace("ё", "е")
    s = s.replace("[скрыто]", " ")
    return " ".join(TOKEN.findall(s))


def text_pair(q, t):
    a, b = set(q.split()), set(t.split())
    both = a & b
    na = {x for x in a if any(c.isdigit() for c in x)}
    nb = {x for x in b if any(c.isdigit() for c in x)}
    return (
        len(a),
        len(b),
        len(both) / max(len(a), 1),
        len(both) / max(len(a | b), 1),
        float(bool(q) and q == t),
        float(bool(q) and q in t),
        len(na & nb) / max(len(na), 1),
        float(bool(na) and bool(nb) and not bool(na & nb)),
        len(q),
        len(t),
    )


def group_relative(out, col):
    g = out.groupby("search_id", sort=False)[col]
    v = out[col]
    mu = g.transform("mean")
    sd = g.transform("std")
    out[f"{col}_pct"] = g.rank(pct=True, method="average").astype("float32")
    out[f"{col}_z"] = ((v - mu) / sd.clip(lower=1e-8)).astype("float32")
    out[f"{col}_gap_max"] = (g.transform("max") - v).astype("float32")
    out[f"{col}_delta_med"] = (v - g.transform("median")).astype("float32")


def build_tabular(df, lexical=False):
    out = df[C.KEYS + C.CAT + C.NUM].copy()
    if "target" in df:
        out["target"] = df["target"].astype("int8")
    for col in C.CAT:
        out[col] = (
            out[col]
            .astype("string")
            .str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
            .fillna("__MISSING__")
            .astype(str)
        )
    for col in C.NUM:
        out[col] = (
            pd.to_numeric(out[col], errors="raise")
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )
    # Keep original precision for pctr (especially ties).
    out["pctr"] = df["pctr"].astype("float64")
    for col in C.NUM:
        out[f"{col}_missing"] = out[col].isna().astype("int8")
    for col in [
        "price",
        "item_age_days",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
    ]:
        out[f"log_{col}"] = np.log1p(out[col].where(out[col] >= 0))
    p = out["pctr"]
    out["pctr_logit"] = np.log(
        p.clip(1e-8, 1 - 1e-8) / (1 - p.clip(1e-8, 1 - 1e-8))
    ).astype("float32")
    g = out.groupby("search_id", sort=False)
    out["query_size"] = g["item_id"].transform("size").astype("int16")
    out["location_share"] = (
        out.groupby(["search_id", "location_id"], sort=False)["item_id"].transform(
            "size"
        )
        / out["query_size"]
    ).astype("float32")
    for col in [
        "pctr",
        "log_price",
        "log_item_age_days",
        "price_vs_user_logcat_median_7d",
        "user_item_views_7d",
        "user_logcat_view_share_7d",
        "user_item_hours_since_view",
    ]:
        group_relative(out, col)
    gp = out.groupby("search_id", sort=False)["pctr"]
    out["pctr_mean"] = gp.transform("mean").astype("float32")
    out["pctr_std"] = gp.transform("std").astype("float32")
    out["pctr_sum"] = gp.transform("sum").astype("float32")
    out["pctr_share"] = (out["pctr"] / out["pctr_sum"].replace(0, np.nan)).astype(
        "float32"
    )
    ordered = out[["search_id", "pctr"]].sort_values(
        ["search_id", "pctr"], ascending=[True, False]
    )
    pos = ordered.groupby("search_id", sort=False).cumcount()
    for k in (2, 10, 11):
        kth = ordered.loc[pos.lt(k)].groupby("search_id")["pctr"].min()
        out[f"pctr_gap_top{k}"] = (p - out["search_id"].map(kth)).astype("float32")
    out["seen_before"] = (out["user_item_views_7d"] > 0).astype("int8")
    out["price_fit"] = -out["price_vs_user_logcat_median_7d"].abs()
    out["pctr_x_seen"] = (p * out["seen_before"]).astype("float32")
    out["pctr_x_affinity"] = (p * out["user_logcat_view_share_7d"]).astype("float32")
    # Distinguish raw missing from empty normalized text.
    for col in ["query", "title"]:
        out[f"{col}_missing"] = df[col].isna().astype("int8")
    if lexical:
        out = out.copy()
        q = df["query"].fillna("").map(normalize)
        t = df["title"].fillna("").map(normalize)
        names = [
            "q_tokens",
            "t_tokens",
            "coverage",
            "jaccard",
            "exact",
            "substring",
            "digit_coverage",
            "digit_conflict",
            "q_chars",
            "t_chars",
        ]
        vals = np.asarray([text_pair(a, b) for a, b in zip(q, t)], dtype=np.float32)
        for i, col in enumerate(names):
            out[col] = vals[:, i]
        for col in ["coverage", "jaccard", "digit_coverage"]:
            group_relative(out, col)
        out["pctr_x_coverage"] = (p * out["coverage"]).astype("float32")
        out["title_share"] = (
            pd.DataFrame({"search_id": out["search_id"], "t": t})
            .groupby(["search_id", "t"], sort=False)["t"]
            .transform("size")
            / out["query_size"]
        ).astype("float32")
    return out


def raw_day(split, day, columns=None):
    path = C.INTERIM / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Adapt to existing parquet paths: {path}")
    df = pd.read_parquet(path, columns=columns, filters=[("day", "==", day)])
    for key in C.KEYS:
        df[key] = df[key].astype("string")
    return df.reset_index(drop=True)


def cached_day(split, day, block):
    if block not in {"tab", "lex", "rich_v2", "lex_cat_v3"}:
        raise ValueError(block)
    path = C.CACHE / f"{split}_d{day}_{block}.parquet"
    if not path.exists():
        print(f"FEATURE CACHE: {split} day {day}, {block}", flush=True)
        df = raw_day(split, day)
        out = build_tabular(df, lexical=block != "tab")
        if block == "rich_v2":
            from avito_rank.features.text import enrich_features

            out = enrich_features(df, out)
        if block == "lex_cat_v3":
            from avito_rank.features.text import add_text_categories

            out = add_text_categories(df, out)
        tmp = path.with_suffix(".tmp.parquet")
        out.to_parquet(tmp, index=False)
        tmp.replace(path)
    return pd.read_parquet(path)


def text_scores(fit_days, split, day):
    """Fold-specific IDF, sparse rowwise cosine. No all-pairs matrix."""
    import joblib

    tag = "_".join(map(str, fit_days))
    cache = C.CACHE / f"tfidf_fit{tag}_{split}_d{day}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    model_path = C.CACHE / f"tfidf_fit{tag}.joblib"
    if model_path.exists():
        vecs = joblib.load(model_path)
    else:
        print(f"Fitting sparse text vocabulary on train days {fit_days}", flush=True)
        parts = []
        for d in fit_days:
            s = raw_day("train", d, ["title", *C.KEYS])["title"].dropna()
            parts.append(s.sample(min(len(s), 100_000), random_state=C.SEED))
        corpus = pd.concat(parts, ignore_index=True).map(normalize)
        corpus = corpus[corpus.ne("")].drop_duplicates()
        vecs = {
            "tfidf_word": TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=140_000, dtype=np.float32
            ),
            "tfidf_char": TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=180_000,
                dtype=np.float32,
            ),
        }
        for v in vecs.values():
            v.fit(corpus)
        bm = CountVectorizer(
            min_df=2,
            max_features=140_000,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        docs = bm.fit_transform(corpus)
        dfreq = np.asarray((docs > 0).sum(axis=0)).ravel()
        idf = np.log1p((docs.shape[0] - dfreq + 0.5) / (dfreq + 0.5))
        avgdl = max(float(np.asarray(docs.sum(axis=1)).mean()), 1.0)
        vecs["bm25"] = (bm, idf, avgdl)
        joblib.dump(vecs, model_path)
    df = raw_day(split, day, [*C.KEYS, "query", "title"])
    out = df[C.KEYS].copy()
    for name, v in vecs.items():
        print(f"TEXT FEATURES: fit={fit_days}, {split} day={day}, {name}", flush=True)
        pieces = []
        for start in range(0, len(df), 30_000):
            part = df.iloc[start : start + 30_000]
            q = part["query"].fillna("").map(normalize)
            t = part["title"].fillna("").map(normalize)
            qi, unique_queries = pd.factorize(q, sort=False)
            ti, unique_titles = pd.factorize(t, sort=False)
            if name == "bm25":
                vectorizer, idf, avgdl = v
                a = vectorizer.transform(unique_queries)[qi]
                a.data[:] = 1
                b = vectorizer.transform(unique_titles).tocsr()
                dl = np.asarray(b.sum(axis=1)).ravel()
                row_ix = np.repeat(np.arange(b.shape[0]), np.diff(b.indptr))
                tf = b.data
                b.data = (
                    idf[b.indices]
                    * tf
                    * 2.2
                    / (tf + 1.2 * (0.25 + 0.75 * dl[row_ix] / avgdl))
                )
                b = b[ti]
            else:
                a = v.transform(unique_queries)[qi]
                b = v.transform(unique_titles)[ti]
            pieces.append(np.asarray(a.multiply(b).sum(axis=1)).ravel())
        out[name] = np.concatenate(pieces).astype("float32")
        group_relative(out, name)
    tmp = cache.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(cache)
    return out


def load_features(
    split,
    days,
    block,
    fit_days,
    active_only=False,
    no_history=False,
    drop_recency=False,
):
    parts = []
    for d in days:
        base_block = (
            "rich_v2"
            if block
            in {"rich_v2", "rich_tfidf", "rich_semantic", "rich_all", "rich_bge"}
            else (
                "lex_cat_v3"
                if block == "lex_cat_v3"
                else ("tab" if block == "tab" else "lex")
            )
        )
        x = cached_day(split, d, base_block)
        if block in {"tfidf", "semantic", "rich_tfidf", "rich_semantic", "rich_all"}:
            z = text_scores(fit_days, split, d)
            x = align(x, z, [c for c in z if c not in C.KEYS])
        if block in {"semantic", "e5", "rich_semantic", "e5_bge", "rich_all"}:
            z = pd.read_parquet(C.CACHE / f"e5_{split}_d{d}.parquet")
            x = align(x, z, [c for c in z if c not in C.KEYS])
        if block in {"bge", "e5_bge", "rich_all", "rich_bge"}:
            z = pd.read_parquet(C.CACHE / f"bge96_{split}_d{d}.parquet")
            x = align(x, z, [c for c in z if c not in C.KEYS])
        # Relative features above always see every candidate in the query.
        if active_only:
            active = x.groupby("search_id", sort=False)["target"].transform("max").gt(0)
            x = x.loc[active].copy()
        if no_history:
            excluded = [
                c
                for c in x
                if "user_" in c
                or c in {"seen_before", "price_fit", "pctr_x_seen", "pctr_x_affinity"}
            ]
            x = x.drop(columns=excluded)
        if drop_recency:
            excluded = [
                c for c in x if "hours_since_view" in c or c.startswith("user_recency")
            ]
            x = x.drop(columns=excluded)
        parts.append(x)
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(C.KEYS).any():
        raise ValueError("duplicate keys across day partitions")
    return out
