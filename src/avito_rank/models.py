"""Leakage-safe model preparation, objectives, and prediction adapters."""

import numpy as np
import pandas as pd

from avito_rank import config as C
from avito_rank.metrics import normalized_labels


def pctr_prior(df, logistic=False):
    prior = df.pctr_share.to_numpy().copy()
    missing = ~np.isfinite(prior)
    if missing.any():
        sizes = df.query_size.to_numpy() if "query_size" in df else np.ones(len(df))
        prior[missing] = 1 / np.maximum(sizes[missing], 1)
    return prior.clip(1e-5, 1 - 1e-5 if logistic else np.inf)


def prepare(df, kind, columns=None, categories=None):
    if columns is None:
        columns = [
            c for c in df if c not in [*C.KEYS, "target", "day", "query", "title"]
        ]
    if set(columns).intersection([*C.KEYS, "target", "day", "query", "title"]):
        raise ValueError("forbidden model features")
    x = df[columns].copy()
    cats = [c for c in [*C.CAT, *C.TEXT_CATEGORICAL] if c in columns]
    if kind.startswith(("lgb", "xgb")):
        if categories is None:
            categories = {c: x[c].astype(str).unique().tolist() for c in cats}
        for c in cats:
            values = x[c].astype(str)
            x[c] = pd.Categorical(
                values.where(values.isin(categories[c])), categories=categories[c]
            )
    else:
        for c in cats:
            x[c] = x[c].astype(str)
    return x, columns, cats, categories


def fit(df, kind, iterations, depth, gpu=False, options=None):
    options = options or {}
    if kind != "cat":
        active = df.groupby("search_id", sort=False)["target"].transform("max") > 0
        df = df.loc[active]
    if kind in {"lgb_rank", "cat_rank", "xgb_rank"}:
        df = df.sort_values(C.KEYS).reset_index(drop=True)
    x, columns, cats, categories = prepare(df, kind)
    y = (
        normalized_labels(df)
        if kind
        in {
            "cat_norm",
            "cat_log",
            "cat_log_offset",
            "cat_poisson",
            "lgb_norm",
            "xgb_norm",
            "xgb_poisson",
            "nn_poisson",
        }
        else df["target"]
    )
    if kind.startswith("lgb"):
        import lightgbm as lgb

        params = {
            "n_estimators": iterations,
            "learning_rate": 0.05,
            "num_leaves": 2**depth - 1,
            "max_depth": depth + 1,
            "min_child_samples": 80,
            "reg_lambda": 3.0,
            "random_state": options.get("seed", C.SEED),
            "n_jobs": C.THREADS,
            "verbosity": -1,
        }
        params.update(
            {
                k: options[v]
                for k, v in {
                    "learning_rate": "learning_rate",
                    "reg_lambda": "l2",
                    "min_child_samples": "min_child_samples",
                }.items()
                if v in options
            }
        )
        if kind == "lgb_rank":
            model = lgb.LGBMRanker(
                objective="lambdarank",
                label_gain=[0, 1, 2, 3],
                lambdarank_truncation_level=13,
                **params,
            )
            group = df.groupby("search_id", sort=False).size().to_numpy()
            model.fit(x, y, group=group, categorical_feature=cats)
        else:
            model = lgb.LGBMRegressor(objective="regression", **params)
            model.fit(x, y, categorical_feature=cats)
    elif kind.startswith("xgb"):
        import xgboost as xgb

        params = {
            "n_estimators": iterations,
            "max_depth": depth,
            "learning_rate": options.get("learning_rate", 0.04),
            "min_child_weight": options.get("min_child_samples", 100),
            "reg_lambda": options.get("l2", 20),
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "tree_method": "hist",
            "device": "cuda" if gpu else "cpu",
            "enable_categorical": True,
            "n_jobs": C.THREADS,
            "random_state": options.get("seed", C.SEED),
        }
        if kind == "xgb_rank":
            model = xgb.XGBRanker(
                objective="rank:ndcg",
                ndcg_exp_gain=False,
                lambdarank_pair_method="topk",
                lambdarank_num_pair_per_sample=10,
                **params,
            )
            group = df.groupby("search_id", sort=False).size().to_numpy()
            model.fit(x, y, group=group)
        elif kind == "xgb_poisson":
            model = xgb.XGBRegressor(objective="count:poisson", **params)
            model.fit(x, y, base_margin=np.log(pctr_prior(df)))
        else:
            model = xgb.XGBRegressor(objective="reg:squarederror", **params)
            model.fit(x, y)
    elif kind == "nn_poisson":
        from avito_rank.neural import FeatureRanker

        model = FeatureRanker(
            steps=iterations,
            depth=depth,
            learning_rate=options.get("learning_rate", 0.001),
            weight_decay=options.get("l2", 0.01),
            seed=options.get("seed", C.SEED),
            gpu=gpu,
        )
        model.fit(x, y, cats)
    else:
        from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool

        params = {
            "iterations": iterations,
            "learning_rate": 0.06,
            "depth": depth,
            "l2_leaf_reg": 5,
            "random_seed": options.get("seed", C.SEED),
            "verbose": 100,
            "allow_writing_files": False,
            "thread_count": C.THREADS,
            "task_type": "GPU" if gpu and kind != "cat_rank" else "CPU",
        }
        params.update(
            {
                k: options[v]
                for k, v in {
                    "learning_rate": "learning_rate",
                    "l2_leaf_reg": "l2",
                }.items()
                if v in options
            }
        )
        if kind == "cat_rank":
            model = CatBoostRanker(
                loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
                **params,
            )
            pool = Pool(x, y, cat_features=cats, group_id=df["search_id"].astype(str))
        elif kind == "cat_two":
            # On active queries, factor expected gain into event and contact.
            any_model = CatBoostClassifier(loss_function="Logloss", **params)
            contact_model = CatBoostClassifier(loss_function="Logloss", **params)
            active = df["target"].gt(0).to_numpy()
            any_model.fit(Pool(x, active.astype("int8"), cat_features=cats))
            contact_model.fit(
                Pool(
                    x.loc[active],
                    df.loc[active, "target"].eq(3).astype("int8"),
                    cat_features=cats,
                )
            )
            return {
                "model": (any_model, contact_model),
                "kind": kind,
                "columns": columns,
                "categories": categories,
            }
        elif kind == "cat_multi":
            model = CatBoostClassifier(loss_function="MultiClass", **params)
            pool = Pool(x, y, cat_features=cats)
        elif kind in {"cat_log", "cat_log_offset"}:
            model = CatBoostClassifier(loss_function="CrossEntropy", **params)
            baseline = None
            if kind == "cat_log_offset":
                prior = pctr_prior(df, logistic=True)
                baseline = np.log(prior / (1 - prior))
            pool = Pool(x, y, cat_features=cats, baseline=baseline)
        elif kind == "cat_poisson":
            model = CatBoostRegressor(loss_function="Poisson", **params)
            baseline = np.log(pctr_prior(df))
            pool = Pool(x, y, cat_features=cats, baseline=baseline)
        else:
            model = CatBoostRegressor(loss_function="RMSE", **params)
            pool = Pool(x, y, cat_features=cats)
        model.fit(pool)
    return {"model": model, "kind": kind, "columns": columns, "categories": categories}


def predict(bundle, df, limit=None):
    kind, model = bundle["kind"], bundle["model"]
    x, *_ = prepare(df, kind, bundle["columns"], bundle["categories"])
    kw = {}
    if limit:
        if kind.startswith("lgb"):
            kw = {"num_iteration": limit}
        elif kind.startswith("xgb"):
            kw = {"iteration_range": (0, limit)}
        else:
            kw = {"ntree_end": limit}
    if kind == "nn_poisson":
        score = model.predict(x, limit=limit)
    elif kind == "xgb_poisson":
        score = model.predict(
            x, output_margin=True, base_margin=np.log(pctr_prior(df)), **kw
        )
    elif kind == "cat_two":
        p_any = model[0].predict_proba(x, **kw)[:, 1]
        p_contact = model[1].predict_proba(x, **kw)[:, 1]
        score = p_any * (1 + 2 * p_contact)
    elif kind == "cat_multi":
        p = model.predict_proba(x, **kw)
        score = p @ np.asarray(model.classes_, dtype=float)
    elif kind == "cat_log":
        score = model.predict_proba(x, **kw)[:, 1]
    elif kind == "cat_log_offset":
        from scipy.special import expit

        prior = pctr_prior(df, logistic=True)
        score = expit(
            model.predict(x, prediction_type="RawFormulaVal", **kw)
            + np.log(prior / (1 - prior))
        )
    elif kind == "cat_poisson":
        score = model.predict(x, prediction_type="RawFormulaVal", **kw)
        score += np.log(pctr_prior(df))
    else:
        score = model.predict(x, **kw)
    score = np.asarray(score, dtype=float).ravel()
    if len(score) != len(df) or not np.isfinite(score).all():
        raise ValueError("invalid prediction")
    return score
