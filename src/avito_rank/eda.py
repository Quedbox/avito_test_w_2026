import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]

    for column in df.columns:
        s = df[column]

        row = {
            "column": column,
            "dtype": str(s.dtype),
            "unique": s.nunique(),
            "missing": int(s.isna().sum()),
            "missing_pct": s.isna().mean() * 100,
        }

        if pd.api.types.is_numeric_dtype(s):
            values = s.to_numpy(dtype=float, na_value=np.nan)
            finite = values[np.isfinite(values)]

            row.update(
                {
                    "inf": np.isinf(values).sum(),
                    "zeros": (values == 0).sum(),
                    "negative": (values < 0).sum(),
                    "sentinels": np.isin(values, [-1, -999, -9999]).sum(),
                }
            )

            if len(finite):
                row["min"] = finite.min()
                row["max"] = finite.max()

                for q, value in zip(
                    quantiles,
                    np.quantile(finite, quantiles),
                ):
                    row[f"q_{q}"] = value

        else:
            normalized = s.astype("string").str.strip().str.lower()

            row["blank"] = normalized.eq("").sum()
            row["sentinels"] = normalized.isin(
                ["null", "nan", "none", "n/a", "unknown"]
            ).sum()

        rows.append(row)

    return pd.DataFrame(rows)


def missingness_by(
    df: pd.DataFrame,
    segment: str,
) -> pd.DataFrame:
    result = df.isna().groupby(df[segment], dropna=False).mean().mul(100)

    result["segment_size"] = df.groupby(segment, dropna=False).size()

    return result


def group_variability(
    df: pd.DataFrame,
) -> pd.DataFrame:
    result = []

    for column in df.columns:
        if column in ["search_id", "target"]:
            continue

        counts = df.groupby("search_id")[column].nunique(dropna=False)

        result.append(
            {
                "column": column,
                "varying_groups": counts.gt(1).sum(),
                "varying_groups_pct": counts.gt(1).mean() * 100,
            }
        )

    return pd.DataFrame(result)
