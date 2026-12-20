import hashlib
from itertools import chain
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from avito_rank.config import DTYPES, KEYS


def table_signature(table: pa.Table) -> tuple:
    """Контроль ключей, pCTR и масок пропусков."""
    columns = table.select(KEYS + ["pctr"]).to_pandas()

    hashes = pd.util.hash_pandas_object(
        columns,
        index=False,
    ).to_numpy()

    digest = hashlib.sha256(hashes.tobytes()).hexdigest()

    null_counts = tuple(table[column].null_count for column in table.column_names)

    return table.num_rows, digest, null_counts


def csv_to_parquet(
    source: Path,
    destination: Path,
    chunksize: int = 200_000,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    columns = pd.read_csv(source, nrows=0).columns.tolist()

    expected = set(DTYPES)

    if "target" not in columns:
        expected.remove("target")

    if set(columns) != expected:
        raise ValueError(
            f"Missing: {expected - set(columns)}; Unexpected: {set(columns) - expected}"
        )

    dtypes = {column: DTYPES[column] for column in columns}

    temporary = destination.with_suffix(".tmp")

    signatures = []

    with pd.read_csv(
        source,
        dtype=dtypes,
        keep_default_na=False,
        na_values=[""],
        chunksize=chunksize,
    ) as reader:
        first = next(reader)

        schema = pa.Table.from_pandas(
            first,
            preserve_index=False,
        ).schema

        with pq.ParquetWriter(
            temporary,
            schema,
            compression="zstd",
        ) as writer:
            for chunk in chain([first], reader):
                table = pa.Table.from_pandas(
                    chunk,
                    schema=schema,
                    preserve_index=False,
                )

                signatures.append(table_signature(table))

                writer.write_table(
                    table,
                    row_group_size=len(chunk),
                )

    parquet = pq.ParquetFile(temporary)

    assert parquet.num_row_groups == len(signatures)

    for i, signature in enumerate(signatures):
        restored = parquet.read_row_group(i)
        assert table_signature(restored) == signature

    row_count = parquet.metadata.num_rows

    parquet.close()
    temporary.replace(destination)

    print(f"{destination.name}: {row_count:,} rows")


def check_same_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
) -> None:
    for frame in (left, right):
        keys = frame[KEYS]

        if keys.isna().any().any():
            raise ValueError("Null keys")

        if keys.eq("").any().any():
            raise ValueError("Empty keys")

        if keys.duplicated().any():
            raise ValueError("Duplicate keys")

    comparison = left[KEYS].merge(
        right[KEYS],
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not comparison["_merge"].eq("both").all():
        raise ValueError(comparison["_merge"].value_counts().to_dict())
