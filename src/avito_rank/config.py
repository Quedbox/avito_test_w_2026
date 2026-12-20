from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
FEATURES = ROOT / "data" / "features"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

TRAIN_RAW = RAW / "train.csv.gz"
TEST_RAW = RAW / "test.csv.gz"

TRAIN_PARQUET = INTERIM / "train.parquet"
TEST_PARQUET = INTERIM / "test.parquet"

SAMPLE_SUBMISSION = RAW / "sample_submission.csv"
PACK_SCRIPT = ROOT / "scripts" / "pack_submission.py"

SEED = 42
CUTOFF = 10

KEYS = ["search_id", "item_id"]

CATEGORICAL = ["category", "location_id"]

TEXT_COLUMNS = ["query", "title"]

HISTORY = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

RAW_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    *CATEGORICAL,
    *HISTORY,
]

STRING_COLUMNS = KEYS + CATEGORICAL + TEXT_COLUMNS

NUMERIC_COLUMNS = [
    "day",
    "target",
    "pctr",
    "price",
    "item_age_days",
    *HISTORY,
]

DTYPES = {
    **dict.fromkeys(STRING_COLUMNS, "string"),
    **dict.fromkeys(NUMERIC_COLUMNS, "float64"),
}

# Temporal experiments. One full day separates fitting and evaluation labels.
DEV = {"d2": ([0], [2]), "d3": ([0, 1], [3])}
HOLDOUT = ([0, 1, 2], [4])
FINAL = [0, 1, 2, 3, 4]
TEST_DAYS = [8, 9, 10, 11, 12]
CAT = CATEGORICAL
TEXT_CATEGORICAL = ["query_head", "title_head", "head_pair"]
NUM = ["pctr", "price", "item_age_days", *HISTORY]
THREADS = 6
E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_MAX_LENGTH = 96
BGE_MODEL = "BAAI/bge-reranker-v2-m3"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
BGE_MAX_LENGTH = 96
CACHE = FEATURES / "v1"
RUNS = ARTIFACTS / "experiments"
METADATA = ARTIFACTS / "metadata"
CHAMPION_CONFIG = ROOT / "configs" / "champion.json"

for directory in (CACHE, RUNS, REPORTS, METADATA):
    directory.mkdir(parents=True, exist_ok=True)


def create_directories() -> None:
    for path in [INTERIM, FEATURES, REPORTS, ARTIFACTS]:
        path.mkdir(parents=True, exist_ok=True)
