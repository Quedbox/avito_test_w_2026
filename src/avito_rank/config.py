from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / 'data' / 'raw'
INTERIM = ROOT / 'data' / 'interim'
FEATURES = ROOT / 'data' / 'features'
REPORTS = ROOT / 'reports'
ARTIFACTS = ROOT / 'artifacts'

TRAIN_RAW = RAW / 'train.csv.gz'
TEST_RAW = RAW / 'test.csv.gz'

SAMPLE_SUBMISSION = RAW / 'sample_submission.csv'
PACK_SCRIPT = ROOT / 'scripts' / 'pack_submission.py'

SEED = 42
CUTOFF = 10 

KEYS = ['search_id', 'item_id']

CATEGORICAL = [
    'category',
    'location_id'
]

TEXT_COLUMNS = ['query', 'title']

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
    'pctr', 
    'price', 
    'item_age_days', 
    *CATEGORICAL,
    *HISTORY,
]

STRING_COLUMNS = KEYS + CATEGORICAL + TEXT_COLUMNS

NUMERIC_COLUMNS = [
    'day',
    'target',
    'pctr',
    'price',
    'item_age_days',
    *HISTORY,
]

DTYPES = {
    **dict.fromkeys(STRING_COLUMNS, 'string'),
    **dict.fromkeys(NUMERIC_COLUMNS, 'float64'),
}

def create_directories() -> None:
    for path in [INTERIM, FEATURES, REPORTS, ARTIFACTS]:
        path.mkdir(parents=True, exist_ok=True)