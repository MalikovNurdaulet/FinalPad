from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_DATA_PATH = RAW_DIR / "online_retail_II.xlsx"
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/502/"
    "online%2Bretail%2Bii.zip"
)

EXPECTED_SHEET_ROWS = {
    "Year 2009-2010": 525_461,
    "Year 2010-2011": 541_910,
}

RAW_COLUMNS = (
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
)

RANDOM_STATE = 42
PREDICTION_HORIZON_DAYS = 90
WARMUP_MONTHS = 6
BUDGET_SHARE = 0.20

OBSERVATION_START = "2009-12-01 00:00:00"
OBSERVATION_END = "2011-12-09 12:50:00"

ORDERS_DATA_PATH = PROCESSED_DIR / "orders.parquet"

CUSTOMER_DATA_PATH = PROCESSED_DIR / "customers.parquet"

FEATURE_COLUMNS = (
    "first_order_amount",
    "total_quantity",
    "unique_products",
    "line_count",
    "min_unit_price",
    "max_unit_price",
    "avg_unit_price",
    "country",
    "order_hour",
    "day_of_week",
    "month",
    "is_weekend",
)

METADATA_COLUMNS = (
    "customer_id",
    "first_order_invoice_id",
    "first_order_date",
    "label_end_date",
)

TARGET_COLUMN = "target"

TEST_START = "2011-06-01 00:00:00"

CV_VALIDATION_WINDOWS = (
    ("2010-11-01 00:00:00", "2010-12-01 00:00:00"),
    ("2010-12-01 00:00:00", "2011-02-01 00:00:00"),
    ("2011-02-01 00:00:00", "2011-03-03 00:00:00"),
)

DEVELOPMENT_DATA_PATH = (PROCESSED_DIR / "development.parquet")

PURGED_DATA_PATH = (PROCESSED_DIR / "purged.parquet")

TEST_DATA_PATH = (PROCESSED_DIR / "holdout_test.parquet")

