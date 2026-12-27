from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CUSTOMER_DATA_PATH,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    OBSERVATION_END,
    OBSERVATION_START,
    ORDERS_DATA_PATH,
    PREDICTION_HORIZON_DAYS,
    REPORTS_DIR,
    TARGET_COLUMN,
    WARMUP_MONTHS,
)


ORDER_FEATURE_COLUMNS = (
    "order_amount",
    "total_quantity",
    "unique_products",
    "line_count",
    "min_unit_price",
    "max_unit_price",
    "avg_unit_price",
)

REQUIRED_ORDER_COLUMNS = (
    "invoice_id",
    "customer_id",
    "country",
    "order_date",
    *ORDER_FEATURE_COLUMNS,
)


def prepare_orders(
    orders: pd.DataFrame,
) -> pd.DataFrame:

    missing = (
        set(REQUIRED_ORDER_COLUMNS)
        - set(orders.columns)
    )

    if missing:
        raise ValueError(
            f"Missing order columns: {sorted(missing)}"
        )

    frame = orders.loc[
        :, list(REQUIRED_ORDER_COLUMNS)
    ].copy()

    frame["order_date"] = pd.to_datetime(
        frame["order_date"],
        errors="coerce",
    )

    if frame.isna().any().any():
        raise ValueError(
            "Missing required order values"
        )

    if frame["invoice_id"].duplicated().any():
        raise ValueError("Duplicate invoice IDs")

    numeric = frame.loc[
        :, list(ORDER_FEATURE_COLUMNS)
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if (
        not np.isfinite(numeric.to_numpy()).all()
        or (numeric <= 0).any().any()
    ):
        raise ValueError(
            "Invalid order feature values"
        )

    frame[list(ORDER_FEATURE_COLUMNS)] = numeric

    return frame


def first_order_features(
    orders: pd.DataFrame,
) -> pd.DataFrame:

    """Build features using only the first observed order."""

    frame = prepare_orders(orders)

    first = (
        frame.sort_values(
            [
                "customer_id",
                "order_date",
                "invoice_id",
            ],
            kind="stable",
        )
        .drop_duplicates(
            "customer_id",
            keep="first",
        )
        .rename(columns={
            "invoice_id": "first_order_invoice_id",
            "order_date": "first_order_date",
            "order_amount": "first_order_amount",
        })
        .copy()
    )

    date = first["first_order_date"]

    first["order_hour"] = (
        date.dt.hour.astype("int8")
    )

    first["day_of_week"] = (
        date.dt.dayofweek.astype("int8")
    )

    first["month"] = (
        date.dt.month.astype("int8")
    )

    first["is_weekend"] = (
        date.dt.dayofweek.ge(5).astype("int8")
    )

    columns = [
        "customer_id",
        "first_order_invoice_id",
        "first_order_date",
        *FEATURE_COLUMNS,
    ]

    return first[columns].reset_index(drop=True)


def validate_customer_dataset(
    dataset: pd.DataFrame,
    warmup_end: pd.Timestamp,
    observation_end: pd.Timestamp,
    horizon_days: int,
) -> None:

    expected = (
        *METADATA_COLUMNS,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    )

    if tuple(dataset.columns) != expected:
        raise ValueError(
            "Unexpected customer dataset columns"
        )

    if dataset.empty:
        raise ValueError("No eligible customers")

    if dataset["customer_id"].duplicated().any():
        raise ValueError(
            "More than one row per customer"
        )

    if dataset.isna().any().any():
        raise ValueError(
            "Missing customer dataset values"
        )

    if not dataset[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Target must be binary"
        )

    if dataset["first_order_date"].lt(
        warmup_end
    ).any():
        raise ValueError(
            "Customer first appeared during warm-up"
        )

    expected_end = (
        dataset["first_order_date"]
        + pd.Timedelta(days=horizon_days)
    )

    if not dataset["label_end_date"].eq(
        expected_end
    ).all():
        raise ValueError(
            "Incorrect target window"
        )

    if dataset["label_end_date"].gt(
        observation_end
    ).any():
        raise ValueError(
            "Incomplete follow-up remains"
        )

def build_customer_dataset(
    orders: pd.DataFrame,
    observation_start: str = OBSERVATION_START,
    observation_end: str = OBSERVATION_END,
    warmup_months: int = WARMUP_MONTHS,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if warmup_months < 0 or horizon_days <= 0:
        raise ValueError(
            "Invalid observation parameters"
        )

    start = pd.Timestamp(observation_start)

    end = pd.Timestamp(observation_end)

    warmup_end = (
        start
        + pd.DateOffset(months=warmup_months)
    )

    if start > end or warmup_end > end:
        raise ValueError(
            "Invalid observation interval"
        )
    observed = prepare_orders(orders)

    observed = observed.loc[
        observed["order_date"].between(
            start,
            end,
            inclusive="both",
        )
    ].copy()

    first = first_order_features(observed)

    after_warmup = first.loc[
        first["first_order_date"].ge(warmup_end)
    ].copy()

    after_warmup["label_end_date"] = (
        after_warmup["first_order_date"]
        + pd.Timedelta(days=horizon_days)
    )

    eligible = after_warmup.loc[
        after_warmup["label_end_date"].le(end)
    ].copy()

    candidates = observed[
        [
            "customer_id",
            "invoice_id",
            "order_date",
        ]
    ].merge(
        eligible[
            [
                "customer_id",
                "first_order_date",
                "label_end_date",
            ]
        ],
        on="customer_id",
        how="inner",
        validate="many_to_one",
    )

    within_window = (
        candidates["order_date"].gt(
            candidates["first_order_date"]
        )
        & candidates["order_date"].le(
            candidates["label_end_date"]
        )
    )

    returned_ids = candidates.loc[
        within_window,
        "customer_id",
    ].unique()

    eligible[TARGET_COLUMN] = (
        ~eligible["customer_id"].isin(returned_ids)
    ).astype("int8")

    same_timestamp = candidates.loc[
        candidates["order_date"].eq(
            candidates["first_order_date"]
        )
    ]

    first_timestamp_ties = int(
        same_timestamp.groupby("customer_id")
        .size()
        .gt(1)
        .sum()
    )

    dataset = (
        eligible.loc[
            :,
            [
                *METADATA_COLUMNS,
                *FEATURE_COLUMNS,
                TARGET_COLUMN,
            ],
        ]
        .sort_values(
            [
                "first_order_date",
                "first_order_invoice_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    validate_customer_dataset(
        dataset,
        warmup_end,
        end,
        horizon_days,
    )

    if len(first) != (
        (len(first) - len(after_warmup))
        + (len(after_warmup) - len(eligible))
        + len(dataset)
    ):
        raise ValueError(
            "Customer eligibility counts do not reconcile"
        )

    summary = pd.DataFrame([
        ("observation_start", start),
        ("observation_end", end),
        ("warmup_end", warmup_end),
        ("horizon_days", horizon_days),
        ("latest_eligible_first_order",end - pd.Timedelta(days=horizon_days),),
        ("observed_orders", len(observed)),
        ("observed_customers", len(first)),
        ("excluded_warmup",len(first) - len(after_warmup),),
        ("customers_after_warmup",len(after_warmup),),
        ("excluded_incomplete_followup",len(after_warmup) - len(eligible),),
        ("eligible_customers", len(dataset)),
        ("first_timestamp_ties",first_timestamp_ties,),
        ("model_features", len(FEATURE_COLUMNS)),
        ("dataset_columns", dataset.shape[1]),
        ("first_eligible_order",dataset["first_order_date"].min(),),
        ("last_eligible_order",dataset["first_order_date"].max(),),
    ], columns=["metric", "value"])

    return dataset, summary


def save_outputs(
    dataset: pd.DataFrame,
    summary: pd.DataFrame,
    dataset_path: Path = CUSTOMER_DATA_PATH,
    reports_dir: Path = REPORTS_DIR / "tables",
) -> None:

    dataset_path = Path(dataset_path)
    reports_dir = Path(reports_dir)

    dataset_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_parquet(
        dataset_path,
        index=False,
    )

    summary.to_csv(
        reports_dir / "customer_dataset_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    if not ORDERS_DATA_PATH.is_file():
        raise FileNotFoundError(
            "Missing orders.parquet. "
            "Run: uv run python -m src.clean"
        )
    orders = pd.read_parquet(ORDERS_DATA_PATH)
    dataset, summary = build_customer_dataset(orders)
    save_outputs(dataset,summary,)
    print("\n=== Customer dataset summary ===")
    print(summary.to_string(index=False))
    print(f"\nDataset shape: {dataset.shape}")
    print(f"Model features: {list(FEATURE_COLUMNS)}")
    print(f"Saved to {CUSTOMER_DATA_PATH}")

if __name__ == "__main__":
    main()