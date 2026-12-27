from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RAW_COLUMNS,
    REPORTS_DIR,
)
from src.data import load_raw_data


NON_MERCHANDISE_CODES = frozenset({
    "POST", "DOT", "C2", "M", "D", "S",
    "BANK CHARGES", "ADJUST", "ADJUST2",
    "AMAZONFEE", "CRUK", "B",
    "TEST001", "TEST002",
})

MAX_ORDER_SPAN_MINUTES = 60


COLUMN_MAP = {
    "Invoice": "invoice_id",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def clean_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()

    return text.mask(
        text.eq("").fillna(False)
    )


def clean_transactions(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if tuple(raw.columns) != RAW_COLUMNS:
        raise ValueError("Unexpected raw columns")

    df = raw.copy()

    flow = []

    def keep_rows(
        step: str,
        mask: pd.Series,
        reason: str,
    ) -> None:

        nonlocal df

        before = len(df)

        df = df.loc[
            mask.fillna(False)
        ].copy()

        flow.append({
            "step": step,
            "rows_before": before,
            "rows_removed": before - len(df),
            "rows_after": len(df),
            "reason": reason,
        })

    # 1. Remove exact duplicates
    keep_rows(
        "exact_duplicates",
        ~df.duplicated(),
        "Remove identical raw rows; "
        "line identifiers are unavailable",
    )

    # 2. Rename and normalize columns
    df = df.rename(columns=COLUMN_MAP)

    for col in (
        "invoice_id",
        "stock_code",
        "customer_id",
        "description",
        "country",
    ):
        df[col] = clean_text(df[col])

    df["invoice_id"] = df["invoice_id"].str.upper()

    df["stock_code"] = df["stock_code"].str.upper()

    df["country"] = df["country"].fillna("Unknown")

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"],
        errors="coerce",
    )

    df["quantity"] = pd.to_numeric(
        df["quantity"],
        errors="coerce",
    )

    df["unit_price"] = pd.to_numeric(
        df["unit_price"],
        errors="coerce",
    )

    # 3. Customer identification
    keep_rows(
        "missing_customer_id",
        df["customer_id"].notna(),
        "Customer-level retention requires "
        "an identified customer",
    )

    keep_rows(
        "invalid_customer_id",
        df["customer_id"].str.fullmatch(
            r"\d{5}",
            na=False,
        ),
        "Keep five-digit customer identifiers",
    )

    # 4. Cancellations and invalid invoices
    keep_rows(
        "cancellation_invoice",
        ~df["invoice_id"].str.startswith(
            "C",
            na=False,
        ),
        "Cancellation is not a new purchase",
    )

    keep_rows(
        "invalid_invoice_id",
        df["invoice_id"].str.fullmatch(
            r"\d{6}",
            na=False,
        ),
        "Keep six-digit sales invoices",
    )

    # 5. Validate dates and product identifiers
    keep_rows(
        "invalid_invoice_date",
        df["invoice_date"].notna(),
        "Purchase date is required "
        "for the observation window",
    )

    keep_rows(
        "missing_stock_code",
        df["stock_code"].notna(),
        "Product identity is required "
        "for basket features",
    )

    # 6. Validate quantities
    quantity = df["quantity"]

    keep_rows(
        "invalid_quantity",
        np.isfinite(quantity)
        & quantity.gt(0)
        & quantity.mod(1).eq(0),
        "Keep positive integer quantities; "
        "exclude returns and adjustments",
    )

    # 7. Validate prices
    price = df["unit_price"]

    keep_rows(
        "invalid_price",
        np.isfinite(price)
        & price.gt(0),
        "Keep positive-price merchandise lines",
    )

    # 8. Remove non-merchandise entries
    keep_rows(
        "non_merchandise",
        ~df["stock_code"].isin(
            NON_MERCHANDISE_CODES
        ),
        "Exclude shipping, fees, discounts, "
        "manual and test entries",
    )

    # 9. Calculate transaction line amount
    df["quantity"] = df["quantity"].astype("int64")

    df["unit_price"] = df["unit_price"].astype(
        "float64"
    )

    df["line_amount"] = (
        df["quantity"] * df["unit_price"]
    )

    df = (
        df.sort_values(
            [
                "invoice_date",
                "invoice_id",
                "stock_code",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    flow_df = pd.DataFrame(flow)

    if (
        int(flow_df["rows_removed"].sum())
        + len(df)
        != len(raw)
    ):
        raise ValueError(
            "Cleaning row counts do not reconcile"
        )

    validate_transactions(df)

    return df, flow_df


def validate_transactions(
    df: pd.DataFrame,
) -> None:

    if df.empty:
        raise ValueError(
            "No valid merchandise purchases after cleaning"
        )

    required = [
        "invoice_id",
        "stock_code",
        "customer_id",
        "invoice_date",
        "quantity",
        "unit_price",
        "country",
        "line_amount",
    ]

    if df[required].isna().any().any():
        raise ValueError(
            "Missing required transaction values"
        )

    if not df["invoice_id"].str.fullmatch(
        r"\d{6}",
        na=False,
    ).all():
        raise ValueError("Invalid sales invoices")

    if not df["customer_id"].str.fullmatch(
        r"\d{5}",
        na=False,
    ).all():
        raise ValueError(
            "Invalid customer identifiers"
        )

    if df["stock_code"].isin(
        NON_MERCHANDISE_CODES
    ).any():
        raise ValueError(
            "Non-merchandise lines remain"
        )

    numeric = df[
        ["quantity", "unit_price", "line_amount"]
    ]

    if (
        not np.isfinite(numeric.to_numpy()).all()
        or (numeric <= 0).any().any()
    ):
        raise ValueError(
            "Non-positive or non-finite numeric values"
        )

    if not df["quantity"].mod(1).eq(0).all():
        raise ValueError(
            "Fractional quantities remain"
        )

    if not np.allclose(
        df["line_amount"],
        df["quantity"] * df["unit_price"],
    ):
        raise ValueError(
            "Line amount calculation is inconsistent"
        )


def aggregate_orders(
    transactions: pd.DataFrame,
) -> pd.DataFrame:

    validate_transactions(transactions)

    grouped = transactions.groupby(
        "invoice_id",
        sort=False,
    )

    conflicts = grouped.agg(
        customers=("customer_id", "nunique"),
        countries=("country", "nunique"),
    )

    if (conflicts > 1).any().any():
        raise ValueError(
            "An invoice has inconsistent "
            "customer or country"
        )

    orders = grouped.agg(
        customer_id=("customer_id", "first"),
        country=("country", "first"),
        order_started_at=("invoice_date", "min"),
        order_date=("invoice_date", "max"),
        order_amount=("line_amount", "sum"),
        total_quantity=("quantity", "sum"),
        unique_products=("stock_code", "nunique"),
        line_count=("stock_code", "size"),
        min_unit_price=("unit_price", "min"),
        max_unit_price=("unit_price", "max"),
    ).reset_index()

    orders["avg_unit_price"] = (
        orders["order_amount"]
        / orders["total_quantity"]
    )

    orders["order_span_minutes"] = (
        (
            orders["order_date"]
            - orders["order_started_at"]
        )
        .dt.total_seconds() / 60
    )

    # Order-level validation
    if orders["invoice_id"].duplicated().any():
        raise ValueError("Duplicate order IDs")

    if orders["order_span_minutes"].gt(
        MAX_ORDER_SPAN_MINUTES
    ).any():
        raise ValueError(
            "Order timestamps span more than 60 minutes"
        )

    if (
        int(orders["line_count"].sum())
        != len(transactions)
    ):
        raise ValueError(
            "Order line counts do not reconcile"
        )

    if (
        orders["total_quantity"].sum()
        != transactions["quantity"].sum()
    ):
        raise ValueError(
            "Order quantities do not reconcile"
        )

    if not np.isclose(
        orders["order_amount"].sum(),
        transactions["line_amount"].sum(),
        rtol=1e-10,
        atol=1e-7,
    ):
        raise ValueError(
            "Order amounts do not reconcile"
        )

    return (
        orders.sort_values(
            ["order_date", "invoice_id"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def cleaning_summary(
    raw: pd.DataFrame,
    transactions: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:

    return pd.DataFrame([
        ("raw_rows", len(raw)),
        ("clean_rows", len(transactions)),
        ("removed_rows", len(raw) - len(transactions)),
        (
            "retained_pct",
            round(
                len(transactions)
                / len(raw) * 100,
                6,
            ),
        ),
        ("orders", len(orders)),
        (
            "customers",
            orders["customer_id"].nunique(),
        ),
        (
            "unique_products",
            transactions["stock_code"].nunique(),
        ),
        (
            "countries",
            orders["country"].nunique(),
        ),
        (
            "first_order_date",
            orders["order_date"].min(),
        ),
        (
            "last_order_date",
            orders["order_date"].max(),
        ),
        (
            "orders_with_multiple_timestamps",
            int(
                orders["order_span_minutes"]
                .gt(0)
                .sum()
            ),
        ),
        (
            "max_order_span_minutes",
            orders["order_span_minutes"].max(),
        ),
    ], columns=["metric", "value"])


def save_outputs(
    transactions: pd.DataFrame,
    orders: pd.DataFrame,
    flow: pd.DataFrame,
    summary: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR / "tables",) -> None:

    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    transactions.to_parquet(
        processed_dir / "transactions_clean.parquet",
        index=False,
    )

    orders.to_parquet(
        processed_dir / "orders.parquet",
        index=False,
    )

    flow.to_csv(
        reports_dir / "cleaning_flow.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        reports_dir / "cleaning_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    raw = load_raw_data()
    transactions, flow = clean_transactions(raw)
    orders = aggregate_orders(transactions)
    summary = cleaning_summary(raw,transactions,orders,)

    save_outputs(
        transactions,
        orders,
        flow,
        summary,
    )

    print("\n=== Cleaning flow ===")
    print(
        flow[
            [
                "step",
                "rows_before",
                "rows_removed",
                "rows_after",
            ]
        ].to_string(index=False)
    )

    print("\n=== Cleaning summary ===")
    print(summary.to_string(index=False))
    print("\nProcessed data and reports ""saved successfully.")

if __name__ == "__main__":
    main()