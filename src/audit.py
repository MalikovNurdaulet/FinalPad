from pathlib import Path
import numpy as np
import pandas as pd
from src.config import RAW_COLUMNS, REPORTS_DIR
from src.data import load_raw_data

def percent(count: int, total: int) -> float:
    return round(100 * count / total, 6) if total else 0.0

def text_field(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.mask(text.eq("").fillna(False))

def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in df.columns:
        series = df[name]
        missing = int(series.isna().sum())

        blank = 0
        if pd.api.types.is_string_dtype(series.dtype):
            blank = int(
                series.astype("string")
                .str.strip()
                .eq("")
                .fillna(False)
                .sum()
            )

        rows.append({
            "column": name,
            "dtype": str(series.dtype),
            "missing": missing,
            "blank": blank,
            "missing_or_blank": missing + blank,
            "missing_or_blank_pct": percent(
                missing + blank, len(df)
            ),
            "unique_non_null": int(
                series.nunique(dropna=True)
            ),
        })
    return pd.DataFrame(rows)


def numeric_profile(
    name: str,
    series: pd.Series,
) -> dict:
    values = series.dropna()
    return {
        "variable": name,
        "valid_count": len(values),
        "min": values.min(),
        "q1": values.quantile(0.25),
        "median": values.median(),
        "q3": values.quantile(0.75),
        "p95": values.quantile(0.95),
        "p99": values.quantile(0.99),
        "max": values.max(),
    }


def iqr_profile(
    name: str,
    series: pd.Series,
) -> dict:
    values = series.dropna()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    below = int((values < lower).sum())
    above = int((values > upper).sum())

    return {
        "variable": name,
        "scope_rows": len(values),
        "q1": q1,
        "q3": q3,
        "lower_bound": lower,
        "upper_bound": upper,
        "below_bound": below,
        "above_bound": above,
        "outlier_rows": below + above,
        "outlier_pct": percent(
            below + above, len(values)
        ),
    }
def audit_raw_data(df: pd.DataFrame,) -> dict[str, pd.DataFrame]:

    if tuple(df.columns) != RAW_COLUMNS:raise ValueError("Unexpected raw columns")

    invoice = text_field(df["Invoice"]).str.upper()
    customer = text_field(df["Customer ID"])
    stock = text_field(df["StockCode"]).str.upper()
    description = text_field(df["Description"])
    country = text_field(df["Country"])

    quantity = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )

    price = pd.to_numeric(
        df["Price"], errors="coerce"
    )

    date = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    quantity = quantity.where(np.isfinite(quantity))
    price = price.where(np.isfinite(price))

    amount = quantity * price
    amount = amount.where(np.isfinite(amount))

    cancellation = invoice.str.startswith(
        "C", na=False
    )

    regular_invoice = invoice.str.fullmatch(
        r"\d{6}", na=False
    )

    regular_customer = customer.str.fullmatch(
        r"\d{5}", na=False
    )

    regular_stock = stock.str.fullmatch(
        r"\d{5}[A-Z]*", na=False
    )

    positive_candidates = (
        regular_invoice
        & regular_customer
        & stock.notna()
        & date.notna()
        & quantity.gt(0)
        & price.gt(0)
        & amount.notna()
    ).fillna(False)

    nonstandard_stock = stock.notna() & ~regular_stock

    issues = []

    def add_issue(name: str,mask: pd.Series,note: str,) -> None:
        count = int(mask.fillna(False).sum())
        issues.append({
            "issue": name,
            "rows": count,
            "pct_all_rows": percent(count, len(df)),
            "note": note,
        })

    add_issue(
        "missing_customer_id",
        customer.isna(),
        "Cannot identify a customer",
    )

    add_issue(
        "missing_description",
        description.isna(),
        "Product description absent",
    )

    add_issue(
        "missing_invoice",
        invoice.isna(),
        "Order identifier absent",
    )

    add_issue(
        "missing_stock_code",
        stock.isna(),
        "Product identifier absent",
    )

    add_issue(
        "missing_country",
        country.isna(),
        "Country absent",
    )

    add_issue(
        "missing_or_invalid_date",
        date.isna(),
        "Date cannot be parsed",
    )

    add_issue(
        "missing_or_invalid_quantity",
        quantity.isna(),
        "Quantity is not finite numeric",
    )

    add_issue(
        "missing_or_invalid_price",
        price.isna(),
        "Price is not finite numeric",
    )

    add_issue(
        "exact_duplicate_excess",
        df.duplicated(),
        "Copies after the first identical row",
    )

    add_issue(
        "exact_duplicate_group_rows",
        df.duplicated(keep=False),
        "All rows in duplicate groups",
    )

    add_issue(
        "cancellation_invoice",
        cancellation,
        "Invoice starts with C",
    )

    add_issue(
        "nonstandard_invoice",
        invoice.notna()
        & ~regular_invoice
        & ~cancellation,
        "Neither six-digit invoice nor C-prefixed invoice",
    )

    add_issue(
        "negative_quantity",
        quantity.lt(0),
        "Possible return or adjustment",
    )

    add_issue(
        "zero_quantity",
        quantity.eq(0),
        "No purchased units",
    )

    add_issue(
        "fractional_quantity",
        quantity.notna() & quantity.mod(1).ne(0),
        "Quantity is not an integer",
    )

    add_issue(
        "negative_price",
        price.lt(0),
        "Possible accounting adjustment",
    )

    add_issue(
        "zero_price",
        price.eq(0),
        "Free item or adjustment",
    )

    add_issue(
        "negative_quantity_without_cancellation",
        quantity.lt(0) & ~cancellation,
        "Negative quantity without C prefix",
    )

    add_issue(
        "nonnegative_quantity_with_cancellation",
        quantity.ge(0) & cancellation,
        "Cancellation with nonnegative quantity",
    )

    # Invalid identifiers
    add_issue(
        "invalid_customer_id_format",
        customer.notna() & ~regular_customer,
        "Customer ID is not five digits",
    )

    add_issue(
        "nonstandard_stock_code",
        nonstandard_stock,
        "Not five digits followed by optional letters; "
        "review, not automatic exclusion",
    )

    quality = pd.DataFrame(issues)

    numeric = pd.DataFrame([
        numeric_profile("Quantity", quantity),
        numeric_profile("Price", price),
        numeric_profile("LineAmount", amount),
    ])

    outliers = pd.DataFrame([
        iqr_profile(
            "Quantity",
            quantity.loc[positive_candidates],
        ),
        iqr_profile(
            "Price",
            price.loc[positive_candidates],
        ),
        iqr_profile(
            "LineAmount",
            amount.loc[positive_candidates],
        ),
    ])

    special_codes = (
        pd.DataFrame({
            "stock_code": stock.loc[nonstandard_stock],
            "description": description.loc[nonstandard_stock],
            "positive_candidate": (
                positive_candidates.loc[nonstandard_stock]
            ),
        })
        .groupby("stock_code", as_index=False)
        .agg(
            rows=("stock_code", "size"),
            example_description=("description", "first"),
            positive_candidate_rows=(
                "positive_candidate", "sum"
            ),
        )
        .sort_values(
            ["rows", "stock_code"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    summary = pd.DataFrame([
        ("rows", len(df)),
        ("columns", df.shape[1]),
        (
            "observed_unique_customers",
            customer.nunique(),
        ),
        (
            "observed_unique_invoices",
            invoice.nunique(),
        ),
        (
            "observed_unique_stock_codes",
            stock.nunique(),
        ),
        (
            "observed_unique_countries",
            country.nunique(),
        ),
        ("min_date", date.min()),
        ("max_date", date.max()),
        (
            "positive_sale_candidate_rows",
            int(positive_candidates.sum()),
        ),
    ], columns=["metric", "value"])

    return {
        "raw_summary": summary,
        "raw_column_profile": column_profile(df),
        "raw_quality_issues": quality,
        "raw_numeric_profile": numeric,
        "raw_iqr_outliers": outliers,
        "raw_special_stock_codes": special_codes,
    }


def write_audit_reports(
    reports: dict[str, pd.DataFrame],
    output_dir: Path = REPORTS_DIR / "tables",) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, table in reports.items():
        table.to_csv(
            output_dir / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

def main() -> None:
    df = load_raw_data()
    reports = audit_raw_data(df)
    write_audit_reports(reports)

    for name in (
        "raw_summary",
        "raw_column_profile",
        "raw_quality_issues",
        "raw_iqr_outliers",
    ):
        print(f"\n=== {name} ===")
        print(reports[name].to_string(index=False))
    print(f"\nReports saved to {REPORTS_DIR / 'tables'}")
    print("No source rows were removed or modified.")


if __name__ == "__main__":
    main()