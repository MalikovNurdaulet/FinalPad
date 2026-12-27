from datetime import datetime

import pandas as pd
import pytest

from src.clean import (
    aggregate_orders,
    clean_transactions,
    cleaning_summary,
    save_outputs,
)
from src.config import RAW_COLUMNS

@pytest.fixture
def raw_sample():
    t0 = datetime(2010, 6, 1, 12, 0)
    t1 = datetime(2010, 6, 1, 12, 2)
    first = ["123456", "00123", "Item",2, t0, 5.0, "12345", "UK",]

    return pd.DataFrame([
        first,
        first.copy(),
        ["123456", " PADS ", None,3, t1, 4.0, "12345", "UK",],
        ["123456", "POST", "Postage",1, t1, 7.0, "12345", "UK",],
        ["C123457", "00123", "Return",-2, t1, 5.0, "12345", "UK",],
        ["123458", "00123", "Item",1, t0, 5.0, None, "UK",],
        ["123459", "00123", "Item",-1, t0, 5.0, "12346", "UK",],
        ["123460", "00123", "Item",1, t0, 0.0, "12346", "UK",],
        ["123461", "00124", "Bulk order",1000, t0, 2.0, "12346", "UK",],
        ["A123462", "00124", "Adjustment",1, t0, 2.0, "12346", "UK",],
        ["123463", "TEST001", "Test",1, t0, 2.0, "12346", "UK",],
    ], columns=RAW_COLUMNS)


def test_cleaning_flow(raw_sample):
    transactions, flow = clean_transactions(
        raw_sample
    )
    assert len(transactions) == 3
    assert flow["rows_removed"].sum() == 8
    assert flow.iloc[0]["rows_before"] == 11
    assert flow.iloc[-1]["rows_after"] == 3
    counts = (flow.set_index("step")["rows_removed"])
    assert counts["exact_duplicates"] == 1
    assert counts["missing_customer_id"] == 1
    assert counts["cancellation_invoice"] == 1
    assert counts["invalid_invoice_id"] == 1
    assert counts["invalid_quantity"] == 1
    assert counts["invalid_price"] == 1
    assert counts["non_merchandise"] == 2

def test_preserve_real_items_and_outliers(raw_sample,):
    transactions, _ = clean_transactions(raw_sample)
    assert set(transactions["stock_code"]) == {
        "00123",
        "PADS",
        "00124",
    }

    assert transactions["quantity"].max() == 1000
    assert (transactions["description"].isna().sum()== 1)

def test_aggregation_and_completion_timestamp(raw_sample,):
    transactions, _ = clean_transactions(raw_sample)
    orders = aggregate_orders(transactions)
    assert len(orders) == 2
    first = (
        orders.set_index("invoice_id")
        .loc["123456"]
    )

    assert first["order_amount"] == 22.0
    assert first["total_quantity"] == 5
    assert first["unique_products"] == 2
    assert first["line_count"] == 2

    assert first["avg_unit_price"] == pytest.approx(4.4)
    assert first["order_date"] == pd.Timestamp("2010-06-01 12:02")
    assert first["order_span_minutes"] == 2

def test_future_cancellation_does_not_change_order(raw_sample,):
    before = raw_sample.loc[~raw_sample["Invoice"].str.startswith("C")].copy()
    later = raw_sample.iloc[[4]].copy()
    later["InvoiceDate"] = pd.Timestamp("2010-06-10 12:00")

    original, _ = clean_transactions(before)
    with_cancellation, _ = clean_transactions(pd.concat([before, later],ignore_index=True,))

    pd.testing.assert_frame_equal(
        aggregate_orders(original),
        aggregate_orders(with_cancellation),
    )

def test_conflicting_invoice_rejected(raw_sample):
    transactions, _ = clean_transactions(raw_sample)
    transactions.loc[transactions["stock_code"].eq("PADS"),"customer_id",] = "99999"

    with pytest.raises(
        ValueError,
        match="inconsistent customer or country",
    ):
        aggregate_orders(transactions)


def test_excessive_order_span_rejected(raw_sample):
    transactions, _ = clean_transactions(
        raw_sample
    )

    transactions.loc[
        transactions["stock_code"].eq("PADS"),
        "invoice_date",
    ] = pd.Timestamp("2010-06-01 14:00")

    with pytest.raises(
        ValueError,
        match="more than 60 minutes",
    ):
        aggregate_orders(transactions)


def test_raw_unchanged_and_outputs(
    raw_sample,
    tmp_path,
):
    before = raw_sample.copy(deep=True)

    transactions, flow = clean_transactions(
        raw_sample
    )

    orders = aggregate_orders(transactions)

    summary = cleaning_summary(
        raw_sample,
        transactions,
        orders,
    )

    pd.testing.assert_frame_equal(
        raw_sample,
        before,
    )

    save_outputs(
        transactions,
        orders,
        flow,
        summary,
        tmp_path / "processed",
        tmp_path / "reports",
    )

    actual = pd.read_parquet(
        tmp_path / "processed" / "orders.parquet"
    )

    pd.testing.assert_frame_equal(
        orders,
        actual,
    )

    assert (
        tmp_path
        / "processed"
        / "transactions_clean.parquet"
    ).is_file()

    assert (
        tmp_path
        / "reports"
        / "cleaning_flow.csv"
    ).is_file()

    assert (
        tmp_path
        / "reports"
        / "cleaning_summary.csv"
    ).is_file()