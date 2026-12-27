from datetime import datetime
import pandas as pd
import pytest
from src.audit import (audit_raw_data,iqr_profile,write_audit_reports,)
from src.config import RAW_COLUMNS

@pytest.fixture
def raw_sample():
    date = datetime(2010, 1, 1)

    first = [
        "123456", "00123", "Item",
        2, date, 5.0,
        "12345", "United Kingdom",
    ]

    return pd.DataFrame([
        first,
        first.copy(),

        [
            "C123457", "A1", "Return",
            -1, date, 5.0,
            "12345", "United Kingdom",
        ],

        [
            "123458", "B2", None,
            1, date, 0.0,
            None, "France",
        ],

        [
            "A123459", "POST", "Adjustment",
            1, date, -5.0,
            "invalid", "France",
        ],

        [
            "123460", "00124", "Item",
            -2, date, 2.0,
            "12346", "France",
        ],

        [
            "123461", "00125", "Item",
            1, date, 4.0,
            "12347", "France",
        ],
    ], columns=RAW_COLUMNS)


def test_quality_counts(raw_sample):
    reports = audit_raw_data(raw_sample)
    issues = (reports["raw_quality_issues"].set_index("issue")["rows"])
    assert issues["exact_duplicate_excess"] == 1
    assert issues["exact_duplicate_group_rows"] == 2
    assert issues["cancellation_invoice"] == 1
    assert issues["negative_quantity"] == 2
    assert (issues["negative_quantity_without_cancellation"]== 1)
    assert issues["missing_customer_id"] == 1
    assert issues["missing_description"] == 1
    assert issues["zero_price"] == 1
    assert issues["negative_price"] == 1
    assert issues["nonstandard_invoice"] == 1
    assert issues["invalid_customer_id_format"] == 1
    assert issues["nonstandard_stock_code"] == 3


def test_no_input_mutation(raw_sample):
    before = raw_sample.copy(deep=True)
    audit_raw_data(raw_sample)
    pd.testing.assert_frame_equal(raw_sample,before,)


def test_outlier_detection():
    result = iqr_profile(
        "Quantity",
        pd.Series([1, 1, 2, 2, 3, 3, 4, 100]),
    )
    assert result["scope_rows"] == 8
    assert result["outlier_rows"] == 1
    assert result["above_bound"] == 1
    assert result["below_bound"] == 0


def test_column_profile_and_candidates(raw_sample):
    reports = audit_raw_data(raw_sample)
    columns = (
        reports["raw_column_profile"]
        .set_index("column")
    )
    summary = (
        reports["raw_summary"]
        .set_index("metric")["value"]
    )

    assert columns.loc["Customer ID", "missing"] == 1
    assert (
        columns.loc["Description", "missing_or_blank"]
        == 1
    )
    assert summary["rows"] == 7
    assert summary["positive_sale_candidate_rows"] == 3


def test_reports_written(raw_sample, tmp_path):
    reports = audit_raw_data(raw_sample)

    write_audit_reports(reports, tmp_path)

    for name, expected in reports.items():
        file = tmp_path / f"{name}.csv"

        assert file.is_file()

        actual = pd.read_csv(file)

        assert len(actual) == len(expected)