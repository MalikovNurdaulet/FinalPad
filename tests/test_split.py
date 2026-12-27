import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
    TEST_START,
    CV_VALIDATION_WINDOWS,
)

from src.split import (
    temporal_split,
    temporal_cv_folds,
    split_summary,
    save_outputs,
)


def customer(n, date, target=1):
    start = pd.Timestamp(date)
    row = {
        "customer_id": str(10000 + n),
        "first_order_invoice_id": str(100000 + n),
        "first_order_date": start,
        "label_end_date": (
            start + pd.Timedelta(days=90)
        ),
    }

    for column in FEATURE_COLUMNS:
        row[column] = 1

    row["country"] = "United Kingdom"

    row[TARGET_COLUMN] = target

    return row


@pytest.fixture
def customer_sample():

    dates = [
        "2010-06-01",
        "2010-07-01",
        "2010-08-02",
        "2010-08-03",
        "2010-09-01",
        "2010-10-01",
        "2010-11-01",
        "2010-11-15",
        "2010-12-01",
        "2011-01-10",
        "2011-02-01",
        "2011-03-02",
        "2011-03-03",
        "2011-05-31",
        "2011-06-01",
        "2011-07-01",
    ]

    return pd.DataFrame([
        customer(i, date, target=i % 2)
        for i, date in enumerate(
            dates,
            start=1,
        )
    ])


def test_split_exact_boundaries(customer_sample):
    parts = temporal_split(customer_sample)
    assert len(parts["development"]) == 12
    assert len(parts["purged"]) == 2
    assert len(parts["holdout_test"]) == 2
    assert (parts["development"]["label_end_date"].max()< pd.Timestamp(TEST_START))
    assert (parts["purged"]["first_order_date"].min()== pd.Timestamp("2011-03-03"))
    assert (parts["holdout_test"]["first_order_date"].min()== pd.Timestamp(TEST_START))


def test_partitions_disjoint_and_exhaustive(
    customer_sample,
):
    original = customer_sample.copy(deep=True)
    parts = temporal_split(customer_sample)

    ids = pd.concat([
        part["customer_id"]
        for part in parts.values()
    ])

    assert len(ids) == len(customer_sample)
    assert ids.is_unique
    assert set(ids) == set(customer_sample["customer_id"])

    pd.testing.assert_frame_equal(
        customer_sample,
        original,
    )


def test_cv_indices_and_label_maturity(
    customer_sample,
):

    development = temporal_split(customer_sample)["development"]

    folds, summary = temporal_cv_folds(development)
    assert len(folds) == 3
    assert len(summary) == 3
    validation_ids = []

    for (train_idx, val_idx), (start, end) in zip(
        folds,
        CV_VALIDATION_WINDOWS,
    ):
        train = development.iloc[train_idx]
        validation = development.iloc[val_idx]
        assert train["label_end_date"].lt(pd.Timestamp(start)).all()
        assert validation["first_order_date"].ge(pd.Timestamp(start)).all()
        assert validation["first_order_date"].lt(pd.Timestamp(end)).all()
        assert not (set(train_idx) & set(val_idx))
        validation_ids.extend(validation["customer_id"])
    assert len(validation_ids) == len(set(validation_ids))


def test_cv_rejects_full_dataset(customer_sample):

    with pytest.raises(
        ValueError,
        match="non-development",
    ):
        temporal_cv_folds(customer_sample)


def test_cv_rejects_overlapping_windows(
    customer_sample,
):

    development = temporal_split(
        customer_sample
    )["development"]

    windows = (
        ("2010-11-01", "2010-12-15"),
        ("2010-12-01", "2011-02-01"),
    )

    with pytest.raises(
        ValueError,
        match="overlap",
    ):
        temporal_cv_folds(
            development,
            windows=windows,
        )


def test_duplicate_customers_rejected(
    customer_sample,
):

    bad = pd.concat(
        [
            customer_sample,
            customer_sample.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate customer",
    ):
        temporal_split(bad)


def test_incorrect_label_window_rejected(
    customer_sample,
):

    bad = customer_sample.copy()

    bad.loc[0, "label_end_date"] += (
        pd.Timedelta(days=1)
    )

    with pytest.raises(
        ValueError,
        match="Invalid label observation",
    ):
        temporal_split(bad)


def test_holdout_outcomes_do_not_affect_development(
    customer_sample,
):

    before = temporal_split(customer_sample)

    altered = customer_sample.copy()

    mask = altered["first_order_date"].ge(
        pd.Timestamp(TEST_START)
    )

    altered.loc[mask, TARGET_COLUMN] = (
        1 - altered.loc[mask, TARGET_COLUMN]
    )

    after = temporal_split(altered)

    pd.testing.assert_frame_equal(
        before["development"],
        after["development"],
    )

    pd.testing.assert_frame_equal(
        split_summary(before),
        split_summary(after),
    )

    pd.testing.assert_frame_equal(
        temporal_cv_folds(before["development"])[1],
        temporal_cv_folds(after["development"])[1],
    )


def test_save_outputs(
    customer_sample,
    tmp_path,
):

    parts = temporal_split(customer_sample)
    summary = split_summary(parts)
    _, cv_summary = temporal_cv_folds(parts["development"])

    processed = tmp_path / "processed"
    reports = tmp_path / "reports"

    save_outputs(
        parts,
        summary,
        cv_summary,
        processed,
        reports,
    )

    for name in parts:
        actual = pd.read_parquet(processed / f"{name}.parquet")
        pd.testing.assert_frame_equal(actual,parts[name],)

    assert (reports / "temporal_split_summary.csv").is_file()
    assert (reports / "temporal_cv_summary.csv").is_file()
    assert TARGET_COLUMN not in summary.columns
    assert TARGET_COLUMN not in cv_summary.columns