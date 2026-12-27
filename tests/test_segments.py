import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

from src.segments import (
    FIGURES,
    assign_budget_group,
    build_tables,
    comparison_row,
    run_segments,
    summarize_direction,
)


@pytest.fixture
def sample():

    dates = [
        "2010-06-07",
        "2010-07-04",
        "2010-06-08",
        "2010-07-05",
        "2010-06-13",
        "2010-07-11",
        "2010-06-15",
        "2010-07-12",
        "2010-06-20",
        "2010-07-13",
    ]

    rows = []

    for i, date in enumerate(dates):

        t = pd.Timestamp(date)

        row = dict(zip(
            METADATA_COLUMNS,
            [
                str(10000 + i),
                str(200000 + i),
                t,
                t + pd.Timedelta(days=90),
            ],
        ))

        row.update({
            col: 1
            for col in FEATURE_COLUMNS
        })

        row["first_order_amount"] = float(
            10 if i < 3 else 10 * i
        )

        row["country"] = (
            "United Kingdom"
            if i % 2 == 0
            else "France"
        )

        row["unique_products"] = [
            1, 2, 1, 2, 5, 6, 10, 11, 12, 12
        ][i]

        row["line_count"] = row["unique_products"]

        row["total_quantity"] = row["unique_products"]

        row["order_hour"] = t.hour
        row["day_of_week"] = t.dayofweek
        row["month"] = t.month
        row["is_weekend"] = int(t.dayofweek >= 5)

        row[TARGET_COLUMN] = int(
            i in (0, 1, 4, 6, 8)
        )

        rows.append(row)

    return pd.DataFrame(rows)


def test_exact_budget_and_ties(sample):

    a = assign_budget_group(sample)

    b = assign_budget_group(
        sample.sample(frac=1, random_state=42)
    )

    pd.testing.assert_frame_equal(a, b)

    assert a["low_budget"].sum() == len(sample) // 5

    assert a.loc[
        a["low_budget"],
        "customer_id",
    ].tolist() == ["10000", "10001"]


def test_rejects_non_development(sample):

    bad = sample.copy()

    bad.loc[0, "first_order_date"] = pd.Timestamp(
        "2011-06-01"
    )

    bad.loc[0, "label_end_date"] = (
        bad.loc[0, "first_order_date"]
        + pd.Timedelta(days=90)
    )

    with pytest.raises(
        ValueError,
        match="development customers only",
    ):
        build_tables(bad)


def test_invalid_amount_rejected(sample):

    bad = sample.copy()

    bad.loc[0, "first_order_amount"] = -1

    with pytest.raises(
        ValueError,
        match="Invalid first_order_amount",
    ):
        build_tables(bad)


def test_counts_and_rates(sample):

    tables = build_tables(sample)

    overall = tables["segment_overall"].iloc[0]

    assert overall["n_low"] == 2
    assert overall["n_rest"] == 8

    assert overall["no_repeat_low"] == 2
    assert overall["no_repeat_rest"] == 3

    assert overall["risk_low_pct"] == 100
    assert overall["risk_rest_pct"] == 37.5

    assert overall["mean_amount_low"] == 10

    for _, s in tables[
        "segment_comparisons"
    ].groupby("dimension"):

        assert s["n_total"].sum() == 10

        assert s["n_low"].sum() == 2

        assert s["n_rest"].sum() == 8

        assert s["no_repeat_low"].sum() == 2

        assert s["no_repeat_rest"].sum() == 3


def example_rows(combinations):

    records = []

    for label, n_low, no_low, n_rest, no_rest in combinations:

        data = pd.DataFrame({
            "low_budget": (
                [True] * n_low
                + [False] * n_rest
            ),
            "first_order_amount": (
                [10] * n_low
                + [50] * n_rest
            ),
            TARGET_COLUMN: (
                [1] * no_low
                + [0] * (n_low - no_low)
                + [1] * no_rest
                + [0] * (n_rest - no_rest)
            ),
        })

        records.append(
            comparison_row(
                data,
                "synthetic",
                label,
            )
        )

    return pd.DataFrame(records)


def test_simpson_reversal_detected():

    rows = example_rows([
        ("high_risk", 18, 15, 2, 2),
        ("low_risk", 2, 0, 78, 20),
    ])

    result = summarize_direction(
        rows,
        75 - 27.5,
    )

    assert result["status"] == "simpson_reversal"

    assert result["opposite_direction"] == 2

    assert result["standardized_diff_pp"] < 0

    assert result["coverage_pct"] == 100


def test_same_direction_and_weighting():

    rows = example_rows([
        ("A", 2, 2, 8, 4),
        ("B", 8, 4, 12, 3),
    ])

    result = summarize_direction(
        rows,
        25,
    )

    assert result["status"] == "same_direction"

    assert result["same_direction"] == 2

    assert result["standardized_low_pct"] == (
        pytest.approx(200 / 3)
    )

    assert result["standardized_rest_pct"] == (
        pytest.approx(100 / 3)
    )

    assert result["standardized_diff_pp"] == (
        pytest.approx(100 / 3)
    )


def test_mixed_direction_not_simpson():

    rows = example_rows([
        ("A", 2, 2, 8, 4),
        ("B", 8, 0, 2, 2),
    ])

    result = summarize_direction(
        rows,
        -40,
    )

    assert result["status"] == "mixed_or_tied"

    assert result["same_direction"] == 1

    assert result["opposite_direction"] == 1


def test_missing_comparison_and_coverage():

    rows = example_rows([
        ("A", 2, 2, 3, 1),
        ("B", 0, 0, 5, 2),
    ])

    result = summarize_direction(
        rows,
        62.5,
    )

    assert result["status"] == "incomplete_coverage"

    assert result["comparable_strata"] == 1

    assert result["coverage_pct"] == 50

    assert result["small_strata"] == 2


def test_no_mutation(sample):

    before = sample.copy(deep=True)

    build_tables(sample)

    pd.testing.assert_frame_equal(
        sample,
        before,
    )


def test_segment_outputs(sample, tmp_path):

    source = tmp_path / "development.parquet"

    sample.to_parquet(
        source,
        index=False,
    )

    tables_dir = tmp_path / "tables"

    figures_dir = tmp_path / "figures"

    tables = run_segments(
        source,
        tables_dir,
        figures_dir,
    )

    assert len(
        tables["segment_summary"]
    ) == 4

    assert len(
        list(tables_dir.glob("segment_*.csv"))
    ) == 3

    assert set(
        p.name
        for p in figures_dir.glob("*.png")
    ) == set(FIGURES.values())

    assert all(
        p.stat().st_size > 0
        for p in figures_dir.glob("*.png")
    )