import numpy as np
import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

from src.eda import (
    FIGURES,
    amount_quintiles,
    build_tables,
    run_eda,
    validate_eda_data,
)


@pytest.fixture
def sample():
    rows = []

    dates = [
        "2010-06-01",
        "2010-06-02",
        "2010-07-01",
        "2010-08-01",
        "2010-09-01",
        "2010-10-01",
        "2010-11-01",
        "2010-12-01",
        "2011-01-01",
        "2011-02-01",
        "2011-03-02",
    ]

    for i, date in enumerate(dates):
        t = pd.Timestamp(date)

        row = dict(zip(
            METADATA_COLUMNS,
            [
                str(10000 + i),
                str(100000 + i),
                t,
                t + pd.Timedelta(days=90),
            ],
        ))

        row.update({
            col: 1
            for col in FEATURE_COLUMNS
        })

        row["country"] = "United Kingdom"

        row["first_order_amount"] = float(
            10 if i < 3 else 10 * i
        )

        row["unique_products"] = [
            1, 2, 6, 11
        ][i % 4]

        row["total_quantity"] = i + 1

        row["line_count"] = row["unique_products"]

        row[TARGET_COLUMN] = i % 2

        rows.append(row)

    return pd.DataFrame(rows)


def test_eda_rejects_non_development(sample):
    bad = sample.copy()

    bad.loc[0, "first_order_date"] = pd.Timestamp(
        "2011-06-01"
    )

    bad.loc[0, "label_end_date"] = (
        pd.Timestamp("2011-06-01")
        + pd.Timedelta(days=90)
    )

    with pytest.raises(
        ValueError,
        match="development customers only",
    ):
        validate_eda_data(bad)


def test_eda_requires_two_classes(sample):
    bad = sample.copy()

    bad[TARGET_COLUMN] = 1

    with pytest.raises(
        ValueError,
        match="Both target classes",
    ):
        validate_eda_data(bad)


def test_target_counts(sample):
    balance = build_tables(sample)["eda_target_balance"]
    assert balance["customers"].sum() == len(sample)
    assert balance.loc[balance["target"].eq(1),"customers",].item() == 5
    assert balance["share_pct"].sum() == pytest.approx(100)


def test_quintile_budget_and_ties(sample):
    a = amount_quintiles(sample)
    b = amount_quintiles(sample.sample(frac=1, random_state=42))
    pd.testing.assert_frame_equal(a, b)
    assert a["customers"].sum() == len(sample)
    assert a.loc[a["quintile"].eq(1),"customers",].item() == len(sample) // 5


def test_product_groups_and_partial_month(sample):
    tables = build_tables(sample)
    groups = tables["eda_product_groups"]
    assert groups["customers"].sum() == len(sample)
    assert groups["no_repeat"].sum() == (sample[TARGET_COLUMN].sum())

    monthly = tables["eda_monthly_acquisition"]
    assert monthly.loc[monthly["month"].eq("2011-03"),"partial_month",].item()
    assert not monthly.loc[monthly["month"].eq("2011-02"),"partial_month",].item()


def test_no_mutation(sample):
    before = sample.copy(deep=True)
    build_tables(sample)
    pd.testing.assert_frame_equal(sample,before,)


def test_eda_outputs(sample, tmp_path):
    source = tmp_path / "development.parquet"
    sample.to_parquet(source,index=False,)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    tables = run_eda(
        source,
        tables_dir,
        figures_dir,
    )

    assert len(tables["eda_findings"]) == 6

    assert set(p.name
        for p in figures_dir.glob("*.png")
    ) == set(FIGURES)

    assert all(p.stat().st_size > 0for p in figures_dir.glob("*.png"))
    assert (tables_dir / "eda_findings.csv").is_file()
    assert len(list(tables_dir.glob("eda_*.csv"))) == 8