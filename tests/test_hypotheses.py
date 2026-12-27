import numpy as np
import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

from src.hypotheses import (
    FIGURE,
    apply_holm,
    build_tables,
    compare_proportions,
    run_hypotheses,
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


def test_z_test_and_intervals():

    a = pd.Series([1] * 70 + [0] * 30)

    b = pd.Series([1] * 50 + [0] * 50)

    result, observed, expected = compare_proportions(
        a,
        b,
    )

    assert result["test"] == "two_proportion_z"

    assert result["diff_pp"] == pytest.approx(20)

    assert result["min_expected_cell"] == pytest.approx(40)

    assert result["p_raw"] == pytest.approx(
        0.003892417,
        rel=1e-5,
    )

    assert observed.tolist() == [
        [70, 30],
        [50, 50],
    ]

    assert expected.tolist() == [
        [60, 40],
        [60, 40],
    ]

    assert (
        result["ci95_low_pp"]
        < 20
        < result["ci95_high_pp"]
    )

    assert (
        result["bonferroni_ci_low_pp"]
        < result["ci95_low_pp"]
    )

    assert (
        result["bonferroni_ci_high_pp"]
        > result["ci95_high_pp"]
    )


def test_fisher_fallback():

    a = pd.Series([1] * 4)

    b = pd.Series([0] * 4)

    result, _, _ = compare_proportions(
        a,
        b,
    )

    assert result["test"] == "fisher_exact"

    assert result["diff_pp"] == 100

    assert result["p_raw"] == pytest.approx(2 / 70)

    assert np.isfinite(result["ci95_low_pp"])

    assert np.isfinite(result["ci95_high_pp"])


def test_degenerate_target():

    result, _, _ = compare_proportions(
        pd.Series([0] * 10),
        pd.Series([0] * 10),
    )

    assert result["test"] == "fisher_exact"

    assert result["p_raw"] == 1

    assert result["diff_pp"] == 0


def test_invalid_groups():

    with pytest.raises(
        ValueError,
        match="nonempty",
    ):
        compare_proportions(
            pd.Series([], dtype=int),
            pd.Series([1]),
        )

    with pytest.raises(
        ValueError,
        match="only 0 and 1",
    ):
        compare_proportions(
            pd.Series([1, 2]),
            pd.Series([0, 1]),
        )


def test_holm_correction():

    table = pd.DataFrame({
        "p_raw": [
            0.01,
            0.04,
            0.03,
            0.002,
        ]
    })

    result = apply_holm(table)

    assert result["p_holm"].tolist() == pytest.approx([
        0.03,
        0.06,
        0.06,
        0.008,
    ])

    assert result["reject_h0"].tolist() == [
        True,
        False,
        False,
        True,
    ]


def test_incomplete_family_rejected():

    with pytest.raises(
        ValueError,
        match="incomplete hypothesis family",
    ):
        apply_holm(
            pd.DataFrame({
                "p_raw": [0.01, 0.02],
            })
        )


def test_hypothesis_group_counts(sample):

    tables = build_tables(sample)

    results = tables[
        "hypotheses_results"
    ].set_index("hypothesis")

    assert results.index.tolist() == [
        "H1", "H2", "H3", "H4",
    ]

    assert (
        results["n_1"] + results["n_2"] == 10
    ).all()

    assert (
        results["no_repeat_1"]
        + results["no_repeat_2"] == 5
    ).all()

    assert results.loc["H1", "n_1"] == 2

    assert results.loc["H1", "no_repeat_1"] == 2

    assert results.loc["H2", "n_1"] == 2

    assert results.loc["H3", "n_1"] == 5

    assert results.loc["H4", "n_1"] == 6

    contingency = tables[
        "hypotheses_contingency"
    ]

    assert len(contingency) == 8

    assert (
        contingency["observed_no_repeat"]
        + contingency["observed_repeat"]
    ).sum() == 40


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


def test_no_mutation(sample):

    before = sample.copy(deep=True)

    build_tables(sample)

    pd.testing.assert_frame_equal(
        sample,
        before,
    )


def test_hypothesis_outputs(sample, tmp_path):

    source = tmp_path / "development.parquet"

    sample.to_parquet(
        source,
        index=False,
    )

    tables_dir = tmp_path / "tables"

    figures_dir = tmp_path / "figures"

    tables = run_hypotheses(
        source,
        tables_dir,
        figures_dir,
    )

    assert len(
        tables["hypotheses_results"]
    ) == 4

    assert len(
        list(tables_dir.glob("hypotheses_*.csv"))
    ) == 2

    assert (
        figures_dir / FIGURE
    ).stat().st_size > 0