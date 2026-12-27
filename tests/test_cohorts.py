import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

from src.cohorts import (
    FIGURES,
    build_customer_activity,
    run_cohorts,
    summarize_cohorts,
)


@pytest.fixture
def sample():

    customers = []
    orders = []

    dates = [
        "2010-06-15",
        "2010-06-20",
        "2011-03-01",
        "2010-07-01",
        "2010-07-15",
    ]

    for i, date in enumerate(dates):

        t = pd.Timestamp(date)

        customer = str(10000 + i)
        invoice = str(100000 + i)

        row = dict(zip(
            METADATA_COLUMNS,
            [
                customer,
                invoice,
                t,
                t + pd.Timedelta(days=90),
            ],
        ))

        row.update({
            col: 1
            for col in FEATURE_COLUMNS
        })

        row["country"] = "United Kingdom"
        row["order_hour"] = t.hour
        row["day_of_week"] = t.dayofweek
        row["month"] = t.month
        row["is_weekend"] = int(t.dayofweek >= 5)

        row[TARGET_COLUMN] = int(
            i not in (0, 1, 3)
        )

        customers.append(row)

        orders.append(
            (customer, invoice, t)
        )

    development = pd.DataFrame(customers)

    extras = [
        (0, 0, 0),
        (0, 5, 0),
        (0, 30, 0),
        (0, 30, 1),
        (0, 60, 0),
        (0, 90, 0),
        (0, 90, 1),
        (1, 60, 0),
        (2, 0, 0),
        (2, 90, 1),
        (3, 90, 0),
    ]

    for j, (i, days, minutes) in enumerate(extras):

        date = (
            development.loc[i, "first_order_date"]
            + pd.Timedelta(
                days=days,
                minutes=minutes,
            )
        )

        orders.append(
            (
                str(10000 + i),
                str(200000 + j),
                date,
            )
        )

    orders.append(
        (
            "99999",
            "900001",
            pd.Timestamp("2010-08-01"),
        )
    )

    return development, pd.DataFrame(
        orders,
        columns=[
            "customer_id",
            "invoice_id",
            "order_date",
        ],
    )


def test_window_boundaries_and_unique_customers(sample):

    activity = build_customer_activity(
        *sample
    ).set_index("customer_id")

    cols = [
        "window_30",
        "window_60",
        "window_90",
    ]

    assert activity.loc[
        "10000", cols
    ].tolist() == [1, 1, 1]

    assert activity.loc[
        "10001", cols
    ].tolist() == [0, 1, 0]

    assert activity.loc[
        "10003", cols
    ].tolist() == [0, 0, 1]


def test_simultaneous_and_late_orders_excluded(sample):

    activity = build_customer_activity(
        *sample
    ).set_index("customer_id")

    assert activity.loc[
        "10002",
        [
            "repeat_30",
            "repeat_60",
            "repeat_90",
        ],
    ].tolist() == [0, 0, 0]

    assert "99999" not in activity.index


def test_rejects_non_development(sample):

    development, orders = sample

    bad = development.copy()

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
        build_customer_activity(
            bad,
            orders,
        )


def test_target_mismatch_rejected(sample):

    development, orders = sample

    bad = development.copy()

    bad.loc[0, TARGET_COLUMN] = 1

    with pytest.raises(
        ValueError,
        match="does not match target",
    ):
        build_customer_activity(
            bad,
            orders,
        )


def test_duplicate_invoice_rejected(sample):

    development, orders = sample

    bad = pd.concat(
        [
            orders,
            orders.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate invoice",
    ):
        build_customer_activity(
            development,
            bad,
        )


def test_missing_first_invoice_rejected(sample):

    development, orders = sample

    bad = orders.loc[
        orders["invoice_id"].ne("100000")
    ]

    with pytest.raises(
        ValueError,
        match="First-order metadata",
    ):
        build_customer_activity(
            development,
            bad,
        )


def test_earlier_order_rejected(sample):

    development, orders = sample

    extra = pd.DataFrame([
        {
            "customer_id": "10000",
            "invoice_id": "900002",
            "order_date": pd.Timestamp("2010-06-14"),
        }
    ])

    bad = pd.concat(
        [orders, extra],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Orders earlier",
    ):
        build_customer_activity(
            development,
            bad,
        )


def test_cohort_denominators_and_partial_month(sample):

    activity = build_customer_activity(*sample)

    tables = summarize_cohorts(activity)

    matrix = tables[
        "cohort_retention"
    ].set_index("cohort")

    overall = tables[
        "cohort_overall"
    ].iloc[0]

    assert matrix["customers"].sum() == 5

    assert matrix.loc[
        "2010-06",
        "repeat_90_pct",
    ] == 100

    assert matrix.loc[
        "2010-07",
        "repeat_90_pct",
    ] == 50

    assert overall[
        [
            "window_30_n",
            "window_60_n",
            "window_90_n",
        ]
    ].tolist() == [1, 2, 2]

    assert overall[
        [
            "repeat_30_n",
            "repeat_60_n",
            "repeat_90_n",
        ]
    ].tolist() == [1, 2, 3]

    assert overall["repeat_90_pct"] == 60

    assert matrix.loc[
        "2011-03",
        "partial_month",
    ]

    assert not matrix.loc[
        "2010-06",
        "partial_month",
    ]


def test_cohort_outputs(sample, tmp_path):

    development, orders = sample

    development_path = (
        tmp_path / "development.parquet"
    )

    orders_path = (
        tmp_path / "orders.parquet"
    )

    development.to_parquet(
        development_path,
        index=False,
    )

    orders.to_parquet(
        orders_path,
        index=False,
    )

    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    result = run_cohorts(
        development_path,
        orders_path,
        tables_dir,
        figures_dir,
    )

    assert result[
        "cohort_overall"
    ]["repeat_90_n"].item() == 3

    assert set(
        p.name
        for p in figures_dir.glob("*.png")
    ) == set(FIGURES)

    assert all(
        p.stat().st_size > 0
        for p in figures_dir.glob("*.png")
    )

    assert len(
        list(tables_dir.glob("cohort_*.csv"))
    ) == 2


def test_exact_time_boundaries(sample):

    development, _ = sample

    base = development.iloc[[0]].copy()

    t = base["first_order_date"].iloc[0]

    customer = base["customer_id"].iloc[0]

    invoice = base[
        "first_order_invoice_id"
    ].iloc[0]

    for days, minutes, expected in [
        (0, 0, [0, 0, 0]),
        (30, 0, [1, 0, 0]),
        (30, 1, [0, 1, 0]),
        (60, 0, [0, 1, 0]),
        (60, 1, [0, 0, 1]),
        (90, 0, [0, 0, 1]),
        (90, 1, [0, 0, 0]),
    ]:

        base[TARGET_COLUMN] = int(
            not any(expected)
        )

        orders = pd.DataFrame(
            [
                (customer, invoice, t),
                (
                    customer,
                    "999001",
                    t + pd.Timedelta(
                        days=days,
                        minutes=minutes,
                    ),
                ),
            ],
            columns=[
                "customer_id",
                "invoice_id",
                "order_date",
            ],
        )

        activity = build_customer_activity(
            base,
            orders,
        )

        assert activity[
            [
                "window_30",
                "window_60",
                "window_90",
            ]
        ].iloc[0].tolist() == expected