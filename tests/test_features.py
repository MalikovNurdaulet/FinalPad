import pandas as pd
import pytest
from src.config import (FEATURE_COLUMNS,METADATA_COLUMNS,TARGET_COLUMN,)
from src.features import (build_customer_dataset,first_order_features,save_outputs,)

START = "2010-01-01 00:00:00"
END = "2010-12-31 12:00:00"

def order(
    invoice_id,
    customer_id,
    date,
    amount=20.0,
    country="United Kingdom",
):
    return {
        "invoice_id": invoice_id,
        "customer_id": customer_id,
        "country": country,
        "order_date": pd.Timestamp(date),
        "order_amount": amount,
        "total_quantity": 2,
        "unique_products": 1,
        "line_count": 1,
        "min_unit_price": amount / 2,
        "max_unit_price": amount / 2,
        "avg_unit_price": amount / 2,
    }


def build(rows):
    return build_customer_dataset(
        pd.DataFrame(rows),
        observation_start=START,
        observation_end=END,
        warmup_months=6,
        horizon_days=90,
    )


def test_eligibility_warmup_and_censoring():
    cutoff = (pd.Timestamp(END)- pd.Timedelta(days=90))
    rows = [
        order("100001", "10001","2010-06-30 23:59:59",),
        order("100002", "10001","2010-08-01",),
        order("100003", "10002","2010-07-01 00:00:00",),
        order("100004", "10003",cutoff,),
        order("100005", "10004",cutoff + pd.Timedelta(seconds=1),),
    ]

    data, summary = build(rows)
    assert set(data["customer_id"]) == {"10002","10003",}
    metrics = (summary.set_index("metric")["value"])
    assert metrics["excluded_warmup"] == 1
    assert (metrics["excluded_incomplete_followup"]== 1)
    assert metrics["eligible_customers"] == 2


def test_target_exact_90_day_boundary():

    t0 = pd.Timestamp(
        "2010-07-01 10:00:00"
    )

    deadline = t0 + pd.Timedelta(days=90)

    rows = [
        order("100001", "10001", t0),
        order("100002", "10001", deadline),
        order("100003", "10002", t0),
        order("100004","10002",deadline + pd.Timedelta(seconds=1),),
        order("100005", "10003", t0),
        order("100006", "10004", t0),
        order("100007","10004",t0 + pd.Timedelta(seconds=1),),
    ]

    data, _ = build(rows)
    target = (data.set_index("customer_id")[TARGET_COLUMN])

    assert target.to_dict() == {
        "10001": 0,
        "10002": 1,
        "10003": 1,
        "10004": 0,
    }


def test_simultaneous_invoices_are_not_repeat():
    t0 = pd.Timestamp("2010-07-01 12:00:00")

    rows = [
        order("100002", "10001",t0, amount=100.0,),
        order("100001", "10001",t0, amount=20.0,),]

    data, summary = build(rows)
    first = data.iloc[0]

    assert (first["first_order_invoice_id"]== "100001")
    assert first["first_order_amount"] == 20.0
    assert first[TARGET_COLUMN] == 1
    assert (summary.set_index("metric").loc["first_timestamp_ties", "value"]== 1)


def test_future_data_changes_target_not_features():

    first = order("100001","10001","2010-07-03 15:00:00",20.0,)
    future = order("100002","10001","2010-07-10 12:00:00",amount=900.0,country="France",)

    before, _ = build([first])
    after, _ = build([first, future])

    pd.testing.assert_frame_equal(
        before.loc[:, list(FEATURE_COLUMNS)],
        after.loc[:, list(FEATURE_COLUMNS)],
    )

    assert before.iloc[0][TARGET_COLUMN] == 1
    assert after.iloc[0][TARGET_COLUMN] == 0


def test_first_order_calendar_and_whitelist():

    rows = [
        order("100002", "10001","2010-07-04 09:00:00",100.0,),
        order("100001", "10001","2010-07-03 15:00:00",20.0,),
        ]

    data, _ = build(rows)
    first = data.iloc[0]

    assert (first["first_order_invoice_id"]== "100001")
    assert first["order_hour"] == 15
    assert first["day_of_week"] == 5
    assert first["month"] == 7
    assert first["is_weekend"] == 1
    assert tuple(data.columns) == (*METADATA_COLUMNS,*FEATURE_COLUMNS,TARGET_COLUMN,)
    assert not (set(FEATURE_COLUMNS)& set(METADATA_COLUMNS))
    assert TARGET_COLUMN not in FEATURE_COLUMNS


def test_outside_observation_window_ignored():
    t0 = (pd.Timestamp(END)- pd.Timedelta(days=90))

    rows = [
        order("100001", "10001", t0),
        order("100002", "10001",pd.Timestamp(END)+ pd.Timedelta(seconds=1),),
        order("100003", "10002",pd.Timestamp(END)+ pd.Timedelta(days=1),),
    ]

    data, _ = build(rows)
    assert list(data["customer_id"]) == ["10001"]
    assert data.iloc[0][TARGET_COLUMN] == 1


def test_duplicate_invoice_rejected():
    first = order("100001","10001","2010-07-01",)

    with pytest.raises(
        ValueError,
        match="Duplicate invoice",
    ):
        first_order_features(
            pd.DataFrame([
                first,
                first.copy(),
            ])
        )


def test_invalid_order_values_rejected():
    row = order("100001","10001","2010-07-01",amount=0,)

    with pytest.raises(ValueError,match="Invalid order feature",):
        first_order_features(pd.DataFrame([row]))


def test_save_and_roundtrip(tmp_path):
    data, summary = build([order("100001","10001","2010-07-01",),])

    path = tmp_path / "customers.parquet"
    reports = tmp_path / "reports"

    save_outputs(data,summary,path,reports,)
    pd.testing.assert_frame_equal(pd.read_parquet(path),data,)
    assert (reports/ "customer_dataset_summary.csv").is_file()