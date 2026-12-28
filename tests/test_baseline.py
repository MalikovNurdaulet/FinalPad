import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.baseline import build_baselines, run_baselines
from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.metrics import top_k_mask, budget_metrics
from src.segments import assign_budget_group


def test_top_k_budget_and_ties():
    data = pd.DataFrame({
        "customer_id": ["B", "A", "C", "D", "E", "F"],
        "first_order_amount": [10, 10, 20, 30, 40, 50],
    })

    mask = top_k_mask(
        -data["first_order_amount"],
        data["customer_id"],
    )

    assert mask.sum() == 1
    assert data.loc[mask, "customer_id"].tolist() == ["A"]

    previous = assign_budget_group(data)

    assert previous.loc[
        previous["low_budget"], "customer_id"
    ].tolist() == ["A"]

    with pytest.raises(ValueError, match="Invalid scores"):
        top_k_mask([np.nan] * 6, data["customer_id"])


def test_business_metrics():
    y = [1, 0, 1, 0, 1, 0, 0, 0, 0, 0]

    selected = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

    result = budget_metrics(y, selected)

    assert [result[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 2, 6]

    assert result["precision_at_k"] == pytest.approx(0.5)

    assert result["recall_at_k"] == pytest.approx(1 / 3)

    assert result["lift_at_k"] == pytest.approx(0.5 / 0.3)

    with pytest.raises(ValueError, match="match budget"):
        budget_metrics(y, [1] * 10)


def test_baseline_outputs_and_reproducibility(tmp_path):
    n = 10
    dates = pd.date_range("2010-06-08", periods=n)

    data = pd.DataFrame({
        "customer_id": [str(10000 + i) for i in range(n)],
        "first_order_invoice_id": [
            str(200000 + i) for i in range(n)
        ],
        "first_order_date": dates,
        "label_end_date": dates + pd.Timedelta(days=90),
    })

    for col in FEATURE_COLUMNS:
        data[col] = 1

    data["country"] = "United Kingdom"
    data["first_order_amount"] = np.arange(1, n + 1) * 10.0
    data["order_hour"] = dates.hour
    data["day_of_week"] = dates.dayofweek
    data["month"] = dates.month
    data["is_weekend"] = (dates.dayofweek >= 5).astype(int)

    data[TARGET_COLUMN] = [1, 1, 0, 0, 1, 0, 1, 0, 1, 0]

    a, ref = build_baselines(data)

    b, _ = build_baselines(
        data.sample(frac=1, random_state=7)
    )

    pd.testing.assert_frame_equal(a, b)

    assert a["selected"].tolist() == [2, 2]

    assert a.loc[
        a["strategy"].eq("lowest_amount"), "tp"
    ].item() == 2

    assert ref["expected_precision"].item() == 0.5

    source = tmp_path / "development.parquet"

    data.to_parquet(source, index=False)

    run_baselines(source, tmp_path)

    assert (
        tmp_path / "tables" / "baseline_metrics.csv"
    ).is_file()

    assert (
        tmp_path / "tables" / "baseline_random_reference.csv"
    ).is_file()

    with Image.open(
        tmp_path / "figures" / "baseline_precision.png"
    ) as image:
        assert image.size == (1050, 600)

    bad = data.copy()

    bad.loc[0, "first_order_date"] = pd.Timestamp("2011-06-01")
    bad.loc[0, "label_end_date"] = pd.Timestamp("2011-08-30")

    with pytest.raises(ValueError, match="development customers only"):
        build_baselines(bad)