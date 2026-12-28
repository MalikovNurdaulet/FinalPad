import json

import pandas as pd
import pytest
from PIL import Image

from src.economics import (
    break_even_uplift,
    campaign_economics,
    historical_inputs,
    run_economics,
)


@pytest.fixture
def sample():
    scored = pd.DataFrame({
        "customer_id": ["1", "2", "3"],
        "selected_baseline": [True, True, False],
        "first_order_date": pd.Timestamp("2021-01-01"),
        "label_end_date": pd.Timestamp("2021-04-01"),
        "target": [0, 1, 0],
    })

    orders = pd.DataFrame({
        "customer_id": ["1", "1", "1", "2", "3"],
        "invoice_id": ["1", "2", "3", "4", "5"],
        "order_date": pd.to_datetime([
            "2021-01-01", "2021-01-10", "2021-01-20",
            "2021-04-02", "2021-01-11",
        ]),
        "order_amount": [20, 80, 150, 50, 200],
    })

    return scored, orders


def test_historical_inputs(sample):
    result = historical_inputs(*sample)

    assert result["selected_customers"] == 2
    assert result["repeat_customers"] == 1
    assert result["repeat_rate"] == 0.5
    assert result["mean_second_order"] == 80


def test_campaign_economics():
    result = campaign_economics(
        100, 0.4, 100, 0.1, contact_cost=0,
    )

    assert result["incremental_purchases"] == 10
    assert result["discount_cost"] == pytest.approx(500)
    assert result["incremental_profit"] == pytest.approx(-200)
    assert result["roi"] == pytest.approx(-0.4)

    threshold = break_even_uplift(
        0.4, 100, contact_cost=0,
    )

    assert threshold == pytest.approx(0.2)

    result = campaign_economics(
        100, 0.4, 100, threshold, contact_cost=0,
    )

    assert result["incremental_profit"] == pytest.approx(0, abs=1e-8)
    assert break_even_uplift(0.4, 100, margin=0.1) is None

    with pytest.raises(ValueError):
        campaign_economics(100, 0.9, 100, 0.2)


def test_economics_outputs(sample, tmp_path):
    scored, orders = sample

    scored_path = tmp_path / "scored.parquet"
    orders_path = tmp_path / "orders.parquet"

    scored.to_parquet(scored_path, index=False)
    orders.to_parquet(orders_path, index=False)

    table, summary = run_economics(
        scored_path, orders_path, tmp_path,
    )

    assert len(table) == 24
    assert summary["status"] == "scenario_not_measured"
    assert summary["discount_recipients"] == 200

    tables = tmp_path / "tables"

    assert (tables / "economic_scenarios.csv").is_file()

    assert json.loads(
        (tables / "economic_summary.json").read_text(encoding="utf-8")
    ) == summary

    with Image.open(tmp_path / "figures" / "economic_scenarios.png") as image:
        assert image.size == (1050, 600)