import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.ab_test import assign_ab, run_ab_design, sample_size


def test_sample_size():
    p0 = 27 / 69

    assert sample_size(p0, 0.05) == 1525
    assert sample_size(p0, 0.10) < sample_size(p0, 0.05)

    assert sample_size(
        p0, 0.05, power=0.90
    ) > sample_size(p0, 0.05)

    with pytest.raises(ValueError):
        sample_size(p0, 0)


def test_assign_ab():
    data = pd.DataFrame({
        "customer_id": np.arange(100),
        "first_order_amount": np.arange(1, 101),
    })

    result = assign_ab(data)

    assert result["group"].value_counts().to_dict() == {
        "outside": 80, "A": 10, "B": 10,
    }

    assert set(
        result.loc[result["group"].ne("outside"), "customer_id"]
    ) == set(range(20))

    pd.testing.assert_frame_equal(
        result,
        assign_ab(data.sample(frac=1, random_state=42)),
    )

    with pytest.raises(ValueError):
        assign_ab(pd.concat([data, data.head(1)], ignore_index=True))


def test_ab_design_outputs(tmp_path):
    path = tmp_path / "holdout_metrics.csv"

    pd.DataFrame([{
        "strategy": "lowest_amount",
        "selected": 69,
        "tp": 42,
        "fp": 27,
    }]).to_csv(path, index=False)

    table, plan = run_ab_design(path, tmp_path)

    assert len(table) == 8
    assert plan["status"] == "planned_not_run"
    assert plan["n_per_group"] == 1525
    assert plan["min_new_customers_ideal"] == 15250
    assert plan["planned_discount_share"] <= 0.20

    tables = tmp_path / "tables"

    assert (tables / "ab_sample_size.csv").is_file()

    assert json.loads(
        (tables / "ab_plan.json").read_text()
    ) == plan

    with Image.open(tmp_path / "figures" / "ab_sample_size.png") as image:
        assert image.size == (1050, 600)