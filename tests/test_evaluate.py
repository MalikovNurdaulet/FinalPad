import json

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import BUDGET_SHARE, FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluate import paired_bootstrap, run_holdout, validate_holdout
from src.train import FEATURES, make_model


def make_data(start, id_start, n=10):
    dates = pd.date_range(start, periods=n)

    data = pd.DataFrame({
        "customer_id": [str(id_start + i) for i in range(n)],
        "first_order_invoice_id": [str(200000 + id_start + i) for i in range(n)],
        "first_order_date": dates,
        "label_end_date": dates + pd.Timedelta(days=90),
    })

    for col in FEATURE_COLUMNS:
        data[col] = 1

    data["first_order_amount"] = np.arange(1, n + 1) * 10.0
    data["country"] = "United Kingdom"
    data["day_of_week"] = dates.dayofweek
    data["month"] = dates.month
    data["is_weekend"] = (dates.dayofweek >= 5).astype(int)
    data[TARGET_COLUMN] = np.arange(n) % 2

    return data


def test_holdout_no_leakage():
    dev = make_data("2010-06-01", 10000)
    test = make_data("2011-06-01", 11000)

    validate_holdout(test, dev)

    bad = test.copy()
    bad.loc[0, "first_order_date"] = pd.Timestamp("2011-05-31")
    bad.loc[0, "label_end_date"] = pd.Timestamp("2011-08-29")

    with pytest.raises(ValueError, match="Invalid holdout"):
        validate_holdout(bad, dev)

    bad = test.copy()
    bad.loc[0, "customer_id"] = dev.loc[0, "customer_id"]

    with pytest.raises(ValueError, match="Invalid holdout"):
        validate_holdout(bad, dev)


def test_paired_bootstrap():
    scores = np.arange(10)
    y = scores % 2

    boot = paired_bootstrap(y, scores, scores, scores, n_boot=100)

    assert len(boot) == 100
    assert boot["delta"].eq(0).all()
    assert boot["model"].between(0, 1).all()

    pd.testing.assert_frame_equal(
        boot,
        paired_bootstrap(y, scores, scores, scores, n_boot=100),
    )


def test_holdout_outputs(tmp_path):
    dev = make_data("2010-06-01", 10000)
    test = make_data("2011-06-01", 11000)

    dev_path = tmp_path / "dev.parquet"
    test_path = tmp_path / "test.parquet"

    dev.to_parquet(dev_path, index=False)
    test.to_parquet(test_path, index=False)

    model = make_model("logistic")
    model.fit(dev[FEATURES], dev[TARGET_COLUMN])

    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    tables = tmp_path / "tables"
    tables.mkdir()

    (tables / "model_selection.json").write_text(json.dumps({
        "selected_ml": "logistic",
        "features": FEATURES,
        "budget_share": BUDGET_SHARE,
    }), encoding="utf-8")

    scored = tmp_path / "scored.parquet"

    metrics, decision = run_holdout(
        test_path, dev_path, model_path,
        tmp_path, scored, n_boot=100,
    )

    assert len(metrics) == 3
    assert metrics["selected"].eq(2).all()

    assert decision["recommended_policy"] in {
        "logistic", "lowest_amount",
    }

    assert (tables / "holdout_metrics.csv").is_file()
    assert (tables / "holdout_decision.json").is_file()

    data = pd.read_parquet(scored)

    assert data["selected_model"].sum() == data["selected_baseline"].sum() == 2

    for name in ["holdout_precision.png", "holdout_delta.png"]:
        with Image.open(tmp_path / "figures" / name) as image:
            assert image.size == (1050, 600)