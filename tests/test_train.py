import joblib
import numpy as np
import pandas as pd
import pytest

from PIL import Image

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.train import (
    FEATURES,
    MODEL_NAMES,
    make_model,
    temporal_folds,
    run_training,
)


@pytest.fixture
def sample():
    dates = pd.to_datetime([
        day for day in (
            "2010-06-15", "2010-07-15", "2010-09-15",
            "2010-11-05", "2010-12-10", "2011-02-10",
        )
        for _ in range(6)
    ])

    n = len(dates)

    data = pd.DataFrame({
        "customer_id": [
            str(10000 + i) for i in range(n)
        ],
        "first_order_invoice_id": [
            str(200000 + i) for i in range(n)
        ],
        "first_order_date": dates,
        "label_end_date": dates + pd.Timedelta(days=90),
    })

    for col in FEATURE_COLUMNS:
        data[col] = 1

    data["first_order_amount"] = np.arange(1, n + 1) * 10.0

    data["country"] = np.where(
        dates.month == 11,
        "France",
        "United Kingdom",
    )

    data["order_hour"] = dates.hour
    data["day_of_week"] = dates.dayofweek
    data["month"] = dates.month
    data["is_weekend"] = (dates.dayofweek >= 5).astype(int)

    data[TARGET_COLUMN] = np.arange(n) % 2

    return data


def test_temporal_folds(sample):
    folds = list(temporal_folds(sample))

    assert [(len(tr), len(va)) for _, tr, va in folds] == [
        (12, 6), (12, 6), (18, 6),
    ]

    for _, train, valid in folds:
        assert (
            train["label_end_date"].max()
            < valid["first_order_date"].min()
        )

        assert not (
            set(train["customer_id"])
            & set(valid["customer_id"])
        )

    bad = sample.copy()
    bad.loc[0, "first_order_date"] = pd.Timestamp("2011-06-01")
    bad.loc[0, "label_end_date"] = pd.Timestamp("2011-08-30")

    with pytest.raises(ValueError, match="development customers only"):
        list(temporal_folds(bad))


def test_pipeline_unknown_category(sample):
    _, train, valid = next(temporal_folds(sample))

    assert set(FEATURES) == set(FEATURE_COLUMNS)
    assert TARGET_COLUMN not in FEATURES
    assert "customer_id" not in FEATURES

    for name in MODEL_NAMES:

        model = make_model(name)

        model.fit(
            train[FEATURES],
            train[TARGET_COLUMN],
        )

        scores = model.predict_proba(
            valid[FEATURES]
        )[:, 1]

        assert len(scores) == len(valid)
        assert np.isfinite(scores).all()
        assert ((scores >= 0) & (scores <= 1)).all()


def test_training_outputs(sample, tmp_path):
    path = tmp_path / "development.parquet"

    sample.to_parquet(path, index=False)

    models_dir = tmp_path / "models"

    summary, selection = run_training(
        path, tmp_path, models_dir
    )

    assert len(summary) == 5
    assert summary["selected"].eq(3).all()
    assert selection["selected_ml"] in MODEL_NAMES

    folds = pd.read_csv(
        tmp_path / "tables" / "model_cv_folds.csv"
    )

    assert len(folds) == 15

    assert (
        tmp_path / "tables" / "model_cv_summary.csv"
    ).is_file()

    assert (
        tmp_path / "tables" / "model_selection.json"
    ).is_file()

    model = joblib.load(
        models_dir / "selected_model.joblib"
    )

    assert len(model.predict_proba(sample[FEATURES])) == len(sample)

    with Image.open(
        tmp_path / "figures" / "model_cv_precision.png"
    ) as image:
        assert image.size == (1050, 600)