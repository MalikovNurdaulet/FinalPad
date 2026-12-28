import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import TARGET_COLUMN
from src.interpret import error_analysis, feature_importance, run_interpretation
from src.metrics import top_k_mask
from src.train import FEATURES, make_model


@pytest.fixture
def sample():
    dev = pd.DataFrame(1, index=range(20), columns=FEATURES)
    dev["first_order_amount"] = np.arange(1, 21) * 10.0
    dev["country"] = "United Kingdom"
    y = (np.arange(20) >= 10).astype(int)

    model = make_model("logistic").fit(dev, y)

    data = dev.copy()
    data["first_order_amount"] += 5
    data["customer_id"] = [str(10000 + i) for i in range(20)]
    data[TARGET_COLUMN] = y

    data["model_score"] = model.predict_proba(data[FEATURES])[:, 1]
    data["selected_model"] = top_k_mask(
        data["model_score"], data["customer_id"]
    )
    data["selected_baseline"] = top_k_mask(
        -data["first_order_amount"], data["customer_id"]
    )

    return model, data


def test_feature_importance(sample):
    model, data = sample
    result = feature_importance(model, data, n_repeats=3)

    assert set(result["feature"]) == set(FEATURES)
    assert np.isfinite(result[["precision_drop", "auc_drop"]]).all().all()
    assert result.set_index("feature").loc[
        "unique_products", "precision_drop"
    ] == 0

    pd.testing.assert_frame_equal(
        result, feature_importance(model, data, n_repeats=3)
    )


def test_error_analysis(sample):
    _, data = sample

    data = data.head(10).copy()
    data[TARGET_COLUMN] = np.arange(10) % 2
    data["selected_model"] = data.index.isin([0, 1])
    data["selected_baseline"] = data.index.isin([1, 2])

    overlap, profiles, examples = error_analysis(data)

    assert overlap["customers"].tolist() == [1, 1, 1, 7]
    assert overlap["nonreturn"].sum() == 5
    assert profiles["customers"].tolist() == [1, 1, 4, 4]
    assert set(examples["outcome"]) == {"FP", "FN"}
    assert "customer_id" not in examples.columns


def test_interpretation_outputs(sample, tmp_path):
    model, data = sample

    scored = tmp_path / "scored.parquet"
    model_path = tmp_path / "model.joblib"

    data.to_parquet(scored, index=False)
    joblib.dump(model, model_path)

    run_interpretation(scored, model_path, tmp_path, n_repeats=3)

    for name in [
        "feature_importance",
        "selection_overlap",
        "error_profiles",
        "error_examples",
    ]:
        assert (tmp_path / "tables" / f"{name}.csv").is_file()

    for name in ["feature_importance", "selection_overlap"]:
        with Image.open(tmp_path / "figures" / f"{name}.png") as image:
            assert image.size == (1050, 600)

    data["model_score"] = 0.123
    data.to_parquet(scored, index=False)

    with pytest.raises(ValueError, match="does not match"):
        run_interpretation(scored, model_path, tmp_path, n_repeats=3)