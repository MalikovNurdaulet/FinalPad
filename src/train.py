import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.baseline import build_baselines
from src.config import (
    BUDGET_SHARE,
    CV_VALIDATION_WINDOWS,
    DEVELOPMENT_DATA_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.metrics import budget_metrics, top_k_mask
from src.segments import validate_development


FEATURES = list(FEATURE_COLUMNS)

CATEGORICAL = [
    "country", "order_hour", "day_of_week",
    "month", "is_weekend",
]

NUMERIC = [
    col for col in FEATURES
    if col not in CATEGORICAL
]

MODEL_NAMES = ("logistic", "random_forest", "catboost")

MODELS_DIR = PROJECT_ROOT / "models"


def make_model(name):
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one",
            ),
            StandardScaler(),
        ), NUMERIC),

        ("categorical", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ), CATEGORICAL),
    ])

    models = {
        "logistic": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "catboost": CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=5,
            random_seed=RANDOM_STATE,
            verbose=False,
            thread_count=1,
            allow_writing_files=False,
        ),
    }

    return Pipeline([
        ("preprocess", preprocessing),
        ("model", models[name]),
    ])


def temporal_folds(data):
    validate_development(data)

    numeric = data[NUMERIC].to_numpy(dtype=float)

    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Invalid numeric order features")

    previous_end = None

    for fold, (start, end) in enumerate(
        CV_VALIDATION_WINDOWS, start=1
    ):
        start, end = pd.Timestamp(start), pd.Timestamp(end)

        if start >= end or (
            previous_end is not None and start < previous_end
        ):
            raise ValueError("Invalid or overlapping validation windows")

        train = data.loc[
            data["label_end_date"].lt(start)
        ]

        valid = data.loc[
            data["first_order_date"].ge(start)
            & data["first_order_date"].lt(end)
        ]

        if (
            train[TARGET_COLUMN].nunique() != 2
            or valid[TARGET_COLUMN].nunique() != 2
        ):
            raise ValueError(f"Fold {fold} requires both classes")

        if (
            train["label_end_date"].max()
            >= valid["first_order_date"].min()
        ):
            raise ValueError("Temporal leakage")

        yield fold, train, valid

        previous_end = end


def evaluate_cv(data):
    records = []

    for fold, train, valid in temporal_folds(data):

        context = {
            "fold": fold,
            "n_train": len(train),
            "train_label_end": train["label_end_date"].max(),
            "validation_start": valid["first_order_date"].min(),
            "validation_end": valid["first_order_date"].max(),
        }

        baseline, _ = build_baselines(valid)

        records.extend(
            {**context, **row}
            for row in baseline.to_dict("records")
        )

        for name in MODEL_NAMES:

            model = make_model(name)

            model.fit(
                train[FEATURES],
                train[TARGET_COLUMN],
            )

            scores = model.predict_proba(
                valid[FEATURES]
            )[:, 1]

            selected = top_k_mask(
                scores,
                valid["customer_id"],
            )

            records.append({
                **context,
                "strategy": name,
                **budget_metrics(
                    valid[TARGET_COLUMN],
                    selected,
                ),
            })

    return pd.DataFrame(records)


def summarize_cv(folds):
    rows = []

    for name, group in folds.groupby("strategy", sort=False):

        n = int(group["customers"].sum())
        k = int(group["selected"].sum())
        tp = int(group["tp"].sum())
        positives = int((group["tp"] + group["fn"]).sum())

        precision = tp / k

        rows.append({
            "strategy": name,
            "folds": len(group),
            "customers": n,
            "selected": k,
            "tp": tp,
            "fp": k - tp,
            "precision_at_k": precision,
            "recall_at_k": tp / positives,
            "lift_at_k": precision / (positives / n),
            "precision_mean": group["precision_at_k"].mean(),
            "precision_std": group["precision_at_k"].std(),
        })

    return pd.DataFrame(rows).sort_values(
        "precision_at_k",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)


def select_model(summary):
    candidates = summary.loc[
        summary["strategy"].isin(MODEL_NAMES)
    ]

    best = candidates.loc[
        candidates["precision_at_k"].idxmax()
    ]

    baseline = summary.loc[
        summary["strategy"].eq("lowest_amount")
    ].iloc[0]

    return {
        "selected_ml": str(best["strategy"]),
        "recommended_policy": (
            str(best["strategy"])
            if best["precision_at_k"] > baseline["precision_at_k"]
            else "lowest_amount"
        ),
        "selection_metric": "pooled_cv_precision_at_k",
        "cv_precision_at_k": float(best["precision_at_k"]),
        "baseline_cv_precision_at_k": float(
            baseline["precision_at_k"]
        ),
        "features": FEATURES,
        "budget_share": BUDGET_SHARE,
        "random_state": RANDOM_STATE,
        "cv_windows": CV_VALIDATION_WINDOWS,
    }


def run_training(
    data_path=DEVELOPMENT_DATA_PATH,
    reports_dir=REPORTS_DIR,
    models_dir=MODELS_DIR,
):
    data = pd.read_parquet(data_path)

    folds = evaluate_cv(data)
    summary = summarize_cv(folds)
    selection = select_model(summary)

    tables = Path(reports_dir) / "tables"
    figures = Path(reports_dir) / "figures"
    models = Path(models_dir)

    for directory in (tables, figures, models):
        directory.mkdir(parents=True, exist_ok=True)

    folds.to_csv(tables / "model_cv_folds.csv", index=False)
    summary.to_csv(tables / "model_cv_summary.csv", index=False)

    (tables / "model_selection.json").write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )

    # Refit the selected ML model on all Development
    model = make_model(selection["selected_ml"])
    model.fit(data[FEATURES], data[TARGET_COLUMN])

    joblib.dump(
        model,
        models / "selected_model.joblib",
        compress=3,
    )

    chart = summary.sort_values("precision_at_k")

    colors = [
        "#D97706" if s == "lowest_amount"
        else "#2563EB" if s == selection["selected_ml"]
        else "#94A3B8"
        for s in chart["strategy"]
    ]

    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.barh(
        chart["strategy"],
        100 * chart["precision_at_k"],
        color=colors,
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=3)

    ax.set(
        xlim=(0, 110),
        xlabel="Precision@20% (%)",
        title="Temporal CV comparison",
    )

    fig.tight_layout()
    fig.savefig(figures / "model_cv_precision.png", dpi=150)
    plt.close(fig)

    return summary, selection


if __name__ == "__main__":
    summary, selection = run_training()

    print(summary.round(4).to_string(index=False))
    print(json.dumps(selection, indent=2))
    print("Holdout test was not analyzed.")