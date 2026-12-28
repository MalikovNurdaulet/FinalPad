from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COLUMN
from src.metrics import top_k_mask
from src.train import FEATURES, MODELS_DIR


def precision_at_20(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    return np.asarray(y)[top_k_mask(scores, X.index)].mean()


def validate_scored(data, model):
    if list(model.classes_) != [0, 1] or set(data[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("Invalid target or model classes")

    scores = model.predict_proba(data[FEATURES])[:, 1]

    if not np.allclose(scores, data["model_score"]):
        raise ValueError("Scored data does not match saved model")

    for col, ranking in [
        ("selected_model", data["model_score"]),
        ("selected_baseline", -data["first_order_amount"]),
    ]:
        expected = top_k_mask(ranking, data["customer_id"])

        if not np.array_equal(data[col], expected):
            raise ValueError("Invalid selection mask")


def feature_importance(model, data, n_repeats=30):
    X = data.set_index("customer_id")[FEATURES]
    y = data[TARGET_COLUMN].to_numpy()

    result = permutation_importance(
        model, X, y,
        scoring={"precision": precision_at_20, "auc": "roc_auc"},
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )

    return pd.DataFrame({
        "feature": FEATURES,
        "precision_drop": result["precision"].importances_mean,
        "precision_std": result["precision"].importances_std,
        "auc_drop": result["auc"].importances_mean,
        "auc_std": result["auc"].importances_std,
    }).sort_values("precision_drop", ascending=False, ignore_index=True)


def error_analysis(data):
    data = data.copy()

    m = data["selected_model"].astype(bool)
    b = data["selected_baseline"].astype(bool)
    y = data[TARGET_COLUMN].eq(1)

    data["group"] = np.select(
        [m & b, m, b],
        ["both", "model_only", "baseline_only"],
        default="neither",
    )

    overlap = (
        data.groupby("group")[TARGET_COLUMN]
        .agg(customers="size", nonreturn="sum")
        .reindex(
            ["both", "model_only", "baseline_only", "neither"],
            fill_value=0,
        )
    )

    overlap["returned"] = overlap["customers"] - overlap["nonreturn"]
    overlap["nonreturn_rate"] = (
        overlap["nonreturn"] / overlap["customers"].replace(0, np.nan)
    )

    data["outcome"] = np.select(
        [m & y, m, y], ["TP", "FP", "FN"], default="TN"
    )

    profiles = data.groupby("outcome").agg(
        customers=(TARGET_COLUMN, "size"),
        median_amount=("first_order_amount", "median"),
        median_products=("unique_products", "median"),
        median_score=("model_score", "median"),
    ).reindex(["TP", "FP", "FN", "TN"])

    profiles["customers"] = profiles["customers"].fillna(0).astype(int)

    examples = pd.concat([
        data.loc[data["outcome"].eq("FP")].nlargest(3, "model_score"),
        data.loc[data["outcome"].eq("FN")].nsmallest(3, "model_score"),
    ])[[
        "outcome", "first_order_amount", "unique_products",
        "country", "model_score", "selected_baseline",
    ]]

    return overlap.reset_index(), profiles.reset_index(), examples


def run_interpretation(
    scored_path=PROCESSED_DIR / "holdout_scored.parquet",
    model_path=MODELS_DIR / "selected_model.joblib",
    reports_dir=REPORTS_DIR,
    n_repeats=30,
):
    data = pd.read_parquet(scored_path)
    model = joblib.load(model_path)

    validate_scored(data, model)

    importance = feature_importance(model, data, n_repeats)
    overlap, profiles, examples = error_analysis(data)

    tables = Path(reports_dir) / "tables"
    figures = Path(reports_dir) / "figures"

    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)

    for name, table in [
        ("feature_importance", importance),
        ("selection_overlap", overlap),
        ("error_profiles", profiles),
        ("error_examples", examples),
    ]:
        table.to_csv(tables / f"{name}.csv", index=False)

    # График 1. Важность признаков
    fig, ax = plt.subplots(figsize=(7, 4))

    values = 100 * importance["precision_drop"]

    ax.barh(
        importance["feature"], values,
        color=np.where(values >= 0, "#2563EB", "#94A3B8"),
    )

    ax.invert_yaxis()
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set(
        xlabel="Mean Precision@20% drop (pp)",
        title="Permutation importance",
    )
    ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(figures / "feature_importance.png", dpi=150)
    plt.close(fig)

    # График 2. Сравнение групп клиентов
    fig, ax = plt.subplots(figsize=(7, 4))

    labels = ["Both", "Model only", "Baseline only", "Neither"]

    labels = [
        f"{name}\n(n={n})"
        for name, n in zip(labels, overlap["customers"])
    ]

    bars = ax.bar(
        labels, 100 * overlap["nonreturn_rate"],
        color=["#2563EB", "#60A5FA", "#D97706", "#94A3B8"],
        width=0.6,
    )

    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set(
        ylim=(0, 100),
        ylabel="Non-return rate (%)",
        title="Overlap of targeting strategies",
    )

    fig.tight_layout()
    fig.savefig(figures / "selection_overlap.png", dpi=150)
    plt.close(fig)

    return importance, overlap, profiles, examples


if __name__ == "__main__":
    for table in run_interpretation():
        print(table.round(4).to_string(index=False), end="\n\n")