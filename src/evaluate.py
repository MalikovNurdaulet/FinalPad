import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import (
    BUDGET_SHARE, DEVELOPMENT_DATA_PATH, OBSERVATION_END,
    PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COLUMN,
    TEST_DATA_PATH, TEST_START,
)
from src.metrics import budget_metrics, budget_size, top_k_mask
from src.segments import validate_development
from src.split import validate_split_input
from src.train import FEATURES, MODEL_NAMES, MODELS_DIR


N_BOOT = 5000


def validate_holdout(test, development):
    validate_development(development)
    validate_split_input(test)

    if (
        test["first_order_date"].lt(pd.Timestamp(TEST_START)).any()
        or test["label_end_date"].gt(pd.Timestamp(OBSERVATION_END)).any()
        or development["label_end_date"].max() >= test["first_order_date"].min()
        or test["customer_id"].isin(development["customer_id"]).any()
    ):
        raise ValueError("Invalid holdout or temporal leakage")

    if test[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Holdout requires both classes")


def paired_bootstrap(y, model_scores, baseline_scores, ids, n_boot=N_BOOT):
    y = np.asarray(y)
    ids = pd.Index(ids)
    n, k = len(y), budget_size(len(y))

    if n_boot < 1 or len(ids) != n or y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid bootstrap input")

    ranks = []

    for scores in (model_scores, baseline_scores):
        scores = np.asarray(scores, dtype=float)
        top_k_mask(scores, ids)

        rank = np.empty(n, dtype=int)
        rank[np.lexsort((ids.astype(str).to_numpy(), -scores))] = np.arange(n)
        ranks.append(rank)

    rng = np.random.default_rng(RANDOM_STATE)
    values = np.empty((n_boot, 2))

    for b in range(n_boot):
        sample = rng.integers(0, n, size=n)

        for j, rank in enumerate(ranks):
            selected = sample[np.argsort(rank[sample], kind="stable")[:k]]
            values[b, j] = y[selected].mean()

    result = pd.DataFrame(values, columns=["model", "baseline"])
    result["delta"] = result["model"] - result["baseline"]

    return result


def evaluate_holdout(test, model, name, n_boot=N_BOOT):
    data = test.sort_values("customer_id").reset_index(drop=True).copy()

    y = data[TARGET_COLUMN].to_numpy()
    ids = data["customer_id"]
    n, k = len(data), budget_size(len(data))

    model_scores = model.predict_proba(data[FEATURES])[:, 1]
    baseline_scores = -data["first_order_amount"].to_numpy(dtype=float)

    if not np.isfinite(baseline_scores).all() or (baseline_scores >= 0).any():
        raise ValueError("Invalid first_order_amount")

    rng = np.random.default_rng(RANDOM_STATE)
    random_mask = np.zeros(n, dtype=bool)
    random_mask[rng.choice(n, k, replace=False)] = True

    baseline_mask = top_k_mask(baseline_scores, ids)
    model_mask = top_k_mask(model_scores, ids)

    rows = []

    for strategy, mask, scores in [
        ("random", random_mask, None),
        ("lowest_amount", baseline_mask, baseline_scores),
        (name, model_mask, model_scores),
    ]:
        rows.append({
            "strategy": strategy,
            **budget_metrics(y, mask),
            "roc_auc": roc_auc_score(y, scores) if scores is not None else np.nan,
            "average_precision": average_precision_score(y, scores)
            if scores is not None else np.nan,
        })

    metrics = pd.DataFrame(rows)
    boot = paired_bootstrap(y, model_scores, baseline_scores, ids, n_boot)

    for strategy, col in [(name, "model"), ("lowest_amount", "baseline")]:
        mask = metrics["strategy"].eq(strategy)
        metrics.loc[mask, "ci95_low"] = boot[col].quantile(0.025)
        metrics.loc[mask, "ci95_high"] = boot[col].quantile(0.975)

    delta = float(y[model_mask].mean() - y[baseline_mask].mean())
    lower_one_sided = float(boot["delta"].quantile(0.05))

    promote = delta > 0 and lower_one_sided > 0

    decision = {
        "selected_ml": name,
        "recommended_policy": name if promote else "lowest_amount",
        "delta_precision": delta,
        "ci95_low": float(boot["delta"].quantile(0.025)),
        "ci95_high": float(boot["delta"].quantile(0.975)),
        "one_sided_95_lower": lower_one_sided,
        "reject_h0": bool(promote),
        "n_boot": n_boot,
        "overlap_selected": int((baseline_mask & model_mask).sum()),
    }

    data["model_score"] = model_scores
    data["selected_model"] = model_mask
    data["selected_baseline"] = baseline_mask
    data["selected_random"] = random_mask

    return metrics, decision, boot, data


def run_holdout(
    test_path=TEST_DATA_PATH,
    development_path=DEVELOPMENT_DATA_PATH,
    model_path=MODELS_DIR / "selected_model.joblib",
    reports_dir=REPORTS_DIR,
    scored_path=PROCESSED_DIR / "holdout_scored.parquet",
    n_boot=N_BOOT,
):
    tables = Path(reports_dir) / "tables"
    figures = Path(reports_dir) / "figures"

    selection = json.loads(
        (tables / "model_selection.json").read_text(encoding="utf-8")
    )

    if (
        selection["selected_ml"] not in MODEL_NAMES
        or selection["features"] != FEATURES
        or selection["budget_share"] != BUDGET_SHARE
    ):
        raise ValueError("Invalid model selection manifest")

    test = pd.read_parquet(test_path)
    dev = pd.read_parquet(development_path)

    validate_holdout(test, dev)

    model = joblib.load(model_path)

    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError("Model feature or class mismatch")

    metrics, decision, boot, scored = evaluate_holdout(
        test, model, selection["selected_ml"], n_boot
    )

    figures.mkdir(parents=True, exist_ok=True)

    scored_path = Path(scored_path)
    scored_path.parent.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(tables / "holdout_metrics.csv", index=False)

    (tables / "holdout_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    scored.to_parquet(scored_path, index=False)

    # График 1. Сравнение стратегий
    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(
        metrics["strategy"],
        100 * metrics["precision_at_k"],
        color=["#94A3B8", "#D97706", "#2563EB"],
        width=0.55,
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(
        ylim=(0, 100),
        ylabel="Precision@20% (%)",
        title="Final holdout comparison",
    )

    fig.tight_layout()
    fig.savefig(figures / "holdout_precision.png", dpi=150)
    plt.close(fig)

    # График 2. Bootstrap-разница
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        100 * boot["delta"], bins=25,
        color="#94A3B8", edgecolor="white",
    )

    ax.axvline(0, color="#334155", linestyle="--", label="No difference")

    ax.axvline(
        100 * decision["delta_precision"],
        color="#2563EB", label="Observed difference",
    )

    ax.axvspan(
        100 * decision["ci95_low"],
        100 * decision["ci95_high"],
        color="#D97706", alpha=0.15,
        label="95% bootstrap interval",
    )

    ax.set(
        xlabel="Model minus baseline (percentage points)",
        ylabel="Resamples",
        title="Paired bootstrap: precision difference",
    )

    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "holdout_delta.png", dpi=150)
    plt.close(fig)

    return metrics, decision


if __name__ == "__main__":
    metrics, decision = run_holdout()

    print(metrics.round(4).to_string(index=False))
    print(json.dumps(decision, indent=2))