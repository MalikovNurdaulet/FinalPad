from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from src.config import (
    DEVELOPMENT_DATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.metrics import budget_size, budget_metrics, top_k_mask
from src.segments import validate_development


def build_baselines(data):
    validate_development(data)

    data = data.sort_values("customer_id").reset_index(drop=True)

    y = data[TARGET_COLUMN].to_numpy()
    amount = data["first_order_amount"].to_numpy(dtype=float)

    n = len(data)
    k = budget_size(n)

    if not np.isfinite(amount).all() or (amount <= 0).any():
        raise ValueError("Invalid first_order_amount")

    # Strategy 1: random selection
    rng = np.random.default_rng(RANDOM_STATE)

    random_mask = np.zeros(n, dtype=bool)
    random_mask[rng.choice(n, k, replace=False)] = True

    # Strategy 2: lowest first-order amount
    amount_mask = top_k_mask(
        -amount,
        data["customer_id"],
    )

    metrics = pd.DataFrame([
        {"strategy": "random", **budget_metrics(y, random_mask)},
        {"strategy": "lowest_amount", **budget_metrics(y, amount_mask)},
    ])

    positives = int(y.sum())

    low, high = hypergeom.ppf(
        [0.025, 0.975],
        n,
        positives,
        k,
    )

    reference = pd.DataFrame([{
        "customers": n,
        "selected": k,
        "expected_tp": k * positives / n,
        "expected_precision": positives / n,
        "expected_recall": k / n,
        "expected_lift": 1.0,
        "random_tp_95_low": int(low),
        "random_tp_95_high": int(high),
    }])

    return metrics, reference


def run_baselines(
    development_path=DEVELOPMENT_DATA_PATH,
    reports_dir=REPORTS_DIR,
):
    data = pd.read_parquet(development_path)

    metrics, reference = build_baselines(data)

    tables_dir = Path(reports_dir) / "tables"
    figures_dir = Path(reports_dir) / "figures"

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(
        tables_dir / "baseline_metrics.csv",
        index=False,
    )

    reference.to_csv(
        tables_dir / "baseline_random_reference.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(
        [f"Random (seed={RANDOM_STATE})", "Lowest amount"],
        100 * metrics["precision_at_k"],
        color=["#94A3B8", "#2563EB"],
        width=0.55,
    )

    expected = 100 * reference["expected_precision"].iloc[0]

    ax.axhline(
        expected,
        color="#D97706",
        linestyle="--",
        label=f"Expected random: {expected:.2f}%",
    )

    for bar in bars:
        value = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 3,
            f"{value:.2f}%",
            ha="center",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 1,
            },
        )

    ax.set(
        title="Baseline precision at 20% budget",
        ylabel="Precision (%)",
        ylim=(0, 100),
    )

    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(figures_dir / "baseline_precision.png", dpi=150)
    plt.close(fig)

    return metrics, reference


if __name__ == "__main__":
    metrics, reference = run_baselines()

    print(metrics[
        [
            "strategy",
            "selected",
            "tp",
            "fp",
            "precision_at_k",
            "recall_at_k",
            "lift_at_k",
        ]
    ].round(4).to_string(index=False))

    print(reference.round(4).to_string(index=False))

    print("Holdout test was not analyzed.")