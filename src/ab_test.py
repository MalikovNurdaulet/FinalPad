import json
from math import ceil, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import (
    BUDGET_SHARE, PREDICTION_HORIZON_DAYS,
    RANDOM_STATE, REPORTS_DIR,
)
from src.metrics import top_k_mask


ALPHA = 0.05
POWER = 0.80
MDE = 0.05


def sample_size(p0, mde, power=POWER, alpha=ALPHA):
    p1 = p0 + mde

    if not (0 < p0 < p1 < 1 and 0.5 < power < 1 and 0 < alpha < 1):
        raise ValueError("Invalid A/B parameters")

    p = (p0 + p1) / 2
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)

    return ceil((
        z_alpha * sqrt(2 * p * (1 - p))
        + z_power * sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2 / mde ** 2)


def assign_ab(batch, seed=RANDOM_STATE):
    data = (
        batch[["customer_id", "first_order_amount"]]
        .sort_values("customer_id")
        .reset_index(drop=True)
        .copy()
    )

    amount = data["first_order_amount"].to_numpy(dtype=float)

    if not np.isfinite(amount).all() or (amount <= 0).any():
        raise ValueError("Invalid first order amount")

    eligible = np.flatnonzero(
        top_k_mask(-amount, data["customer_id"])
    )

    if len(eligible) < 2:
        raise ValueError("Batch too small for A/B test")

    rng = np.random.default_rng(seed)

    treatment = rng.choice(
        eligible, len(eligible) // 2, replace=False
    )

    data["group"] = "outside"
    data.loc[eligible, "group"] = "A"
    data.loc[treatment, "group"] = "B"

    return data


def run_ab_design(
    metrics_path=REPORTS_DIR / "tables" / "holdout_metrics.csv",
    reports_dir=REPORTS_DIR,
):
    metrics = pd.read_csv(metrics_path)
    baseline = metrics.loc[metrics["strategy"].eq("lowest_amount")]

    if len(baseline) != 1:
        raise ValueError("Expected one baseline row")

    row = baseline.iloc[0]

    if not 0 < row["fp"] < row["selected"] or row["tp"] + row["fp"] != row["selected"]:
        raise ValueError("Invalid historical baseline counts")

    p0 = float(row["fp"] / row["selected"])
    rows = []

    for mde in [0.03, 0.05, 0.07, 0.10]:
        for power in [0.80, 0.90]:
            n = sample_size(p0, mde, power)

            rows.append({
                "mde": mde,
                "power": power,
                "n_per_group": n,
                "total_randomized": 2 * n,
                "min_new_customers_ideal": ceil(2 * n / BUDGET_SHARE),
            })

    scenarios = pd.DataFrame(rows)
    n = sample_size(p0, MDE)

    plan = {
        "status": "planned_not_run",
        "strategy": "lowest_amount",
        "historical_selected": int(row["selected"]),
        "historical_repeat": int(row["fp"]),
        "historical_repeat_rate": p0,
        "planned_treatment_rate": p0 + MDE,
        "alpha": ALPHA,
        "power": POWER,
        "mde": MDE,
        "n_per_group": n,
        "total_randomized": 2 * n,
        "min_new_customers_ideal": ceil(2 * n / BUDGET_SHARE),
        "eligible_share": BUDGET_SHARE,
        "planned_discount_share": BUDGET_SHARE / 2,
        "followup_days": PREDICTION_HORIZON_DAYS,
        "random_state": RANDOM_STATE,
    }

    tables = Path(reports_dir) / "tables"
    figures = Path(reports_dir) / "figures"

    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)

    scenarios.to_csv(tables / "ab_sample_size.csv", index=False)

    (tables / "ab_plan.json").write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    for power, group in scenarios.groupby("power"):
        ax.plot(
            100 * group["mde"],
            group["n_per_group"],
            marker="o",
            label=f"Power {power:.0%}",
        )

    ax.set(
        xlabel="Minimum detectable effect (pp)",
        ylabel="Customers per group",
        title="A/B test sample size planning",
        xticks=[3, 5, 7, 10],
    )

    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "ab_sample_size.png", dpi=150)
    plt.close(fig)

    return scenarios, plan


if __name__ == "__main__":
    scenarios, plan = run_ab_design()

    print(scenarios.to_string(index=False))
    print(json.dumps(plan, indent=2))