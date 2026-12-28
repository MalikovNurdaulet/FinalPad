import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ab_test import MDE
from src.config import (
    ORDERS_DATA_PATH, PROCESSED_DIR,
    REPORTS_DIR, TARGET_COLUMN,
)
from src.metrics import budget_size


NEW_CUSTOMERS = 1000
MARGIN = 0.30
DISCOUNT = 0.10
REDEMPTION = 1.00
CONTACT_COST = 0.10
DISCOUNTS = [0.02, 0.05, DISCOUNT]


def historical_inputs(scored, orders):
    selected = scored.loc[scored["selected_baseline"], [
        "customer_id", "first_order_date",
        "label_end_date", TARGET_COLUMN,
    ]]

    pairs = selected.merge(
        orders[["customer_id", "invoice_id", "order_date", "order_amount"]],
        on="customer_id",
        validate="one_to_many",
    )

    second = (
        pairs.loc[
            pairs["order_date"].gt(pairs["first_order_date"])
            & pairs["order_date"].le(pairs["label_end_date"])
        ]
        .sort_values(["customer_id", "order_date", "invoice_id"])
        .drop_duplicates("customer_id")
    )

    expected = set(
        selected.loc[selected[TARGET_COLUMN].eq(0), "customer_id"]
    )

    if second.empty or set(second["customer_id"]) != expected:
        raise ValueError("Historical repeat orders do not match targets")

    amount = second["order_amount"].to_numpy(dtype=float)

    if not np.isfinite(amount).all() or (amount <= 0).any():
        raise ValueError("Invalid second order amount")

    return {
        "selected_customers": len(selected),
        "repeat_customers": len(second),
        "repeat_rate": len(second) / len(selected),
        "mean_second_order": float(amount.mean()),
        "median_second_order": float(np.median(amount)),
    }


def campaign_economics(
    n, p0, aov, uplift, margin=MARGIN, discount=DISCOUNT,
    redemption=REDEMPTION, contact_cost=CONTACT_COST,
):
    p1 = p0 + uplift

    if (
        not np.isfinite([
            n, p0, aov, uplift, margin,
            discount, redemption, contact_cost,
        ]).all()
        or not (n > 0 and aov > 0 and contact_cost >= 0)
        or not all(
            0 <= x <= 1
            for x in [p0, p1, margin, discount, redemption]
        )
    ):
        raise ValueError("Invalid economic parameters")

    incremental_purchases = n * uplift
    revenue = incremental_purchases * aov
    contribution = revenue * margin

    discount_cost = n * p1 * redemption * aov * discount
    contacts = n * contact_cost

    cost = discount_cost + contacts
    profit = contribution - cost

    return {
        "discount": discount,
        "uplift": uplift,
        "repeat_without_offer": n * p0,
        "repeat_with_offer": n * p1,
        "incremental_purchases": incremental_purchases,
        "incremental_revenue": revenue,
        "incremental_margin": contribution,
        "discount_cost": discount_cost,
        "contact_cost": contacts,
        "campaign_cost": cost,
        "incremental_profit": profit,
        "roi": profit / cost if cost > 0 else None,
    }


def break_even_uplift(
    p0, aov, margin=MARGIN, discount=DISCOUNT,
    redemption=REDEMPTION, contact_cost=CONTACT_COST,
):
    baseline = campaign_economics(
        1, p0, aov, 0, margin,
        discount, redemption, contact_cost,
    )

    if baseline["campaign_cost"] == 0:
        return 0.0

    effective_discount = discount * redemption
    remaining_margin = margin - effective_discount

    if remaining_margin <= 0:
        return None

    uplift = (
        p0 * effective_discount + contact_cost / aov
    ) / remaining_margin

    return uplift if uplift <= 1 - p0 else None


def run_economics(
    scored_path=PROCESSED_DIR / "holdout_scored.parquet",
    orders_path=ORDERS_DATA_PATH,
    reports_dir=REPORTS_DIR,
):
    historical = historical_inputs(
        pd.read_parquet(scored_path),
        pd.read_parquet(orders_path),
    )

    p0 = historical["repeat_rate"]
    aov = historical["mean_second_order"]
    n = budget_size(NEW_CUSTOMERS)

    scenarios = pd.DataFrame([
        campaign_economics(n, p0, aov, uplift, discount=discount)
        for discount in DISCOUNTS
        for uplift in [-0.05, 0, 0.03, MDE, 0.10, 0.20, 0.25, 0.30]
        if 0 <= p0 + uplift <= 1
    ])

    summary = {
        "status": "scenario_not_measured",
        "historical": historical,
        "new_customers": NEW_CUSTOMERS,
        "discount_recipients": n,
        "margin": MARGIN,
        "redemption": REDEMPTION,
        "contact_cost_per_customer": CONTACT_COST,
        "scenario_at_mde": campaign_economics(n, p0, aov, MDE),
        "break_even_by_discount": {
            str(discount): break_even_uplift(p0, aov, discount=discount)
            for discount in DISCOUNTS
        },
    }

    tables = Path(reports_dir) / "tables"
    figures = Path(reports_dir) / "figures"

    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)

    scenarios.to_csv(
        tables / "economic_scenarios.csv", index=False,
    )

    (tables / "economic_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    for discount, group in scenarios.groupby("discount"):
        ax.plot(
            100 * group["uplift"],
            group["incremental_profit"],
            marker="o",
            label=f"Discount {discount:.0%}",
        )

    ax.axhline(0, color="#334155", linewidth=1)

    ax.axvline(
        100 * MDE, color="#94A3B8",
        linestyle="--", label="Planned MDE",
    )

    ax.set(
        xlabel="Repeat purchase uplift (pp)",
        ylabel="Incremental profit (GBP)",
        title="Campaign economics per 1,000 new customers",
    )

    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "economic_scenarios.png", dpi=150)
    plt.close(fig)

    return scenarios, summary


if __name__ == "__main__":
    scenarios, summary = run_economics()

    print(scenarios.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))