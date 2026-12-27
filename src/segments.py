from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    BUDGET_SHARE,
    DEVELOPMENT_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_START,
)
from src.split import validate_split_input


MIN_GROUP_SIZE = 20

SLICES = {
    "geography": "Country of first order",
    "assortment": "Unique products in first order",
    "day_type": "Day type of first order",
    "cohort": "First-order month",
}

FIGURES = {
    name: f"segment_{i:02d}_{name}.png"
    for i, name in enumerate(SLICES, start=1)
}


def validate_development(
    data: pd.DataFrame,
) -> None:

    validate_split_input(data)

    if not data["label_end_date"].lt(
        pd.Timestamp(TEST_START)
    ).all():
        raise ValueError(
            "Segments accept development customers only"
        )

    products = data["unique_products"].to_numpy(
        dtype=float
    )

    if (
        not np.isfinite(products).all()
        or (products <= 0).any()
        or (products % 1 != 0).any()
    ):
        raise ValueError("Invalid unique_products")

    if not data["is_weekend"].isin([0, 1]).all():
        raise ValueError("Invalid is_weekend")


def assign_budget_group(
    data: pd.DataFrame,
    budget_share: float = BUDGET_SHARE,
) -> pd.DataFrame:

    if not 0 < budget_share < 1:
        raise ValueError("Invalid budget share")

    if (
        data["customer_id"].isna().any()
        or data["customer_id"].duplicated().any()
    ):
        raise ValueError("Invalid customer IDs")

    amount = data["first_order_amount"].to_numpy(
        dtype=float
    )

    if (
        not np.isfinite(amount).all()
        or (amount <= 0).any()
    ):
        raise ValueError("Invalid first_order_amount")

    ranked = data.sort_values(
        ["first_order_amount", "customer_id"],
        kind="stable",
    ).reset_index(drop=True).copy()

    k = int(len(ranked) * budget_share)

    if not 0 < k < len(ranked):
        raise ValueError(
            "Budget must select a nonempty proper subset"
        )

    ranked["low_budget"] = np.arange(len(ranked)) < k

    return ranked


def comparison_row(
    data: pd.DataFrame,
    dimension: str,
    segment: str,
) -> dict:

    low = data.loc[data["low_budget"]]
    rest = data.loc[~data["low_budget"]]

    low_risk = 100 * low[TARGET_COLUMN].mean()
    rest_risk = 100 * rest[TARGET_COLUMN].mean()

    return {
        "dimension": dimension,
        "segment": segment,
        "n_total": len(data),
        "n_low": len(low),
        "n_rest": len(rest),
        "no_repeat_low": int(
            low[TARGET_COLUMN].sum()
        ),
        "no_repeat_rest": int(
            rest[TARGET_COLUMN].sum()
        ),
        "risk_low_pct": low_risk,
        "risk_rest_pct": rest_risk,
        "diff_pp": low_risk - rest_risk,
        "mean_amount_low": low[
            "first_order_amount"
        ].mean(),
        "mean_amount_rest": rest[
            "first_order_amount"
        ].mean(),
        "small_group": (
            min(len(low), len(rest)) < MIN_GROUP_SIZE
        ),
    }


def summarize_direction(
    rows: pd.DataFrame,
    overall_diff: float,
) -> dict:

    valid = rows.loc[
        rows["diff_pp"].notna()
    ].copy()

    n_total = rows["n_total"].sum()

    coverage = (
        valid["n_total"].sum()
        / n_total
    )

    def sign(value):
        return np.sign(
            np.where(
                np.abs(value) < 1e-10,
                0,
                value,
            )
        )

    direction = sign(overall_diff)

    signs = sign(valid["diff_pp"].to_numpy())
    same = (
        int((signs == direction).sum())
        if direction != 0
        else 0
    )

    opposite = (
        int((signs == -direction).sum())
        if direction != 0
        else 0
    )

    ties = int((signs == 0).sum())

    if len(valid) != len(rows):
        status = "incomplete_coverage"

    elif direction == 0:
        status = "overall_tie"

    elif opposite == len(rows):
        status = "simpson_reversal"

    elif same == len(rows):
        status = "same_direction"

    else:
        status = "mixed_or_tied"

    if valid.empty:

        adjusted_low = np.nan
        adjusted_rest = np.nan

    else:

        weights = (
            valid["n_total"]
            / valid["n_total"].sum()
        )

        adjusted_low = (
            weights * valid["risk_low_pct"]
        ).sum()

        adjusted_rest = (
            weights * valid["risk_rest_pct"]
        ).sum()

    return {
        "dimension": rows["dimension"].iloc[0],
        "strata": len(rows),
        "comparable_strata": len(valid),
        "same_direction": same,
        "opposite_direction": opposite,
        "tied_strata": ties,
        "small_strata": int(
            rows["small_group"].sum()
        ),
        "coverage_pct": 100 * coverage,
        "crude_diff_pp": overall_diff,
        "standardized_low_pct": adjusted_low,
        "standardized_rest_pct": adjusted_rest,
        "standardized_diff_pp": (
            adjusted_low - adjusted_rest
        ),
        "status": status,
    }


def build_tables(
    data: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    validate_development(data)

    ranked = assign_budget_group(data)

    ranked["geography"] = (
        ranked["country"]
        .eq("United Kingdom")
        .map({
            True: "UK",
            False: "Other",
        })
    )

    ranked["assortment"] = pd.cut(
        ranked["unique_products"],
        bins=[0, 1, 5, 10, np.inf],
        labels=["1", "2-5", "6-10", "11+"],
    )

    ranked["day_type"] = ranked["is_weekend"].map({
        0: "Weekday",
        1: "Weekend",
    })

    ranked["cohort"] = (
        ranked["first_order_date"]
        .dt.to_period("M")
        .astype(str)
    )

    overall = comparison_row(
        ranked,
        "overall",
        "ALL",
    )

    overall["cutoff_amount"] = ranked.loc[
        ranked["low_budget"],
        "first_order_amount",
    ].max()

    records = []
    summaries = []

    for dimension in SLICES:

        rows = pd.DataFrame([
            comparison_row(
                group,
                dimension,
                str(segment),
            )
            for segment, group in ranked.groupby(
                dimension,
                observed=True,
                sort=True,
            )
        ])

        if (
            rows["n_low"].sum()
            != overall["n_low"]

            or rows["n_rest"].sum()
            != overall["n_rest"]

            or rows["no_repeat_low"].sum()
            != overall["no_repeat_low"]

            or rows["no_repeat_rest"].sum()
            != overall["no_repeat_rest"]
        ):
            raise ValueError(
                "Segment counts do not reconcile"
            )

        records.append(rows)

        summaries.append(
            summarize_direction(
                rows,
                overall["diff_pp"],
            )
        )

    return {
        "segment_overall": pd.DataFrame([overall]),
        "segment_comparisons": pd.concat(
            records,
            ignore_index=True,
        ),
        "segment_summary": pd.DataFrame(summaries),
    }


def plot_segments(
    comparisons: pd.DataFrame,
    figures_dir: Path,
) -> None:

    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans",
    )

    for dimension, title in SLICES.items():

        rows = comparisons.loc[
            comparisons["dimension"].eq(dimension)
        ].reset_index(drop=True)

        fig, ax = plt.subplots(
            figsize=(
                10,
                max(4, 1.05 * len(rows) + 1.7),
            )
        )

        y = np.arange(len(rows))

        left = ax.barh(
            y - 0.19,
            rows["risk_low_pct"].fillna(0),
            height=0.34,
            color="#D97706",
            label="Lowest 20%",
        )

        right = ax.barh(
            y + 0.19,
            rows["risk_rest_pct"].fillna(0),
            height=0.34,
            color="#2563EB",
            label="Remaining customers",
        )

        for bars, column in [
            (left, "risk_low_pct"),
            (right, "risk_rest_pct"),
        ]:

            ax.bar_label(
                bars,
                padding=4,
                labels=[
                    f"{value:.1f}%"
                    if pd.notna(value)
                    else "N/A"
                    for value in rows[column]
                ],
                fontsize=10,
            )

        labels = [
            f"{segment}{'*' if small else ''}\n"
            f"(low n={n_low}, rest n={n_rest})"
            for segment, small, n_low, n_rest in zip(
                rows["segment"],
                rows["small_group"],
                rows["n_low"],
                rows["n_rest"],
            )
        ]

        ax.set_yticks(y, labels)

        ax.invert_yaxis()

        ax.set_xlim(0, 110)

        ax.set_xticks(
            np.arange(0, 101, 20)
        )

        ax.set_xlabel(
            "No repeat within 90 days (%)"
        )

        ax.set_title(
            title,
            loc="left",
            pad=38,
        )

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.005),
            ncol=2,
            frameon=False,
        )

        fig.text(
            0.02,
            0.015,
            f"* At least one comparison group has fewer "
            f"than {MIN_GROUP_SIZE} customers. "
            "Rates are descriptive.",
            fontsize=9,
        )

        fig.tight_layout(
            rect=(0, 0.045, 1, 1)
        )

        fig.savefig(
            figures_dir / FIGURES[dimension],
            dpi=160,
            bbox_inches="tight",
        )

        plt.close(fig)


def run_segments(
    development_path: Path = DEVELOPMENT_DATA_PATH,
    tables_dir: Path = REPORTS_DIR / "tables",
    figures_dir: Path = REPORTS_DIR / "figures",
) -> dict[str, pd.DataFrame]:

    data = pd.read_parquet(development_path)

    tables = build_tables(data)

    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)

    tables_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, table in tables.items():

        table.to_csv(
            tables_dir / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    plot_segments(
        tables["segment_comparisons"],
        figures_dir,
    )

    return tables


def main() -> None:

    tables = run_segments()

    overall = tables["segment_overall"].iloc[0]

    print(
        f"Lowest 20%: {overall['n_low']} customers, "
        f"risk {overall['risk_low_pct']:.2f}%"
    )

    print(
        f"Remaining: {overall['n_rest']} customers, "
        f"risk {overall['risk_rest_pct']:.2f}%"
    )

    print(
        f"Crude difference: "
        f"{overall['diff_pp']:.2f} pp"
    )

    print(
        tables["segment_summary"][
            [
                "dimension",
                "strata",
                "same_direction",
                "small_strata",
                "standardized_diff_pp",
                "status",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print(
        "Segment reports saved. "
        "Holdout test was not analyzed."
    )


if __name__ == "__main__":
    main()