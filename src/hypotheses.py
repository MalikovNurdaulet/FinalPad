from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import fisher_exact

from statsmodels.stats.multitest import multipletests

from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportions_ztest,
)

from src.config import (
    DEVELOPMENT_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
)

from src.segments import (
    assign_budget_group,
    validate_development,
)


ALPHA = 0.05

SPECS = {
    "H1": ("Lowest 20%", "Remaining customers"),
    "H2": ("One unique product", "Two or more products"),
    "H3": ("United Kingdom", "Other countries"),
    "H4": ("Weekday", "Weekend"),
}

FAMILY_SIZE = len(SPECS)

FIGURE = "hypotheses_01_risk_differences.png"


def compare_proportions(
    group_1: pd.Series,
    group_2: pd.Series,
) -> tuple[dict, np.ndarray, np.ndarray]:

    for group in (group_1, group_2):

        if len(group) == 0:
            raise ValueError(
                "Both comparison groups must be nonempty"
            )

        if not group.isin([0, 1]).all():
            raise ValueError(
                "Target must contain only 0 and 1"
            )

    n1, n2 = len(group_1), len(group_2)

    x1, x2 = int(group_1.sum()), int(group_2.sum())

    observed = np.array([
        [x1, n1 - x1],
        [x2, n2 - x2],
    ])

    expected = (
        np.outer(
            observed.sum(axis=1),
            observed.sum(axis=0),
        )
        / observed.sum()
    )

    min_expected = float(expected.min())

    # Select statistical test
    if min_expected >= 5:

        statistic, p_raw = proportions_ztest(
            count=[x1, x2],
            nobs=[n1, n2],
            alternative="two-sided",
        )

        test = "two_proportion_z"

        z_statistic = float(statistic)

    else:

        p_raw = fisher_exact(
            observed,
            alternative="two-sided",
        ).pvalue

        test = "fisher_exact"

        z_statistic = np.nan

    # Individual 95% confidence interval
    ci_low, ci_high = confint_proportions_2indep(
        x1,
        n1,
        x2,
        n2,
        method="newcomb",
        compare="diff",
        alpha=ALPHA,
    )

    # Bonferroni-adjusted confidence interval
    family_low, family_high = confint_proportions_2indep(
        x1,
        n1,
        x2,
        n2,
        method="newcomb",
        compare="diff",
        alpha=ALPHA / FAMILY_SIZE,
    )

    p1 = x1 / n1

    p2 = x2 / n2

    result = {
        "n_1": n1,
        "n_2": n2,
        "no_repeat_1": x1,
        "no_repeat_2": x2,
        "risk_1_pct": 100 * p1,
        "risk_2_pct": 100 * p2,
        "diff_pp": 100 * (p1 - p2),
        "ci95_low_pp": 100 * ci_low,
        "ci95_high_pp": 100 * ci_high,
        "bonferroni_ci_low_pp": 100 * family_low,
        "bonferroni_ci_high_pp": 100 * family_high,
        "min_expected_cell": min_expected,
        "test": test,
        "z_statistic": z_statistic,
        "p_raw": float(p_raw),
    }

    return result, observed, expected


def apply_holm(
    results: pd.DataFrame,
) -> pd.DataFrame:

    output = results.copy()

    p_values = output["p_raw"].to_numpy(
        dtype=float
    )

    if (
        len(p_values) != FAMILY_SIZE
        or not np.isfinite(p_values).all()
        or ((p_values < 0) | (p_values > 1)).any()
    ):
        raise ValueError(
            "Invalid p-values or incomplete hypothesis family"
        )

    reject, adjusted, _, _ = multipletests(
        p_values,
        alpha=ALPHA,
        method="holm",
    )

    output["p_holm"] = adjusted

    output["reject_h0"] = reject

    return output


def build_tables(
    development: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    validate_development(development)

    ranked = assign_budget_group(development)

    masks = {
        "H1": ranked["low_budget"],
        "H2": ranked["unique_products"].eq(1),
        "H3": ranked["country"].eq("United Kingdom"),
        "H4": ranked["is_weekend"].eq(0),
    }

    records = []

    contingency = []

    for name, (label_1, label_2) in SPECS.items():

        mask = masks[name]

        group_1 = ranked.loc[
            mask,
            TARGET_COLUMN,
        ]

        group_2 = ranked.loc[
            ~mask,
            TARGET_COLUMN,
        ]

        if (
            len(group_1) + len(group_2)
            != len(ranked)

            or group_1.sum() + group_2.sum()
            != ranked[TARGET_COLUMN].sum()
        ):
            raise ValueError(
                "Hypothesis group counts do not reconcile"
            )

        result, observed, expected = compare_proportions(
            group_1,
            group_2,
        )

        records.append({
            "hypothesis": name,
            "group_1": label_1,
            "group_2": label_2,
            "alternative": "two-sided",
            **result,
        })

        for i, label in enumerate(
            (label_1, label_2)
        ):

            contingency.append({
                "hypothesis": name,
                "group": label,
                "observed_no_repeat": int(
                    observed[i, 0]
                ),
                "observed_repeat": int(
                    observed[i, 1]
                ),
                "expected_no_repeat": float(
                    expected[i, 0]
                ),
                "expected_repeat": float(
                    expected[i, 1]
                ),
            })

    return {
        "hypotheses_results": apply_holm(
            pd.DataFrame(records)
        ),
        "hypotheses_contingency": pd.DataFrame(
            contingency
        ),
    }


def plot_effects(
    results: pd.DataFrame,
    figures_dir: Path,
) -> None:

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    y = np.arange(len(results))

    for i, row in enumerate(
        results.itertuples(index=False)
    ):

        color = (
            "#D97706"
            if row.reject_h0
            else "#64748B"
        )

        ax.errorbar(
            row.diff_pp,
            i,
            xerr=[
                [
                    max(
                        0,
                        row.diff_pp - row.ci95_low_pp,
                    )
                ],
                [
                    max(
                        0,
                        row.ci95_high_pp - row.diff_pp,
                    )
                ],
            ],
            fmt="o",
            color=color,
            markersize=7,
            capsize=5,
            linewidth=2,
        )

    labels = [
        f"{row.hypothesis}: "
        f"{row.group_1} vs {row.group_2}\n"
        f"(n1={row.n_1}, n2={row.n_2})"
        for row in results.itertuples(index=False)
    ]

    ax.set_yticks(y, labels)

    ax.invert_yaxis()

    ax.axvline(
        0,
        linestyle="--",
        color="#334155",
        linewidth=1.2,
    )

    ax.set_xlabel(
        "Difference in 90-day no-repeat rate "
        "(percentage points)"
    )

    ax.set_title(
        "Risk differences with 95% confidence intervals"
    )

    ax.grid(axis="x", alpha=0.25)

    fig.text(
        0.02,
        0.015,
        "Orange: reject H0 after Holm correction; "
        "gray: do not reject. "
        "Intervals are individual 95% Newcombe intervals.",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.055, 1, 1)
    )

    fig.savefig(
        figures_dir / FIGURE,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_hypotheses(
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

    plot_effects(
        tables["hypotheses_results"],
        figures_dir,
    )

    return tables


def main() -> None:

    tables = run_hypotheses()

    print(
        tables["hypotheses_results"][
            [
                "hypothesis",
                "n_1",
                "n_2",
                "diff_pp",
                "ci95_low_pp",
                "ci95_high_pp",
                "min_expected_cell",
                "p_raw",
                "p_holm",
                "reject_h0",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}",
        )
    )

    print(
        "Hypothesis reports saved. "
        "Holdout test was not analyzed."
    )


if __name__ == "__main__":
    main()