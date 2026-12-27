from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    DEVELOPMENT_DATA_PATH,
    ORDERS_DATA_PATH,
    PREDICTION_HORIZON_DAYS,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_START,
)
from src.split import validate_split_input


WINDOWS = (30, 60, 90)

ORDER_COLUMNS = [
    "customer_id",
    "invoice_id",
    "order_date",
]

FIGURES = (
    "cohort_01_windows.png",
    "cohort_02_cumulative.png",
)


def validate_development(
    development: pd.DataFrame,
) -> None:

    validate_split_input(development)

    if PREDICTION_HORIZON_DAYS != WINDOWS[-1]:
        raise ValueError(
            "Cohort horizon must match target horizon"
        )

    if not development["label_end_date"].lt(
        pd.Timestamp(TEST_START)
    ).all():
        raise ValueError(
            "Cohorts accept development customers only"
        )


def build_customer_activity(
    development: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:

    validate_development(development)

    missing = set(ORDER_COLUMNS) - set(orders.columns)

    if missing:
        raise ValueError(
            f"Missing order columns: {sorted(missing)}"
        )

    base = development[
        [
            "customer_id",
            "first_order_invoice_id",
            "first_order_date",
            "label_end_date",
            TARGET_COLUMN,
        ]
    ].copy()

    # Select only Development customers
    events = orders.loc[
        orders["customer_id"].isin(base["customer_id"]),
        ORDER_COLUMNS,
    ].copy()

    if events.isna().any().any():
        raise ValueError("Missing order values")

    if not pd.api.types.is_datetime64_any_dtype(
        events["order_date"]
    ):
        raise ValueError("order_date must be datetime")

    events = events.loc[
        events["order_date"].lt(pd.Timestamp(TEST_START))
    ].copy()

    if events["invoice_id"].duplicated().any():
        raise ValueError("Duplicate invoice IDs")

    events = events.merge(
        base[
            [
                "customer_id",
                "first_order_invoice_id",
                "first_order_date",
                "label_end_date",
            ]
        ],
        on="customer_id",
        how="inner",
        validate="many_to_one",
    )

    # Verify first-order metadata
    first = events.loc[
        events["invoice_id"].eq(
            events["first_order_invoice_id"]
        )
        & events["order_date"].eq(
            events["first_order_date"]
        )
    ]

    if (
        len(first) != len(base)
        or first["customer_id"].nunique() != len(base)
    ):
        raise ValueError(
            "First-order metadata does not match orders"
        )

    if events["order_date"].lt(
        events["first_order_date"]
    ).any():
        raise ValueError(
            "Orders earlier than first observed purchase"
        )

    # Only repeat purchases within 90 days
    repeats = events.loc[
        events["order_date"].gt(
            events["first_order_date"]
        )
        & events["order_date"].le(
            events["label_end_date"]
        )
    ].copy()

    activity = base[["customer_id"]].copy()

    activity["cohort"] = (
        base["first_order_date"]
        .dt.to_period("M")
        .astype(str)
    )

    previous = 0

    for day in WINDOWS:

        window_ids = repeats.loc[
            repeats["order_date"].gt(
                repeats["first_order_date"]
                + pd.Timedelta(days=previous)
            )
            & repeats["order_date"].le(
                repeats["first_order_date"]
                + pd.Timedelta(days=day)
            ),
            "customer_id",
        ]

        cumulative_ids = repeats.loc[
            repeats["order_date"].le(
                repeats["first_order_date"]
                + pd.Timedelta(days=day)
            ),
            "customer_id",
        ]

        activity[f"window_{day}"] = (
            activity["customer_id"]
            .isin(window_ids)
            .astype(int)
        )

        activity[f"repeat_{day}"] = (
            activity["customer_id"]
            .isin(cumulative_ids)
            .astype(int)
        )

        previous = day

    # Independent target validation
    if not (1 - activity["repeat_90"]).eq(
        base[TARGET_COLUMN]
    ).all():
        raise ValueError(
            "90-day cohort activity does not match target"
        )

    return activity


def summarize_cohorts(
    activity: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    flags = [
        f"{prefix}_{day}"
        for prefix in ("window", "repeat")
        for day in WINDOWS
    ]

    grouped = activity.groupby("cohort", sort=True)

    matrix = (
        grouped[flags]
        .sum()
        .rename(columns=lambda col: f"{col}_n")
    )

    matrix.insert(
        0,
        "customers",
        grouped.size(),
    )

    matrix = matrix.reset_index()

    cutoff = (
        pd.Timestamp(TEST_START)
        - pd.Timedelta(days=PREDICTION_HORIZON_DAYS)
    )

    matrix["partial_month"] = (
        (
            pd.PeriodIndex(
                matrix["cohort"],
                freq="M",
            ) + 1
        ).start_time > cutoff
    )

    overall = pd.DataFrame({
        "cohort": ["ALL"],
        "customers": [len(activity)],
        "partial_month": [False],
        **{
            f"{flag}_n": [int(activity[flag].sum())]
            for flag in flags
        },
    })

    for table in (matrix, overall):

        for flag in flags:

            table[f"{flag}_pct"] = (
                100
                * table[f"{flag}_n"]
                / table["customers"]
            )

    columns = [
        "cohort",
        "customers",
        "partial_month",
    ] + [
        f"{flag}_{suffix}"
        for flag in flags
        for suffix in ("n", "pct")
    ]

    return {
        "cohort_retention": matrix[columns],
        "cohort_overall": overall[columns],
    }


def plot_heatmaps(
    matrix: pd.DataFrame,
    figures_dir: Path,
) -> None:

    sns.set_theme(
        style="white",
        font="DejaVu Sans",
    )

    row_labels = [
        f"{month}{'*' if partial else ''} (n={n})"
        for month, n, partial in zip(
            matrix["cohort"],
            matrix["customers"],
            matrix["partial_month"],
        )
    ]

    specs = [
        (
            "window",
            ["Days 1–30", "Days 31–60", "Days 61–90"],
            "Repeat purchase activity within each 30-day window",
            FIGURES[0],
        ),
        (
            "repeat",
            ["By day 30", "By day 60", "By day 90"],
            "Cumulative repeat purchase by observation horizon",
            FIGURES[1],
        ),
    ]

    for prefix, labels, title, filename in specs:

        rates = matrix[
            [
                f"{prefix}_{day}_pct"
                for day in WINDOWS
            ]
        ].copy()

        counts = matrix[
            [
                f"{prefix}_{day}_n"
                for day in WINDOWS
            ]
        ].copy()

        annotations = [
            [
                f"{rate:.1f}%\n({int(n)})"
                for rate, n in zip(
                    rates_row,
                    counts_row,
                )
            ]
            for rates_row, counts_row in zip(
                rates.to_numpy(),
                counts.to_numpy(),
            )
        ]

        rates.columns = labels
        rates.index = row_labels

        fig, ax = plt.subplots(
            figsize=(9.5, 7.5)
        )

        sns.heatmap(
            rates,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            linewidths=0.6,
            linecolor="white",
            cbar_kws={"label": "Customers (%)"},
            ax=ax,
        )

        ax.set_title(title, pad=15)

        ax.set_ylabel("First-order month")

        ax.set_xlabel("Days since first purchase")

        ax.tick_params(axis="y", rotation=0)

        fig.text(
            0.02,
            0.015,
            "* Incomplete acquisition month; "
            "all customers have 90-day follow-up. "
            "Cells show percentage and customer count.",
            fontsize=9,
        )

        fig.tight_layout(
            rect=(0, 0.045, 1, 1)
        )

        fig.savefig(
            figures_dir / filename,
            dpi=160,
            bbox_inches="tight",
        )

        plt.close(fig)


def run_cohorts(
    development_path: Path = DEVELOPMENT_DATA_PATH,
    orders_path: Path = ORDERS_DATA_PATH,
    tables_dir: Path = REPORTS_DIR / "tables",
    figures_dir: Path = REPORTS_DIR / "figures",
) -> dict[str, pd.DataFrame]:

    development = pd.read_parquet(
        development_path
    )

    validate_development(development)

    # Parquet pushdown: read required customers,
    # columns and dates only
    orders = pd.read_parquet(
        orders_path,
        columns=ORDER_COLUMNS,
        filters=[
            (
                "customer_id",
                "in",
                development["customer_id"].tolist(),
            ),
            (
                "order_date",
                "<",
                pd.Timestamp(TEST_START),
            ),
        ],
    )

    activity = build_customer_activity(
        development,
        orders,
    )

    tables = summarize_cohorts(activity)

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

    plot_heatmaps(tables["cohort_retention"],figures_dir,)

    return tables


def main() -> None:
    tables = run_cohorts()
    overall = tables["cohort_overall"].iloc[0]
    print(f"Development customers: "f"{int(overall['customers'])}")

    for day in WINDOWS:
        print(
            f"Day {day}: "
            f"window {int(overall[f'window_{day}_n'])} "
            f"({overall[f'window_{day}_pct']:.2f}%), "
            f"cumulative {int(overall[f'repeat_{day}_n'])} "
            f"({overall[f'repeat_{day}_pct']:.2f}%)"
        )

    print("90-day cohort activity matches target.")

    print("Cohort tables and figures saved. ""Holdout test was not analyzed.")

if __name__ == "__main__":
    main()