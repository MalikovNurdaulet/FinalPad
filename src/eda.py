from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DEVELOPMENT_DATA_PATH,
    PREDICTION_HORIZON_DAYS,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_START,
)
from src.split import validate_split_input


ORDER_NUMERIC = [
    "first_order_amount",
    "total_quantity",
    "unique_products",
    "line_count",
    "min_unit_price",
    "max_unit_price",
    "avg_unit_price",
]

FIGURES = (
    "eda_01_target.png",
    "eda_02_order_amount.png",
    "eda_03_amount_quintiles.png",
    "eda_04_product_diversity.png",
    "eda_05_monthly_acquisition.png",
    "eda_06_spearman.png",
)

RETURN_COLOR = "#2563EB"
RISK_COLOR = "#D97706"
TEXT_COLOR = "#172B4D"


def validate_eda_data(data: pd.DataFrame) -> None:
    validate_split_input(data)

    if not data["label_end_date"].lt(pd.Timestamp(TEST_START)).all():
        raise ValueError("EDA accepts development customers only")

    if len(data) < 5:
        raise ValueError(
            "At least five development customers are required"
        )

    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Both target classes are required")

    numeric = data[ORDER_NUMERIC].to_numpy(dtype=float)

    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Invalid numeric order features")


def group_rates(data: pd.DataFrame, group: str) -> pd.DataFrame:
    result = (
        data.groupby(group, observed=False)[TARGET_COLUMN]
        .agg(customers="size", no_repeat="sum")
        .reset_index()
    )

    result["returned"] = (
        result["customers"] - result["no_repeat"]
    )

    result["no_repeat_pct"] = (
        100 * result["no_repeat"]
        / result["customers"].replace(0, np.nan)
    )

    return result


def amount_quintiles(data: pd.DataFrame) -> pd.DataFrame:
    ranked = data.sort_values(
        ["first_order_amount", "customer_id"],
        kind="stable",
    ).reset_index(drop=True).copy()

    n = len(ranked)

    edges = np.arange(1, 6) * n // 5

    ranked["quintile"] = (
        np.searchsorted(
            edges,
            np.arange(1, n + 1),
            side="left",
        ) + 1
    )

    rates = group_rates(ranked, "quintile")

    bounds = (
        ranked.groupby("quintile")["first_order_amount"]
        .agg(amount_min="min", amount_max="max")
        .reset_index()
    )

    return rates.merge(
        bounds,
        on="quintile",
        validate="one_to_one",
    )


def build_tables(
    data: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    validate_eda_data(data)

    balance = (
        data[TARGET_COLUMN]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .rename("customers")
        .rename_axis("target")
        .reset_index()
    )

    balance["share_pct"] = (
        100 * balance["customers"] / len(data)
    )

    balance["class"] = balance["target"].map({
        0: "Returned",
        1: "No repeat",
    })

    numeric = (
        data[ORDER_NUMERIC]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99])
        .T
        .rename_axis("feature")
        .reset_index()
    )

    by_target = (
        data.groupby(TARGET_COLUMN)["first_order_amount"]
        .agg(
            customers="size",
            mean="mean",
            median="median",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )

    products = data.assign(
        product_group=pd.cut(
            data["unique_products"],
            bins=[0, 1, 5, 10, np.inf],
            labels=["1", "2-5", "6-10", "11+"],
        )
    )

    product_rates = group_rates(
        products,
        "product_group",
    )

    monthly = (
        data.groupby(
            data["first_order_date"].dt.to_period("M")
        )
        .size()
        .rename("customers")
        .reset_index()
        .rename(columns={"first_order_date": "month"})
    )

    cutoff = (
        pd.Timestamp(TEST_START)
        - pd.Timedelta(days=PREDICTION_HORIZON_DAYS)
    )

    monthly["partial_month"] = (
        (monthly["month"] + 1).dt.start_time > cutoff
    )

    monthly["month"] = monthly["month"].astype(str)

    correlation = data[
        ORDER_NUMERIC + [TARGET_COLUMN]
    ].corr(method="spearman")

    return {
        "eda_target_balance": balance,
        "eda_numeric_summary": numeric,
        "eda_amount_by_target": by_target,
        "eda_amount_quintiles": amount_quintiles(data),
        "eda_product_groups": product_rates,
        "eda_monthly_acquisition": monthly,
        "eda_spearman": correlation,
    }


def build_findings(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    balance = tables["eda_target_balance"].set_index("target")
    by_target = tables["eda_amount_by_target"].set_index("target")
    numeric = tables["eda_numeric_summary"].set_index("feature")
    quintiles = tables["eda_amount_quintiles"].set_index("quintile")
    products = tables["eda_product_groups"].set_index("product_group")
    monthly = tables["eda_monthly_acquisition"]
    corr = tables["eda_spearman"]

    peak = monthly.loc[monthly["customers"].idxmax()]

    q1 = quintiles.loc[1]
    q5 = quintiles.loc[5]

    single = products.loc["1"]
    many = products.loc["11+"]

    product_conclusion = (
        f"При одном уникальном товаре доля невозврата "
        f"{single['no_repeat_pct']:.2f}% "
        f"(n={int(single['customers'])}), при 11 и более — "
        f"{many['no_repeat_pct']:.2f}% "
        f"(n={int(many['customers'])})."
        if single["customers"] and many["customers"]
        else "Одна из крайних групп по числу товаров пуста; "
             "сравнение невозможно."
    )

    conclusions = [
        f"Не вернулись {int(balance.loc[1, 'customers'])} клиентов "
        f"({balance.loc[1, 'share_pct']:.2f}%), вернулись "
        f"{int(balance.loc[0, 'customers'])} "
        f"({balance.loc[0, 'share_pct']:.2f}%).",

        f"Медиана первого заказа у вернувшихся — "
        f"£{by_target.loc[0, 'median']:.2f}, "
        f"у не вернувшихся — £{by_target.loc[1, 'median']:.2f}. "
        f"Среднее по выборке "
        f"£{numeric.loc['first_order_amount', 'mean']:.2f} "
        f"превышает медиану "
        f"£{numeric.loc['first_order_amount', '50%']:.2f}.",

        f"В нижнем квинтиле не вернулись "
        f"{q1['no_repeat_pct']:.2f}% "
        f"(n={int(q1['customers'])}), в верхнем — "
        f"{q5['no_repeat_pct']:.2f}% "
        f"(n={int(q5['customers'])}); разница "
        f"{q1['no_repeat_pct'] - q5['no_repeat_pct']:.2f} п.п.",

        product_conclusion,

        f"Наибольшее число новых клиентов в Development — "
        f"{int(peak['customers'])} в {peak['month']}. "
        "Последний месяц может быть неполным из-за "
        "границы временного разбиения.",

        f"Корреляция Спирмена суммы и количества товаров "
        f"{corr.loc['first_order_amount', 'total_quantity']:.3f}; "
        f"уникальных товаров и строк заказа "
        f"{corr.loc['unique_products', 'line_count']:.3f}. "
        f"Корреляция суммы заказа с target "
        f"{corr.loc['first_order_amount', TARGET_COLUMN]:.3f}.",
    ]

    return pd.DataFrame({
        "figure": FIGURES,
        "conclusion": conclusions,
    })


def save_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_rates(
    table,
    group,
    title,
    overall_pct,
    path,
):
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = [
        f"{g}\n(n={n})"
        for g, n in zip(table[group], table["customers"])
    ]

    bars = ax.bar(
        labels,
        table["no_repeat_pct"].fillna(0),
        color=RISK_COLOR,
    )

    for bar, rate, n in zip(
        bars,
        table["no_repeat_pct"],
        table["customers"],
    ):
        label = f"{rate:.1f}%" if n else "No data"

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            label,
            ha="center",
            zorder=5,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.9,
                pad=1.5,
            ),
        )

    ax.axhline(
        overall_pct,
        color=TEXT_COLOR,
        linestyle="--",
        linewidth=1.4,
        label=f"Overall: {overall_pct:.1f}%",
    )

    ax.set(
        title=title,
        ylabel="No repeat within 90 days (%)",
        ylim=(0, 110),
    )

    ax.legend(loc="upper right")

    save_figure(fig, path)


def create_figures(
    data,
    tables,
    figures_dir: Path,
) -> None:

    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans",
        context="notebook",
    )

    overall = 100 * data[TARGET_COLUMN].mean()

    # 1. Target balance
    balance = tables["eda_target_balance"]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        balance["class"],
        balance["customers"],
        color=[RETURN_COLOR, RISK_COLOR],
    )

    for bar, n, pct in zip(
        bars,
        balance["customers"],
        balance["share_pct"],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + balance["customers"].max() * 0.035,
            f"{n:,} ({pct:.1f}%)",
            ha="center",
        )

    ax.set(
        title="90-day repeat purchase outcome",
        ylabel="Customers",
    )

    ax.set_ylim(
        0,
        balance["customers"].max() * 1.25,
    )

    save_figure(fig, figures_dir / FIGURES[0])

    # 2. First-order amount distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    amounts = data["first_order_amount"]

    low, high = amounts.min(), amounts.max()

    if low == high:
        low, high = low / 2, high * 2

    bins = np.geomspace(low, high, 28)
    bins[0], bins[-1] = low, high

    for target, color, label in [
        (0, RETURN_COLOR, "Returned"),
        (1, RISK_COLOR, "No repeat"),
    ]:
        x = data.loc[
            data[TARGET_COLUMN].eq(target),
            "first_order_amount",
        ]

        ax.hist(
            x,
            bins=bins,
            weights=np.full(len(x), 100 / len(x)),
            histtype="stepfilled",
            alpha=0.24,
            edgecolor=color,
            facecolor=color,
            linewidth=1.5,
            label=f"{label} (n={len(x):,})",
        )

        ax.axvline(
            x.median(),
            color=color,
            linestyle="--",
            label=f"{label} median: £{x.median():,.2f}",
        )

    ax.set_xscale("log")

    ax.set(
        title="First-order amount by outcome",
        xlabel="First-order amount (GBP, log scale)",
        ylabel="Share within outcome class (%)",
    )

    ax.legend(fontsize=9)

    save_figure(fig, figures_dir / FIGURES[1])

    # 3. Amount quintiles
    plot_rates(
        tables["eda_amount_quintiles"],
        "quintile",
        "No repeat by first-order amount quintile (1 = lowest)",
        overall,
        figures_dir / FIGURES[2],
    )

    # 4. Product diversity
    plot_rates(
        tables["eda_product_groups"],
        "product_group",
        "No repeat by number of unique products",
        overall,
        figures_dir / FIGURES[3],
    )

    # 5. Monthly acquisition
    monthly = tables["eda_monthly_acquisition"]

    fig, ax = plt.subplots(figsize=(10, 5))

    labels = [
        m + ("*" if p else "")
        for m, p in zip(
            monthly["month"],
            monthly["partial_month"],
        )
    ]

    colors = [
        "#94A3B8" if p else RETURN_COLOR
        for p in monthly["partial_month"]
    ]

    bars = ax.bar(
        labels,
        monthly["customers"],
        color=colors,
    )

    ax.bar_label(
        bars,
        padding=3,
        fontsize=9,
    )

    ax.set(
        title="New customer acquisition in Development",
        ylabel="Customers",
        xlabel="First-order month (* incomplete month)",
    )

    ax.tick_params(axis="x", rotation=35)

    ax.set_ylim(
        0,
        monthly["customers"].max() * 1.2,
    )

    save_figure(fig, figures_dir / FIGURES[4])

    # 6. Spearman correlation heatmap
    corr = tables["eda_spearman"].copy()

    labels = [
        "Order amount",
        "Quantity",
        "Unique products",
        "Line count",
        "Min price",
        "Max price",
        "Avg price",
        "No repeat",
    ]

    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Spearman rho"},
    )

    ax.set_title(
        "Spearman correlations: first-order features"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
    )

    save_figure(fig, figures_dir / FIGURES[5])


def run_eda(
    development_path: Path = DEVELOPMENT_DATA_PATH,
    tables_dir: Path = REPORTS_DIR / "tables",
    figures_dir: Path = REPORTS_DIR / "figures",
) -> dict[str, pd.DataFrame]:

    development_path = Path(development_path)

    if not development_path.is_file():
        raise FileNotFoundError(
            "Run: uv run python -m src.split"
        )

    data = pd.read_parquet(development_path)

    tables = build_tables(data)

    tables["eda_findings"] = build_findings(tables)

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    for name, table in tables.items():
        table.to_csv(
            tables_dir / f"{name}.csv",
            index=name == "eda_spearman",
            encoding="utf-8-sig",
        )

    create_figures(
        data,
        tables,
        Path(figures_dir),
    )

    return tables


def main():
    tables = run_eda()

    print(
        tables["eda_target_balance"]
        .to_string(index=False)
    )

    for row in tables["eda_findings"].itertuples(index=False):
        print(f"\n{row.figure}\n{row.conclusion}")

    print(
        "\nEDA reports saved. "
        "Holdout test was not analyzed."
    )


if __name__ == "__main__":
    main()