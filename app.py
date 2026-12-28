import json
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.ab_test import sample_size
from src.config import REPORTS_DIR
from src.economics import break_even_uplift, campaign_economics
from src.metrics import budget_size


TABLES = REPORTS_DIR / "tables"
FIGURES = REPORTS_DIR / "figures"

LABELS = {
    "random": "Случайный выбор",
    "lowest_amount": "Минимальная сумма",
    "catboost": "CatBoost",
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
}


def read_csv(name):
    return pd.read_csv(TABLES / name)


def read_json(name):
    return json.loads((TABLES / name).read_text(encoding="utf-8"))


def show_image(name):
    st.image(str(FIGURES / name), width=700)


def metric_cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


# 1. Общий обзор
def overview():
    data = read_csv("customer_dataset_summary.csv").set_index("metric")["value"]
    metrics = read_csv("holdout_metrics.csv")
    decision = read_json("holdout_decision.json")

    policy = decision["recommended_policy"]
    row = metrics.loc[metrics["strategy"].eq(policy)].iloc[0]

    st.header("Итоговая рекомендация")

    metric_cards([
        ("Заказов", f"{int(data['observed_orders']):,}"),
        ("Новых клиентов", f"{int(data['eligible_customers']):,}"),
        ("Holdout Test", int(row["customers"])),
        ("Precision@20%", f"{row['precision_at_k']:.2%}"),
    ])

    st.success(f"Рекомендуемая стратегия отбора: {LABELS[policy]}.")

    st.write(
        f"Среди {int(row['selected'])} отобранных клиентов "
        f"{int(row['tp'])} не совершили повторную покупку за 90 дней."
    )

    st.warning(
        "Риск невозврата не равен эффекту скидки. "
        "Реальный A/B-тест ещё не проводился."
    )

    show_image("holdout_precision.png")


# 2. Анализ данных
def analysis_page():
    st.header("Анализ данных и гипотезы")

    prefixes = ("model_", "holdout_", "ab_", "economic_", "error_")

    files = sorted(
        p.name for p in TABLES.glob("*.csv")
        if not p.name.startswith(prefixes)
        and p.name not in {
            "feature_importance.csv", "selection_overlap.csv"
        }
    )

    if "customer_dataset_summary.csv" not in files:
        raise FileNotFoundError("customer_dataset_summary.csv")

    name = st.selectbox(
        "Таблица анализа", files,
        index=files.index("customer_dataset_summary.csv"),
    )

    st.dataframe(
        read_csv(name), hide_index=True, use_container_width=True,
    )

    figures = sorted(
        p.name for p in FIGURES.glob("*.png")
        if not p.name.startswith(prefixes)
        and p.name not in {
            "feature_importance.png", "selection_overlap.png"
        }
    )

    if figures:
        show_image(st.selectbox("График анализа", figures))


# 3. Сравнение моделей
def models_page():
    st.header("Сравнение моделей и гипотеза H5")

    scope = st.radio(
        "Выборка", ["Временная CV", "Holdout Test"],
        index=1, horizontal=True, key="evaluation_scope",
    )

    is_test = scope == "Holdout Test"

    data = read_csv(
        "holdout_metrics.csv" if is_test else "model_cv_summary.csv"
    )[[
        "strategy", "selected", "tp", "fp",
        "precision_at_k", "recall_at_k", "lift_at_k",
    ]].copy()

    data["strategy"] = data["strategy"].map(LABELS)

    for col in ["precision_at_k", "recall_at_k"]:
        data[col] = (100 * data[col]).round(2)

    data.columns = [
        "Стратегия", "Выбрано", "TP", "FP",
        "Precision, %", "Recall, %", "Lift",
    ]

    st.dataframe(data.round(2), hide_index=True, use_container_width=True)

    show_image(
        "holdout_precision.png" if is_test else "model_cv_precision.png"
    )

    if is_test:
        decision = read_json("holdout_decision.json")

        st.write(
            f"ML минус baseline: {100 * decision['delta_precision']:.2f} п.п. "
            f"95% CI [{100 * decision['ci95_low']:.2f}; "
            f"{100 * decision['ci95_high']:.2f}] п.п."
        )

        st.info(
            "Преимущество ML подтверждено."
            if decision["reject_h0"]
            else "Статистически значимое преимущество ML не подтверждено."
        )

        show_image("holdout_delta.png")


# 4. Интерпретация модели
def interpretation():
    st.header("Важность признаков и ошибки")

    show_image("feature_importance.png")

    st.caption(
        "Важность признаков не доказывает причинно-следственную связь."
    )

    show_image("selection_overlap.png")

    st.subheader("Профили ошибок")

    st.dataframe(
        read_csv("error_profiles.csv").round(2),
        hide_index=True, use_container_width=True,
    )

    with st.expander("Примеры ошибок"):
        st.dataframe(
            read_csv("error_examples.csv").round(4),
            hide_index=True, use_container_width=True,
        )


# 5. A/B-тест
def ab_page():
    st.header("План A/B-теста")

    st.info("Эксперимент спроектирован, но не проведён.")

    plan = read_json("ab_plan.json")
    p0 = plan["historical_repeat_rate"]

    mde = st.slider("MDE, п.п.", 3, 10, 5, key="ab_mde") / 100

    power = st.selectbox(
        "Мощность", [0.80, 0.90],
        format_func=lambda x: f"{x:.0%}",
    )

    n = sample_size(p0, mde, power, plan["alpha"])

    metric_cards([
        ("Базовая конверсия", f"{p0:.2%}"),
        ("Участников на группу", f"{n:,}"),
        ("Новых клиентов, минимум", f"{ceil(2 * n / plan['eligible_share']):,}"),
    ])

    st.caption(
        "Группа A — без скидки, B — со скидкой. Наблюдение: 90 дней."
    )

    show_image("ab_sample_size.png")


# 6. Экономический калькулятор
def economics_page():
    st.header("Калькулятор экономики скидки")

    st.info("Сценарные расчёты, а не измеренный эффект скидки.")

    summary = read_json("economic_summary.json")
    p0 = summary["historical"]["repeat_rate"]
    aov = summary["historical"]["mean_second_order"]

    st.caption(
        f"Историческая конверсия: {p0:.2%}. "
        f"Средний второй заказ: £{aov:.2f}."
    )

    left, right = st.columns(2)

    with left:
        customers = st.number_input(
            "Новые клиенты", 10, 100000, 1000, step=100,
        )

        discount = st.slider(
            "Скидка, %", 0, 30, 10, key="discount",
        ) / 100

        margin = st.slider(
            "Маржинальность, %", 5, 60, 30, step=5,
        ) / 100

    with right:
        uplift = st.slider(
            "Рост конверсии, п.п.", -5, 40, 5,
        ) / 100

        redemption = st.slider(
            "Использование скидки, %", 0, 100, 100, step=5,
        ) / 100

        contact = st.number_input(
            "Стоимость контакта, £", 0.0, 10.0, 0.10, step=0.10,
        )

    n = budget_size(customers)

    result = campaign_economics(
        n, p0, aov, uplift, margin, discount, redemption, contact,
    )

    threshold = break_even_uplift(
        p0, aov, margin, discount, redemption, contact,
    )

    roi = result["roi"]

    metric_cards([
        ("Получателей скидки", n),
        ("Доп. покупки", f"{result['incremental_purchases']:.1f}"),
        ("Прибыль", f"{result['incremental_profit']:,.2f} £"),
        ("ROI", f"{roi:.2%}" if roi is not None else "Не определён"),
    ])

    st.write(
        "Точка безубыточности: "
        + (
            f"{100 * threshold:.2f} п.п."
            if threshold is not None else "недостижима"
        )
    )

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)

    grid = np.linspace(-0.05, 0.40, 46)

    profits = [
        campaign_economics(
            n, p0, aov, u, margin, discount, redemption, contact,
        )["incremental_profit"]
        for u in grid
    ]

    ax.plot(100 * grid, profits, color="#2563EB")

    ax.scatter(
        100 * uplift, result["incremental_profit"],
        color="#D97706", zorder=3,
    )

    ax.axhline(0, color="#64748B", linewidth=1)

    ax.set(
        xlabel="Uplift (pp)",
        ylabel="Incremental profit (GBP)",
        title="Campaign profitability",
    )

    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


PAGES = {
    "Обзор": overview,
    "Анализ данных": analysis_page,
    "Модели и гипотезы": models_page,
    "Интерпретация": interpretation,
    "A/B-тест": ab_page,
    "Экономика": economics_page,
}


def main():
    st.set_page_config(
        page_title="FinalPad | Retention", layout="wide",
    )

    st.title("Удержание новых клиентов")
    st.caption("Online Retail II · 90 дней · бюджет 20%")

    page = st.sidebar.radio("Раздел", list(PAGES), key="page")

    try:
        PAGES[page]()
    except FileNotFoundError:
        st.error("Отчёты не найдены. Выполните предыдущие шаги по README.")


if __name__ == "__main__":
    main()