import json
from html import escape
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



MAGENTA = "#a31551"
BURGUNDY = "#4a0221"
CORAL = "#fc9385"
MUTED = "#9f929b"

STYLE = """
<style>
[data-testid="stAppViewContainer"] {
    background: #f7f5f6;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1440px;
    padding: 2.2rem 2.7rem 3rem;
}
[data-testid="stHeader"] {
    background: #f7f5f6;
}
[data-testid="stSidebar"] {
    background: #fff;
    border-right: 1px solid #eadfe4;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.1rem;
}
.brand {
    border-bottom: 1px solid #eadfe4;
    padding: .4rem 0 1rem;
    margin-bottom: .5rem;
}
.brand b {
    font-size: 1.8rem;
    color: #a31551;
    letter-spacing: -1px;
}
.brand small {
    display: block;
    color: #766370;
    font-size: .82rem;
    margin-top: .15rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: .65rem .8rem;
    border-radius: 12px;
    transition: background .15s;
    width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #f7f5f6;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #f8eaf0;
    color: #a31551;
    font-weight: 700;
}
.hero {
    padding: 1.9rem 2rem;
    border-radius: 24px;
    background: linear-gradient(115deg, #4a0221 0%, #861044 64%, #a31551 100%);
    box-shadow: 0 18px 38px -25px #4a022177;
    color: #fff;
    margin-bottom: .7rem;
}
.hero .label {
    color: #fc9385;
    font-size: .77rem;
    text-transform: uppercase;
    font-weight: 700;
    letter-spacing: .12em;
}
.hero h1 {
    color: white !important;
    font-size: clamp(1.65rem, 3.1vw, 2.65rem);
    line-height: 1.15;
    padding: .5rem 0;
    font-weight: 750;
    letter-spacing: -.045em;
}
.hero p {
    color: #fae8f0;
    font-size: .98rem;
    margin: .15rem 0 0;
    line-height: 1.5;
}
.hero strong {
    color: #fc9385;
}
[data-testid="stMetric"] {
    background: #fff;
    border: 1px solid #eadfe4;
    border-top: 3px solid #a31551;
    border-radius: 18px;
    padding: 1.15rem 1rem;
    box-shadow: 0 12px 24px -20px #4a022144;
    min-height: 112px;
}
[data-testid="stMetricLabel"] p {
    color: #756570;
    font-size: .82rem;
}
[data-testid="stMetricValue"] {
    color: #a31551;
    font-size: clamp(1.15rem, 2.45vw, 2rem);
    font-weight: 750;
    letter-spacing: -.045em;
}
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
    color: #4a0221;
    letter-spacing: -.035em;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: #eadfe4;
    border-radius: 18px;
}
[data-testid="stDataFrame"],
[data-testid="stImage"] img {
    border: 1px solid #eadfe4;
    border-radius: 14px;
}
[data-testid="stImage"] {
    max-width: 700px;
}
[data-testid="stImage"] img {
    max-width: 100%;
    height: auto;
}
[data-testid="stAlert"] {
    border-radius: 12px;
}
[data-testid="stExpander"] details {
    border-color: #eadfe4;
    border-radius: 14px;
}
.recommendation {
    border: 1px solid #eadfe4;
    border-left: 4px solid #a31551;
    background: white;
    padding: 1.3rem 1.4rem;
    border-radius: 18px;
    color: #28212a;
}
.recommendation h3 {
    color: #a31551;
    font-size: 1.25rem;
    padding: .35rem 0 .6rem;
}
.recommendation .label {
    color: #756570;
    text-transform: uppercase;
    font-weight: 700;
    font-size: .73rem;
    letter-spacing: .08em;
}
.recommendation p {
    line-height: 1.6;
    margin: 0;
}
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] {padding: 1rem 1rem 2rem;}
    .hero {padding: 1.3rem;border-radius: 18px;}
    [data-testid="stMetricValue"] {font-size: 1.5rem;}
}
</style>
"""


def apply_style():
    st.markdown(STYLE, unsafe_allow_html=True)


def chart(title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", color=BURGUNDY, fontweight="bold", pad=15)
    ax.tick_params(colors="#756570", labelsize=9)
    ax.xaxis.label.set_color("#756570")
    ax.yaxis.label.set_color("#756570")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#eadfe4")
    ax.set_axisbelow(True)
    return fig, ax


def show_chart(fig):
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def precision_chart(data, title):
    data = data.sort_values("precision_at_k")
    colors = [
        MAGENTA if name == "lowest_amount" else
        CORAL if name == "catboost" else MUTED
        for name in data["strategy"]
    ]
    fig, ax = chart(title, "Precision@20%, %")
    bars = ax.barh(
        data["strategy"].map(LABELS),
        100 * data["precision_at_k"],
        color=colors, height=.48,
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=5, color=BURGUNDY, fontsize=10)
    ax.set_xlim(0, 112)
    ax.grid(axis="x", color="#eee9ec", linewidth=.7)
    show_chart(fig)


def read_csv(name):
    return pd.read_csv(TABLES / name)


def read_json(name):
    return json.loads((TABLES / name).read_text(encoding="utf-8"))


def show_image(name):
    st.image(str(FIGURES / name), width=700)


def metric_cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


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

    left, right = st.columns([1.65, 1], gap="large")

    with left:
        precision_chart(metrics, "Сравнение стратегий на Holdout Test")

    with right:
        st.markdown(
            f"""
            <div class="recommendation">
                <div class="label">Рекомендуемая стратегия</div>
                <h3>{escape(LABELS[policy])}</h3>
                <p><b>{int(row['tp'])} из {int(row['selected'])}</b>
                отобранных клиентов не совершили повторную покупку
                за 90 дней.</p>
            </div>
            """, unsafe_allow_html=True,
        )
        st.info(
            "Скидку можно протестировать на выбранной группе. "
            "Риск невозврата не равен эффекту скидки."
        )
        st.warning("Реальный A/B-тест ещё не проводился.")


def analysis_page():
    st.header("Анализ данных и гипотезы")

    prefixes = ("model_", "holdout_", "ab_", "economic_", "error_")

    files = sorted(
        p.name for p in TABLES.glob("*.csv")
        if not p.name.startswith(prefixes)
        and p.name not in {"feature_importance.csv", "selection_overlap.csv"}
    )

    if "customer_dataset_summary.csv" not in files:
        raise FileNotFoundError("customer_dataset_summary.csv")

    name = st.selectbox(
        "Таблица анализа", files,
        index=files.index("customer_dataset_summary.csv"),
    )
    st.dataframe(read_csv(name), hide_index=True, use_container_width=True)

    figures = sorted(
        p.name for p in FIGURES.glob("*.png")
        if not p.name.startswith(prefixes)
        and p.name not in {"feature_importance.png", "selection_overlap.png"}
    )

    if figures:
        show_image(st.selectbox("График анализа", figures))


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

    chart_data = data.copy()
    data["strategy"] = data["strategy"].map(LABELS)
    for col in ["precision_at_k", "recall_at_k"]:
        data[col] = (100 * data[col]).round(2)

    data.columns = [
        "Стратегия", "Выбрано", "TP", "FP",
        "Precision, %", "Recall, %", "Lift",
    ]

    st.dataframe(data.round(2), hide_index=True, use_container_width=True)

    precision_chart(
        chart_data, "Holdout Test" if is_test else "Временная кросс-валидация",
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
        fig, ax = chart("Разница Precision: ML − baseline", "Процентные пункты")
        delta = 100 * decision["delta_precision"]
        low = 100 * decision["ci95_low"]
        high = 100 * decision["ci95_high"]
        ax.hlines(0, low, high, color=MAGENTA, linewidth=3)
        ax.scatter(delta, 0, color=MAGENTA, s=85, zorder=3)
        ax.axvline(0, color=MUTED, linestyle="--")
        ax.set_yticks([])
        ax.set_ylim(-1, 1)
        ax.set_xlim(min(-2, low - 2), max(2, high + 2))
        ax.text(delta, .18, f"{delta:+.2f} п.п.", ha="center", color=BURGUNDY)
        show_chart(fig)
        with st.expander("Распределение bootstrap"):
            show_image("holdout_delta.png")


def interpretation():
    st.header("Важность признаков и ошибки")

    left, right = st.columns(2, gap="large")
    with left:
        importance = read_csv("feature_importance.csv")
        values = 100 * importance["precision_drop"]
        fig, ax = chart("Важность признаков", "Падение Precision@20%, п.п.")
        ax.barh(
            importance["feature"], values,
            color=np.where(values >= 0, MAGENTA, MUTED),
        )
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, linewidth=.8)
        show_chart(fig)
        st.caption("Важность признаков не доказывает причинно-следственную связь.")

    with right:
        overlap = read_csv("selection_overlap.csv")
        names = overlap["group"].map({
            "both": "Обе",
            "model_only": "Только ML",
            "baseline_only": "Только правило",
            "neither": "Ни одна",
        })
        labels = [f"{name}\n(n={n})" for name, n in zip(names, overlap["customers"])]
        fig, ax = chart("Пересечение стратегий", ylabel="Не вернулись, %")
        bars = ax.bar(
            labels, 100 * overlap["nonreturn_rate"],
            color=[MAGENTA, CORAL, "#ce6895", MUTED], width=.55,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=4, color=BURGUNDY)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", color="#eee9ec")
        show_chart(fig)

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


def ab_page():
    st.header("План A/B-теста")
    st.info("Эксперимент спроектирован, но не проведён.")

    plan = read_json("ab_plan.json")
    p0 = plan["historical_repeat_rate"]

    mde = st.slider("MDE, п.п.", 3, 10, 5, key="ab_mde") / 100
    power = st.selectbox("Мощность", [0.80, 0.90], format_func=lambda x: f"{x:.0%}")

    n = sample_size(p0, mde, power, plan["alpha"])

    metric_cards([
        ("Базовая конверсия", f"{p0:.2%}"),
        ("Участников на группу", f"{n:,}"),
        ("Новых клиентов, минимум", f"{ceil(2 * n / plan['eligible_share']):,}"),
    ])

    st.caption("Группа A — без скидки, B — со скидкой. Наблюдение: 90 дней.")
    fig, ax = chart("Размер выборки A/B-теста", "MDE, п.п.", "Клиентов на группу")
    effects = np.arange(3, 11)
    for level, color in [(0.80, MAGENTA), (0.90, CORAL)]:
        sizes = [
            sample_size(p0, effect / 100, level, plan["alpha"])
            for effect in effects
        ]
        ax.plot(effects, sizes, marker="o", color=color, label=f"Мощность {level:.0%}")
    ax.scatter(100 * mde, n, s=90, color=BURGUNDY, zorder=4, label="Выбранный сценарий")
    ax.grid(color="#eee9ec")
    ax.legend(frameon=False)
    show_chart(fig)


def economics_page():
    st.header("Калькулятор экономики скидки")
    st.info("Сценарные расчёты, а не измеренный эффект скидки.")

    summary = read_json("economic_summary.json")
    p0 = summary["historical"]["repeat_rate"]
    aov = summary["historical"]["mean_second_order"]

    st.caption(f"Историческая конверсия: {p0:.2%}. Средний второй заказ: £{aov:.2f}.")

    left, right = st.columns(2)

    with left:
        customers = st.number_input("Новые клиенты", 10, 100000, 1000, step=100)
        discount = st.slider("Скидка, %", 0, 30, 10, key="discount") / 100
        margin = st.slider("Маржинальность, %", 5, 60, 30, step=5) / 100

    with right:
        uplift = st.slider("Рост конверсии, п.п.", -5, 40, 5) / 100
        redemption = st.slider("Использование скидки, %", 0, 100, 100, step=5) / 100
        contact = st.number_input("Стоимость контакта, £", 0.0, 10.0, 0.10, step=0.10)

    n = budget_size(customers)
    result = campaign_economics(n, p0, aov, uplift, margin, discount, redemption, contact)
    threshold = break_even_uplift(p0, aov, margin, discount, redemption, contact)

    roi = result["roi"]

    metric_cards([
        ("Получателей скидки", n),
        ("Доп. покупки", f"{result['incremental_purchases']:.1f}"),
        ("Прибыль", f"{result['incremental_profit']:,.2f} £"),
        ("ROI", f"{roi:.2%}" if roi is not None else "Не определён"),
    ])

    st.write(
        "Точка безубыточности: "
        + (f"{100 * threshold:.2f} п.п." if threshold is not None else "недостижима")
    )

    fig, ax = chart("Прибыль кампании", "Рост конверсии, п.п.", "Прибыль, £")
    grid = np.linspace(-0.05, 0.40, 46)

    profits = [
        campaign_economics(n, p0, aov, u, margin, discount, redemption, contact)
        ["incremental_profit"] for u in grid
    ]

    ax.plot(100 * grid, profits, color=MAGENTA, linewidth=2.4)
    ax.fill_between(100 * grid, profits, 0, color=CORAL, alpha=.17)
    ax.scatter(100 * uplift, result["incremental_profit"], color=BURGUNDY, s=85, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.grid(color="#eee9ec")
    show_chart(fig)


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
        initial_sidebar_state="expanded",
    )
    apply_style()
    st.sidebar.markdown(
        '<div class="brand"><b>FinalPad</b><small>Аналитика удержания</small></div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Раздел", list(PAGES), key="page")

    st.markdown(
        """
        <div class="hero">
            <div class="label">Online Retail II</div>
            <h1>Удержание новых клиентов</h1>
            <p>Горизонт <strong>90 дней</strong> · Бюджет скидок
            <strong>20%</strong> новых клиентов</p>
        </div>
        """, unsafe_allow_html=True,
    )

    try:
        PAGES[page]()
    except FileNotFoundError:
        st.error("Отчёты не найдены. Выполните предыдущие шаги по README.")


if __name__ == "__main__":
    main()
