import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.ab_test import sample_size
from src.config import REPORTS_DIR
from src.economics import campaign_economics


APP = Path(__file__).resolve().parents[1] / "app.py"


def test_overview():
    app = AppTest.from_file(str(APP)).run()

    assert not app.exception
    assert not app.error

    metrics = pd.read_csv(
        REPORTS_DIR / "tables" / "holdout_metrics.csv"
    )

    decision = json.loads(
        (REPORTS_DIR / "tables" / "holdout_decision.json").read_text()
    )

    row = metrics.loc[
        metrics["strategy"].eq(decision["recommended_policy"])
    ].iloc[0]

    cards = {m.label: m.value for m in app.metric}

    assert cards["Precision@20%"] == f"{row['precision_at_k']:.2%}"


def test_navigation_and_ab():
    app = AppTest.from_file(str(APP)).run()

    for page in [
        "Анализ данных", "Модели и гипотезы",
        "Интерпретация", "A/B-тест",
    ]:
        app.radio(key="page").set_value(page).run()

        assert not app.exception
        assert not app.error

    app.slider(key="ab_mde").set_value(7).run()

    plan = json.loads(
        (REPORTS_DIR / "tables" / "ab_plan.json").read_text()
    )

    expected = sample_size(
        plan["historical_repeat_rate"], 0.07,
    )

    cards = {m.label: m.value for m in app.metric}

    assert cards["Участников на группу"] == f"{expected:,}"


def test_economics_interaction():
    app = AppTest.from_file(str(APP)).run()
    app.radio(key="page").set_value("Экономика").run()

    assert not app.exception
    assert not app.error

    app.slider(key="discount").set_value(5).run()

    summary = json.loads(
        (REPORTS_DIR / "tables" / "economic_summary.json").read_text()
    )

    historical = summary["historical"]

    expected = campaign_economics(
        200,
        historical["repeat_rate"],
        historical["mean_second_order"],
        0.05,
        discount=0.05,
    )

    cards = {m.label: m.value for m in app.metric}

    assert cards["Прибыль"] == f"{expected['incremental_profit']:,.2f} £"
    assert not app.exception