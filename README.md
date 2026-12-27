<div align="center">

# 🏙️ Аналитика удержания клиентов
### «Прогнозирование повторных покупок и разработка стратегии удержания новых клиентов интернет-магазина в условиях ограниченного маркетингового бюджета»

**Студент:** Маликов Нурдаулет  
**Тема:** ИТОГОВЫЙ ПРОЕКТ  
**Специальность:** Прикладная статистика и Data Science  
**Проверил(а):** Тихонова О. А.  
**Репозиторий:** [MalikovNurdaulet/MLOps](https://github.com/MalikovNurdaulet/MLOps)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-Package_Manager-6E56CF)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-ML-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-In_Development-orange)

</div>


## 1. Постановка задачи

### 1.1. Бизнес-вопрос
Кому из новых клиентов дать скидку на второй заказ, еслибюджета хватает только на 20%, чтобы не тратить деньги на тех, кто вернётся и сам?

### 1.2. Цель исследования
Разработать и оценить стратегию отбора клиентов с высоким риском отсутствия повторной покупки в течение 90 дней при ограниченном маркетинговом бюджете.

### 1.3. Бизнес-решение
Отдел маркетинга получает ранжированный список новых клиентов на основании характеристик первого заказа.

Для маркетинговой кампании приоритетно отбирается не более 20% клиентов с наибольшим риском невозврата.

Эффективность предоставления скидки должна быть подтверждена отдельным A/B-тестом.

### 1.4. Простое бизнес-правило
Дать скидку тем 20% новых клиентов, у которых самая маленькая сумма первого заказа.

Данное правило используется как Baseline. 

### 1.5. Целевая переменная

| Target | Описание |
|---|---|
| 0 | Клиент совершил повторную покупку в течение 90 дней |
| 1 | Клиент не совершил повторную покупку в течение 90 дней |


### 1.6. Метрики

Основная метрика — Precision@20%.

Она показывает долю клиентов, фактически не совершившихповторную покупку, среди отобранных 20% клиентов.

Дополнительные метрики:
- Recall@20%;
- Lift@20%;
- ROC-AUC;
- PR-AUC.

### 1.8. Сравниваемые подходы

| Подход | Принцип отбора |
|---|---|
| Random Baseline | Случайный отбор |
| Business Baseline | Минимальная сумма первого заказа |
| Logistic Regression | Оценка вероятности невозврата |
| Random Forest | Оценка вероятности невозврата |
| CatBoost | Оценка вероятности невозврата |

---

## 2. Данные

**Название:** Online Retail II.

**Источник:** UCI Machine Learning Repository.

**Период:** 01.12.2009 — 09.12.2011.

**Количество записей:** 1 067 371.

**Количество столбцов:** 8.

**Лицензия:** CC BY 4.0.

**Источник данных:**
https://archive.ics.uci.edu/dataset/502/online+retail+ii

### 2.1. Описание столбцов

| Столбец | Описание |
|---|---|
| Invoice | Номер заказа или отмены |
| StockCode | Код товара |
| Description | Название товара |
| Quantity | Количество единиц товара |
| InvoiceDate | Дата и время транзакции |
| Price | Цена единицы товара в GBP |
| Customer ID | Идентификатор клиента |
| Country | Страна клиента |

### 2.2. Загрузка данных

Исходные данные не хранятся в Git из-за размера файла.

Скчачать по ссылке: https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip

## 3. Исследовательские гипотезы

| ID | Исследовательская гипотеза |
|---|---|
| H1 | Сумма первого заказа связана с невозвратом |
| H2 | Количество уникальных товаров связано с невозвратом |
| H3 | Вероятность невозврата различается между UK и другими странами |
| H4 | Вероятность невозврата различается между будними и выходными днями |
| H5 | **Итоговая модель ML превосходит простое бизнес-правило** |

Подробная методология: [Гипотеза](docs/doc.md).

---

## 4. Ограничения исследования

- Признаки формируются только на основании первого заказа.
- Будущие транзакции используются исключительно для target.
- Клиент считается новым в пределах наблюдаемой истории.
- Данные о предоставлении скидок отсутствуют.
- Модель риска невозврата не является моделью причинного эффекта скидки.
- Эффективность скидки требует отдельного A/B-теста.

---

## 5. Структура проекта

```text
FinalPad/
├── data/
│   ├── raw/
│   │   └── online_retail_II.xlsx
│   └── processed/
├── docs/
│   └── Гипотеза.md
├── notebooks/
├── reports/
│   ├── figures/
│   └── tables/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   └── download.py
├── tests/
│   └── test_data.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```
---

## 6. Технологический стек

- ![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) Python 3.13
- ![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white) uv
- ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) Pandas и NumPy
- ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white) ![Statsmodels](https://img.shields.io/badge/Statsmodels-4051B5) SciPy и Statsmodels
- ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C) ![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0) Matplotlib и Seaborn
- ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) scikit-learn
- ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00) CatBoost
- ![SHAP](https://img.shields.io/badge/SHAP-FF0D57) SHAP
- ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white) Streamlit и Plotly
- ![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?logo=pytest&logoColor=white) Pytest
- ![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white) ![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white) Git и GitHub

## 7. История разработки

| Этап | Результат |
|---|---|
| 01 | Определены бизнес-вопрос, метрики, гипотезы, ограничения и структура проекта |


## 8. Воспроизводимый запуск
### 8.1. Установка через uv

*Если uv установлен*
```bash
git clone https://github.com/MalikovNurdaulet/FinalPad.git
cd FinalPad
uv python install 3.12
uv sync --locked
```

### 8.2. Загрузка исходного датасета
```bash
uv run --locked python -m src.download
```
При наличии локального датасета повторное скачивание не производится.

### 8.3. Проверка загрузки
```bash
uv run --locked python -m src.data
```
| Показатель | Значение |
|---|---:|
| Year 2009-2010 | 525 461 |
| Year 2010-2011 | 541 910 |
| Всего строк | 1 067 371 |
| Количество столбцов | 8 |

Фактический период наблюдений:
01.12.2009 07:45 — 09.12.2011 12:50.

### 8.4. Тестирование
```bash
uv run --locked python -m pytest -v
```
5 автоматических тестов.

### 8.5. Модули загрузки и конфигурации

| Файл | Назначение |
|---|---|
| pyproject.toml | Конфигурация проекта и зависимости |
| uv.lock | Фиксация версий зависимостей |
| requirements.txt | Установка через pip |
| src/config.py | Пути и бизнес-параметры |
| src/download.py | Автоматическая загрузка исходных данных |
| src/data.py | Проверка и объединение листов Excel |
| tests/test_data.py | Автоматические тесты загрузки |

На данном этапе очистка данных не выполнялась.
