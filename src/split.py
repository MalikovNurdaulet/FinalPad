from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CUSTOMER_DATA_PATH,
    CV_VALIDATION_WINDOWS,
    DEVELOPMENT_DATA_PATH,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    PREDICTION_HORIZON_DAYS,
    PROCESSED_DIR,
    PURGED_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_START,
)


def validate_split_input(
    dataset: pd.DataFrame,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> None:

    expected = (
        *METADATA_COLUMNS,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    )

    if tuple(dataset.columns) != expected:
        raise ValueError(
            "Unexpected customer dataset columns"
        )

    if dataset.empty:
        raise ValueError("Empty customer dataset")

    if dataset.isna().any().any():
        raise ValueError(
            "Missing customer dataset values"
        )

    if dataset["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs")

    if not dataset[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Target must be binary")

    if not pd.api.types.is_datetime64_any_dtype(
        dataset["first_order_date"]
    ):
        raise ValueError(
            "first_order_date must be datetime"
        )

    if not pd.api.types.is_datetime64_any_dtype(
        dataset["label_end_date"]
    ):
        raise ValueError(
            "label_end_date must be datetime"
        )

    expected_end = (
        dataset["first_order_date"]
        + pd.Timedelta(days=horizon_days)
    )

    if not dataset["label_end_date"].eq(
        expected_end
    ).all():
        raise ValueError(
            "Invalid label observation window"
        )


def temporal_split(
    dataset: pd.DataFrame,
    test_start: str = TEST_START,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> dict[str, pd.DataFrame]:

    validate_split_input(
        dataset,
        horizon_days,
    )

    cutoff = pd.Timestamp(test_start)
    development_mask = (dataset["label_end_date"].lt(cutoff))
    test_mask = (dataset["first_order_date"].ge(cutoff))
    purged_mask = ~(development_mask | test_mask)

    masks = {
        "development": development_mask,
        "purged": purged_mask,
        "holdout_test": test_mask,
    }

    parts = {
        name: (
            dataset.loc[mask]
            .sort_values(
                [
                    "first_order_date",
                    "first_order_invoice_id",
                ],
                kind="stable",
            )
            .reset_index(drop=True)
        )
        for name, mask in masks.items()
    }

    development = parts["development"]
    purged = parts["purged"]
    test = parts["holdout_test"]

    if development.empty or test.empty:
        raise ValueError(
            "Development and holdout test "
            "must not be empty"
        )

    if not development["label_end_date"].lt(
        cutoff
    ).all():
        raise ValueError(
            "Development labels are not mature "
            "at test start"
        )

    if not test["first_order_date"].ge(
        cutoff
    ).all():
        raise ValueError(
            "Invalid test date boundary"
        )

    if not (
        purged["first_order_date"].lt(cutoff)
        & purged["label_end_date"].ge(cutoff)
    ).all():
        raise ValueError(
            "Invalid purged interval"
        )

    all_ids = pd.concat(
        [
            part["customer_id"]
            for part in parts.values()
        ],
        ignore_index=True,
    )

    if (
        len(all_ids) != len(dataset)
        or all_ids.duplicated().any()
    ):
        raise ValueError(
            "Temporal partitions are not "
            "disjoint and exhaustive"
        )

    return parts


def split_summary(
    parts: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    total = sum(
        len(part)
        for part in parts.values()
    )

    return pd.DataFrame([
        {
            "split": name,
            "customers": len(part),
            "share_pct": round(
                100 * len(part) / total,
                6,
            ),
            "first_order_min": (part["first_order_date"].min()),
            "first_order_max": (part["first_order_date"].max()),
            "label_end_max": (part["label_end_date"].max()),
        }
        for name, part in parts.items()
    ])


def temporal_cv_folds(
    development: pd.DataFrame,
    windows: tuple[tuple[str, str], ...] = (
        CV_VALIDATION_WINDOWS
    ),
    test_start: str = TEST_START,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    pd.DataFrame,
]:

    validate_split_input(
        development,
        horizon_days,
    )

    cutoff = pd.Timestamp(test_start)

    latest_validation_end = (
        cutoff
        - pd.Timedelta(days=horizon_days)
    )

    if not development["label_end_date"].lt(
        cutoff
    ).all():
        raise ValueError(
            "CV input contains non-development customers"
        )

    if not windows:
        raise ValueError(
            "At least one CV window is required"
        )

    folds = []
    rows = []

    previous_end = None

    for fold_id, (start_str, end_str) in enumerate(
        windows,
        start=1,
    ):

        start = pd.Timestamp(start_str)
        end = pd.Timestamp(end_str)

        if (
            start >= end
            or end > latest_validation_end
        ):
            raise ValueError(
                "Invalid CV validation window"
            )

        if (previous_end is not None
            and start < previous_end
        ):
            raise ValueError(
                "CV validation windows overlap"
            )

        train_mask = (development["label_end_date"].lt(start))
        validation_mask = (development["first_order_date"].ge(start)& development["first_order_date"].lt(end))
        gap_mask = (development["first_order_date"].lt(start)& development["label_end_date"].ge(start))
        train_idx = np.flatnonzero(train_mask.to_numpy())
        validation_idx = np.flatnonzero(validation_mask.to_numpy())

        if (len(train_idx) == 0 or len(validation_idx) == 0):
            raise ValueError(
                f"Empty CV train or validation "
                f"in fold {fold_id}"
            )

        train = development.iloc[train_idx]
        validation = development.iloc[validation_idx]

        if train["label_end_date"].max() >= start:
            raise ValueError(
                "Unmatured training outcomes in CV"
            )

        if np.intersect1d(
            train_idx,
            validation_idx,
        ).size:
            raise ValueError(
                "CV train and validation overlap"
            )

        folds.append(
            (train_idx, validation_idx)
        )

        rows.append({
            "fold": fold_id,
            "validation_start": start,
            "validation_end_exclusive": end,
            "train_customers": len(train),
            "gap_customers": int(
                gap_mask.sum()
            ),
            "validation_customers": len(validation),
            "train_first_order_max": (
                train["first_order_date"].max()
            ),
            "train_label_end_max": (
                train["label_end_date"].max()
            ),
            "validation_first_order_min": (
                validation["first_order_date"].min()
            ),
            "validation_first_order_max": (
                validation["first_order_date"].max()
            ),
        })

        previous_end = end
    return folds, pd.DataFrame(rows)


def save_outputs(
    parts: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    cv_summary: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR / "tables",
) -> None:

    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    names = {
        "development": DEVELOPMENT_DATA_PATH.name,
        "purged": PURGED_DATA_PATH.name,
        "holdout_test": TEST_DATA_PATH.name,
    }

    for split_name, file_name in names.items():
        parts[split_name].to_parquet(processed_dir / file_name,index=False,)
    summary.to_csv(reports_dir / "temporal_split_summary.csv",index=False,encoding="utf-8-sig",)
    cv_summary.to_csv(reports_dir / "temporal_cv_summary.csv",index=False,encoding="utf-8-sig",)


def main() -> None:
    if not CUSTOMER_DATA_PATH.is_file():
        raise FileNotFoundError(
            "Missing customers.parquet. "
            "Run: uv run python -m src.features"
        )

    dataset = pd.read_parquet(CUSTOMER_DATA_PATH)
    parts = temporal_split(dataset)
    summary = split_summary(parts)

    _, cv_summary = temporal_cv_folds(parts["development"])

    save_outputs(parts,summary,cv_summary,)
    print("\n=== Temporal split ===")
    print(summary.to_string(index=False))
    print("\n=== Expanding-window CV ===")
    print(cv_summary.to_string(index=False))
    print("\nHoldout outcomes are not analyzed.")
    print("Temporal partitions and CV summary ""saved successfully.")


if __name__ == "__main__":
    main()