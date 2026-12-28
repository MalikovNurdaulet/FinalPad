import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image

from src.config import PROJECT_ROOT, RAW_DATA_PATH


STEPS = (
    "src.download", "src.data", "src.audit", "src.clean",
    "src.features", "src.split", "src.eda", "src.cohorts",
    "src.segments", "src.hypotheses", "src.baseline", "src.train",
    "src.evaluate", "src.interpret", "src.ab_test", "src.economics",
)

RAW_FILE = RAW_DATA_PATH.relative_to(PROJECT_ROOT).as_posix()

FIGURES = tuple(f"reports/figures/{name}.png" for name in (
    "model_cv_precision",
    "holdout_precision",
    "holdout_delta",
    "feature_importance",
    "selection_overlap",
    "ab_sample_size",
    "economic_scenarios",
))

ARTIFACTS = (
    RAW_FILE,
    "data/processed/transactions_clean.parquet",
    "data/processed/orders.parquet",
    "data/processed/customers.parquet",
    "data/processed/development.parquet",
    "data/processed/holdout_test.parquet",
    "data/processed/holdout_scored.parquet",
    "models/selected_model.joblib",

    *tuple(f"reports/tables/{name}" for name in (
        "raw_summary.csv",
        "cleaning_flow.csv",
        "cleaning_summary.csv",
        "customer_dataset_summary.csv",
        "model_cv_summary.csv",
        "model_selection.json",
        "holdout_metrics.csv",
        "holdout_decision.json",
        "feature_importance.csv",
        "selection_overlap.csv",
        "error_profiles.csv",
        "error_examples.csv",
        "ab_sample_size.csv",
        "ab_plan.json",
        "economic_scenarios.csv",
        "economic_summary.json",
    )),

    *FIGURES,
)


def verify_artifacts(root=PROJECT_ROOT):
    root = Path(root)

    missing = [
        name for name in ARTIFACTS
        if not (root / name).is_file()
        or (root / name).stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            "Missing or empty artifacts: " + ", ".join(missing)
        )

    for name in FIGURES:
        with Image.open(root / name) as image:
            if image.size != (1050, 600):
                raise ValueError(f"Invalid figure size: {name}")

    print(f"Verified {len(ARTIFACTS)} artifacts", flush=True)


def run_pipeline(offline=False, run_tests=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    steps = STEPS[1:] if offline else STEPS

    if offline and not (root / RAW_FILE).is_file():
        raise FileNotFoundError(f"Offline mode requires {RAW_FILE}")

    for module in steps:
        if not (root / (module.replace(".", "/") + ".py")).is_file():
            raise FileNotFoundError(f"Module not found: {module}")

    started = perf_counter()

    for i, module in enumerate(steps, start=1):
        print(f"\n[{i}/{len(steps)}] {module}", flush=True)

        subprocess.run(
            [sys.executable, "-m", module],
            cwd=root,
            check=True,
        )

    verify_artifacts(root)

    if run_tests:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            check=True,
        )

    print(f"\nSUCCESS: pipeline finished in {perf_counter() - started:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="FinalPad reproducible pipeline",
    )

    parser.add_argument(
        "--offline", action="store_true", help="Skip downloading data",
    )

    parser.add_argument(
        "--test", action="store_true", help="Run pytest at the end",
    )

    parser.add_argument("--list", action="store_true", dest="list_only")

    args = parser.parse_args()

    if args.list_only:
        steps = STEPS[1:] if args.offline else STEPS

        for i, module in enumerate(steps, start=1):
            print(f"{i:02d}. {module}")

        return 0

    try:
        run_pipeline(
            offline=args.offline,
            run_tests=args.test,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())