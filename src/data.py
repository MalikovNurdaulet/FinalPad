from collections.abc import Mapping
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook

from src.config import (
    EXPECTED_SHEET_ROWS,
    RAW_COLUMNS,
    RAW_DATA_PATH,
)

def inspect_workbook(
    path: Path = RAW_DATA_PATH,
    expected_rows: Mapping[str, int] = EXPECTED_SHEET_ROWS,
) -> dict[str, int]:
    """Validate source workbook metadata without reading all transaction rows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run: uv run python -m src.download"
        )
    workbook = load_workbook(path, read_only=True, data_only=True)

    try:
        if workbook.sheetnames != list(expected_rows):
            raise ValueError(f"Unexpected sheets: {workbook.sheetnames}")
        counts = {}

        for sheet_name, expected in expected_rows.items():
            sheet = workbook[sheet_name]
            header = next(
                sheet.iter_rows(
                    min_row=1,
                    max_row=1,
                    values_only=True,
                )
            )

            if header != RAW_COLUMNS:
                raise ValueError(
                    f"Invalid columns in {sheet_name}: {header}"
                )

            count = sheet.max_row - 1
            if count != expected:
                raise ValueError(
                    f"{sheet_name}: expected {expected} rows, found {count}"
                )
            counts[sheet_name] = count
        return counts
    finally:
        workbook.close()

def load_raw_data(
    path: Path = RAW_DATA_PATH,
    expected_rows: Mapping[str, int] = EXPECTED_SHEET_ROWS,
) -> pd.DataFrame:
    """Load both worksheets. No filtering, deduplication or imputation."""
    inspect_workbook(path, expected_rows)
    sheets = pd.read_excel(
        path,
        sheet_name=list(expected_rows),
        engine="openpyxl",
        dtype={
            "Invoice": "string",
            "StockCode": "string",
            "Customer ID": "string",
            "Description": "string",
            "Country": "string",
        },
        keep_default_na=False,
        na_values=[""],
    )
    for name, expected in expected_rows.items():
        frame = sheets[name]
        if frame.shape != (expected, len(RAW_COLUMNS)):
            raise ValueError(
                f"Unexpected data shape in {name}: {frame.shape}"
            )
    return pd.concat(sheets.values(), ignore_index=True)

def main() -> None:
    df = load_raw_data()
    print("Sheet rows:")
    for name, count in EXPECTED_SHEET_ROWS.items():
        print(f"  {name}: {count:,}")
    print(f"Total rows: {len(df):,}")
    print(f"Columns: {df.shape[1]}")
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    print(f"Date range: {dates.min()} — {dates.max()}")
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nData loaded successfully (no cleaning).")

if __name__ == "__main__":
    main()