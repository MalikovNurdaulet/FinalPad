from collections.abc import Mapping
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile
from src.config import DATA_URL, EXPECTED_SHEET_ROWS, RAW_DATA_PATH
from src.data import inspect_workbook


def download_dataset(
    destination: Path = RAW_DATA_PATH,
    url: str = DATA_URL,
    expected_rows: Mapping[str, int] = EXPECTED_SHEET_ROWS,
) -> Path:
    destination = Path(destination)
    if destination.exists():
        inspect_workbook(destination, expected_rows)
        print(f"Dataset already exists: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        temp_path = Path(temp)
        zip_path = temp_path / "dataset.zip"
        xlsx_path = temp_path / destination.name
        print("Downloading Online Retail II...")
        request = Request(
            url,
            headers={"User-Agent": "FinalPad/0.1"},
        )

        with urlopen(request, timeout=120) as response, zip_path.open("wb") as file:
            copyfileobj(response, file)
        with ZipFile(zip_path) as archive:
            members = [
                member
                for member in archive.namelist()
                if Path(member).name.lower() == destination.name.lower()
            ]
            if len(members) != 1:
                raise ValueError(
                    "Expected exactly one matching XLSX in the ZIP"
                )
            with archive.open(members[0]) as source, xlsx_path.open("wb") as output:
                copyfileobj(source, output)

        inspect_workbook(xlsx_path, expected_rows)
        xlsx_path.replace(destination)
    print(f"Dataset saved: {destination}")
    return destination


if __name__ == "__main__":
    download_dataset()