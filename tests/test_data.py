from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile
from openpyxl import Workbook, load_workbook
from src.config import RAW_COLUMNS
from src.data import inspect_workbook, load_raw_data
from src.download import download_dataset

class TestRawData(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "online_retail_II.xlsx"
        self.expected = {
            "Year 2009-2010": 2,
            "Year 2010-2011": 1,
        }
        workbook = Workbook()
        first = workbook.active
        first.title = "Year 2009-2010"
        second = workbook.create_sheet("Year 2010-2011")
        for sheet in (first, second):
            sheet.append(RAW_COLUMNS)
        date = datetime(2010, 1, 1)
        first.append([
            1001, "00123", "Item", 2, date,
            5.0, 12345, "United Kingdom",
        ])
        first.append([
            "C1002", "A1", "Return", -1, date,
            5.0, 12345, "United Kingdom",
        ])
        second.append([
            1003, "B2", None, 1, date,
            0.0, None, "France",
        ])
        workbook.save(self.path)
        workbook.close()

    def tearDown(self):
        self.tmp.cleanup()

    #Проверяет, что для корректного файла inspect_workbook возвращает метаданные, совпадающие с ожидаемыми: названия листов и количество строк на каждом
    def test_workbook_metadata(self):
        self.assertEqual(
            inspect_workbook(self.path, self.expected),
            self.expected,
        )

    #Проверяет, что load_raw_data загружает все строки и столбцы (3×8) без очистки: сохраняются ведущие нули в коде товара, возврат с префиксом C и отрицательным количеством, нулевая цена и пропуск в Customer ID.
    def test_load_preserves_all_rows(self):
        data = load_raw_data(self.path, self.expected)
        self.assertEqual(data.shape, (3, 8))
        self.assertEqual(data.loc[0, "StockCode"], "00123")
        self.assertEqual(data.loc[1, "Invoice"], "C1002")
        self.assertEqual(data.loc[1, "Quantity"], -1)
        self.assertEqual(data.loc[2, "Price"], 0)
        self.assertTrue(data["Customer ID"].isna().iloc[2])

    #Проверяет, что inspect_workbook выбрасывает ValueError, если заголовок на листе неверный (в ячейке A1 первого листа стоит WrongHeader).
    def test_rejects_invalid_header(self):
        workbook = load_workbook(self.path)
        workbook.worksheets[0]["A1"] = "WrongHeader"
        workbook.save(self.path)
        workbook.close()
        with self.assertRaises(ValueError):
            inspect_workbook(self.path, self.expected)

    #Проверяет, что inspect_workbook выбрасывает ValueError, если число строк на листах Excel не совпадает с ожидаемым (здесь для листа Year 2009-2010 намеренно указано 99).
    def test_rejects_incorrect_row_count(self):
        wrong_expected = {
            "Year 2009-2010": 5000,
            "Year 2010-2011": 5000,
        }
        with self.assertRaises(ValueError):
            inspect_workbook(self.path, wrong_expected)

    #Проверяет, что download_dataset извлекает датасет из локального ZIP-архива, а при повторном вызове использует уже скачанный файл, не обращаясь к источнику.
    def test_download_from_local_archive_and_reuse(self):
        zip_path = self.root / "source.zip"
        with ZipFile(zip_path, "w") as archive:
            archive.write(
                self.path,
                arcname="online_retail_II.xlsx",
            )
        destination = (
            self.root / "downloaded" / "online_retail_II.xlsx"
        )
        result = download_dataset(
            destination,
            zip_path.as_uri(),
            self.expected,
        )
        self.assertEqual(
            result.read_bytes(),
            self.path.read_bytes(),
        )
        result = download_dataset(
            destination,
            (self.root / "missing.zip").as_uri(),
            self.expected,
        )
        self.assertEqual(result, destination)