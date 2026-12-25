"""
SmartCompta AI — Unit Tests for Excel Exporter
Tests for generating structured, styled Excel workbooks for evaluation and training datasets.
"""

import sys
import tempfile
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import openpyxl
from src.utils.excel_exporter import ExcelExporter


class TestExcelExporter(unittest.TestCase):
    """Test suite for Excel workbook generation."""

    @classmethod
    def setUpClass(cls):
        # A temporary folder: running the tests must not modify the workbooks tracked in data/exports.
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.exporter = ExcelExporter(exports_dir=Path(cls._tmp.name))
        cls.exports = cls.exporter.export_all()

    def test_export_files_exist(self):
        eval_path = self.exports["evaluation"]
        train_path = self.exports["training"]

        self.assertTrue(eval_path.exists(), f"Evaluation workbook missing: {eval_path}")
        self.assertTrue(train_path.exists(), f"Training workbook missing: {train_path}")
        self.assertGreater(eval_path.stat().st_size, 1000)
        self.assertGreater(train_path.stat().st_size, 1000)

    def test_evaluation_workbook_sheets(self):
        eval_path = self.exports["evaluation"]
        wb = openpyxl.load_workbook(eval_path, data_only=True)
        expected_sheets = [
            "Factures",
            "Relevés Bancaires",
            "Transactions Bancaires",
            "Rapprochement",
            "Manifeste Évaluation",
        ]
        for sheet_name in expected_sheets:
            self.assertIn(sheet_name, wb.sheetnames, f"Sheet '{sheet_name}' missing from evaluation workbook")

    def test_invoices_sheet_data(self):
        eval_path = self.exports["evaluation"]
        wb = openpyxl.load_workbook(eval_path, data_only=True)
        ws = wb["Factures"]

        # Check headers
        headers = [cell.value for cell in ws[1]]
        self.assertIn("Document ID", headers)
        self.assertIn("Total TTC", headers)
        self.assertIn("Taux TVA", headers)

        # Check at least 24 invoice rows (+ header = 25)
        self.assertGreaterEqual(ws.max_row, 25)

        # Check first data row Document ID
        doc_id = ws.cell(row=2, column=1).value
        self.assertTrue(str(doc_id).startswith("EVAL-"), f"Unexpected doc_id: {doc_id}")

    def test_bank_statements_sheet_data(self):
        eval_path = self.exports["evaluation"]
        wb = openpyxl.load_workbook(eval_path, data_only=True)
        ws = wb["Relevés Bancaires"]

        # Check 4 statements (+ header = 5)
        self.assertEqual(ws.max_row, 5)

        headers = [cell.value for cell in ws[1]]
        self.assertIn("Relevé ID", headers)
        self.assertIn("Solde Clôture", headers)

    def test_reconciliation_sheet_data(self):
        eval_path = self.exports["evaluation"]
        wb = openpyxl.load_workbook(eval_path, data_only=True)
        ws = wb["Rapprochement"]

        # 18 valid invoices (+ header = 19)
        self.assertEqual(ws.max_row, 19)

        statuses = [ws.cell(row=r, column=2).value for r in range(2, 20)]
        self.assertIn("MATCHED", statuses)
        self.assertIn("PARTIALLY_MATCHED", statuses)
        self.assertIn("UNMATCHED", statuses)
        self.assertIn("MANUAL_REVIEW", statuses)
        self.assertIn("NOT_APPLICABLE", statuses)

    def test_training_workbook_sheets(self):
        train_path = self.exports["training"]
        wb = openpyxl.load_workbook(train_path, data_only=True)
        expected_sheets = ["Échantillons Entraînement", "Statistiques Classes"]
        for sheet_name in expected_sheets:
            self.assertIn(sheet_name, wb.sheetnames, f"Sheet '{sheet_name}' missing from training workbook")

        ws_samples = wb["Échantillons Entraînement"]
        self.assertGreaterEqual(ws_samples.max_row, 301)  # 300 samples + 1 header


if __name__ == "__main__":
    unittest.main(verbosity=2)
