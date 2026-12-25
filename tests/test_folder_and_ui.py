"""Folder processing, the workbook it writes and the web interface, all without an API key."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import openpyxl

from src.pipeline.folder import process_documents
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.reporting import build_workbook
from src.utils.config import get_dataset_paths


class TestFolder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = get_dataset_paths("dev")
        files = sorted(paths["bank_pdf_dir"].glob("*.pdf"))[::-1]  # statements arrive in any order
        files += sorted(paths["anonymized_dir"].glob("case_0*.pdf")) + [paths["anonymized_dir"] / "case_19.pdf"]
        cls.result = process_documents(SmartComptaPipeline(extractor="offline"), files)

    def test_statements_are_recognised_and_ordered(self):
        self.assertEqual(len(self.result.statements), 4)
        self.assertTrue(self.result.statement_checks["is_valid"])

    def test_workbook_has_real_values_and_formulas(self):
        with tempfile.TemporaryDirectory() as tmp:
            wb = openpyxl.load_workbook(self.result.save_workbook(Path(tmp) / "out.xlsx"))
        ws = wb["Factures Rapprochées"]
        self.assertIsInstance(ws["D2"].value, datetime)
        self.assertIsInstance(ws["H2"].value, float)
        self.assertTrue(wb["Synthèse mensuelle"]["E2"].value.startswith("=SUMIFS("))
        self.assertIn("ARITHMETIC_ERROR", [c.value for c in wb["Exceptions & Refus"]["C"]])

    def test_document_text_cannot_become_a_formula(self):
        case = {"case_id": "x", "outcome": "UNMATCHED", "extracted": {"supplier_name": '=HYPERLINK("http://x")'}}
        with tempfile.TemporaryDirectory() as tmp:
            wb = openpyxl.load_workbook(build_workbook([case], Path(tmp) / "out.xlsx"))
        self.assertEqual(wb["Factures Rapprochées"]["B2"].data_type, "s")


class TestInterface(unittest.TestCase):
    def test_runs_without_a_key_and_never_shows_a_placeholder(self):
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            from src.ui import app
            app.create_ui()
            figures, invoices, review, workbook, _ = app.run(app.sample_files(), app.OFFLINE)
        self.assertEqual((len(invoices), len(review)), (18, 10))
        self.assertNotIn("TEST SUPPLIER", invoices.to_string())
        self.assertTrue(Path(workbook).exists())
        self.assertIn("387\u00a0207,63", figures)
