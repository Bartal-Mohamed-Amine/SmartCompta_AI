"""Rule-based extraction, checked on DEV documents and on hand-written text."""

import json
import unittest
from decimal import Decimal

from src.evaluation.scorer import Scorer
from src.extraction import OfflineExtractor
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.utils.config import get_dataset_paths

STATEMENT = """SOLDE D'OUVERTURE 1 000,00 MAD
Date Date Valeur Libellé Débit (MAD) Crédit (MAD) Solde (MAD)
02/01/202
6
03/01/202
6 VIREMENT RECU CLI944 500,00 MAD
1 500,00
MAD
10/01/2026 10/01/2026 FRAIS BANCAIRES JAN 125 539,00 MAD 961,00 MAD
SOLDE DE CLÔTURE 961,00 MAD"""


class TestInvoiceRules(unittest.TestCase):
    def setUp(self):
        self.ex = OfflineExtractor()

    def test_missing_fields_are_none_not_guessed(self):
        out = self.ex.extract_invoice("Bonjour, ceci est une lettre.")
        for field in ("invoice_number", "invoice_date", "total_ht", "vat_amount", "total_ttc", "vat_rate"):
            self.assertIsNone(out[field], field)
        self.assertEqual((out["payment_method"], out["payment_method_explicit"]), ("UNKNOWN", False))

    def test_bank_account_in_footer_is_not_a_payment_method(self):
        out = self.ex.extract_invoice("FACTURE N° A-100\nIBAN fournisseur : MA40 0001\nVirement possible")
        self.assertEqual(out["payment_method"], "UNKNOWN")

    def test_impossible_date_is_rejected(self):
        self.assertIsNone(self.ex.extract_invoice("Date : 31/02/2026")["invoice_date"])


class TestStatementRules(unittest.TestCase):
    def setUp(self):
        self.ex = OfflineExtractor()

    def test_balance_decides_direction_and_amount(self):
        out = self.ex.extract_statement(STATEMENT, "S1")
        credit, debit = out["transactions"]
        self.assertEqual((credit["credit"], credit["transaction_date"]), ("500.00", "2026-01-02"))
        # "125 539,00" would be the greedy reading; only 539,00 agrees with the balance.
        self.assertEqual((debit["debit"], debit["description"]), ("539.00", "FRAIS BANCAIRES JAN 125"))
        self.assertEqual(out["unresolved_lines"], [])

    def test_line_that_contradicts_the_balance_is_reported(self):
        out = self.ex.extract_statement(STATEMENT.replace("539,00", "540,00"), "S1")
        self.assertEqual(len(out["transactions"]), 1)
        self.assertEqual(len(out["unresolved_lines"]), 1)


class TestOnDevDocuments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = get_dataset_paths("dev")
        cls.pipeline = SmartComptaPipeline(extractor="offline")

    def test_every_readable_dev_invoice(self):
        invoices = json.loads(
            (self.paths["ground_truth_dir"] / "evaluation_invoices_ground_truth.json").read_text(encoding="utf-8")
        )
        for inv in (i for i in invoices if i["is_valid"]):
            with self.subTest(inv["document_id"]):
                got = self.pipeline.extract(
                    self.pipeline.recognize(self.paths["invoice_pdf_dir"] / f"{inv['document_id']}.pdf")
                )
                for field in ("supplier_name", "supplier_identifier", "invoice_number", "invoice_date", "due_date"):
                    self.assertEqual(got[field], inv[field], field)
                for field in ("total_ht", "vat_amount", "total_ttc", "vat_rate"):
                    self.assertEqual(Decimal(got[field]), Decimal(inv[field]), field)

    def test_dev_statements_balance(self):
        statements = [
            self.pipeline.extract_bank_statement_full(p) for p in sorted(self.paths["bank_pdf_dir"].glob("*.pdf"))
        ]
        self.assertTrue(self.pipeline.validate_bank_statements(statements)["is_valid"])
        txns = [t for s in statements for t in s["transactions"]]
        score = Scorer(dataset="dev").score_bank_transactions(txns)
        self.assertEqual(score["correctly_extracted_transactions"], score["total_ground_truth_transactions"])
