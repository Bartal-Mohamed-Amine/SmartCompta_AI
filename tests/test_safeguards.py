"""Safeguards added after the final run: statement cross-check, duplicates, unnamed grouped transfers, no mock leaks."""

import json
import tempfile
import unittest
from pathlib import Path

from src.accounting.duplicates import find_duplicate_invoices
from src.accounting.reconciliation_engine import ReconciliationEngine
from src.gemini.gemini_client import GeminiClient
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.utils.config import get_dataset_paths


class ScriptedClient:
    """Stands in for Gemini and always returns the given answer."""

    def __init__(self, answer):
        self.answer = json.dumps(answer)

    def generate_content(self, *_args, **_kwargs):
        return self.answer


class TestStatementCrossCheck(unittest.TestCase):
    def setUp(self):
        self.pdf = sorted(get_dataset_paths("dev")["bank_pdf_dir"].glob("*.pdf"))[0]
        self.good = SmartComptaPipeline(extractor="offline").extract_bank_statement_full(self.pdf)

    def _read(self, transactions):
        answer = {**self.good, "transactions": transactions}
        return SmartComptaPipeline(gemini_client=ScriptedClient(answer)).extract_bank_statement_full(self.pdf)

    def test_misread_line_is_replaced(self):
        lines = [dict(t) for t in self.good["transactions"]]
        lines[1]["debit"], lines[1]["credit"] = lines[1]["credit"], lines[1]["debit"]
        out = self._read(lines)
        self.assertEqual(out["extraction_source"], "offline-rules")
        self.assertTrue(out["replaced_model_errors"])
        self.assertEqual(out["transactions"][1]["debit"], self.good["transactions"][1]["debit"])

    def test_consistent_answer_is_kept(self):
        self.assertEqual(self._read(self.good["transactions"])["extraction_source"], "gemini")


class TestDuplicates(unittest.TestCase):
    def test_same_supplier_and_number(self):
        invoices = [
            {"case_id": "a", "supplier_identifier": "RC-1", "invoice_number": "F-2026-01"},
            {"case_id": "b", "supplier_identifier": "rc 1", "invoice_number": "F 2026 01"},
            {"case_id": "c", "supplier_identifier": "RC-2", "invoice_number": "F-2026-01"},
            {"case_id": "d", "supplier_identifier": "RC-1", "invoice_number": None},
        ]
        self.assertEqual(find_duplicate_invoices(invoices), {"b": "a"})

    def test_batch_sends_the_copy_to_review(self):
        pdf = sorted(get_dataset_paths("dev")["invoice_pdf_dir"].glob("DEV-INV-*.pdf"))[0]
        out = SmartComptaPipeline(extractor="offline").process_batch(
            [{"case_id": "first", "pdf_path": pdf}, {"case_id": "copy", "pdf_path": pdf}], []
        )
        self.assertEqual(out["copy"]["refusal_category"], "DUPLICATE_INVOICE")
        self.assertNotEqual(out["first"].get("refusal_category"), "DUPLICATE_INVOICE")


class TestUnnamedGroupedTransfer(unittest.TestCase):
    INVOICES = [
        {"case_id": n, "supplier_name": n, "invoice_number": f"{n}-9", "invoice_date": "2026-01-05", "total_ttc": t}
        for n, t in (("ALPHA", "100.00"), ("BRAVO", "250.50"), ("CHARLIE", "75.25"))
    ]

    def _run(self, debit, invoices=None):
        txn = {"transaction_id": "T1", "transaction_date": "2026-02-01", "debit": debit,
               "description": "VIREMENT GROUPE FOURNISSEURS"}
        return ReconciliationEngine().reconcile_batch(invoices or self.INVOICES, [txn])

    def test_exact_sum_goes_to_review_with_the_transfer(self):
        out = self._run("350.50")
        for name in ("ALPHA", "BRAVO"):
            self.assertEqual(out[name]["predicted_status"], "MANUAL_REVIEW")
            self.assertEqual(out[name]["matched_transaction_ids"], ["T1"])
        self.assertEqual(out["CHARLIE"]["predicted_status"], "UNMATCHED")

    def test_no_exact_sum_changes_nothing(self):
        self.assertEqual({r["predicted_status"] for r in self._run("360.00").values()}, {"UNMATCHED"})

    def test_two_possible_sums_name_nobody(self):
        twin = {**self.INVOICES[0], "case_id": "DELTA", "supplier_name": "DELTA", "invoice_number": "DELTA-9"}
        out = self._run("350.50", [*self.INVOICES, twin])
        self.assertTrue(all(not r["matched_transaction_ids"] for r in out.values()))


class TestMockNeverPersisted(unittest.TestCase):
    def test_mock_answer_is_not_written_to_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.json"
            client = GeminiClient(strict_mode=False, api_key="mock_key", cache_file=cache)
            client.generate_content("anything")
            self.assertEqual(client.cache, {})
            self.assertFalse(cache.exists())
