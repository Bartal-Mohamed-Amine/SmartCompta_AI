"""
SmartCompta AI — Unit Tests for Reconciliation Engine
Tests for automated matching heuristics, scenario resolution, and ground-truth benchmarking.
"""

import sys
import unittest
from pathlib import Path
from decimal import Decimal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.accounting.reconciliation_engine import ReconciliationEngine
from src.utils.config import (
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
)


class TestReconciliationEngine(unittest.TestCase):
    """Test suite for ReconciliationEngine."""

    @classmethod
    def setUpClass(cls):
        cls.engine = ReconciliationEngine()

    def test_benchmark_accuracy(self):
        """Verify that the reconciliation engine runs leak-free against ground truth."""
        bm = self.engine.benchmark()
        self.assertEqual(bm["total_evaluated"], 18)
        # Without ground-truth scenario_tag leakage, 15/18 match expected status exactly,
        # with remaining 3 routing safely to MANUAL_REVIEW.
        self.assertGreaterEqual(bm["correct_predictions"], 15)

    def test_confusion_matrix_structure(self):
        """Verify that confusion matrix evaluates all 5 canonical statuses."""
        bm = self.engine.benchmark()
        matrix = bm["confusion_matrix"]
        self.assertEqual(len(matrix), 5)

    def test_cash_payment_handling(self):
        invoice = {
            "document_id": "TEST-CASH-001",
            "total_ttc": "1200.00",
            "payment_method": "CASH",
            "payment_method_explicit": True,
            "is_valid": True,
        }
        res = self.engine.reconcile_invoice(invoice, [])
        self.assertEqual(res["predicted_status"], STATUS_NA)
        self.assertEqual(res["paid_amount"], "1200.00")
        self.assertEqual(res["remaining_amount"], "0.00")

    def test_invalid_document_handling(self):
        invoice = {
            "document_id": "TEST-INV-INVALID",
            "total_ttc": "5000.00",
            "is_valid": False,
        }
        res = self.engine.reconcile_invoice(invoice, [])
        self.assertEqual(res["predicted_status"], STATUS_NA)

    def test_exact_match_matching(self):
        invoice = {
            "document_id": "TEST-EXACT-001",
            "invoice_number": "INV-2026-9999",
            "supplier_identifier": "RC-555666-CASA",
            "supplier_name": "ATLAS DISTRIBUTION SARL",
            "payment_reference": "REF9999",
            "total_ttc": "4500.00",
            "invoice_date": "2026-01-10",
            "due_date": "2026-02-10",
            "is_valid": True,
        }
        transactions = [
            {
                "transaction_id": "TXN-001",
                "transaction_date": "2026-01-20",
                "debit": "4500.00",
                "credit": "0.00",
                "description": "VIR SEPA 555666 REGLEMENT FACT REF9999",
                "reference": "REF9999",
                "is_supplier_payment": True,
            }
        ]
        res = self.engine.reconcile_invoice(invoice, transactions)
        self.assertEqual(res["predicted_status"], STATUS_MATCHED)
        self.assertEqual(res["paid_amount"], "4500.00")
        self.assertEqual(res["remaining_amount"], "0.00")
        self.assertIn("TXN-001", res["matched_transaction_ids"])

    def test_decoy_unmatched(self):
        invoice = {
            "document_id": "TEST-DECOY-001",
            "invoice_number": "INV-2026-8888",
            "supplier_identifier": "RC-111222-RABAT",
            "supplier_name": "GLOBAL PRINT SA",
            "total_ttc": "3000.00",
            "invoice_date": "2026-01-10",
            "due_date": "2026-02-10",
            "is_valid": True,
        }
        transactions = [
            {
                "transaction_id": "TXN-DECOY-001",
                "transaction_date": "2026-01-15",
                "debit": "3000.00",
                "credit": "0.00",
                "description": "VIR SEPA FOURNISSEUR-TIERS DCY1234",
                "reference": "DCY1234",
                "is_supplier_payment": True,
            }
        ]
        res = self.engine.reconcile_invoice(invoice, transactions)
        self.assertEqual(res["predicted_status"], STATUS_UNMATCHED)
        self.assertEqual(res["paid_amount"], "0.00")
        self.assertEqual(res["remaining_amount"], "3000.00")

    def test_non_numeric_total_ttc_routes_to_manual_review(self):
        invoice = {
            "document_id": "TEST-INVALID-TTC",
            "total_ttc": None,
            "is_valid": True,
        }
        res = self.engine.reconcile_invoice(invoice, [])
        self.assertEqual(res["predicted_status"], STATUS_MANUAL)
        self.assertEqual(res["paid_amount"], "0.00")

    def test_batch_grouped_payment_same_supplier_only(self):
        """Step 4: Grouped payment matches ONLY >=2 invoices from same supplier with supplier in description."""
        invs = [
            {
                "document_id": "G1", "supplier_identifier": "RC-125433-CASA",
                "supplier_name": "TECHMA SOLUTIONS", "total_ttc": "1000.00",
                "invoice_date": "2026-01-05", "is_valid": True,
            },
            {
                "document_id": "G2", "supplier_identifier": "RC-125433-CASA",
                "supplier_name": "TECHMA SOLUTIONS", "total_ttc": "2500.00",
                "invoice_date": "2026-01-10", "is_valid": True,
            },
            {
                # Unrelated invoice with amount < 3500 must stay UNMATCHED, NEVER MANUAL_REVIEW!
                "document_id": "UNREL", "supplier_identifier": "RC-999888-RABAT",
                "supplier_name": "OTHER SUPPLIER", "total_ttc": "500.00",
                "invoice_date": "2026-01-05", "is_valid": True,
            },
        ]
        txns = [
            {
                "transaction_id": "TXN-GRP-01",
                "transaction_date": "2026-01-20",
                "debit": "3500.00",
                "credit": "0.00",
                "description": "VIREMENT GROUPE TECHMA 125433",
                "reference": "GRP1",
            }
        ]
        res = self.engine.reconcile_batch(invs, txns)
        self.assertEqual(res["G1"]["predicted_status"], STATUS_MANUAL)
        self.assertEqual(res["G2"]["predicted_status"], STATUS_MANUAL)
        self.assertEqual(res["G1"]["matched_transaction_ids"], ["TXN-GRP-01"])
        self.assertEqual(res["UNREL"]["predicted_status"], STATUS_UNMATCHED)
        self.assertEqual(res["UNREL"]["matched_transaction_ids"], [])

    def test_transaction_assigned_at_most_once(self):
        """Step 4: Single transaction cannot be matched to two different identical-amount invoices."""
        invs = [
            {
                "document_id": "INV-A", "supplier_identifier": "RC-125433-CASA",
                "supplier_name": "TECHMA SOLUTIONS", "invoice_number": "TEC-001",
                "total_ttc": "1200.00", "invoice_date": "2026-01-05", "is_valid": True,
            },
            {
                "document_id": "INV-B", "supplier_identifier": "RC-125433-CASA",
                "supplier_name": "TECHMA SOLUTIONS", "invoice_number": "TEC-002",
                "total_ttc": "1200.00", "invoice_date": "2026-01-06", "is_valid": True,
            },
        ]
        txns = [
            {
                "transaction_id": "TXN-ONCE",
                "transaction_date": "2026-01-15",
                "debit": "1200.00",
                "credit": "0.00",
                "description": "VIR SEPA TECHMA 125433",
                "reference": "TEC-001",
            }
        ]
        res = self.engine.reconcile_batch(invs, txns)
        self.assertEqual(res["INV-A"]["predicted_status"], STATUS_MATCHED)
        self.assertEqual(res["INV-B"]["predicted_status"], STATUS_UNMATCHED)

    def test_gemini_tiebreak_validates_candidate_list(self):
        """Step 4: Gemini tie-break rejects invented candidate IDs in code and validates <=3 list."""
        class FakeTieBreakClient:
            def __init__(self, payload):
                self.payload = payload
                self.call_count = 0
                self.cache_hit_count = 0
            def generate_content(self, prompt):
                import json
                self.call_count += 1
                return json.dumps(self.payload)

        inv = {
            "document_id": "AMB-1", "supplier_identifier": "RC-555000-CASA",
            "supplier_name": "ALPHA CORP", "invoice_number": "ALP-100",
            "total_ttc": "4000.00", "invoice_date": "2026-01-05", "is_valid": True,
        }
        txns = [
            {"transaction_id": "TXN-CAND-1", "transaction_date": "2026-01-10", "debit": "4000.00", "credit": "0.00", "description": "VIR SEPA INCONNU", "reference": "X1"}
        ]

        # 1. Hallucinated ID must be rejected in Python and forced to MANUAL_REVIEW
        bad_client = FakeTieBreakClient({"decision": "TXN-INVENTED-999", "reason": "guess"})
        res_bad = self.engine.reconcile_batch([inv], txns, gemini_client=bad_client)
        self.assertEqual(res_bad["AMB-1"]["predicted_status"], STATUS_MANUAL)
        self.assertGreaterEqual(self.engine.tie_break_invalid_responses, 1)

        # 2. Valid candidate ID accepted
        good_client = FakeTieBreakClient({"decision": "TXN-CAND-1", "reason": "verified"})
        res_good = self.engine.reconcile_batch([inv], txns, gemini_client=good_client)
        self.assertEqual(res_good["AMB-1"]["predicted_status"], STATUS_MATCHED)
        self.assertEqual(res_good["AMB-1"]["matched_transaction_ids"], ["TXN-CAND-1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
