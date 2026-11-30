"""
SmartCompta AI — Unit Tests
Tests for accounting rules, invoice generation, bank statement balances,
reconciliation logic, and dataset separation.
"""

import sys
import json
import csv
import random
import unittest
from decimal import Decimal
from datetime import date, timedelta
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.accounting.invoice_rules import (
    round2, compute_line_ht, compute_total_ht, compute_vat_amount,
    compute_total_ttc, verify_invoice_arithmetic,
    introduce_vat_error, introduce_ttc_error, format_mad,
)
from src.accounting.transaction_rules import (
    compute_closing_balance, assign_running_balances,
    verify_statement_balances, verify_month_continuity,
)
from src.accounting.reconciliation_rules import determine_reconciliation_status
from src.utils.ids import (
    make_invoice_id, make_bank_statement_id, make_transaction_id,
    make_training_id, make_other_doc_id,
)
from src.utils.config import (
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
    CURRENCY,
)


class TestInvoiceArithmetic(unittest.TestCase):
    """Tests for invoice accounting calculations."""

    def test_round2_basic(self):
        self.assertEqual(round2(Decimal("1.234")), Decimal("1.23"))
        self.assertEqual(round2(Decimal("1.235")), Decimal("1.24"))
        self.assertEqual(round2(Decimal("1.000")), Decimal("1.00"))
        self.assertEqual(round2(Decimal("0")), Decimal("0.00"))

    def test_compute_line_ht(self):
        qty = Decimal("3")
        price = Decimal("150.00")
        result = compute_line_ht(qty, price)
        self.assertEqual(result, Decimal("450.00"))

    def test_compute_line_ht_fractional(self):
        qty = Decimal("2")
        price = Decimal("99.99")
        result = compute_line_ht(qty, price)
        self.assertEqual(result, Decimal("199.98"))

    def test_compute_total_ht_single_line(self):
        lines = [(Decimal("5"), Decimal("200.00"))]
        result = compute_total_ht(lines)
        self.assertEqual(result, Decimal("1000.00"))

    def test_compute_total_ht_multiple_lines(self):
        lines = [
            (Decimal("2"), Decimal("500.00")),
            (Decimal("3"), Decimal("100.00")),
            (Decimal("1"), Decimal("750.50")),
        ]
        # 1000 + 300 + 750.50 = 2050.50
        result = compute_total_ht(lines)
        self.assertEqual(result, Decimal("2050.50"))

    def test_compute_vat_20_percent(self):
        ht = Decimal("1000.00")
        rate = Decimal("0.20")
        vat = compute_vat_amount(ht, rate)
        self.assertEqual(vat, Decimal("200.00"))

    def test_compute_vat_14_percent(self):
        ht = Decimal("1000.00")
        rate = Decimal("0.14")
        vat = compute_vat_amount(ht, rate)
        self.assertEqual(vat, Decimal("140.00"))

    def test_compute_vat_7_percent_rounding(self):
        ht = Decimal("1234.56")
        rate = Decimal("0.07")
        vat = compute_vat_amount(ht, rate)
        # 1234.56 * 0.07 = 86.4192 → 86.42
        self.assertEqual(vat, Decimal("86.42"))

    def test_compute_total_ttc(self):
        ht = Decimal("1000.00")
        vat = Decimal("200.00")
        ttc = compute_total_ttc(ht, vat)
        self.assertEqual(ttc, Decimal("1200.00"))

    def test_verify_invoice_arithmetic_valid(self):
        ht = Decimal("2500.00")
        rate = Decimal("0.20")
        vat = compute_vat_amount(ht, rate)
        ttc = compute_total_ttc(ht, vat)
        ok, errors = verify_invoice_arithmetic(ht, rate, vat, ttc)
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_verify_invoice_arithmetic_vat_error(self):
        ht = Decimal("2500.00")
        rate = Decimal("0.20")
        wrong_vat = Decimal("600.00")  # should be 500
        ttc = compute_total_ttc(ht, wrong_vat)
        ok, errors = verify_invoice_arithmetic(ht, rate, wrong_vat, ttc)
        self.assertFalse(ok)
        self.assertTrue(any("VAT" in e for e in errors))

    def test_verify_invoice_arithmetic_ttc_error(self):
        ht = Decimal("2500.00")
        rate = Decimal("0.20")
        vat = compute_vat_amount(ht, rate)  # 500.00
        wrong_ttc = Decimal("3100.00")  # should be 3000
        ok, errors = verify_invoice_arithmetic(ht, rate, vat, wrong_ttc)
        self.assertFalse(ok)
        self.assertTrue(any("TTC" in e for e in errors))

    def test_introduce_vat_error(self):
        ht = Decimal("1000.00")
        rate = Decimal("0.20")
        delta = Decimal("50.00")
        wrong_vat, wrong_ttc = introduce_vat_error(ht, rate, delta)
        self.assertEqual(wrong_vat, Decimal("250.00"))  # 200 + 50
        self.assertEqual(wrong_ttc, Decimal("1250.00"))  # 1000 + 250

    def test_introduce_ttc_error(self):
        ht = Decimal("1000.00")
        vat = Decimal("200.00")
        delta = Decimal("100.00")
        wrong_ttc = introduce_ttc_error(ht, vat, delta)
        self.assertEqual(wrong_ttc, Decimal("1300.00"))  # 1200 + 100

    def test_format_mad(self):
        val = Decimal("1250.00")
        formatted = format_mad(val)
        self.assertIn("MAD", formatted)
        self.assertIn("1", formatted)

    def test_all_vat_rates_produce_valid_arithmetic(self):
        from src.utils.config import VAT_RATES
        for rate_float in VAT_RATES:
            rate = Decimal(str(rate_float))
            ht = Decimal("3750.00")
            vat = compute_vat_amount(ht, rate)
            ttc = compute_total_ttc(ht, vat)
            ok, errors = verify_invoice_arithmetic(ht, rate, vat, ttc)
            self.assertTrue(ok, f"VAT rate {rate} failed: {errors}")


class TestBankStatementArithmetic(unittest.TestCase):
    """Tests for bank statement balance calculations."""

    def _make_txn(self, debit: str, credit: str) -> dict:
        return {
            "debit": Decimal(debit),
            "credit": Decimal(credit),
            "balance_after_transaction": Decimal("0"),
        }

    def test_compute_closing_balance_debits(self):
        opening = Decimal("10000.00")
        txns = [
            self._make_txn("500.00", "0"),
            self._make_txn("300.00", "0"),
        ]
        closing = compute_closing_balance(opening, txns)
        self.assertEqual(closing, Decimal("9200.00"))

    def test_compute_closing_balance_credits(self):
        opening = Decimal("5000.00")
        txns = [self._make_txn("0", "2000.00")]
        closing = compute_closing_balance(opening, txns)
        self.assertEqual(closing, Decimal("7000.00"))

    def test_compute_closing_balance_mixed(self):
        opening = Decimal("10000.00")
        txns = [
            self._make_txn("1000.00", "0"),
            self._make_txn("0", "5000.00"),
            self._make_txn("250.75", "0"),
        ]
        # 10000 - 1000 + 5000 - 250.75 = 13749.25
        closing = compute_closing_balance(opening, txns)
        self.assertEqual(closing, Decimal("13749.25"))

    def test_assign_running_balances(self):
        opening = Decimal("1000.00")
        txns = [
            {"debit": Decimal("200.00"), "credit": Decimal("0"), "balance_after_transaction": Decimal("0")},
            {"debit": Decimal("0"), "credit": Decimal("500.00"), "balance_after_transaction": Decimal("0")},
        ]
        assign_running_balances(opening, txns)
        self.assertEqual(txns[0]["balance_after_transaction"], Decimal("800.00"))
        self.assertEqual(txns[1]["balance_after_transaction"], Decimal("1300.00"))

    def test_verify_statement_balances_valid(self):
        opening = Decimal("5000.00")
        txns = [
            {"debit": Decimal("1000.00"), "credit": Decimal("0"),
             "balance_after_transaction": Decimal("4000.00"), "transaction_id": "T1"},
            {"debit": Decimal("0"), "credit": Decimal("2000.00"),
             "balance_after_transaction": Decimal("6000.00"), "transaction_id": "T2"},
        ]
        closing = Decimal("6000.00")
        ok, errors = verify_statement_balances(opening, txns, closing)
        self.assertTrue(ok, f"Errors: {errors}")

    def test_verify_statement_balances_invalid(self):
        opening = Decimal("5000.00")
        txns = [
            {"debit": Decimal("1000.00"), "credit": Decimal("0"),
             "balance_after_transaction": Decimal("5000.00"),  # WRONG: should be 4000
             "transaction_id": "T1"},
        ]
        closing = Decimal("4000.00")
        ok, errors = verify_statement_balances(opening, txns, closing)
        self.assertFalse(ok)
        self.assertTrue(len(errors) > 0)

    def test_verify_month_continuity(self):
        stmts = [
            {"opening_balance": Decimal("10000"), "closing_balance": Decimal("12000")},
            {"opening_balance": Decimal("12000"), "closing_balance": Decimal("11500")},
            {"opening_balance": Decimal("11500"), "closing_balance": Decimal("13000")},
        ]
        ok, errors = verify_month_continuity(stmts)
        self.assertTrue(ok, f"Errors: {errors}")

    def test_verify_month_continuity_broken(self):
        stmts = [
            {"opening_balance": Decimal("10000"), "closing_balance": Decimal("12000")},
            {"opening_balance": Decimal("11000"), "closing_balance": Decimal("11500")},  # broken
        ]
        ok, errors = verify_month_continuity(stmts)
        self.assertFalse(ok)
        self.assertTrue(len(errors) > 0)


class TestReconciliationRules(unittest.TestCase):
    """Tests for reconciliation scenario determination."""

    def _make_inv(self, doc_id: str, total_ttc: str, pm: str, pm_explicit: bool) -> dict:
        return {
            "document_id": doc_id,
            "total_ttc": total_ttc,
            "payment_method": pm,
            "payment_method_explicit": pm_explicit,
        }

    def _make_txn(self, txn_id: str, debit: str) -> dict:
        return {"transaction_id": txn_id, "debit": debit, "credit": "0"}

    def test_exact_match(self):
        inv = self._make_inv("INV-001", "1200.00", PAYMENT_METHOD_TRANSFER, True)
        txn = self._make_txn("TXN-001", "1200.00")
        rec = determine_reconciliation_status(inv, [txn], "EXACT_MATCH")
        self.assertEqual(rec["expected_status"], STATUS_MATCHED)
        self.assertEqual(rec["expected_paid_amount"], "1200.00")
        self.assertEqual(rec["expected_remaining_amount"], "0.00")

    def test_partial_match(self):
        inv = self._make_inv("INV-002", "2000.00", PAYMENT_METHOD_TRANSFER, True)
        txn = self._make_txn("TXN-002", "1000.00")
        rec = determine_reconciliation_status(inv, [txn], "PARTIAL_MATCH")
        self.assertEqual(rec["expected_status"], STATUS_PARTIAL)
        self.assertEqual(rec["expected_paid_amount"], "1000.00")
        self.assertEqual(rec["expected_remaining_amount"], "1000.00")

    def test_no_payment(self):
        inv = self._make_inv("INV-003", "3500.00", PAYMENT_METHOD_UNKNOWN, False)
        rec = determine_reconciliation_status(inv, [], "NO_PAYMENT")
        self.assertEqual(rec["expected_status"], STATUS_UNMATCHED)
        self.assertEqual(rec["expected_paid_amount"], "0.00")
        self.assertEqual(rec["expected_remaining_amount"], "3500.00")

    def test_cash_payment(self):
        inv = self._make_inv("INV-004", "5000.00", PAYMENT_METHOD_CASH, True)
        rec = determine_reconciliation_status(inv, [], "CASH_PAYMENT")
        self.assertEqual(rec["expected_status"], STATUS_NA)
        self.assertEqual(rec["expected_paid_amount"], "5000.00")
        self.assertEqual(rec["expected_remaining_amount"], "0.00")

    def test_ambiguous(self):
        inv = self._make_inv("INV-005", "1500.00", PAYMENT_METHOD_UNKNOWN, False)
        txn = self._make_txn("TXN-005", "1500.00")
        rec = determine_reconciliation_status(inv, [txn], "AMBIGUOUS")
        self.assertEqual(rec["expected_status"], STATUS_MANUAL)

    def test_grouped_payment(self):
        inv = self._make_inv("INV-006", "2000.00", PAYMENT_METHOD_TRANSFER, True)
        txn = {"transaction_id": "TXN-006", "debit": "4000.00", "credit": "0",
                "covers_invoices": ["INV-006", "INV-007"]}
        rec = determine_reconciliation_status(inv, [txn], "GROUPED_PAYMENT")
        self.assertEqual(rec["expected_status"], STATUS_MANUAL)

    def test_decoy_only(self):
        inv = self._make_inv("INV-007", "1800.00", PAYMENT_METHOD_UNKNOWN, False)
        rec = determine_reconciliation_status(inv, [], "DECOY_ONLY")
        self.assertEqual(rec["expected_status"], STATUS_UNMATCHED)

    def test_method_no_transaction(self):
        inv = self._make_inv("INV-008", "2500.00", PAYMENT_METHOD_CHEQUE, True)
        rec = determine_reconciliation_status(inv, [], "METHOD_NO_TRANSACTION")
        self.assertEqual(rec["expected_status"], STATUS_MANUAL)


class TestPaymentMethodRules(unittest.TestCase):
    """Tests for payment method classification rules."""

    def test_unknown_when_not_explicit(self):
        from src.accounting.validation_rules import validate_payment_method_rule
        inv = {
            "payment_method": PAYMENT_METHOD_UNKNOWN,
            "payment_method_explicit": False,
        }
        ok, msg = validate_payment_method_rule(inv)
        self.assertTrue(ok)

    def test_known_requires_explicit(self):
        from src.accounting.validation_rules import validate_payment_method_rule
        inv = {
            "payment_method": PAYMENT_METHOD_TRANSFER,
            "payment_method_explicit": False,
        }
        ok, msg = validate_payment_method_rule(inv)
        self.assertFalse(ok)

    def test_known_with_explicit_valid(self):
        from src.accounting.validation_rules import validate_payment_method_rule
        inv = {
            "payment_method": PAYMENT_METHOD_CASH,
            "payment_method_explicit": True,
        }
        ok, msg = validate_payment_method_rule(inv)
        self.assertTrue(ok)

    def test_cheque_explicit(self):
        from src.accounting.validation_rules import validate_payment_method_rule
        inv = {
            "payment_method": PAYMENT_METHOD_CHEQUE,
            "payment_method_explicit": True,
        }
        ok, msg = validate_payment_method_rule(inv)
        self.assertTrue(ok)


class TestIDGeneration(unittest.TestCase):
    """Tests for ID generation utilities."""

    def test_invoice_id_format(self):
        inv_id = make_invoice_id("TECHMA", "TECH-202601-1234")
        self.assertTrue(inv_id.startswith("EVAL-INV-"))
        self.assertIn("TECHMA", inv_id)

    def test_bank_statement_id_format(self):
        stmt_id = make_bank_statement_id(2026, 1)
        self.assertEqual(stmt_id, "STMT-2026-01")

    def test_transaction_id_format(self):
        txn_id = make_transaction_id("STMT-2026-01", 42)
        self.assertEqual(txn_id, "TXN-STMT-2026-01-0042")

    def test_training_id_format(self):
        train_id = make_training_id("INVOICE", 1)
        self.assertTrue(train_id.startswith("TRN-INV-"))

    def test_other_doc_id_format(self):
        other_id = make_other_doc_id("DEVIS", 1)
        self.assertIn("DEVIS", other_id)
        self.assertIn("EVAL-OTHER", other_id)

    def test_unique_invoice_ids(self):
        ids = [make_invoice_id("TECHMA", f"TECH-{i}") for i in range(100)]
        self.assertEqual(len(ids), len(set(ids)))


class TestInvoiceGeneration(unittest.TestCase):
    """Integration tests for invoice generation."""

    def setUp(self):
        from src.generators.invoice_generator import build_all_evaluation_invoices
        self.invoice_data = build_all_evaluation_invoices(seed=42)

    def test_correct_total_valid_invoices(self):
        from src.utils.config import NUM_VALID_INVOICES
        self.assertEqual(len(self.invoice_data["valid"]), NUM_VALID_INVOICES)

    def test_correct_total_inconsistent(self):
        from src.utils.config import NUM_INCONSISTENT_TOTAL_DOCS
        self.assertEqual(len(self.invoice_data["inconsistent"]), NUM_INCONSISTENT_TOTAL_DOCS)

    def test_correct_total_unreadable(self):
        from src.utils.config import NUM_UNREADABLE_DOCS
        self.assertEqual(len(self.invoice_data["unreadable"]), NUM_UNREADABLE_DOCS)

    def test_valid_invoices_arithmetic(self):
        for inv in self.invoice_data["valid"]:
            ht = Decimal(str(inv["total_ht"]))
            rate = Decimal(str(inv["vat_rate"]))
            vat = Decimal(str(inv["vat_amount"]))
            ttc = Decimal(str(inv["total_ttc"]))
            ok, errors = verify_invoice_arithmetic(ht, rate, vat, ttc)
            self.assertTrue(ok, f"Arithmetic failed for {inv['document_id']}: {errors}")

    def test_valid_invoices_dates(self):
        for inv in self.invoice_data["valid"]:
            inv_date = date.fromisoformat(inv["invoice_date"])
            due_date = date.fromisoformat(inv["due_date"])
            self.assertLessEqual(inv_date, due_date,
                                 f"Date error in {inv['document_id']}")

    def test_valid_invoices_currency(self):
        for inv in self.invoice_data["valid"]:
            self.assertEqual(inv["currency"], CURRENCY)

    def test_payment_method_explicit_rule(self):
        for inv in self.invoice_data["valid"]:
            pm = inv["payment_method"]
            explicit = inv["payment_method_explicit"]
            if pm != PAYMENT_METHOD_UNKNOWN:
                self.assertTrue(explicit,
                                f"Payment method {pm} set without explicit flag in {inv['document_id']}")

    def test_inconsistent_invoices_have_errors_documented(self):
        for inv in self.invoice_data["inconsistent"]:
            self.assertIn("expected_validation_error", inv)
            self.assertTrue(len(inv["expected_validation_error"]) > 10)

    def test_unreadable_invoices_marked(self):
        for inv in self.invoice_data["unreadable"]:
            self.assertEqual(inv["validity_reason"], "UNREADABLE")
            self.assertTrue(inv.get("hidden_from_pipeline"))

    def test_no_duplicate_document_ids(self):
        all_ids = (
            [i["document_id"] for i in self.invoice_data["valid"]] +
            [i["document_id"] for i in self.invoice_data["inconsistent"]] +
            [i["document_id"] for i in self.invoice_data["unreadable"]]
        )
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_reproducibility_same_seed(self):
        from src.generators.invoice_generator import build_all_evaluation_invoices
        data1 = build_all_evaluation_invoices(seed=42)
        data2 = build_all_evaluation_invoices(seed=42)
        ids1 = [i["document_id"] for i in data1["valid"]]
        ids2 = [i["document_id"] for i in data2["valid"]]
        self.assertEqual(ids1, ids2)

    def test_different_seeds_produce_different_data(self):
        from src.generators.invoice_generator import build_all_evaluation_invoices
        data1 = build_all_evaluation_invoices(seed=42)
        data2 = build_all_evaluation_invoices(seed=99)
        # Invoice numbers should differ (not just IDs)
        nums1 = [i["invoice_number"] for i in data1["valid"]]
        nums2 = [i["invoice_number"] for i in data2["valid"]]
        # At least some should differ
        self.assertNotEqual(nums1, nums2)


class TestBankStatementGeneration(unittest.TestCase):
    """Integration tests for bank statement generation."""

    def setUp(self):
        from src.generators.invoice_generator import build_all_evaluation_invoices
        from src.generators.bank_statement_generator import build_all_bank_statements
        self.invoice_data = build_all_evaluation_invoices(seed=42)
        self.statements, self.links = build_all_bank_statements(
            self.invoice_data["valid"], seed=42
        )

    def test_four_statements_generated(self):
        from src.utils.config import NUM_BANK_STATEMENTS
        self.assertEqual(len(self.statements), NUM_BANK_STATEMENTS)

    def test_statements_chronological(self):
        periods = [s["period_start"] for s in self.statements]
        self.assertEqual(periods, sorted(periods))

    def test_all_statement_balances_correct(self):
        for stmt in self.statements:
            opening = Decimal(stmt["opening_balance"])
            closing = Decimal(stmt["closing_balance"])
            txns = [
                {
                    "debit": Decimal(t["debit"]),
                    "credit": Decimal(t["credit"]),
                    "balance_after_transaction": Decimal(t["balance_after_transaction"]),
                    "transaction_id": t.get("transaction_id", "?"),
                }
                for t in stmt.get("transactions", [])
            ]
            ok, errors = verify_statement_balances(opening, txns, closing)
            self.assertTrue(ok, f"Balance error in {stmt['statement_id']}: {errors}")

    def test_month_continuity(self):
        stmt_dicts = [
            {
                "opening_balance": Decimal(s["opening_balance"]),
                "closing_balance": Decimal(s["closing_balance"]),
            }
            for s in self.statements
        ]
        ok, errors = verify_month_continuity(stmt_dicts)
        self.assertTrue(ok, f"Continuity errors: {errors}")

    def test_no_duplicate_transaction_ids(self):
        all_ids = []
        for stmt in self.statements:
            for txn in stmt.get("transactions", []):
                all_ids.append(txn["transaction_id"])
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_all_statements_use_mad(self):
        for stmt in self.statements:
            self.assertEqual(stmt["currency"], CURRENCY)


class TestTrainingDataset(unittest.TestCase):
    """Tests for training dataset generation."""

    def setUp(self):
        from src.generators.training_dataset_generator import build_training_dataset
        self.samples = build_training_dataset(seed=42, n_per_class=50)  # Faster test

    def test_correct_class_distribution(self):
        from collections import Counter
        counts = Counter(s["document_type"] for s in self.samples)
        self.assertEqual(counts["INVOICE"], 50)
        self.assertEqual(counts["BANK_STATEMENT"], 50)
        self.assertEqual(counts["OTHER"], 50)

    def test_all_samples_have_text(self):
        for s in self.samples:
            self.assertIn("extracted_text", s)
            self.assertGreater(len(s["extracted_text"]), 10, f"Empty text for {s['document_id']}")

    def test_all_samples_have_ids(self):
        for s in self.samples:
            self.assertIn("document_id", s)
            self.assertTrue(s["document_id"].startswith("TRN-"))

    def test_no_duplicate_training_ids(self):
        ids = [s["document_id"] for s in self.samples]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_overlap_with_evaluation_ids(self):
        from src.generators.invoice_generator import build_all_evaluation_invoices
        eval_data = build_all_evaluation_invoices(seed=42)
        eval_ids = set(
            [i["document_id"] for i in eval_data["valid"]] +
            [i["document_id"] for i in eval_data["inconsistent"]] +
            [i["document_id"] for i in eval_data["unreadable"]]
        )
        train_ids = {s["document_id"] for s in self.samples}
        overlap = eval_ids & train_ids
        self.assertEqual(len(overlap), 0, f"Overlap found: {overlap}")

    def test_reproducibility(self):
        from src.generators.training_dataset_generator import build_training_dataset
        s1 = build_training_dataset(seed=42, n_per_class=10)
        s2 = build_training_dataset(seed=42, n_per_class=10)
        ids1 = [s["document_id"] for s in s1]
        ids2 = [s["document_id"] for s in s2]
        self.assertEqual(ids1, ids2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
