"""
SmartCompta AI — Consistency Checker
Cross-checks relationships between invoices, transactions and reconciliation records.
"""

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, Any, List, Tuple

from src.utils.config import EVAL_GROUND_TRUTH_DIR
from src.validation.dataset_validator import ValidationResult


class ConsistencyChecker:
    """
    Performs deep cross-document consistency checks.
    Verifies that every reconciliation relationship is internally consistent.
    """

    def __init__(self):
        self.result = ValidationResult()
        self.gt_dir = Path(EVAL_GROUND_TRUTH_DIR)

    def check_all(self) -> ValidationResult:
        """Run all consistency checks."""
        print("\n=== Running Consistency Checks ===\n")
        self._load_data()
        self._check_invoice_uniqueness()
        self._check_reconciliation_amounts()
        self._check_payment_method_vs_scenario()
        self._check_no_fabricated_matches()
        return self.result

    def _load_data(self):
        try:
            with open(self.gt_dir / "evaluation_invoices_ground_truth.json", encoding="utf-8") as f:
                self.invoices = json.load(f)
        except Exception:
            self.invoices = []
            self.result.warn("Could not load invoice ground truth")

        try:
            with open(self.gt_dir / "bank_transactions_ground_truth.json", encoding="utf-8") as f:
                self.statements = json.load(f)
        except Exception:
            self.statements = []
            self.result.warn("Could not load bank GT")

        try:
            with open(self.gt_dir / "reconciliation_ground_truth.json", encoding="utf-8") as f:
                self.recon = json.load(f)
        except Exception:
            self.recon = []
            self.result.warn("Could not load reconciliation GT")

        # Build lookups
        self.invoice_map = {i["document_id"]: i for i in self.invoices}
        self.txn_map = {}
        for stmt in self.statements:
            for txn in stmt.get("transactions", []):
                self.txn_map[txn["transaction_id"]] = txn

    def _check_invoice_uniqueness(self):
        """Check invoice numbers are unique per supplier."""
        seen = {}  # (supplier_identifier, invoice_number) → document_id
        for inv in self.invoices:
            if not inv.get("is_valid"):
                continue
            key = (inv.get("supplier_identifier", ""), inv.get("invoice_number", ""))
            if key in seen:
                self.result.fail(
                    f"Duplicate invoice number '{inv['invoice_number']}' for supplier "
                    f"'{inv['supplier_identifier']}': {seen[key]} and {inv['document_id']}"
                )
            else:
                seen[key] = inv["document_id"]
                self.result.ok(f"Invoice number unique: {inv.get('invoice_number','?')}")

    def _check_reconciliation_amounts(self):
        """
        Verify that partial match amounts are consistent with actual transaction amounts.
        """
        for rec in self.recon:
            status = rec.get("expected_status", "")
            inv_id = rec.get("invoice_id", "")

            if status == "PARTIALLY_MATCHED":
                inv = self.invoice_map.get(inv_id)
                if not inv:
                    self.result.warn(f"Invoice not found for reconciliation: {inv_id}")
                    continue
                try:
                    total_ttc = Decimal(str(inv["total_ttc"]))
                    paid = Decimal(str(rec["expected_paid_amount"]))
                    remaining = Decimal(str(rec["expected_remaining_amount"]))

                    expected_remaining = total_ttc - paid
                    if abs(remaining - expected_remaining) < Decimal("0.01"):
                        self.result.ok(f"Partial match amounts consistent: {inv_id}")
                    else:
                        self.result.fail(
                            f"Partial match amount inconsistency for {inv_id}: "
                            f"TTC={total_ttc}, paid={paid}, remaining={remaining}, "
                            f"expected remaining={expected_remaining}"
                        )
                except (InvalidOperation, KeyError) as e:
                    self.result.fail(f"Partial amount check failed for {inv_id}: {e}")

    def _check_payment_method_vs_scenario(self):
        """
        Verify that cash invoices don't require bank transactions,
        and that UNKNOWN payment method is not marked as MATCHED.
        """
        for rec in self.recon:
            inv_id = rec.get("invoice_id", "")
            inv = self.invoice_map.get(inv_id)
            if not inv:
                continue

            status = rec.get("expected_status", "")
            pm = inv.get("payment_method", "")
            scenario = inv.get("scenario_tag", "")

            # Cash payments should be NOT_APPLICABLE
            if pm == "CASH" and inv.get("payment_method_explicit"):
                if status == "NOT_APPLICABLE":
                    self.result.ok(f"Cash payment correctly marked NOT_APPLICABLE: {inv_id}")
                else:
                    self.result.fail(
                        f"Cash invoice {inv_id} has status {status} instead of NOT_APPLICABLE"
                    )

            # Decoy scenarios must NOT be MATCHED
            if scenario == "DECOY_ONLY":
                if status in {"UNMATCHED", "MANUAL_REVIEW"}:
                    self.result.ok(f"Decoy scenario correctly unmatched: {inv_id}")
                else:
                    self.result.fail(
                        f"Decoy invoice {inv_id} incorrectly marked as {status}"
                    )

    def _check_no_fabricated_matches(self):
        """
        Verify that every MATCHED and PARTIALLY_MATCHED transaction reference
        actually exists in bank statements and has the expected debit amount.
        """
        for rec in self.recon:
            status = rec.get("expected_status", "")
            if status not in {"MATCHED", "PARTIALLY_MATCHED"}:
                continue

            inv_id = rec.get("invoice_id", "")
            inv = self.invoice_map.get(inv_id)
            if not inv:
                self.result.fail(f"Reconciliation references unknown invoice: {inv_id}")
                continue

            for txn_id in rec.get("related_transaction_ids", []):
                txn = self.txn_map.get(txn_id)
                if not txn:
                    self.result.fail(f"Fabricated transaction reference {txn_id} for invoice {inv_id}")
                    continue

                # Verify amount consistency between transaction and reconciliation record
                txn_debit = Decimal(str(txn.get("debit", "0")))
                if status == "MATCHED":
                    inv_ttc = Decimal(str(inv.get("total_ttc", "0")))
                    if txn_debit == inv_ttc:
                        self.result.ok(f"Matched transaction amount matches invoice TTC: {txn_id} ({txn_debit} MAD)")
                    else:
                        self.result.fail(
                            f"Matched transaction debit ({txn_debit}) differs from invoice TTC ({inv_ttc}) for {inv_id}"
                        )
                elif status == "PARTIALLY_MATCHED":
                    expected_paid = Decimal(str(rec.get("expected_paid_amount", "0")))
                    if txn_debit == expected_paid:
                        self.result.ok(f"Partial transaction amount matches expected paid: {txn_id} ({txn_debit} MAD)")
                    else:
                        self.result.fail(
                            f"Partial transaction debit ({txn_debit}) differs from expected paid ({expected_paid}) for {inv_id}"
                        )
