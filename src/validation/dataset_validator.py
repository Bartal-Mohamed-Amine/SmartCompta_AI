"""
SmartCompta AI — Dataset Validator
Performs all mandatory validation checks after generation.
"""

import json
import csv
from decimal import Decimal, InvalidOperation
from datetime import date
from pathlib import Path
from typing import Dict, Any, List, Tuple

from src.utils.config import (
    EVAL_GROUND_TRUTH_DIR, EVAL_MANIFESTS_DIR,
    EVAL_INVOICE_PDF_DIR, EVAL_INVOICE_IMG_DIR,
    EVAL_BANK_PDF_DIR, EVAL_BANK_IMG_DIR,
    EVAL_OTHER_DIR, TRAIN_LABELS_DIR, TRAIN_MANIFESTS_DIR,
    NUM_VALID_INVOICES, NUM_INVALID_INVOICES,
    NUM_NON_ACCOUNTING_DOCS, NUM_INCONSISTENT_TOTAL_DOCS, NUM_UNREADABLE_DOCS,
    NUM_BANK_STATEMENTS,
    PAYMENT_METHOD_UNKNOWN, PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE, PAYMENT_METHOD_TRANSFER,
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED, STATUS_MANUAL, STATUS_NA,
    CURRENCY,
)
from src.accounting.invoice_rules import compute_vat_amount, compute_total_ttc, round2
from src.accounting.transaction_rules import verify_statement_balances, verify_month_continuity


class ValidationResult:
    def __init__(self):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.checks_passed: int = 0
        self.checks_failed: int = 0

    def ok(self, msg: str):
        self.checks_passed += 1

    def fail(self, msg: str):
        self.errors.append(msg)
        self.checks_failed += 1

    def warn(self, msg: str):
        self.warnings.append(msg)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            f"Validation Summary:",
            f"  Checks passed : {self.checks_passed}",
            f"  Checks failed : {self.checks_failed}",
            f"  Warnings      : {len(self.warnings)}",
        ]
        if self.errors:
            lines.append("\nFailed checks:")
            for e in self.errors:
                lines.append(f"  [FAIL] {e}")
        if self.warnings:
            lines.append("\nWarnings:")
            for w in self.warnings:
                lines.append(f"  [WARN] {w}")
        return "\n".join(lines)


class DatasetValidator:
    """Validates all generated dataset files for correctness."""

    def __init__(self):
        self.result = ValidationResult()
        self.gt_dir = Path(EVAL_GROUND_TRUTH_DIR)
        self.manifest_dir = Path(EVAL_MANIFESTS_DIR)

    def validate_all(self) -> ValidationResult:
        """Run all mandatory validation checks."""
        print("\n=== Running Dataset Validation ===\n")
        self._validate_ground_truth_files_exist()
        self._validate_invoice_ground_truth()
        self._validate_bank_ground_truth()
        self._validate_reconciliation_ground_truth()
        self._validate_manifest()
        self._validate_file_existence()
        self._validate_training_dataset()
        return self.result

    # ─── Ground Truth File Existence ─────────────────────────────────────────

    def _validate_ground_truth_files_exist(self):
        required = [
            "evaluation_invoices_ground_truth.json",
            "bank_transactions_ground_truth.json",
            "reconciliation_ground_truth.json",
        ]
        for fname in required:
            fpath = self.gt_dir / fname
            if fpath.exists():
                self.result.ok(f"Ground truth file exists: {fname}")
            else:
                self.result.fail(f"Missing ground truth file: {fname}")

    # ─── Invoice Ground Truth Validation ─────────────────────────────────────

    def _validate_invoice_ground_truth(self):
        fpath = self.gt_dir / "evaluation_invoices_ground_truth.json"
        if not fpath.exists():
            return

        with open(fpath, encoding="utf-8") as f:
            invoices = json.load(f)

        total = len(invoices)
        expected_total = NUM_VALID_INVOICES + NUM_INVALID_INVOICES
        if total == expected_total:
            self.result.ok(f"Total evaluation cases: {total} (expected {expected_total})")
        else:
            self.result.fail(f"Expected {expected_total} evaluation cases, found {total}")

        # Count by category
        valid_count = sum(1 for i in invoices if i.get("is_valid") and i.get("expected_class") != "OTHER")
        invalid_count = sum(1 for i in invoices if not i.get("is_valid") or i.get("expected_class") == "OTHER")
        non_accounting = sum(1 for i in invoices if "NON_ACCOUNTING" in i.get("scenario_tag", ""))
        inconsistent = sum(1 for i in invoices if "INCONS" in i.get("document_id", ""))
        unreadable = sum(1 for i in invoices if "UNREAD" in i.get("document_id", ""))

        # Valid count
        if valid_count == NUM_VALID_INVOICES:
            self.result.ok(f"Valid invoice count: {valid_count}")
        else:
            self.result.fail(f"Expected {NUM_VALID_INVOICES} valid invoices, found {valid_count}")

        # Invalid distribution
        if non_accounting == NUM_NON_ACCOUNTING_DOCS:
            self.result.ok(f"Non-accounting documents: {non_accounting}")
        else:
            self.result.fail(f"Expected {NUM_NON_ACCOUNTING_DOCS} non-accounting docs, found {non_accounting}")

        if inconsistent == NUM_INCONSISTENT_TOTAL_DOCS:
            self.result.ok(f"Inconsistent total documents: {inconsistent}")
        else:
            self.result.fail(f"Expected {NUM_INCONSISTENT_TOTAL_DOCS} inconsistent docs, found {inconsistent}")

        if unreadable == NUM_UNREADABLE_DOCS:
            self.result.ok(f"Unreadable documents: {unreadable}")
        else:
            self.result.fail(f"Expected {NUM_UNREADABLE_DOCS} unreadable docs, found {unreadable}")

        # Check unique document_ids
        doc_ids = [i["document_id"] for i in invoices]
        if len(doc_ids) == len(set(doc_ids)):
            self.result.ok("All document IDs are unique")
        else:
            self.result.fail(f"Duplicate document IDs found: {len(doc_ids) - len(set(doc_ids))} duplicates")

        # For each valid invoice: check arithmetic
        for inv in invoices:
            if not inv.get("is_valid"):
                continue
            self._check_invoice_arithmetic(inv)
            self._check_payment_method_rule(inv)
            self._check_date_ordering(inv)

        # For inconsistent invoices: check that errors ARE present
        for inv in invoices:
            if "INCONS" in inv.get("document_id", ""):
                self._check_inconsistency_documented(inv)

        # For unreadable: check marked as UNREADABLE
        for inv in invoices:
            if "UNREAD" in inv.get("document_id", ""):
                if inv.get("validity_reason") == "UNREADABLE":
                    self.result.ok(f"Unreadable invoice correctly marked: {inv['document_id']}")
                else:
                    self.result.fail(f"Unreadable invoice not marked: {inv['document_id']}")

    def _check_invoice_arithmetic(self, inv: Dict):
        try:
            total_ht = Decimal(str(inv["total_ht"]))
            vat_rate = Decimal(str(inv["vat_rate"]))
            vat_amount = Decimal(str(inv["vat_amount"]))
            total_ttc = Decimal(str(inv["total_ttc"]))

            expected_vat = compute_vat_amount(total_ht, vat_rate)
            expected_ttc = compute_total_ttc(total_ht, expected_vat)

            if expected_vat == vat_amount:
                self.result.ok(f"VAT arithmetic OK: {inv['document_id']}")
            else:
                self.result.fail(f"VAT error in {inv['document_id']}: expected {expected_vat}, got {vat_amount}")

            if expected_ttc == total_ttc:
                self.result.ok(f"TTC arithmetic OK: {inv['document_id']}")
            else:
                self.result.fail(f"TTC error in {inv['document_id']}: expected {expected_ttc}, got {total_ttc}")

        except (InvalidOperation, KeyError, TypeError) as e:
            self.result.fail(f"Arithmetic check failed for {inv.get('document_id','?')}: {e}")

    def _check_payment_method_rule(self, inv: Dict):
        pm = inv.get("payment_method", "")
        explicit = inv.get("payment_method_explicit", False)
        valid_methods = {PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE, PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN}

        if pm not in valid_methods:
            self.result.fail(f"Invalid payment_method '{pm}' in {inv.get('document_id','?')}")
            return

        if pm != PAYMENT_METHOD_UNKNOWN and not explicit:
            self.result.fail(
                f"Payment method '{pm}' set without explicit statement in {inv.get('document_id','?')}"
            )
        else:
            self.result.ok(f"Payment method rule OK: {inv.get('document_id','?')}")

    def _check_date_ordering(self, inv: Dict):
        try:
            inv_date = date.fromisoformat(str(inv["invoice_date"]))
            due_date = date.fromisoformat(str(inv["due_date"]))
            if inv_date <= due_date:
                self.result.ok(f"Date ordering OK: {inv['document_id']}")
            else:
                self.result.fail(f"invoice_date after due_date in {inv['document_id']}: {inv_date} > {due_date}")
        except Exception as e:
            self.result.fail(f"Date check failed for {inv.get('document_id','?')}: {e}")

    def _check_inconsistency_documented(self, inv: Dict):
        if inv.get("expected_validation_error"):
            self.result.ok(f"Inconsistency documented: {inv['document_id']}")
        else:
            self.result.fail(f"Missing expected_validation_error for inconsistent doc: {inv['document_id']}")

    # ─── Bank Statement Validation ────────────────────────────────────────────

    def _validate_bank_ground_truth(self):
        fpath = self.gt_dir / "bank_transactions_ground_truth.json"
        if not fpath.exists():
            return

        with open(fpath, encoding="utf-8") as f:
            statements = json.load(f)

        # Count statements
        if len(statements) == NUM_BANK_STATEMENTS:
            self.result.ok(f"Bank statement count: {len(statements)}")
        else:
            self.result.fail(f"Expected {NUM_BANK_STATEMENTS} statements, found {len(statements)}")

        # Chronological order
        try:
            periods = [(s["period_start"], s["statement_id"]) for s in statements]
            sorted_periods = sorted(periods)
            if periods == sorted_periods:
                self.result.ok("Bank statements are in chronological order")
            else:
                self.result.fail("Bank statements are NOT in chronological order")
        except KeyError:
            self.result.warn("Could not check chronological order (missing fields)")

        # Balance checks per statement
        for stmt in statements:
            self._check_statement_balances(stmt)

        # Month-to-month continuity
        if len(statements) >= 2:
            stmt_dicts = [{"closing_balance": Decimal(s["closing_balance"]),
                           "opening_balance": Decimal(s["opening_balance"])} for s in statements]
            ok, errors = verify_month_continuity(stmt_dicts)
            if ok:
                self.result.ok("Month-to-month balance continuity OK")
            else:
                for e in errors:
                    self.result.fail(e)

        # Unique transaction IDs across all statements
        all_txn_ids = []
        for stmt in statements:
            for txn in stmt.get("transactions", []):
                all_txn_ids.append(txn.get("transaction_id", ""))

        if len(all_txn_ids) == len(set(all_txn_ids)):
            self.result.ok(f"All transaction IDs are unique ({len(all_txn_ids)} total)")
        else:
            self.result.fail(f"Duplicate transaction IDs found")

        # Currency consistency
        for stmt in statements:
            if stmt.get("currency") == CURRENCY:
                self.result.ok(f"Currency OK: {stmt['statement_id']}")
            else:
                self.result.fail(f"Wrong currency in {stmt.get('statement_id','?')}: {stmt.get('currency')}")

    def _check_statement_balances(self, stmt: Dict):
        try:
            opening = Decimal(stmt["opening_balance"])
            closing = Decimal(stmt["closing_balance"])
            txns = stmt.get("transactions", [])

            txns_dec = []
            for t in txns:
                txns_dec.append({
                    "debit": Decimal(t["debit"]),
                    "credit": Decimal(t["credit"]),
                    "balance_after_transaction": Decimal(t["balance_after_transaction"]),
                    "transaction_id": t.get("transaction_id", "?"),
                })

            ok, errors = verify_statement_balances(opening, txns_dec, closing)
            if ok:
                self.result.ok(f"Balance consistency OK: {stmt['statement_id']}")
            else:
                for e in errors:
                    self.result.fail(f"Balance error in {stmt['statement_id']}: {e}")
        except (InvalidOperation, KeyError, TypeError) as e:
            self.result.fail(f"Balance check failed for {stmt.get('statement_id','?')}: {e}")

    # ─── Reconciliation Validation ────────────────────────────────────────────

    def _validate_reconciliation_ground_truth(self):
        fpath = self.gt_dir / "reconciliation_ground_truth.json"
        if not fpath.exists():
            return

        with open(fpath, encoding="utf-8") as f:
            records = json.load(f)

        txn_gt_path = self.gt_dir / "bank_transactions_ground_truth.json"
        if not txn_gt_path.exists():
            self.result.warn("Cannot validate reconciliation references: bank GT missing")
            return

        with open(txn_gt_path, encoding="utf-8") as f:
            statements = json.load(f)

        all_txn_ids = set()
        for stmt in statements:
            for txn in stmt.get("transactions", []):
                all_txn_ids.add(txn.get("transaction_id", ""))

        valid_statuses = {STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED, STATUS_MANUAL, STATUS_NA}

        for rec in records:
            # Check status is valid
            status = rec.get("expected_status", "")
            if status in valid_statuses:
                self.result.ok(f"Valid status '{status}' for {rec.get('invoice_id','?')}")
            else:
                self.result.fail(f"Invalid status '{status}' for {rec.get('invoice_id','?')}")

            # Check referenced transactions exist
            for txn_id in rec.get("related_transaction_ids", []):
                if txn_id in all_txn_ids:
                    self.result.ok(f"Transaction reference valid: {txn_id}")
                else:
                    self.result.fail(f"Referenced transaction not found: {txn_id}")

            # Check partial payment amounts
            if status == STATUS_PARTIAL:
                try:
                    paid = Decimal(str(rec.get("expected_paid_amount", "0")))
                    remaining = Decimal(str(rec.get("expected_remaining_amount", "0")))
                    if paid > 0 and remaining >= 0:
                        self.result.ok(f"Partial match amounts OK: {rec.get('invoice_id','?')}")
                    else:
                        self.result.warn(f"Suspicious partial amounts for {rec.get('invoice_id','?')}: paid={paid}, remaining={remaining}")
                except InvalidOperation:
                    self.result.fail(f"Invalid amounts in reconciliation for {rec.get('invoice_id','?')}")

    # ─── Manifest Validation ─────────────────────────────────────────────────

    def _validate_manifest(self):
        fpath = self.manifest_dir / "evaluation_manifest.csv"
        if not fpath.exists():
            self.result.fail("Missing evaluation_manifest.csv")
            return

        with open(fpath, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.result.ok(f"Manifest readable: {len(rows)} rows")

        required_fields = [
            "document_id", "expected_class", "expected_validity",
            "expected_reconciliation_status", "image_quality",
        ]
        for field in required_fields:
            if field in (rows[0].keys() if rows else []):
                self.result.ok(f"Manifest field present: {field}")
            else:
                self.result.fail(f"Manifest missing field: {field}")

        # Check no duplicate document_ids
        doc_ids = [r["document_id"] for r in rows]
        if len(doc_ids) == len(set(doc_ids)):
            self.result.ok("Manifest document IDs are unique")
        else:
            self.result.fail("Duplicate document IDs in manifest")

    # ─── File Existence Validation ────────────────────────────────────────────

    def _validate_file_existence(self):
        """Verify that all files referenced in manifest actually exist."""
        fpath = self.manifest_dir / "evaluation_manifest.csv"
        if not fpath.exists():
            return

        with open(fpath, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        missing_pdfs = 0
        missing_imgs = 0
        found_pdfs = 0
        found_imgs = 0

        for row in rows:
            pdf_name = row.get("pdf_filename", "")
            img_name = row.get("image_filename", "")
            doc_type = row.get("expected_class", "")

            # Determine PDF directory
            if doc_type == "BANK_STATEMENT":
                pdf_dir = Path(EVAL_BANK_PDF_DIR)
                img_dir = Path(EVAL_BANK_IMG_DIR)
            elif doc_type == "OTHER":
                pdf_dir = Path(EVAL_OTHER_DIR)
                img_dir = Path(EVAL_OTHER_DIR)
            else:
                pdf_dir = Path(EVAL_INVOICE_PDF_DIR)
                img_dir = Path(EVAL_INVOICE_IMG_DIR)

            if pdf_name and (pdf_dir / pdf_name).exists():
                found_pdfs += 1
            elif pdf_name:
                missing_pdfs += 1

            if img_name and (img_dir / img_name).exists():
                found_imgs += 1
            elif img_name:
                missing_imgs += 1

        if missing_pdfs == 0:
            self.result.ok(f"All {found_pdfs} PDF files exist")
        else:
            self.result.fail(f"{missing_pdfs} missing PDF files ({found_pdfs} found)")

        if missing_imgs == 0:
            self.result.ok(f"All {found_imgs} image files exist")
        else:
            self.result.fail(f"{missing_imgs} missing image files ({found_imgs} found)")

    # ─── Training Dataset Validation ─────────────────────────────────────────

    def _validate_training_dataset(self):
        labels_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
        if not labels_path.exists():
            self.result.warn("training_labels.csv not found — skipping training validation")
            return

        with open(labels_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Check class distribution
        from collections import Counter
        class_counts = Counter(r.get("document_type", "") for r in rows)
        for cls in ["INVOICE", "BANK_STATEMENT", "OTHER"]:
            count = class_counts.get(cls, 0)
            if count >= 100:
                self.result.ok(f"Training class '{cls}': {count} samples (≥100)")
            else:
                self.result.fail(f"Training class '{cls}' has only {count} samples (need ≥100)")

        # Check no overlap with evaluation
        gt_path = self.gt_dir / "evaluation_invoices_ground_truth.json"
        if gt_path.exists():
            with open(gt_path, encoding="utf-8") as f:
                eval_docs = json.load(f)
            eval_ids = {d["document_id"] for d in eval_docs}
            train_ids = {r["document_id"] for r in rows}
            overlap = eval_ids & train_ids
            if not overlap:
                self.result.ok("No overlap between training and evaluation IDs")
            else:
                self.result.fail(f"Training/evaluation overlap detected: {overlap}")

        # Check unique training IDs
        train_ids_list = [r["document_id"] for r in rows]
        if len(train_ids_list) == len(set(train_ids_list)):
            self.result.ok(f"All {len(train_ids_list)} training IDs are unique")
        else:
            self.result.fail("Duplicate training document IDs found")
