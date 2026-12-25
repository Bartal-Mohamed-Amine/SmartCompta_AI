"""
SmartCompta AI — Real Post-Hoc Evaluation Scorer
Conforms strictly to Charter Annex A and Zero-Fakery Protocol:
- Supports both 'eval' and 'dev' datasets.
- Scores predictions against ground truth AFTER predictions are saved.
- Uses strict financial number normalizer (fails non-matching on malformed numbers).
- Reports explicit numerators and denominators for every metric.
"""

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any, Optional

from src.utils.config import get_dataset_paths
from src.utils.number_normalizer import normalize_number, NumberNormalizationError


def _clean_num(val: Any) -> Optional[Decimal]:
    """Parse number strictly using normalize_number; returns None if unparseable."""
    if val is None:
        return None
    try:
        return normalize_number(val)
    except NumberNormalizationError:
        return None


def _normalize_str(s: Any) -> str:
    if not s:
        return ""
    return re.sub(r"[^A-Za-z0-9]", "", str(s).upper())


class Scorer:
    """Independent evaluation scorer evaluating predictions against ground-truth keys."""

    def __init__(
        self,
        ground_truth_dir: Optional[Path] = None,
        dataset: str = "eval",
    ):
        paths = get_dataset_paths(dataset)
        self.dataset = dataset
        self.gt_dir = Path(ground_truth_dir or paths["ground_truth_dir"])
        self.invoices_gt = self._load_json("evaluation_invoices_ground_truth.json")
        self.recon_gt = self._load_json("reconciliation_ground_truth.json")
        self.bank_gt = self._load_json("bank_transactions_ground_truth.json")

        self.inv_gt_by_id = {inv["document_id"]: inv for inv in self.invoices_gt}
        self.recon_gt_by_id = {r["invoice_id"]: r for r in self.recon_gt}

    def _load_json(self, filename: str) -> List[Dict]:
        p = self.gt_dir / filename
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def score_single_case(
        self,
        prediction: Dict[str, Any],
        ground_truth_inv: Dict[str, Any],
        ground_truth_recon: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Score a single prediction against ground truth after the fact.
        Returns per-field checks, overall correctness, failing step, and failure reason.
        """
        is_valid = ground_truth_inv.get("is_valid", True)
        validity_reason = ground_truth_inv.get("validity_reason", "OK")

        expected_category = "OK"
        if not is_valid:
            if "NON_ACCOUNTING" in validity_reason:
                expected_category = "NON_ACCOUNTING"
            elif "ARITHMETIC_ERROR" in validity_reason:
                expected_category = "ARITHMETIC_ERROR"
            elif "UNREADABLE" in validity_reason:
                expected_category = "UNREADABLE"
            else:
                expected_category = validity_reason

        # ─── CASE TYPE: INVALID DOCUMENT ──────────────────────────────────────
        if not is_valid:
            outcome = prediction.get("outcome", "")
            step = prediction.get("step_completed", "")
            pred_category = str(prediction.get("refusal_category") or "")
            refusal_reason = str(prediction.get("refusal_reason") or "")

            if not pred_category and prediction.get("is_valid") is False:
                pred_category = str(prediction.get("refusal_reason") or "")

            is_refused = (
                outcome in ("REFUSED", "REFUSED_ARITHMETIC_ERROR", "MANUAL_REVIEW", "ESCALATED")
                or step in ("RECOGNIZE", "VALIDATE")
                or prediction.get("is_valid") is False
                or "REFUSED" in outcome
            )

            category_matches = False
            if expected_category in pred_category or expected_category in refusal_reason.upper():
                category_matches = True
            elif expected_category == "NON_ACCOUNTING" and (
                prediction.get("document_type") == "OTHER"
                or (outcome == "REFUSED" and step == "RECOGNIZE" and pred_category not in ("UNREADABLE", "LOW_CONFIDENCE", "OCR_UNAVAILABLE"))
            ):
                category_matches = True
            elif expected_category == "ARITHMETIC_ERROR" and (
                outcome == "REFUSED_ARITHMETIC_ERROR" or step == "VALIDATE"
            ):
                category_matches = True
            elif expected_category == "UNREADABLE" and (
                "UNREADABLE" in refusal_reason.upper() or pred_category == "UNREADABLE"
            ):
                category_matches = True

            correct = is_refused and category_matches
            failing_step = None if correct else (step or "RECOGNIZE")
            failure_reason = None
            if not correct:
                if not is_refused:
                    failure_reason = f"Invalid document was not refused (outcome={outcome}, step={step})"
                else:
                    failure_reason = (
                        f"Refusal category mismatch: expected {expected_category}, "
                        f"got category='{pred_category}' reason='{refusal_reason}'"
                    )

            return {
                "is_valid_case": False,
                "expected_category": expected_category,
                "predicted_outcome": outcome,
                "is_refused": is_refused,
                "category_matches": category_matches,
                "correct": correct,
                "failing_step": failing_step,
                "failure_reason": failure_reason,
                "doc_type_correct": (
                    (prediction.get("document_type") == "OTHER" or (outcome == "REFUSED" and step == "RECOGNIZE" and "NON_ACCOUNTING" in pred_category))
                    if expected_category == "NON_ACCOUNTING"
                    else (outcome == "REFUSED_ARITHMETIC_ERROR" or prediction.get("document_type") == "INVOICE")
                    if expected_category == "ARITHMETIC_ERROR"
                    else (is_refused and category_matches)
                ),
                "field_checks": {},
                "reconciliation_correct": False,
            }

        # ─── CASE TYPE: VALID INVOICE ─────────────────────────────────────────
        extracted = prediction.get("extracted", {})
        if not extracted and "supplier_name" in prediction:
            extracted = prediction

        recon = prediction.get("reconciliation", {})
        if not recon and "reconciliation_status" in prediction:
            recon = prediction

        outcome = prediction.get("outcome", "")
        if outcome in ("REFUSED", "ERROR"):
            pred_doc_type = prediction.get("document_type", "UNKNOWN")
        else:
            pred_doc_type = prediction.get("document_type") or extracted.get("document_type") or (
                "INVOICE" if prediction.get("step_completed") in ("VALIDATE", "RECONCILE") else "UNKNOWN"
            )
        doc_type_ok = (pred_doc_type == "INVOICE")

        field_checks: Dict[str, bool] = {}

        exp_sup = _normalize_str(ground_truth_inv.get("supplier_name", ""))
        pred_sup = _normalize_str(extracted.get("supplier_name", ""))
        sup_ok = bool(exp_sup and pred_sup and (exp_sup in pred_sup or pred_sup in exp_sup or exp_sup[:6] in pred_sup))
        field_checks["supplier_name"] = sup_ok

        exp_num = _normalize_str(ground_truth_inv.get("invoice_number", ""))
        pred_num = _normalize_str(extracted.get("invoice_number", ""))
        num_ok = bool(exp_num and pred_num and (exp_num == pred_num or exp_num in pred_num or pred_num in exp_num))
        field_checks["invoice_number"] = num_ok

        exp_date = str(ground_truth_inv.get("invoice_date", "")).strip()
        pred_date = str(extracted.get("invoice_date", "")).strip()
        date_ok = bool(exp_date and pred_date == exp_date)
        field_checks["invoice_date"] = date_ok

        exp_ht = _clean_num(ground_truth_inv.get("total_ht"))
        pred_ht = _clean_num(extracted.get("total_ht"))
        ht_ok = (exp_ht is not None and pred_ht is not None and abs(exp_ht - pred_ht) <= Decimal("0.05"))
        field_checks["total_ht"] = ht_ok

        exp_vat = _clean_num(ground_truth_inv.get("vat_amount"))
        pred_vat = _clean_num(extracted.get("vat_amount"))
        vat_ok = (exp_vat is not None and pred_vat is not None and abs(exp_vat - pred_vat) <= Decimal("0.05"))
        field_checks["vat_amount"] = vat_ok

        exp_ttc = _clean_num(ground_truth_inv.get("total_ttc"))
        pred_ttc = _clean_num(extracted.get("total_ttc"))
        ttc_ok = (exp_ttc is not None and pred_ttc is not None and abs(exp_ttc - pred_ttc) <= Decimal("0.05"))
        field_checks["total_ttc"] = ttc_ok

        exp_pm_explicit = bool(ground_truth_inv.get("payment_method_explicit", False))
        exp_pm = str(ground_truth_inv.get("payment_method", "UNKNOWN")).upper()
        pred_pm = str(extracted.get("payment_method", "UNKNOWN")).upper()
        pred_pm_explicit = bool(extracted.get("payment_method_explicit", False))

        if exp_pm_explicit:
            pm_ok = (pred_pm == exp_pm)
        else:
            pm_ok = (pred_pm == "UNKNOWN" or not pred_pm_explicit)
        field_checks["payment_method"] = pm_ok

        all_fields_ok = all(field_checks.values())

        recon_status_ok = False
        paid_amount_ok = False
        remaining_amount_ok = False
        recon_ok = False

        if ground_truth_recon:
            exp_status = ground_truth_recon.get("expected_status", "")
            pred_status = recon.get("predicted_status") or recon.get("reconciliation_status") or prediction.get("outcome", "")
            recon_status_ok = (pred_status == exp_status)

            exp_paid = _clean_num(ground_truth_recon.get("expected_paid_amount", "0.00"))
            pred_paid = _clean_num(recon.get("paid_amount", "0.00"))
            paid_amount_ok = (exp_paid is not None and pred_paid is not None and abs(exp_paid - pred_paid) <= Decimal("0.05"))

            exp_rem = _clean_num(ground_truth_recon.get("expected_remaining_amount", "0.00"))
            pred_rem = _clean_num(recon.get("remaining_amount", "0.00"))
            remaining_amount_ok = (exp_rem is not None and pred_rem is not None and abs(exp_rem - pred_rem) <= Decimal("0.05"))

            recon_ok = (recon_status_ok and paid_amount_ok and remaining_amount_ok)

        correct = bool(doc_type_ok and all_fields_ok and recon_ok)

        failing_step = None
        failure_reason = None
        if not correct:
            if not doc_type_ok or prediction.get("step_completed") == "RECOGNIZE":
                failing_step = "RECOGNIZE"
                failure_reason = prediction.get("refusal_reason") or f"Document type classified as {pred_doc_type} instead of INVOICE"
            elif prediction.get("step_completed") == "VALIDATE" or outcome == "REFUSED_ARITHMETIC_ERROR":
                failing_step = "VALIDATE"
                failure_reason = prediction.get("refusal_reason") or "Valid invoice rejected at VALIDATE step"
            elif not all_fields_ok:
                failing_step = "EXTRACT"
                failed_fields = [k for k, v in field_checks.items() if not v]
                failure_reason = f"Required field mismatch on: {', '.join(failed_fields)}"
            elif not recon_ok:
                failing_step = "RECONCILE"
                failure_reason = (
                    f"Reconciliation mismatch: expected status='{ground_truth_recon.get('expected_status')}' "
                    f"paid={ground_truth_recon.get('expected_paid_amount')} remaining={ground_truth_recon.get('expected_remaining_amount')}; "
                    f"got status='{recon.get('predicted_status') or prediction.get('outcome')}' "
                    f"paid={recon.get('paid_amount')} remaining={recon.get('remaining_amount')}"
                )

        return {
            "is_valid_case": True,
            "correct": correct,
            "failing_step": failing_step,
            "failure_reason": failure_reason,
            "doc_type_correct": doc_type_ok,
            "field_checks": field_checks,
            "all_fields_ok": all_fields_ok,
            "reconciliation_correct": recon_ok,
            "reconciliation_status_ok": recon_status_ok,
            "paid_amount_ok": paid_amount_ok,
            "remaining_amount_ok": remaining_amount_ok,
        }

    def score_configuration(
        self,
        predictions: Dict[str, Dict[str, Any]],
        case_mapping: Dict[str, Dict[str, Any]],
        config_name: str,
        gemini_used: bool = True,
        extraction_ran: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Score all 24 cases for a specific configuration with explicit numerators and denominators.
        """
        # Metrics are "not measured" when nothing was extracted, whichever backend was meant to do it.
        measured = gemini_used if extraction_ran is None else extraction_ran
        e2e_correct = 0
        valid_correct = 0
        invalid_refused = 0
        total_invalid = 0
        total_valid = 0
        doc_type_correct_count = 0
        recon_correct_count = 0
        pm_correct_count = 0

        total_evaluated_fields = 0
        total_correct_fields = 0

        case_results = []
        failed_cases = []

        for case_id, mapping in sorted(case_mapping.items()):
            doc_id = mapping["document_id"]
            gt_inv = self.inv_gt_by_id.get(doc_id)
            if not gt_inv:
                continue

            is_valid = gt_inv.get("is_valid", True)
            if is_valid:
                total_valid += 1
            else:
                total_invalid += 1

            pred = predictions.get(case_id, {})
            gt_recon = self.recon_gt_by_id.get(doc_id)

            score_res = self.score_single_case(pred, gt_inv, gt_recon)

            if score_res["correct"]:
                e2e_correct += 1
                if is_valid:
                    valid_correct += 1

            if score_res["doc_type_correct"]:
                doc_type_correct_count += 1

            if not is_valid:
                if score_res["correct"]:
                    invalid_refused += 1
            else:
                if score_res["reconciliation_correct"]:
                    recon_correct_count += 1
                if score_res["field_checks"].get("payment_method", False):
                    pm_correct_count += 1

                for f_name, f_ok in score_res["field_checks"].items():
                    total_evaluated_fields += 1
                    if f_ok:
                        total_correct_fields += 1

            if not score_res["correct"]:
                failed_cases.append({
                    "case_id": case_id,
                    "document_id": doc_id,
                    "is_valid": is_valid,
                    "scenario_tag": mapping.get("scenario_tag", ""),
                    "failing_step": score_res["failing_step"],
                    "failure_reason": score_res["failure_reason"],
                })

            case_results.append({
                "case_id": case_id,
                "document_id": doc_id,
                "is_valid": is_valid,
                "scenario_tag": mapping.get("scenario_tag", ""),
                "correct": score_res["correct"],
                "failing_step": score_res["failing_step"],
                "failure_reason": score_res["failure_reason"],
                "score_details": score_res,
            })

        total_cases = len(case_mapping)
        field_accuracy = (total_correct_fields / total_evaluated_fields) if total_evaluated_fields else 0.0

        return {
            "config_name": config_name,
            "dataset": self.dataset,
            "gemini_used": gemini_used,
            "total_cases": total_cases,
            "e2e_correct_cases": e2e_correct,
            "valid_correct_cases": valid_correct,
            "e2e_accuracy": (e2e_correct / total_cases if total_cases else 0.0) if measured else None,
            "total_invalid": total_invalid,
            "invalid_correctly_refused": invalid_refused,
            "invalid_refusal_rate": (invalid_refused / total_invalid) if total_invalid else 0.0,
            "total_valid": total_valid,
            "classification_correct": doc_type_correct_count,
            "classification_accuracy": (doc_type_correct_count / total_cases) if total_cases else 0.0,
            "field_level_correct": total_correct_fields if measured else None,
            "field_level_total": total_evaluated_fields,
            "field_level_accuracy": field_accuracy if measured else None,
            "payment_method_correct": pm_correct_count if measured else None,
            "payment_method_accuracy": ((pm_correct_count / total_valid) if total_valid else 0.0) if measured else None,
            "reconciliation_correct": recon_correct_count if measured else None,
            "reconciliation_accuracy": ((recon_correct_count / total_valid) if total_valid else 0.0) if measured else None,
            "case_results": case_results,
            "failed_cases": failed_cases,
        }

    def score_bank_transactions(self, extracted_transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Score extracted bank transactions against the ground-truth statements.
        """
        all_gt_txns = []
        for s in self.bank_gt:
            all_gt_txns.extend(s.get("transactions", []))

        total_gt = len(all_gt_txns)
        if not total_gt:
            return {
                "total_ground_truth_transactions": 0,
                "correctly_extracted_transactions": 0,
                "transaction_extraction_accuracy": 0.0,
            }

        matched = 0
        used_gt_ids = set()

        for ext in extracted_transactions:
            ext_date = str(ext.get("transaction_date", "")).strip()
            ext_debit = _clean_num(ext.get("debit"))
            ext_credit = _clean_num(ext.get("credit"))
            if ext_debit is None or ext_credit is None:
                continue

            best_match = None
            for gt_txn in all_gt_txns:
                gt_id = gt_txn["transaction_id"]
                if gt_id in used_gt_ids:
                    continue

                gt_date = str(gt_txn.get("transaction_date", "")).strip()
                gt_debit = _clean_num(gt_txn.get("debit"))
                gt_credit = _clean_num(gt_txn.get("credit"))
                if gt_debit is None or gt_credit is None:
                    continue

                if ext_date == gt_date and abs(ext_debit - gt_debit) <= Decimal("0.05") and abs(ext_credit - gt_credit) <= Decimal("0.05"):
                    best_match = gt_id
                    break

            if best_match:
                matched += 1
                used_gt_ids.add(best_match)

        return {
            "total_ground_truth_transactions": total_gt,
            "correctly_extracted_transactions": matched,
            "transaction_extraction_accuracy": matched / total_gt if total_gt else 0.0,
        }
