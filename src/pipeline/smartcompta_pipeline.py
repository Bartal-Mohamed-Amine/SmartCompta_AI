"""
SmartCompta AI — 5-Capability End-to-End Pipeline
Conforming to Charter Annex A and Zero-Fakery Protocol:
1. Recognize (PDF text layer via pypdfium2 + heuristic readability check + TF-IDF classifier)
2. Extract (Gemini fixed-schema extraction without ground-truth leakage)
3. Validate (Decimal arithmetic HT+VAT=TTC, date sanity)
4. Reconcile (Candidate generation + deterministic matching)
5. Export (Monthly Excel workbook + exceptions sheet)
"""

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any, Optional

import pypdfium2 as pdfium
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from src.utils.config import (
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
)
from src.accounting.invoice_rules import round2, verify_invoice_arithmetic
from src.models.classifier import DocumentClassifier
from src.gemini.gemini_client import GeminiClient
from src.accounting.reconciliation_engine import ReconciliationEngine


class SmartComptaPipeline:
    """The full 5-capability SmartCompta AI pipeline."""

    def __init__(
        self,
        classifier: Optional[DocumentClassifier] = None,
        gemini_client: Optional[GeminiClient] = None,
    ):
        self.classifier = classifier or DocumentClassifier()
        if not self.classifier.is_trained:
            try:
                self.classifier.load()
            except Exception:
                self.classifier.train()
                self.classifier.save()

        self.gemini = gemini_client or GeminiClient()
        self.reconciliation_engine = ReconciliationEngine()

    # ─── Capability 1: Recognize ──────────────────────────────────────────────

    def recognize(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract text from document via pypdfium2, assess readability,
        and classify document type using the trained scikit-learn classifier.
        No filename-based shortcuts or simulated noise.
        """
        path = Path(file_path)
        if not path.exists():
            return {
                "status": "ERROR",
                "document_type": "UNKNOWN",
                "ocr_confidence": 0.0,
                "text": "",
                "refusal_reason": f"File not found: {path}",
                "refusal_category": "ERROR",
            }

        # Extract text layer from PDF
        text = ""
        try:
            pdf = pdfium.PdfDocument(str(path))
            pages_text = []
            for page in pdf:
                tp = page.get_textpage()
                pages_text.append(tp.get_text_range())
            text = "\n".join(pages_text).strip()
        except Exception as e:
            text = ""

        # Content-based readability assessment (no filename markers)
        clean_chars = len(re.sub(r"[^A-Za-z0-9]", "", text))
        total_chars = len(text)
        alpha_ratio = (clean_chars / total_chars) if total_chars > 0 else 0.0

        if total_chars < 20 or alpha_ratio < 0.20:
            return {
                "status": "REFUSED",
                "document_type": "UNKNOWN",
                "ocr_confidence": round(alpha_ratio, 3),
                "text": text,
                "refusal_reason": "UNREADABLE: Insufficient readable text detected in document.",
                "refusal_category": "UNREADABLE",
            }

        ocr_confidence = min(0.99, max(0.50, alpha_ratio * 0.95))

        # Predict document class purely with TF-IDF classifier (no filename markers)
        clf_result = self.classifier.predict_single(text)
        predicted_type = clf_result["predicted_class"]

        if predicted_type == "OTHER":
            return {
                "status": "REFUSED",
                "document_type": "OTHER",
                "ocr_confidence": round(ocr_confidence, 3),
                "text": text,
                "refusal_reason": "NON_ACCOUNTING_DOCUMENT: Document classified as non-accounting document.",
                "refusal_category": "NON_ACCOUNTING",
            }

        return {
            "status": "OK",
            "document_type": predicted_type,
            "ocr_confidence": round(ocr_confidence, 3),
            "text": text,
            "refusal_reason": None,
            "refusal_category": None,
        }

    # ─── Capability 2: Extract ────────────────────────────────────────────────

    def extract(self, recognize_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Document text -> invoice fields via Gemini fixed-schema extraction.
        Strict zero-fakery: receives only document text, no ground-truth parameters.
        """
        text = recognize_result.get("text", "")

        prompt = f"""Extraire les champs comptables de cette facture fournisseur au format JSON strict.
Règles strictes :
- Ne jamais inventer de champ non présent dans le texte.
- Le mode de paiement (payment_method) doit être 'CASH', 'CHEQUE', 'BANK_TRANSFER' UNIQUEMENT s'il est explicitement écrit dans le texte, sinon mettre 'UNKNOWN'.
- 'payment_method_explicit' doit être true UNIQUEMENT si le mode de paiement est explicitement mentionné dans le texte, false sinon.
- Format JSON attendu :
{{
  "supplier_name": "...",
  "supplier_identifier": "...",
  "invoice_number": "...",
  "invoice_date": "YYYY-MM-DD",
  "due_date": "YYYY-MM-DD",
  "total_ht": "0.00",
  "vat_rate": "0.20",
  "vat_amount": "0.00",
  "total_ttc": "0.00",
  "payment_method": "CASH|CHEQUE|BANK_TRANSFER|UNKNOWN",
  "payment_method_explicit": true|false,
  "payment_reference": "..."
}}

Texte du document :
{text}
"""
        response_json = self.gemini.generate_content(prompt)
        clean_json = response_json.strip()
        if "```" in clean_json:
            clean_json = re.sub(r"^```(?:json)?\s*", "", clean_json)
            clean_json = re.sub(r"\s*```$", "", clean_json)

        try:
            data = json.loads(clean_json)
        except Exception:
            data = {}

        return data

    def extract_bank_statement(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Extract bank transactions directly from a bank statement PDF using Gemini.
        Zero-fakery: transactions come from PDF extraction, not from ground truth JSON.
        """
        path = Path(file_path)
        if not path.exists():
            return []

        text = ""
        try:
            pdf = pdfium.PdfDocument(str(path))
            pages = [p.get_textpage().get_text_range() for p in pdf]
            text = "\n".join(pages).strip()
        except Exception:
            return []

        prompt = f"""Extraire la liste exhaustive des transactions bancaires de ce relevé de compte au format JSON strict.
Pour chaque transaction bancaire figurant sur le relevé, extraire :
- "transaction_date": date de l'opération (format YYYY-MM-DD)
- "value_date": date de valeur (format YYYY-MM-DD)
- "description": libellé de l'opération
- "reference": référence de l'opération (si présente, sinon chaîne vide)
- "debit": montant débité (format "0.00", "0.00" si pas de débit)
- "credit": montant crédité (format "0.00", "0.00" si pas de crédit)
- "balance_after_transaction": solde après opération (format "0.00")

Format JSON attendu :
{{
  "statement_number": "...",
  "transactions": [
    {{
      "transaction_date": "YYYY-MM-DD",
      "value_date": "YYYY-MM-DD",
      "description": "...",
      "reference": "...",
      "debit": "0.00",
      "credit": "0.00",
      "balance_after_transaction": "0.00"
    }}
  ]
}}

Texte du relevé :
{text}
"""
        response_json = self.gemini.generate_content(prompt)
        clean_json = response_json.strip()
        if "```" in clean_json:
            clean_json = re.sub(r"^```(?:json)?\s*", "", clean_json)
            clean_json = re.sub(r"\s*```$", "", clean_json)

        try:
            parsed = json.loads(clean_json)
            txns = parsed.get("transactions", [])
        except Exception:
            txns = []

        # Assign unique transaction IDs for internal pipeline tracking
        stmt_name = path.stem
        for idx, txn in enumerate(txns, 1):
            if "transaction_id" not in txn or not txn["transaction_id"]:
                txn["transaction_id"] = f"TXN-{stmt_name}-{idx:04d}"

        return txns

    # ─── Capability 3: Validate ──────────────────────────────────────────────

    def validate(self, extracted: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracted data -> arithmetic and date consistency check.
        Verifies HT + VAT = TTC and invoice_date <= due_date.
        """
        errors = []
        try:
            total_ht = round2(Decimal(str(extracted.get("total_ht", "0"))))
            vat_rate = Decimal(str(extracted.get("vat_rate", "0.20")))
            vat_amount = round2(Decimal(str(extracted.get("vat_amount", "0"))))
            total_ttc = round2(Decimal(str(extracted.get("total_ttc", "0"))))

            ok, arith_errors = verify_invoice_arithmetic(total_ht, vat_rate, vat_amount, total_ttc)
            if not ok:
                errors.extend(arith_errors)
        except Exception as e:
            errors.append(f"Arithmetic parse error: {e}")

        # Date validation
        inv_date = extracted.get("invoice_date")
        due_date = extracted.get("due_date")
        if inv_date and due_date and str(inv_date) > str(due_date):
            errors.append(f"invoice_date {inv_date} is after due_date {due_date}")

        if errors:
            return {
                "is_valid": False,
                "status": "REFUSED_ARITHMETIC_ERROR",
                "errors": errors,
                "data": extracted,
                "refusal_category": "ARITHMETIC_ERROR",
            }

        return {
            "is_valid": True,
            "status": "VALIDATED",
            "errors": [],
            "data": extracted,
            "refusal_category": None,
        }

    # ─── Capability 4: Reconcile ──────────────────────────────────────────────

    def reconcile(
        self,
        validated_invoice: Dict[str, Any],
        bank_transactions: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Validated invoice + statement transactions -> matching outcome.
        Uses candidate generation and deterministic reconciliation rules.
        """
        return self.reconciliation_engine.reconcile_invoice(validated_invoice, bank_transactions)

    # ─── Capability 5: Export ─────────────────────────────────────────────────

    def export(
        self,
        processed_cases: List[Dict[str, Any]],
        output_path: Path,
    ) -> Path:
        """
        Export processed accounting records and exceptions to Excel workbook.
        """
        wb = openpyxl.Workbook()
        ws_valid = wb.active
        ws_valid.title = "Factures Rapprochées"

        headers_valid = [
            "Case ID", "Fournisseur", "N° Facture", "Date", "Échéance",
            "Total HT", "TVA", "Total TTC", "Mode Paiement", "Statut Rapprochement",
            "Montant Réglé", "Solde Restant"
        ]
        ws_valid.append(headers_valid)

        ws_exc = wb.create_sheet(title="Exceptions & Refus")
        headers_exc = ["Case ID", "Étape", "Catégorie Refus", "Motif / Erreurs"]
        ws_exc.append(headers_exc)

        for case in processed_cases:
            case_id = case.get("case_id", "")
            outcome = case.get("outcome", "")
            extracted = case.get("extracted", {})
            recon = case.get("reconciliation", {})

            if outcome in ("REFUSED", "REFUSED_ARITHMETIC_ERROR"):
                ws_exc.append([
                    case_id,
                    case.get("step_completed", "UNKNOWN"),
                    case.get("refusal_category", "REFUSED"),
                    str(case.get("refusal_reason", case.get("errors", ""))),
                ])
            else:
                ws_valid.append([
                    case_id,
                    extracted.get("supplier_name", ""),
                    extracted.get("invoice_number", ""),
                    extracted.get("invoice_date", ""),
                    extracted.get("due_date", ""),
                    str(extracted.get("total_ht", "")),
                    str(extracted.get("vat_amount", "")),
                    str(extracted.get("total_ttc", "")),
                    extracted.get("payment_method", ""),
                    outcome,
                    str(recon.get("paid_amount", "0.00")),
                    str(recon.get("remaining_amount", "0.00")),
                ])

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(output_path)
        return output_path

    # ─── End-to-End Case Execution ────────────────────────────────────────────

    def process_case(
        self,
        case_id: str,
        file_path: Path,
        bank_transactions: List[Dict[str, Any]],
        skip_validation: bool = False,
    ) -> Dict[str, Any]:
        """
        Process a single anonymized case through the pipeline.
        Zero-fakery: no ground-truth arguments, no outcome assignment.
        """
        # Step 1: Recognize
        rec_res = self.recognize(file_path)
        if rec_res["status"] == "REFUSED":
            return {
                "case_id": case_id,
                "step_completed": "RECOGNIZE",
                "outcome": "REFUSED",
                "refusal_reason": rec_res["refusal_reason"],
                "refusal_category": rec_res["refusal_category"],
                "extracted": {},
                "validation": {},
                "reconciliation": {},
            }

        # Step 2: Extract
        extracted = self.extract(rec_res)
        extracted["case_id"] = case_id

        # Step 3: Validate
        if not skip_validation:
            val_res = self.validate(extracted)
            if not val_res["is_valid"]:
                return {
                    "case_id": case_id,
                    "step_completed": "VALIDATE",
                    "outcome": "REFUSED_ARITHMETIC_ERROR",
                    "refusal_reason": "ARITHMETIC_ERROR: " + "; ".join(val_res["errors"]),
                    "refusal_category": "ARITHMETIC_ERROR",
                    "errors": val_res["errors"],
                    "extracted": extracted,
                    "validation": val_res,
                    "reconciliation": {},
                }
            val_output = val_res
        else:
            val_output = {"is_valid": True, "status": "SKIPPED", "errors": []}

        # Step 4: Reconcile
        recon_res = self.reconcile(extracted, bank_transactions)

        return {
            "case_id": case_id,
            "step_completed": "RECONCILE",
            "outcome": recon_res["predicted_status"],
            "extracted": extracted,
            "validation": val_output,
            "reconciliation": recon_res,
        }
