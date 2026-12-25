"""
SmartCompta AI — 5-Capability End-to-End Pipeline
Conforming to Charter Annex A and Zero-Fakery Protocol:
1. Recognize (PDF text layer via pypdfium2 when present and good; Tesseract OCR fra+eng on scan images otherwise + TF-IDF+LR classifier with DEV-calibrated abstention)
2. Extract (Gemini fixed-schema extraction without ground-truth leakage)
3. Validate (Normalized Decimal arithmetic HT+VAT=TTC, date sanity, bank statement balance continuity)
4. Reconcile (Batch-level reconciliation + strict same-supplier grouped payment + Gemini tie-break on <=3 candidates)
5. Export (Monthly Excel workbook + exceptions sheet)
"""

import os
import json
import re
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import pypdfium2 as pdfium
from PIL import Image
import openpyxl

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    pytesseract = None
    HAS_PYTESSERACT = False

from src.accounting.invoice_rules import round2, verify_invoice_arithmetic
from src.utils.number_normalizer import normalize_number, NumberNormalizationError
from src.models.classifier import DocumentClassifier
from src.gemini.gemini_client import GeminiClient
from src.extraction import OfflineExtractor
from src.accounting.reconciliation_engine import ReconciliationEngine
from src.accounting.duplicates import find_duplicate_invoices

# Thresholds calibrated strictly on DEV set + out-of-distribution text (never on EVAL)
OCR_READABILITY_CONFIDENCE_THRESHOLD = 0.45
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.55


class OCREngineUnavailableError(RuntimeError):
    """Raised when Tesseract OCR is required for a scan image but not installed."""
    pass


def _resolve_tesseract_cmd() -> Optional[str]:
    """Locate tesseract binary from PATH or standard Windows install paths."""
    if not HAS_PYTESSERACT:
        return None
    found = shutil.which("tesseract")
    if found:
        return found
    cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    if cmd and Path(cmd).exists():
        return cmd
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    if local_app:
        candidates.insert(0, str(Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe"))
    for win_path in candidates:
        if Path(win_path).exists():
            pytesseract.pytesseract.tesseract_cmd = win_path
            return win_path
    return None


def is_tesseract_available() -> bool:
    """Return True if pytesseract is installed and the tesseract binary is reachable."""
    return _resolve_tesseract_cmd() is not None


def run_tesseract_ocr(img: Image.Image) -> Tuple[str, float]:
    """
    Run real Tesseract OCR (fra+eng when installed) on a PIL Image.
    Returns (extracted_text, mean_confidence_0_to_1).
    Raises OCREngineUnavailableError if tesseract binary is not installed.
    """
    if not is_tesseract_available():
        raise OCREngineUnavailableError(
            "Tesseract OCR binary ('tesseract') is not installed on this host. "
            "Install tesseract-ocr (e.g. 'apt-get install -y tesseract-ocr tesseract-ocr-fra' on Colab/Linux)."
        )

    try:
        langs = set(pytesseract.get_languages(config=""))
        if "fra" in langs and "eng" in langs:
            lang_arg = "fra+eng"
        elif "fra" in langs:
            lang_arg = "fra"
        elif "eng" in langs:
            lang_arg = "eng"
        else:
            lang_arg = None
    except Exception:
        lang_arg = "fra+eng"

    kwargs: Dict[str, Any] = {"output_type": pytesseract.Output.DICT}
    if lang_arg:
        kwargs["lang"] = lang_arg

    data = pytesseract.image_to_data(img, **kwargs)
    lines: Dict[Tuple[int, int, int], List[str]] = {}
    confs = []
    positions = zip(data["block_num"], data["par_num"], data["line_num"])
    for txt, conf, position in zip(data.get("text", []), data.get("conf", []), positions):
        txt_str = str(txt).strip()
        try:
            conf_val = float(conf)
        except (ValueError, TypeError):
            conf_val = -1.0
        if txt_str and conf_val >= 0:
            lines.setdefault(position, []).append(txt_str)
            confs.append(conf_val)

    # Keep the line breaks: supplier names and table rows are unreadable as one long string.
    extracted_text = "\n".join(" ".join(words) for words in lines.values()).strip()
    mean_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return extracted_text, round(mean_conf, 4)


class SmartComptaPipeline:
    """The full 5-capability SmartCompta AI pipeline."""

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        classifier: Optional[DocumentClassifier] = None,
        gemini_client: Optional[GeminiClient] = None,
        ocr_confidence_threshold: float = OCR_READABILITY_CONFIDENCE_THRESHOLD,
        classifier_confidence_threshold: float = CLASSIFIER_CONFIDENCE_THRESHOLD,
        extractor: str = "gemini",
    ):
        if extractor not in ("gemini", "offline"):
            raise ValueError(f"extractor must be 'gemini' or 'offline', got {extractor!r}")
        self.extractor = extractor
        self.offline_extractor = OfflineExtractor()
        self.classifier = classifier or DocumentClassifier()
        if not self.classifier.is_trained:
            try:
                self.classifier.load()
            except Exception:
                self.classifier.train()
                self.classifier.save()

        self.gemini = None if extractor == "offline" else (gemini_client or GeminiClient())
        self.reconciliation_engine = ReconciliationEngine()
        self.ocr_confidence_threshold = ocr_confidence_threshold
        self.classifier_confidence_threshold = classifier_confidence_threshold

    def read_document_text(self, file_path: Path) -> Tuple[str, float, str]:
        """
        Read document text:
        - If image scan, run real Tesseract OCR (fra+eng).
        - If PDF and text layer is present and sufficient, return PDF text layer.
        - Otherwise render PDF pages and OCR via Tesseract (fra+eng).
        Returns (text, confidence, source_mode).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()

        if ext in self.IMAGE_EXTENSIONS:
            with Image.open(path) as img:
                text, conf = run_tesseract_ocr(img.convert("RGB"))
            return text, conf, "tesseract_ocr"

        # Attempt PDF text layer extraction via pypdfium2
        text = ""
        try:
            pdf = pdfium.PdfDocument(str(path))
            pages_text = []
            for page in pdf:
                tp = page.get_textpage()
                pages_text.append(tp.get_text_range())
            text = "\n".join(pages_text).strip()
        except Exception:
            text = ""

        clean_chars = len(re.sub(r"[^A-Za-z0-9]", "", text))
        total_chars = len(text)
        alpha_ratio = (clean_chars / total_chars) if total_chars > 0 else 0.0

        # Use PDF text layer when sufficient
        if total_chars >= 20 and alpha_ratio >= 0.25:
            conf = min(0.99, max(0.75, alpha_ratio * 0.99))
            return text, round(conf, 4), "pdf_text_layer"

        # Otherwise render PDF pages and OCR via Tesseract
        pdf = pdfium.PdfDocument(str(path))
        ocr_texts = []
        ocr_confs = []
        for page in pdf:
            pil_img = page.render(scale=2.0).to_pil()
            page_txt, page_conf = run_tesseract_ocr(pil_img)
            if page_txt:
                ocr_texts.append(page_txt)
            ocr_confs.append(page_conf)

        combined_text = "\n".join(ocr_texts).strip()
        avg_conf = (sum(ocr_confs) / len(ocr_confs)) if ocr_confs else 0.0
        return combined_text, round(avg_conf, 4), "tesseract_ocr_pdf"

    # ─── Capability 1: Recognize ──────────────────────────────────────────────

    def recognize(self, file_path: Path) -> Dict[str, Any]:
        """
        Use PDF text layer when sufficient, otherwise Tesseract OCR (fra+eng).
        Assess readability from real mean OCR confidence & content (never filenames),
        classify document type with TF-IDF+LR, and escalate low-confidence predictions
        with reason LOW_CONFIDENCE.
        """
        path = Path(file_path)
        if not path.exists():
            return {
                "status": "ERROR",
                "document_type": "UNKNOWN",
                "ocr_confidence": 0.0,
                "confidence_kind": "error",
                "classifier_confidence": 0.0,
                "classifier_probabilities": {},
                "text": "",
                "text_source": "none",
                "refusal_reason": f"File not found: {path}",
                "refusal_category": "ERROR",
            }

        try:
            text, ocr_confidence, text_source = self.read_document_text(path)
        except OCREngineUnavailableError as e:
            return {
                "status": "ERROR",
                "document_type": "UNKNOWN",
                "ocr_confidence": None,
                "confidence_kind": "ocr_unavailable",
                "classifier_confidence": None,
                "classifier_probabilities": {},
                "text": "",
                "text_source": "ocr_unavailable",
                "refusal_reason": f"OCR_UNAVAILABLE: {e}",
                "refusal_category": "OCR_UNAVAILABLE",
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "document_type": "UNKNOWN",
                "ocr_confidence": 0.0,
                "confidence_kind": "error",
                "classifier_confidence": 0.0,
                "classifier_probabilities": {},
                "text": "",
                "text_source": "error",
                "refusal_reason": f"Read error: {e}",
                "refusal_category": "ERROR",
            }

        confidence_kind = (
            "pdf_text_layer_alpha_heuristic"
            if text_source == "pdf_text_layer"
            else "tesseract_mean_word_confidence"
        )

        clean_chars = len(re.sub(r"[^A-Za-z0-9]", "", text))
        total_chars = len(text)
        alpha_ratio = (clean_chars / total_chars) if total_chars > 0 else 0.0

        # Readability check derived from OCR confidence (or PDF char-ratio heuristic) and extracted text content
        if ocr_confidence < self.ocr_confidence_threshold or total_chars < 20 or alpha_ratio < 0.25:
            return {
                "status": "REFUSED",
                "document_type": "UNKNOWN",
                "ocr_confidence": ocr_confidence,
                "confidence_kind": confidence_kind,
                "classifier_confidence": 0.0,
                "classifier_probabilities": {},
                "text": text,
                "text_source": text_source,
                "refusal_reason": (
                    f"UNREADABLE: Low {confidence_kind} ({ocr_confidence:.2f} < {self.ocr_confidence_threshold}) or "
                    f"insufficient readable text (chars={total_chars}, alpha_ratio={alpha_ratio:.2f})."
                ),
                "refusal_category": "UNREADABLE",
            }

        # Predict document class with TF-IDF+LR classifier + calibrated abstention threshold
        clf_result = self.classifier.predict_single(text)
        predicted_type = clf_result["predicted_class"]
        clf_confidence = float(clf_result["confidence"])
        clf_probs = clf_result["probabilities"]

        if clf_confidence < self.classifier_confidence_threshold:
            return {
                "status": "ESCALATED",
                "document_type": predicted_type,
                "ocr_confidence": ocr_confidence,
                "confidence_kind": confidence_kind,
                "classifier_confidence": round(clf_confidence, 4),
                "classifier_probabilities": clf_probs,
                "text": text,
                "text_source": text_source,
                "refusal_reason": (
                    f"LOW_CONFIDENCE: Classifier probability {clf_confidence:.2%} is below "
                    f"abstention threshold ({self.classifier_confidence_threshold:.0%})."
                ),
                "refusal_category": "LOW_CONFIDENCE",
            }

        if predicted_type == "OTHER":
            return {
                "status": "REFUSED",
                "document_type": "OTHER",
                "ocr_confidence": ocr_confidence,
                "confidence_kind": confidence_kind,
                "classifier_confidence": round(clf_confidence, 4),
                "classifier_probabilities": clf_probs,
                "text": text,
                "text_source": text_source,
                "refusal_reason": "NON_ACCOUNTING_DOCUMENT: Document classified as non-accounting document.",
                "refusal_category": "NON_ACCOUNTING",
            }

        return {
            "status": "OK",
            "document_type": predicted_type,
            "ocr_confidence": ocr_confidence,
            "confidence_kind": confidence_kind,
            "classifier_confidence": round(clf_confidence, 4),
            "classifier_probabilities": clf_probs,
            "text": text,
            "text_source": text_source,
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
        if self.extractor == "offline":
            return self.offline_extractor.extract_invoice(text)

        prompt = f"""Extraire les champs comptables de cette facture fournisseur au format JSON strict.
Règles strictes :
- Ne jamais inventer de champ non présent dans le texte.
- The supplier identifier (RC:, ICE:, IF:) is often printed in the header or footer; look there as well.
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
        except Exception as exc:
            print(f"  [WARN] Invoice extract JSON parse error: {exc}")
            data = {}

        return data

    def extract_bank_statement_full(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract bank statement header balances (opening_balance, closing_balance)
        and full transaction list directly from a bank statement PDF using Gemini.
        Zero-fakery: comes from PDF extraction, not from ground truth JSON.
        """
        path = Path(file_path)
        if not path.exists():
            return {"statement_id": path.stem, "transactions": []}

        text, _, _ = self.read_document_text(path)
        if not text:
            return {"statement_id": path.stem, "transactions": []}
        if self.extractor == "offline":
            return {**self.offline_extractor.extract_statement(text, path.stem), "extraction_source": "offline-rules"}

        prompt = f"""Extraire les soldes d'ouverture et de clôture ainsi que la liste exhaustive des transactions bancaires de ce relevé de compte au format JSON strict.
Pour le relevé, extraire :
- "statement_number": numéro du relevé
- "opening_balance": solde d'ouverture / ancien solde (format "0.00")
- "closing_balance": solde de clôture / nouveau solde (format "0.00")
- "transactions": liste des opérations avec :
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
  "opening_balance": "0.00",
  "closing_balance": "0.00",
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
            parsed = {}
            txns = []

        stmt_name = path.stem
        for idx, txn in enumerate(txns, 1):
            if "transaction_id" not in txn or not txn["transaction_id"]:
                txn["transaction_id"] = f"TXN-{stmt_name}-{idx:04d}"

        statement = {
            "statement_id": stmt_name,
            "statement_number": parsed.get("statement_number", stmt_name),
            "opening_balance": parsed.get("opening_balance"),
            "closing_balance": parsed.get("closing_balance"),
            "transactions": txns,
            "extraction_source": "gemini",
        }
        return self._cross_check_statement(statement, text)

    def _cross_check_statement(self, statement: Dict[str, Any], text: str) -> Dict[str, Any]:
        """
        If the balances of a model-read statement do not add up, read it again with the rule-based parser and use that
        version only when its own balances do. Otherwise the original stays, and validation reports the discrepancy.
        """
        first = self.validate_bank_statement(statement)
        if first["is_valid"]:
            return statement
        second = self.offline_extractor.extract_statement(text, statement["statement_id"])
        if not second["transactions"] or not self.validate_bank_statement(second)["is_valid"]:
            return statement
        return {**second, "extraction_source": "offline-rules", "replaced_model_errors": first["errors"]}

    def extract_bank_statement(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Backward-compatible wrapper returning the list of transactions extracted
        from a bank statement PDF via Gemini.
        """
        return self.extract_bank_statement_full(file_path).get("transactions", [])

    # ─── Capability 3: Validate ──────────────────────────────────────────────

    def validate(self, extracted: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracted invoice data -> normalized arithmetic & date consistency checks.
        Uses strict financial number normalizer for comma/space/dot/currency formats.
        Surfaces explicit error and confidence flags.

        What IS checked:
          - Numeric parseability via normalize_number() on HT, VAT rate, VAT amount, TTC
          - Arithmetic rules: round2(HT * VAT_rate) == VAT_amount and HT + VAT == TTC
          - Chronological date sanity: invoice_date <= due_date (ISO YYYY-MM-DD)
        What is NOT checked here:
          - Line-item sum against total_ht (line items are not in the fixed extraction schema)
          - Tax registration authenticity (RC/ICE registry lookup)
        """
        errors: List[str] = []
        warnings: List[str] = []
        numbers_ok = True
        arith_ok = False
        dates_ok = True

        parsed_nums: Dict[str, Decimal] = {}
        for field_name, default_val in (
            ("total_ht", None),
            ("vat_rate", "0.20"),
            ("vat_amount", None),
            ("total_ttc", None),
        ):
            raw_val = extracted.get(field_name)
            if raw_val is None and default_val is not None:
                raw_val = default_val
                warnings.append(f"vat_rate missing in extraction; defaulted to {default_val}")
            try:
                dec_val = normalize_number(raw_val)
                parsed_nums[field_name] = round2(dec_val) if field_name != "vat_rate" else dec_val
            except NumberNormalizationError as e:
                numbers_ok = False
                errors.append(f"Number normalization failed for '{field_name}': {e}")

        if numbers_ok:
            ok, arith_errors = verify_invoice_arithmetic(
                parsed_nums["total_ht"],
                parsed_nums["vat_rate"],
                parsed_nums["vat_amount"],
                parsed_nums["total_ttc"],
            )
            arith_ok = ok
            if not ok:
                errors.extend(arith_errors)

        inv_date_raw = extracted.get("invoice_date")
        due_date_raw = extracted.get("due_date")
        try:
            inv_d = date.fromisoformat(str(inv_date_raw)) if inv_date_raw else None
            due_d = date.fromisoformat(str(due_date_raw)) if due_date_raw else None
            if inv_d and due_d and inv_d > due_d:
                dates_ok = False
                errors.append(f"invoice_date {inv_d} is after due_date {due_d}")
        except (ValueError, TypeError) as e:
            dates_ok = False
            warnings.append(f"Unparseable invoice/due date format: {e}")

        pm_explicit = bool(extracted.get("payment_method_explicit", False))
        pm_val = str(extracted.get("payment_method", "UNKNOWN")).upper()
        if pm_val != "UNKNOWN" and not pm_explicit:
            warnings.append("Payment method present without payment_method_explicit=true flag.")

        missing_fields = [f for f in ("supplier_name", "invoice_number", "invoice_date") if not extracted.get(f)]
        if missing_fields:
            warnings.append(f"Fields not found on the document: {', '.join(missing_fields)}")

        flags = {
            "missing_fields": missing_fields,
            "numbers_normalized_ok": numbers_ok,
            "arithmetic_ok": arith_ok,
            "dates_ok": dates_ok,
            "payment_method_explicit": pm_explicit,
        }

        if errors:
            return {
                "is_valid": False,
                "status": "REFUSED_ARITHMETIC_ERROR",
                "errors": errors,
                "warnings": warnings,
                "flags": flags,
                "confidence": "FAILED",
                "data": extracted,
                "refusal_category": "ARITHMETIC_ERROR",
            }

        return {
            "is_valid": True,
            "status": "VALIDATED",
            "errors": [],
            "warnings": warnings,
            "flags": flags,
            "confidence": "HIGH" if not warnings else "MEDIUM",
            "data": extracted,
            "refusal_category": None,
        }

    def validate_bank_statement(self, statement: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check single bank statement balance continuity using normalized Decimals:
          - opening_balance + sum(credits) - sum(debits) == closing_balance (tol 0.01)
          - per-line running balance consistency against balance_after_transaction
        """
        errors: List[str] = [
            f"Statement {statement.get('statement_id', 'UNKNOWN')}: unreadable line: {line}"
            for line in statement.get("unresolved_lines", [])
        ]
        warnings: List[str] = []
        stmt_id = statement.get("statement_id", "UNKNOWN")

        try:
            opening = round2(normalize_number(statement.get("opening_balance")))
            closing = round2(normalize_number(statement.get("closing_balance")))
        except NumberNormalizationError as e:
            return {
                "statement_id": stmt_id,
                "is_valid": False,
                "status": "BALANCE_DISCREPANCY",
                "errors": [f"Statement {stmt_id}: opening/closing balance parse error: {e}"],
                "warnings": warnings,
                "flags": {
                    "closing_balance_ok": False,
                    "running_balances_ok": False,
                },
                "confidence": "FAILED",
            }

        running = opening
        running_ok = True
        txns = statement.get("transactions", [])
        for idx, txn in enumerate(txns):
            try:
                debit = round2(normalize_number(txn.get("debit", "0.00")))
                credit = round2(normalize_number(txn.get("credit", "0.00")))
            except NumberNormalizationError as e:
                running_ok = False
                errors.append(
                    f"Statement {stmt_id} line {idx}: debit/credit parse error: {e}"
                )
                continue

            running = round2(running + credit - debit)
            stated_after = txn.get("balance_after_transaction")
            if stated_after is not None and str(stated_after).strip() != "":
                try:
                    stated_dec = round2(normalize_number(stated_after))
                    if abs(running - stated_dec) > Decimal("0.01"):
                        running_ok = False
                        errors.append(
                            f"Statement {stmt_id} line {idx} ({txn.get('transaction_id', '?')}): "
                            f"running balance expected {running}, got {stated_dec}"
                        )
                except NumberNormalizationError as e:
                    running_ok = False
                    errors.append(
                        f"Statement {stmt_id} line {idx}: balance_after parse error: {e}"
                    )

        closing_ok = abs(running - closing) <= Decimal("0.01")
        if not closing_ok:
            errors.append(
                f"Statement {stmt_id}: closing balance mismatch — "
                f"opening ({opening}) + credits - debits = {running}, stated closing = {closing}"
            )

        is_valid = len(errors) == 0
        return {
            "statement_id": stmt_id,
            "is_valid": is_valid,
            "status": "VALIDATED" if is_valid else "BALANCE_DISCREPANCY",
            "errors": errors,
            "warnings": warnings,
            "flags": {
                "opening_balance": str(opening),
                "computed_closing_balance": str(running),
                "stated_closing_balance": str(closing),
                "closing_balance_ok": closing_ok,
                "running_balances_ok": running_ok,
            },
            "confidence": "HIGH" if is_valid else "FAILED",
        }

    def validate_bank_statements(self, statements: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate a chronological list of bank statements for per-statement
        balance equations AND month-to-month continuity (closing[i] == opening[i+1]).
        """
        per_statement = [self.validate_bank_statement(s) for s in statements]
        continuity_errors: List[str] = []

        for i in range(len(statements) - 1):
            s_cur, s_nxt = statements[i], statements[i + 1]
            try:
                cur_close = round2(normalize_number(s_cur.get("closing_balance")))
                nxt_open = round2(normalize_number(s_nxt.get("opening_balance")))
                if abs(cur_close - nxt_open) > Decimal("0.01"):
                    continuity_errors.append(
                        f"Continuity mismatch {s_cur.get('statement_id')} -> {s_nxt.get('statement_id')}: "
                        f"closing {cur_close} != next opening {nxt_open}"
                    )
            except NumberNormalizationError as e:
                continuity_errors.append(
                    f"Continuity parse error {s_cur.get('statement_id')} -> {s_nxt.get('statement_id')}: {e}"
                )

        all_errors = [err for res in per_statement for err in res["errors"]] + continuity_errors
        return {
            "is_valid": len(all_errors) == 0,
            "status": "VALIDATED" if not all_errors else "BALANCE_DISCREPANCY",
            "per_statement": per_statement,
            "continuity_errors": continuity_errors,
            "month_continuity_ok": len(continuity_errors) == 0,
            "all_errors": all_errors,
        }

    # ─── Capability 4: Reconcile ──────────────────────────────────────────────

    def reconcile(
        self,
        validated_invoice: Dict[str, Any],
        bank_transactions: List[Dict[str, Any]],
        use_gemini_tiebreak: bool = True,
    ) -> Dict[str, Any]:
        """
        Single invoice + statement transactions -> matching outcome.
        For period-wide batch matching, prefer reconcile_batch().
        """
        tiebreak_client = self.gemini if use_gemini_tiebreak else None
        return self.reconciliation_engine.reconcile_invoice(
            validated_invoice, bank_transactions, gemini_client=tiebreak_client
        )

    def reconcile_batch(
        self,
        validated_invoices: List[Dict[str, Any]],
        bank_transactions: List[Dict[str, Any]],
        use_gemini_tiebreak: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Batch-level reconciliation across all validated invoices of a period together.
        Enforces single-use transaction allocation, strict same-supplier grouped payments,
        and Gemini tie-break on <=3 candidates when deterministic rules cannot decide.
        """
        tiebreak_client = self.gemini if use_gemini_tiebreak else None
        return self.reconciliation_engine.reconcile_batch(
            validated_invoices, bank_transactions, gemini_client=tiebreak_client
        )

    # ─── Capability 5: Export ─────────────────────────────────────────────────

    def export(
        self,
        processed_cases: List[Dict[str, Any]],
        output_path: Path,
    ) -> Path:
        """
        Export processed accounting records and exceptions to Excel workbook.
        Includes low-confidence escalations, refusals, arithmetic failures, and manual review cases.
        """
        wb = openpyxl.Workbook()
        ws_valid = wb.active
        ws_valid.title = "Factures Rapprochées"

        headers_valid = [
            "Case ID", "Fournisseur", "N° Facture", "Date", "Échéance",
            "Total HT", "TVA", "Total TTC", "Mode Paiement", "Statut Rapprochement",
            "Montant Réglé", "Solde Restant", "Motif / Confiance"
        ]
        ws_valid.append(headers_valid)

        ws_exc = wb.create_sheet(title="Exceptions & Refus")
        headers_exc = ["Case ID", "Étape", "Catégorie", "Motif / Erreurs"]
        ws_exc.append(headers_exc)

        for case in processed_cases:
            case_id = case.get("case_id", "")
            outcome = case.get("outcome", "")
            refusal_cat = case.get("refusal_category", "")
            extracted = case.get("extracted", {})
            recon = case.get("reconciliation", {})

            is_early_exception = (
                outcome in ("REFUSED", "REFUSED_ARITHMETIC_ERROR", "ERROR", "ESCALATED")
                or refusal_cat == "LOW_CONFIDENCE"
            )
            if is_early_exception:
                ws_exc.append([
                    case_id,
                    case.get("step_completed", "UNKNOWN"),
                    refusal_cat or outcome,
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
                    str(recon.get("explanation", "")),
                ])
                if outcome == "MANUAL_REVIEW":
                    ws_exc.append([
                        case_id,
                        case.get("step_completed", "RECONCILE"),
                        "MANUAL_REVIEW",
                        str(recon.get("explanation", "Rapprochement manuel requis.")),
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
        use_gemini_tiebreak: bool = True,
    ) -> Dict[str, Any]:
        """
        Process a single anonymized case through the pipeline.
        Zero-fakery: no ground-truth arguments, no outcome assignment.
        """
        # Step 1: Recognize
        rec_res = self.recognize(file_path)
        if rec_res["status"] in ("REFUSED", "ERROR", "ESCALATED"):
            return {
                "case_id": case_id,
                "step_completed": "RECOGNIZE",
                "outcome": (
                    "MANUAL_REVIEW"
                    if rec_res["status"] == "ESCALATED"
                    else rec_res["status"]
                ),
                "document_type": rec_res.get("document_type"),
                "refusal_reason": rec_res["refusal_reason"],
                "refusal_category": rec_res["refusal_category"],
                "ocr_confidence": rec_res.get("ocr_confidence"),
                "classifier_confidence": rec_res.get("classifier_confidence"),
                "text_source": rec_res.get("text_source"),
                "extracted": {},
                "validation": {},
                "reconciliation": {},
            }

        # Step 2: Extract
        extracted = self.extract(rec_res)
        extracted["case_id"] = case_id
        extracted["document_id"] = case_id

        # Step 3: Validate
        if not skip_validation:
            val_res = self.validate(extracted)
            if not val_res["is_valid"]:
                return {
                    "case_id": case_id,
                    "step_completed": "VALIDATE",
                    "outcome": "REFUSED_ARITHMETIC_ERROR",
                    "document_type": rec_res.get("document_type"),
                    "refusal_reason": "ARITHMETIC_ERROR: " + "; ".join(val_res["errors"]),
                    "refusal_category": "ARITHMETIC_ERROR",
                    "errors": val_res["errors"],
                    "ocr_confidence": rec_res.get("ocr_confidence"),
                    "classifier_confidence": rec_res.get("classifier_confidence"),
                    "extracted": extracted,
                    "validation": val_res,
                    "reconciliation": {},
                }
            val_output = val_res
        else:
            val_output = {"is_valid": True, "status": "SKIPPED", "errors": [], "flags": {}}

        # Step 4: Reconcile
        recon_res = self.reconcile(
            extracted, bank_transactions, use_gemini_tiebreak=use_gemini_tiebreak
        )

        return {
            "case_id": case_id,
            "step_completed": "RECONCILE",
            "outcome": recon_res["predicted_status"],
            "document_type": rec_res.get("document_type"),
            "ocr_confidence": rec_res.get("ocr_confidence"),
            "classifier_confidence": rec_res.get("classifier_confidence"),
            "extracted": extracted,
            "validation": val_output,
            "reconciliation": recon_res,
        }

    def process_batch(
        self,
        cases: List[Dict[str, Any]],
        bank_transactions: List[Dict[str, Any]],
        skip_validation: bool = False,
        use_gemini_tiebreak: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Process all cases of a period together:
          - Step 1-3 per document (Recognize -> Extract -> Validate)
          - Step 4 batch-level Reconcile across all validated invoices together
        Returns dict mapping case_id -> result.
        """
        results: Dict[str, Dict[str, Any]] = {}
        valid_invoices_for_recon: List[Dict[str, Any]] = []

        for case in cases:
            case_id = case["case_id"]
            file_path = case.get("pdf_path") or case.get("file_path")

            rec_res = self.recognize(file_path)
            if rec_res["status"] in ("REFUSED", "ERROR", "ESCALATED"):
                results[case_id] = {
                    "case_id": case_id,
                    "step_completed": "RECOGNIZE",
                    "outcome": (
                        "MANUAL_REVIEW"
                        if rec_res["status"] == "ESCALATED"
                        else rec_res["status"]
                    ),
                    "document_type": rec_res.get("document_type"),
                    "refusal_reason": rec_res["refusal_reason"],
                    "refusal_category": rec_res["refusal_category"],
                    "ocr_confidence": rec_res.get("ocr_confidence"),
                    "classifier_confidence": rec_res.get("classifier_confidence"),
                    "text_source": rec_res.get("text_source"),
                    "extracted": {},
                    "validation": {},
                    "reconciliation": {},
                }
                continue

            extracted = self.extract(rec_res)
            extracted["case_id"] = case_id
            extracted["document_id"] = case_id

            if not skip_validation:
                val_res = self.validate(extracted)
                if not val_res["is_valid"]:
                    results[case_id] = {
                        "case_id": case_id,
                        "step_completed": "VALIDATE",
                        "outcome": "REFUSED_ARITHMETIC_ERROR",
                        "document_type": rec_res.get("document_type"),
                        "refusal_reason": "ARITHMETIC_ERROR: " + "; ".join(val_res["errors"]),
                        "refusal_category": "ARITHMETIC_ERROR",
                        "errors": val_res["errors"],
                        "ocr_confidence": rec_res.get("ocr_confidence"),
                        "classifier_confidence": rec_res.get("classifier_confidence"),
                        "extracted": extracted,
                        "validation": val_res,
                        "reconciliation": {},
                    }
                    continue
                val_output = val_res
            else:
                val_output = {"is_valid": True, "status": "SKIPPED", "errors": [], "flags": {}}

            results[case_id] = {
                "case_id": case_id,
                "step_completed": "VALIDATE",
                "outcome": "PENDING_RECONCILE",
                "document_type": rec_res.get("document_type"),
                "ocr_confidence": rec_res.get("ocr_confidence"),
                "classifier_confidence": rec_res.get("classifier_confidence"),
                "extracted": extracted,
                "validation": val_output,
                "reconciliation": {},
            }
            valid_invoices_for_recon.append(extracted)

        # The same invoice sent twice must not be paid twice: only the first copy goes on to reconciliation.
        duplicates = find_duplicate_invoices(valid_invoices_for_recon)
        for cid, original in duplicates.items():
            results[cid].update({
                "outcome": "MANUAL_REVIEW",
                "refusal_category": "DUPLICATE_INVOICE",
                "refusal_reason": f"DUPLICATE_INVOICE: same supplier and invoice number as {original}.",
            })
        valid_invoices_for_recon = [i for i in valid_invoices_for_recon if i["case_id"] not in duplicates]

        # Batch-level reconciliation across all validated invoices of the period
        recon_by_id = self.reconcile_batch(
            valid_invoices_for_recon,
            bank_transactions,
            use_gemini_tiebreak=use_gemini_tiebreak,
        )

        for inv in valid_invoices_for_recon:
            cid = inv["case_id"]
            recon_res = recon_by_id.get(cid, {})
            results[cid]["step_completed"] = "RECONCILE"
            results[cid]["outcome"] = recon_res.get("predicted_status", "UNKNOWN")
            results[cid]["reconciliation"] = recon_res

        return results
