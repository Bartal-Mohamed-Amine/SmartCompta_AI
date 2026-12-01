"""
SmartCompta AI — 5-Capability End-to-End Pipeline
Conforming to Charter Annex A and Zero-Fakery Protocol:
1. Recognize (PDF text layer via pypdfium2 when present and good; Tesseract OCR on scan images otherwise + TF-IDF classifier)
2. Extract (Gemini fixed-schema extraction without ground-truth leakage)
3. Validate (Decimal arithmetic HT+VAT=TTC, date sanity)
4. Reconcile (Candidate generation + deterministic matching)
5. Export (Monthly Excel workbook + exceptions sheet)
"""

import json
import re
import shutil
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
from src.models.classifier import DocumentClassifier
from src.gemini.gemini_client import GeminiClient
from src.accounting.reconciliation_engine import ReconciliationEngine


class OCREngineUnavailableError(RuntimeError):
    """Raised when Tesseract OCR is required for a scan image but not installed."""
    pass


def is_tesseract_available() -> bool:
    """Return True if pytesseract is installed and the tesseract binary is reachable."""
    if not HAS_PYTESSERACT:
        return False
    if shutil.which("tesseract"):
        return True
    cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    return Path(cmd).exists()


def run_tesseract_ocr(img: Image.Image) -> Tuple[str, float]:
    """
    Run real Tesseract OCR on a PIL Image.
    Returns (extracted_text, mean_confidence_0_to_1).
    Raises OCREngineUnavailableError if tesseract binary is not installed.
    """
    if not is_tesseract_available():
        raise OCREngineUnavailableError(
            "Tesseract OCR binary ('tesseract') is not installed on this host. "
            "Install tesseract-ocr (e.g. 'apt-get install -y tesseract-ocr' on Colab/Linux)."
        )

    # Try French+English first, fall back to default language if 'fra' data is absent
    try:
        langs = pytesseract.get_languages(config="")
        lang_arg = "fra+eng" if "fra" in langs else "eng"
    except Exception:
        lang_arg = None

    kwargs = {"output_type": pytesseract.Output.DICT}
    if lang_arg:
        kwargs["lang"] = lang_arg

    data = pytesseract.image_to_data(img, **kwargs)
    words = []
    confs = []
    for txt, conf in zip(data.get("text", []), data.get("conf", [])):
        txt_str = str(txt).strip()
        try:
            conf_val = float(conf)
        except (ValueError, TypeError):
            conf_val = -1.0
        if txt_str and conf_val >= 0:
            words.append(txt_str)
            confs.append(conf_val)

    extracted_text = " ".join(words).strip()
    mean_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return extracted_text, round(mean_conf, 4)


class SmartComptaPipeline:
    """The full 5-capability SmartCompta AI pipeline."""

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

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

    def read_document_text(self, file_path: Path) -> Tuple[str, float, str]:
        """
        Read document text:
        - If PDF and text layer is present and good, return PDF text layer.
        - If image scan (or PDF without good text layer), run real Tesseract OCR.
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

        # Use PDF text layer when present and good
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
        Use PDF text layer when present and good, otherwise Tesseract OCR on scan image.
        Assess readability from real OCR confidence & content (never filenames),
        and classify document type with the trained TF-IDF classifier.
        """
        path = Path(file_path)
        if not path.exists():
            return {
                "status": "ERROR",
                "document_type": "UNKNOWN",
                "ocr_confidence": 0.0,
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
                "text": "",
                "text_source": "error",
                "refusal_reason": f"Read error: {e}",
                "refusal_category": "ERROR",
            }

        clean_chars = len(re.sub(r"[^A-Za-z0-9]", "", text))
        total_chars = len(text)
        alpha_ratio = (clean_chars / total_chars) if total_chars > 0 else 0.0

        # Real readability threshold derived from OCR confidence and extracted text content
        if ocr_confidence < 0.45 or total_chars < 20 or alpha_ratio < 0.25:
            return {
                "status": "REFUSED",
                "document_type": "UNKNOWN",
                "ocr_confidence": ocr_confidence,
                "text": text,
                "text_source": text_source,
                "refusal_reason": (
                    f"UNREADABLE: Low OCR confidence ({ocr_confidence:.2f}) or "
                    f"insufficient readable text (chars={total_chars}, alpha_ratio={alpha_ratio:.2f})."
                ),
                "refusal_category": "UNREADABLE",
            }

        # Predict document class purely with TF-IDF classifier (no filename markers)
        clf_result = self.classifier.predict_single(text)
        predicted_type = clf_result["predicted_class"]

        if predicted_type == "OTHER":
            return {
                "status": "REFUSED",
                "document_type": "OTHER",
                "ocr_confidence": ocr_confidence,
                "text": text,
                "text_source": text_source,
                "refusal_reason": "NON_ACCOUNTING_DOCUMENT: Document classified as non-accounting document.",
                "refusal_category": "NON_ACCOUNTING",
            }

        return {
            "status": "OK",
            "document_type": predicted_type,
            "ocr_confidence": ocr_confidence,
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

        text, _, _ = self.read_document_text(path)
        if not text:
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

            if outcome in ("REFUSED", "REFUSED_ARITHMETIC_ERROR", "ERROR"):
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
        if rec_res["status"] in ("REFUSED", "ERROR"):
            return {
                "case_id": case_id,
                "step_completed": "RECOGNIZE",
                "outcome": rec_res["status"],
                "refusal_reason": rec_res["refusal_reason"],
                "refusal_category": rec_res["refusal_category"],
                "ocr_confidence": rec_res.get("ocr_confidence"),
                "text_source": rec_res.get("text_source"),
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
