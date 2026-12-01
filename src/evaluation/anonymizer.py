"""
SmartCompta AI — Evaluation Dataset Anonymizer
Copies the 24 evaluation cases to neutral names (case_01.pdf ... case_24.pdf,
with degraded scan cases staged as case_XX.jpg for real OCR evaluation)
and maintains a ground-truth mapping file strictly isolated from the pipeline.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Any

from src.utils.config import (
    EVAL_GROUND_TRUTH_DIR, EVAL_INVOICE_PDF_DIR, EVAL_INVOICE_IMG_DIR,
    EVAL_OTHER_DIR, DATA_DIR
)

ANONYMIZED_DIR = DATA_DIR / "evaluation" / "anonymized_cases"
MAPPING_FILE = Path(EVAL_GROUND_TRUTH_DIR) / "anonymized_mapping.json"


def anonymize_evaluation_cases() -> List[Dict[str, Any]]:
    """
    Ensure all 24 evaluation cases are copied to neutral names in ANONYMIZED_DIR.
    Unreadable scan cases are staged as their degraded JPG images so Recognize
    must evaluate them via real OCR rather than reading a synthetic PDF text layer.
    Returns: [{"case_id": "case_01", "pdf_path": Path(...)}, ...].
    Writes ground-truth mapping to MAPPING_FILE (for scorer use ONLY).
    """
    ANONYMIZED_DIR.mkdir(parents=True, exist_ok=True)
    gt_invoices_path = Path(EVAL_GROUND_TRUTH_DIR) / "evaluation_invoices_ground_truth.json"

    if not gt_invoices_path.exists():
        raise FileNotFoundError(f"Ground truth not found: {gt_invoices_path}")

    with open(gt_invoices_path, "r", encoding="utf-8") as f:
        gt_invoices = json.load(f)

    mapping = {}
    cases = []

    for i, inv in enumerate(gt_invoices, 1):
        case_id = f"case_{i:02d}"
        doc_id = inv["document_id"]
        is_unreadable_scan = (inv.get("validity_reason") == "UNREADABLE")

        src_path = None
        if is_unreadable_scan:
            # Stage the degraded JPG scan for real OCR evaluation
            matches = list(Path(EVAL_INVOICE_IMG_DIR).glob(f"*{doc_id}*.jpg"))
            if matches:
                src_path = matches[0]
            ext = ".jpg"
            stale_pdf = ANONYMIZED_DIR / f"{case_id}.pdf"
            if stale_pdf.exists():
                stale_pdf.unlink()
        else:
            for d in [EVAL_INVOICE_PDF_DIR, EVAL_OTHER_DIR]:
                matches = list(Path(d).glob(f"*{doc_id}*.pdf"))
                if matches:
                    src_path = matches[0]
                    break
            ext = ".pdf"
            stale_jpg = ANONYMIZED_DIR / f"{case_id}.jpg"
            if stale_jpg.exists():
                stale_jpg.unlink()

        if not src_path or not src_path.exists():
            raise FileNotFoundError(f"Could not find evaluation file for document_id: {doc_id}")

        dest_path = ANONYMIZED_DIR / f"{case_id}{ext}"
        if not dest_path.exists() or dest_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dest_path)

        mapping[case_id] = {
            "document_id": doc_id,
            "original_filename": src_path.name,
            "anonymized_filename": dest_path.name,
            "is_valid": inv.get("is_valid", True),
            "validity_reason": inv.get("validity_reason", "OK"),
            "scenario_tag": inv.get("scenario_tag", ""),
        }
        cases.append({
            "case_id": case_id,
            "pdf_path": dest_path,  # kept key 'pdf_path' for backward compatibility
            "file_path": dest_path,
        })

    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    return cases


def load_anonymized_mapping() -> Dict[str, Dict[str, Any]]:
    """Load the ground-truth mapping for the scorer."""
    if not MAPPING_FILE.exists():
        anonymize_evaluation_cases()
    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
