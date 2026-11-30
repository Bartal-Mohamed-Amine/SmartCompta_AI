"""
SmartCompta AI — Evaluation Dataset Anonymizer
Copies the 24 evaluation PDF cases to neutral names (case_01.pdf ... case_24.pdf)
and maintains a ground-truth mapping file strictly isolated from the pipeline.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Any

from src.utils.config import (
    EVAL_GROUND_TRUTH_DIR, EVAL_INVOICE_PDF_DIR, EVAL_OTHER_DIR, DATA_DIR
)

ANONYMIZED_DIR = DATA_DIR / "evaluation" / "anonymized_cases"
MAPPING_FILE = Path(EVAL_GROUND_TRUTH_DIR) / "anonymized_mapping.json"


def anonymize_evaluation_cases() -> List[Dict[str, Any]]:
    """
    Ensure all 24 evaluation cases are copied to neutral names in ANONYMIZED_DIR.
    Returns the list of cases: [{"case_id": "case_01", "pdf_path": Path(...)}, ...].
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

        # Locate original PDF
        src_path = None
        for d in [EVAL_INVOICE_PDF_DIR, EVAL_OTHER_DIR]:
            matches = list(d.glob(f"*{doc_id}*.pdf"))
            if matches:
                src_path = matches[0]
                break

        if not src_path or not src_path.exists():
            raise FileNotFoundError(f"Could not find PDF for document_id: {doc_id}")

        dest_path = ANONYMIZED_DIR / f"{case_id}.pdf"
        # Copy to anonymized location if not already copied or size differs
        if not dest_path.exists() or dest_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dest_path)

        mapping[case_id] = {
            "document_id": doc_id,
            "original_filename": src_path.name,
            "is_valid": inv.get("is_valid", True),
            "validity_reason": inv.get("validity_reason", "OK"),
            "scenario_tag": inv.get("scenario_tag", ""),
        }
        cases.append({
            "case_id": case_id,
            "pdf_path": dest_path,
        })

    # Save mapping for scorer use
    with open(MAPPING_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    return cases


def load_anonymized_mapping() -> Dict[str, Dict[str, Any]]:
    """Load the ground-truth mapping for the scorer."""
    if not MAPPING_FILE.exists():
        anonymize_evaluation_cases()
    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
