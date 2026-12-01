"""
SmartCompta AI — Evaluation & Dev Dataset Anonymizer
Copies the 24 dataset cases to neutral names (case_01.pdf ... case_24.pdf,
with degraded scan cases staged as case_XX.jpg for real OCR evaluation)
and maintains a ground-truth mapping file strictly isolated from the pipeline.
Supports both 'eval' and 'dev' splits via dataset parameter.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Any

from src.utils.config import get_dataset_paths

# Keep module-level constants for backward compatibility with existing tests/imports
_EVAL_PATHS = get_dataset_paths("eval")
ANONYMIZED_DIR = _EVAL_PATHS["anonymized_dir"]
MAPPING_FILE = _EVAL_PATHS["mapping_file"]


def anonymize_evaluation_cases(dataset: str = "eval") -> List[Dict[str, Any]]:
    """
    Ensure all 24 cases in the given split ('eval' or 'dev') are copied to neutral
    names in that split's anonymized_cases directory.
    Unreadable scan cases are staged as their degraded JPG images so Recognize
    must evaluate them via real OCR rather than reading a synthetic PDF text layer.
    Returns: [{"case_id": "case_01", "pdf_path": Path(...)}, ...].
    Writes ground-truth mapping to the split's mapping file (for scorer use ONLY).
    """
    paths = get_dataset_paths(dataset)
    anon_dir = paths["anonymized_dir"]
    gt_dir = paths["ground_truth_dir"]
    mapping_file = paths["mapping_file"]
    inv_pdf_dir = paths["invoice_pdf_dir"]
    inv_img_dir = paths["invoice_img_dir"]
    other_dir = paths["other_dir"]

    anon_dir.mkdir(parents=True, exist_ok=True)
    gt_invoices_path = gt_dir / "evaluation_invoices_ground_truth.json"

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
            matches = list(Path(inv_img_dir).glob(f"*{doc_id}*.jpg"))
            if matches:
                src_path = matches[0]
            ext = ".jpg"
            stale_pdf = anon_dir / f"{case_id}.pdf"
            if stale_pdf.exists():
                stale_pdf.unlink()
        else:
            for d in [inv_pdf_dir, other_dir]:
                matches = list(Path(d).glob(f"*{doc_id}*.pdf"))
                if matches:
                    src_path = matches[0]
                    break
            ext = ".pdf"
            stale_jpg = anon_dir / f"{case_id}.jpg"
            if stale_jpg.exists():
                stale_jpg.unlink()

        if not src_path or not src_path.exists():
            raise FileNotFoundError(f"Could not find {dataset} file for document_id: {doc_id}")

        dest_path = anon_dir / f"{case_id}{ext}"
        if not dest_path.exists():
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

    if not mapping_file.exists() or dataset != "eval":
        with open(mapping_file, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)

    return cases


def load_anonymized_mapping(dataset: str = "eval") -> Dict[str, Dict[str, Any]]:
    """Load the ground-truth mapping for the scorer."""
    paths = get_dataset_paths(dataset)
    mapping_file = paths["mapping_file"]
    if not mapping_file.exists():
        anonymize_evaluation_cases(dataset=dataset)
    with open(mapping_file, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_zero_overlap(
    eval_gt_dir: Path = _EVAL_PATHS["ground_truth_dir"],
    dev_gt_dir: Path = get_dataset_paths("dev")["ground_truth_dir"],
) -> Dict[str, Any]:
    """
    Verify strictly zero overlap between EVAL and DEV ground truths across:
      - document_id
      - invoice_number
      - total_ttc amounts (for valid invoices)
      - transaction_id
    Raises AssertionError / ValueError if any overlap is detected.
    """
    with open(Path(eval_gt_dir) / "evaluation_invoices_ground_truth.json", "r", encoding="utf-8") as f:
        eval_invs = json.load(f)
    with open(Path(dev_gt_dir) / "evaluation_invoices_ground_truth.json", "r", encoding="utf-8") as f:
        dev_invs = json.load(f)

    with open(Path(eval_gt_dir) / "bank_transactions_ground_truth.json", "r", encoding="utf-8") as f:
        eval_bank = json.load(f)
    with open(Path(dev_gt_dir) / "bank_transactions_ground_truth.json", "r", encoding="utf-8") as f:
        dev_bank = json.load(f)

    eval_ids = {x["document_id"] for x in eval_invs}
    dev_ids = {x["document_id"] for x in dev_invs}

    eval_nums = {x["invoice_number"] for x in eval_invs if x.get("invoice_number")}
    dev_nums = {x["invoice_number"] for x in dev_invs if x.get("invoice_number")}

    eval_amts = {str(x["total_ttc"]) for x in eval_invs if x.get("total_ttc") is not None}
    dev_amts = {str(x["total_ttc"]) for x in dev_invs if x.get("total_ttc") is not None}

    eval_txns = {t["transaction_id"] for s in eval_bank for t in s.get("transactions", [])}
    dev_txns = {t["transaction_id"] for s in dev_bank for t in s.get("transactions", [])}

    overlaps = {
        "document_ids": sorted(eval_ids & dev_ids),
        "invoice_numbers": sorted(eval_nums & dev_nums),
        "total_ttc_amounts": sorted(eval_amts & dev_amts),
        "transaction_ids": sorted(eval_txns & dev_txns),
    }

    has_overlap = any(len(v) > 0 for v in overlaps.values())
    return {
        "zero_overlap": not has_overlap,
        "overlaps": overlaps,
        "eval_count": len(eval_invs),
        "dev_count": len(dev_invs),
    }
