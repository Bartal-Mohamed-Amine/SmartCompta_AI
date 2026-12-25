"""
How often does the offline mode accept a wrong amount from a scan?

Reads the 20 DEV invoice images (18 valid, 2 with deliberately wrong totals) with Tesseract, some of them degraded on
purpose, and compares what the pipeline accepted with the answer key.
"""

import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline.smartcompta_pipeline import SmartComptaPipeline  # noqa: E402
from src.utils.config import get_dataset_paths  # noqa: E402
from src.utils.number_normalizer import normalize_number  # noqa: E402

AMOUNTS = ("total_ht", "vat_amount", "total_ttc")


def main() -> None:
    paths = get_dataset_paths("dev")
    key = json.loads((paths["ground_truth_dir"] / "evaluation_invoices_ground_truth.json").read_text(encoding="utf-8"))
    pipeline = SmartComptaPipeline(extractor="offline")
    counts = {"accepted, amounts right": 0, "accepted, amounts wrong": 0, "refused": 0}
    invalid_refused = 0
    for inv in key:
        if not inv["is_valid"] and "ARITHMETIC" not in inv["validity_reason"]:
            continue
        out = pipeline.process_case(inv["document_id"], paths["invoice_img_dir"] / f"{inv['document_id']}.jpg", [])
        accepted = out["step_completed"] == "RECONCILE"
        if not inv["is_valid"]:
            invalid_refused += not accepted
        elif not accepted:
            counts["refused"] += 1
        else:
            right = all(normalize_number(out["extracted"][f]) == Decimal(inv[f]) for f in AMOUNTS)
            counts["accepted, amounts right" if right else "accepted, amounts wrong"] += 1
    print("18 valid scans:", counts)
    print(f"2 scans with wrong totals: {invalid_refused} refused")


if __name__ == "__main__":
    main()
