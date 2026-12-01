"""
SmartCompta AI — Configuration Module
Centralized configuration for all generation parameters.
"""

import os
from pathlib import Path

# ─── Project Root ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ─── Data Directories ────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = DATA_DIR / "evaluation"
DEV_DIR = DATA_DIR / "dev"
TRAIN_DIR = DATA_DIR / "training"
EXPORTS_DIR = DATA_DIR / "exports"
REPORTS_DIR = PROJECT_ROOT / "reports"

EVAL_INVOICE_PDF_DIR = EVAL_DIR / "invoices" / "pdf"
EVAL_INVOICE_IMG_DIR = EVAL_DIR / "invoices" / "images"
EVAL_BANK_PDF_DIR = EVAL_DIR / "bank_statements" / "pdf"
EVAL_BANK_IMG_DIR = EVAL_DIR / "bank_statements" / "images"
EVAL_OTHER_DIR = EVAL_DIR / "other_documents"
EVAL_GROUND_TRUTH_DIR = EVAL_DIR / "ground_truth"
EVAL_MANIFESTS_DIR = EVAL_DIR / "manifests"

TRAIN_DOCS_DIR = TRAIN_DIR / "documents"
TRAIN_LABELS_DIR = TRAIN_DIR / "labels"
TRAIN_MANIFESTS_DIR = TRAIN_DIR / "manifests"

# ─── Randomness ───────────────────────────────────────────────────────────────
DEFAULT_SEED = 42
DEV_SEED = 2027


def get_dataset_paths(dataset: str = "eval") -> dict:
    """
    Return all directory and mapping paths for 'eval' (default) or 'dev'.
    """
    ds = dataset.strip().lower()
    if ds == "eval":
        base = EVAL_DIR
        prefix = "EVAL"
    elif ds == "dev":
        base = DEV_DIR
        prefix = "DEV"
    else:
        raise ValueError(f"Unsupported dataset split: {dataset!r}. Must be 'eval' or 'dev'.")

    return {
        "dataset": ds,
        "id_prefix": prefix,
        "base_dir": base,
        "invoice_pdf_dir": base / "invoices" / "pdf",
        "invoice_img_dir": base / "invoices" / "images",
        "bank_pdf_dir": base / "bank_statements" / "pdf",
        "bank_img_dir": base / "bank_statements" / "images",
        "other_dir": base / "other_documents",
        "ground_truth_dir": base / "ground_truth",
        "manifests_dir": base / "manifests",
        "anonymized_dir": base / "anonymized_cases",
        "mapping_file": base / "ground_truth" / "anonymized_mapping.json",
    }

# ─── Currency & Locale ───────────────────────────────────────────────────────
CURRENCY = "MAD"
LOCALE = "fr_MA"
FALLBACK_LOCALE = "fr_FR"

# ─── VAT Rates ───────────────────────────────────────────────────────────────
VAT_RATES = [0.20, 0.14, 0.10, 0.07]

# ─── Date Range ──────────────────────────────────────────────────────────────
# Four consecutive months for bank statements & invoices
BANK_MONTHS = [
    {"year": 2026, "month": 1},
    {"year": 2026, "month": 2},
    {"year": 2026, "month": 3},
    {"year": 2026, "month": 4},
]

# ─── Document Counts ─────────────────────────────────────────────────────────
NUM_VALID_INVOICES = 18
NUM_INVALID_INVOICES = 6  # 2 non-accounting + 2 inconsistent + 2 unreadable
NUM_BANK_STATEMENTS = 4
NUM_TRAINING_PER_CLASS = 100

# ─── Invalid Invoice Distribution ────────────────────────────────────────────
NUM_NON_ACCOUNTING_DOCS = 2
NUM_INCONSISTENT_TOTAL_DOCS = 2
NUM_UNREADABLE_DOCS = 2

# ─── Payment Methods ─────────────────────────────────────────────────────────
PAYMENT_METHOD_CASH = "CASH"
PAYMENT_METHOD_CHEQUE = "CHEQUE"
PAYMENT_METHOD_TRANSFER = "BANK_TRANSFER"
PAYMENT_METHOD_UNKNOWN = "UNKNOWN"

# ─── Reconciliation Statuses ─────────────────────────────────────────────────
STATUS_MATCHED = "MATCHED"
STATUS_PARTIAL = "PARTIALLY_MATCHED"
STATUS_UNMATCHED = "UNMATCHED"
STATUS_MANUAL = "MANUAL_REVIEW"
STATUS_NA = "NOT_APPLICABLE"

# ─── Image Quality Levels ─────────────────────────────────────────────────────
IMAGE_QUALITY_CLEAN = "CLEAN"
IMAGE_QUALITY_MODERATE = "MODERATE"
IMAGE_QUALITY_DEGRADED = "DEGRADED"
IMAGE_QUALITY_UNREADABLE = "UNREADABLE"

# ─── PDF/Image Dimensions ────────────────────────────────────────────────────
PAGE_WIDTH_PT = 595   # A4 width in points
PAGE_HEIGHT_PT = 842  # A4 height in points
IMAGE_DPI = 150
IMAGE_UNREADABLE_DPI = 30

# ─── Training Dataset ─────────────────────────────────────────────────────────
TRAINING_CLASSES = ["INVOICE", "BANK_STATEMENT", "OTHER"]

# ─── File Name Prefixes ──────────────────────────────────────────────────────
INVOICE_PREFIX = "INV"
BANK_PREFIX = "BANK"
OTHER_PREFIX = "OTHER"
TRAIN_PREFIX = "TRN"

# ─── Company Name for Bank Account ───────────────────────────────────────────
BANK_ACCOUNT_HOLDER = "SOCIÉTÉ ALMADAR COMMERCE"
BANK_NAME = "BANQUE MAGHRÉBIA FINANCES"
BANK_ACCOUNT_ID = "MA40 0030 0100 0000 1234 5678 900"
BANK_SWIFT = "BMAFMACX"

# ─── Rounding ────────────────────────────────────────────────────────────────
DECIMAL_PLACES = 2
