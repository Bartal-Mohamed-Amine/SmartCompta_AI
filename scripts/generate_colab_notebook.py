"""
Generate SmartCompta_AI_Colab.ipynb
Runs top-to-bottom from an empty Google Colab runtime.
Pinned to the `eval-freeze` git tag, defaults RUN_MODE="EVAL" for jury demo/evaluation,
installs tesseract-ocr (fra+eng), labels text-layer heuristics vs real OCR confidence
honestly, and discloses all calibration shortcuts and limitations.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "SmartCompta_AI_Colab.ipynb"


def make_notebook():
    cells = []

    def md_cell(source):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        }

    def code_cell(source):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.split("\n")]
        }

    # ─── Cell 1: Header ──────────────────────────────────────────────────────────
    cells.append(md_cell(r"""# SmartCompta AI — End-to-End Accounting Pipeline & Comparative Evaluation
**Université Internationale de Rabat (UIR) — ESIN · 4th Year Artificial Intelligence**  
**Academic Year:** 2026–2027  
**Authors:** Bartal Mohamed Amine · Guelzim Ali  
**Pair:** SmartCompta AI  

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bartal-Mohamed-Amine/SmartCompta_AI/blob/main/SmartCompta_AI_Colab.ipynb)

---

### Project Charter Summary (Annex A)
- **Problem:** *"Every month I spend hours reading supplier invoices and bank statements, re-typing the data into Excel and checking line by line which invoice was paid — and I make data-entry errors, miss payments and am never sure a match is right."*
- **Target User:** Accounting assistant / accountant in a Moroccan SME (e.g. *Kawtar Benjelloun, Comptable chez Almadar Distribution SARL*).
- **Chained Capabilities:**
  1. **Recognize** *(Non-LLM)*: PDF text layer (`pypdfium2`) with a character-ratio heuristic when present, or real Tesseract OCR (`fra+eng`) on image scans + TF-IDF & Logistic Regression classifier with `LOW_CONFIDENCE` abstention threshold.
  2. **Extract** *(Gemini)*: Fixed-schema JSON extraction of invoice fields and bank statement balances/transactions, strictly cached to disk.
  3. **Validate** *(Deterministic)*: Strict financial number normalizer + `HT + VAT = TTC` arithmetic checks + date chronology + bank statement balance-continuity check (`opening + credits - debits == closing`).
  4. **Reconcile** *(Batch + Gemini Tie-Break)*: Period-wide single-use matching, strict same-supplier grouped payment verification, and Gemini tie-break on `<= 3` candidates validated in code.
  5. **Export** *(Excel)*: Multi-sheet monthly Excel workbook (`Factures Rapprochées` + `Exceptions & Refus`)."""))

    # ─── Cell 2: Environment Setup (Pinned to eval-freeze) ───────────────────────
    cells.append(md_cell("## 1. Environment Setup (Pinned to `eval-freeze` Tag + Tesseract `fra+eng`)"))
    cells.append(code_cell(r"""import sys, os, shutil, subprocess
IN_COLAB = 'google.colab' in sys.modules
print(f"Running in Google Colab: {IN_COLAB}")

if IN_COLAB:
    for d in ["src", "tests", "scripts", "data", "models", "reports", "results", ".git"]:
        if os.path.exists(d):
            if os.path.isdir(d):
                shutil.rmtree(d)
            else:
                os.remove(d)
    # Pin clone strictly to eval-freeze tag so notebook provenance matches the final report
    !git clone --depth 1 --branch eval-freeze https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI.git repo_tmp
    !cp -a repo_tmp/. .
    !rm -rf repo_tmp
    commit_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"Cloned pinned tag 'eval-freeze' at commit: {commit_sha}")

    # System Tesseract OCR with French + English language packs
    !apt-get update -qq && apt-get install -y -qq tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng
    !pip install -q "pillow<13.0,>=8.0" faker reportlab openpyxl scikit-learn pypdfium2 pytesseract requests pytest matplotlib pandas

import faker, reportlab, PIL, openpyxl, sklearn, pypdfium2, pytesseract, requests, matplotlib, pandas
from src.pipeline.smartcompta_pipeline import is_tesseract_available
print(f"Tesseract binary available: {is_tesseract_available()}")
if is_tesseract_available():
    print("Tesseract languages:", pytesseract.get_languages(config=""))
print("All dependencies are installed and ready.")"""))

    # ─── Cell 3: Mode Selection Cell (Defaults to EVAL for jury demo) ───────────
    cells.append(md_cell("""## 2. Select Execution Mode (`EVAL`, `DEV`, or `BOTH`)
- **`EVAL` (Default):** Runs once on the frozen 24-case evaluation set (`results/run_final/`) and sets the interactive demo to EVAL cases.
- **`DEV`:** Runs only on the separate 24-case DEV dataset (`results/dev_run/`).
- **`BOTH`:** Runs `DEV` first, then `EVAL`."""))
    cells.append(code_cell(r"""#@title Benchmark Run Mode { run: "auto" }
RUN_MODE = "EVAL" #@param ["EVAL", "DEV", "BOTH"]
print(f"Selected RUN_MODE: {RUN_MODE}")"""))

    # ─── Cell 4: API Key & Provenance Policy ─────────────────────────────────────
    cells.append(md_cell("""## 3. Gemini API Key Configuration (Colab Secrets, Strict Mode)
- Free tier rate limit enforced in `GeminiClient`: <= 12 req/min paced calls + retry backoff.
- Every call is cached persistently in `data/cache/gemini_cache.json` with `source="real"`.
- Strict mode fails loudly if `GEMINI_API_KEY` is missing or a call fails (zero simulated fallbacks)."""))
    cells.append(code_cell(r"""import os

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get('GEMINI_API_KEY')
    except Exception:
        api_key = None

if api_key:
    os.environ['GEMINI_API_KEY'] = str(api_key).strip()
    print("Gemini API key configured cleanly.")
else:
    raise RuntimeError(
        "GEMINI_API_KEY is not set! Add it in Colab Secrets (key icon on the left) as 'GEMINI_API_KEY' before running."
    )"""))

    # ─── Cell 5: Dataset Integrity & Classifier Check ────────────────────────────
    cells.append(md_cell("""## 4. Dataset Integrity & Non-LLM Classifier Check
- The **24 frozen evaluation cases** in `data/evaluation/` are NEVER regenerated or edited.
- Retrains `DocumentClassifier` under Colab's runtime `scikit-learn` version and verifies zero overlap between `dev` and `eval`.
- *Honest note on classifier scores:* 100% accuracy on the 60 held-out synthetic samples and 28 eval documents reflects template separability across three synthetic document formats rather than real-world generalization."""))
    cells.append(code_cell(r"""from src.evaluation.anonymizer import verify_zero_overlap

!python src/main.py --generate-dev
overlap = verify_zero_overlap()
print("Zero-overlap verification:", overlap)
assert overlap["zero_overlap"], "DEV and EVAL must have zero overlap!"

!python src/main.py --train-classifier
!python src/main.py --eval-classifier"""))

    # ─── Cell 6: DEV-Only OCR Readability Calibration ────────────────────────────
    cells.append(md_cell("""## 5. DEV-Only OCR Readability Calibration & Honest Limitations
Runs Tesseract (`fra+eng`) strictly on DEV `.jpg` scans (`data/dev/`) to inspect real OCR word confidence and character counts.
- **Shortcut disclosure:** For reporting only, this inspection script labels ground-truth unreadable vs readable DEV images by checking `"UNREAD"` in the filename (`UNREADABLE_GT` vs `READABLE_GT`). The pipeline (`Recognize`) itself never inspects filenames.
- **Threshold limitation:** On unreadable DEV/EVAL scans (`30` DPI blur + noise), Tesseract returns `0` characters and `0.00` confidence, so refusal occurs due to **empty text** (`chars < 20`), whereas readable degraded scans can yield mean word confidence as low as `0.36`. Thus `OCR_READABILITY_CONFIDENCE_THRESHOLD = 0.45` does not cleanly separate non-empty degraded scans from unreadable ones."""))
    cells.append(code_cell(r"""import re
from pathlib import Path
from PIL import Image
from src.utils.config import get_dataset_paths
from src.pipeline.smartcompta_pipeline import (
    run_tesseract_ocr, is_tesseract_available,
    OCR_READABILITY_CONFIDENCE_THRESHOLD, CLASSIFIER_CONFIDENCE_THRESHOLD
)

dev_img_dir = Path(get_dataset_paths("dev")["invoice_img_dir"])
if not is_tesseract_available():
    print("Tesseract not installed on this host — skipping live OCR calibration.")
else:
    readable_confs, unreadable_confs = [], []
    print("=== DEV Scan OCR Readability Check (Tesseract fra+eng, DEV ONLY) ===")
    for img_path in sorted(dev_img_dir.glob("*.jpg")):
        with Image.open(img_path) as im:
            txt, conf = run_tesseract_ocr(im.convert("RGB"))
        clean_chars = len(re.sub(r"[^A-Za-z0-9]", "", txt))
        total_chars = len(txt)
        alpha = (clean_chars / total_chars) if total_chars > 0 else 0.0
        # Calibration script shortcut: inspect filename marker ONLY for grouping DEV inspection output
        is_unread = "UNREAD" in img_path.name.upper()
        (unreadable_confs if is_unread else readable_confs).append(conf)
        tag = "UNREADABLE_GT" if is_unread else "READABLE_GT  "
        print(f"  [{tag}] {img_path.name:40s} | tesseract_mean_conf={conf:.4f} | chars={total_chars:4d} | alpha={alpha:.2f}")

    print("\nSummary (DEV ONLY):")
    print(f"  Readable DEV scans   (n={len(readable_confs)}): min={min(readable_confs):.4f}, max={max(readable_confs):.4f}")
    print(f"  Unreadable DEV scans (n={len(unreadable_confs)}): min={min(unreadable_confs):.4f}, max={max(unreadable_confs):.4f}")
    print(f"  Configured OCR_READABILITY_CONFIDENCE_THRESHOLD = {OCR_READABILITY_CONFIDENCE_THRESHOLD} (note: empty text drives UNREADABLE refusal)")
    print(f"  Configured CLASSIFIER_CONFIDENCE_THRESHOLD      = {CLASSIFIER_CONFIDENCE_THRESHOLD}")"""))

    # ─── Cell 7: Interactive Case Picker Demo (Step 7) ───────────────────────────
    cells.append(md_cell("""## 6. Live Interactive Case Picker Demo (Pick Any Case by ID)
Pick any case (`case_01`..`case_24` or original document ID) from the selected split (`eval` when `RUN_MODE` is `EVAL`/`BOTH`, `dev` when `DEV`) to inspect end-to-end:
- **Recognize** (doc type, text source, text-layer char-ratio heuristic or Tesseract mean OCR confidence, classifier probability)
- **Extract** (invoice fields) & **Payment Method** (explicit or `UNKNOWN`)
- **Validate** (normalizer + arithmetic/date flags + statement continuity check)
- **Reconcile** (batch outcome + explanation)
- **Exceptions Sheet** & **Monthly Excel Workbook** (`data/exports/demo_monthly_workbook.xlsx`)"""))
    cells.append(code_cell(r"""#@title Pick a Case ID to Inspect { run: "auto" }
SELECTED_CASE_ID = "case_01" #@param ["case_01", "case_02", "case_03", "case_04", "case_05", "case_06", "case_07", "case_08", "case_09", "case_10", "case_11", "case_12", "case_13", "case_14", "case_15", "case_16", "case_17", "case_18", "case_19", "case_20", "case_21", "case_22", "case_23", "case_24"]

import pandas as pd
from pathlib import Path
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.evaluation.anonymizer import anonymize_evaluation_cases, load_anonymized_mapping
from src.utils.config import get_dataset_paths

demo_dataset = "eval" if RUN_MODE in ("EVAL", "BOTH") else "dev"
pipeline = SmartComptaPipeline()
cases = anonymize_evaluation_cases(demo_dataset)
mapping = load_anonymized_mapping(demo_dataset)

target_case = next((c for c in cases if c["case_id"] == SELECTED_CASE_ID), None)
if target_case is None:
    for cid, info in mapping.items():
        if info["document_id"] == SELECTED_CASE_ID:
            target_case = next((c for c in cases if c["case_id"] == cid), None)
            break

assert target_case is not None, f"Case ID not found in {demo_dataset}: {SELECTED_CASE_ID}"
cid = target_case["case_id"]
fpath = target_case["pdf_path"]

stmt_pdfs = sorted(Path(get_dataset_paths(demo_dataset)["bank_pdf_dir"]).glob("*.pdf"))
stmts = [pipeline.extract_bank_statement_full(p) for p in stmt_pdfs]
stmt_val = pipeline.validate_bank_statements(stmts)
bank_txns = [t for s in stmts for t in s.get("transactions", [])]

rec = pipeline.recognize(fpath)
result = pipeline.process_case(cid, fpath, bank_txns)

export_path = Path("data/exports/demo_monthly_workbook.xlsx")
pipeline.export([result], export_path)

conf_label = (
    "PDF Char-Ratio Heuristic"
    if rec.get("text_source") == "pdf_text_layer"
    else "Tesseract Mean OCR Conf"
)

print(f"=== DEMO RESULT ({demo_dataset.upper()}) FOR {cid} ({fpath.name}) ===")
print("\n[1] RECOGNIZE:")
print(f"  Status:                    {rec.get('status')}")
print(f"  Document Type:             {rec.get('document_type')}")
print(f"  Text Source:               {rec.get('text_source')}")
print(f"  {conf_label:26s}: {rec.get('ocr_confidence')} ({rec.get('confidence_kind')})")
print(f"  Classifier Confidence:     {rec.get('classifier_confidence')}")
if rec.get("refusal_reason"):
    print(f"  Refusal/Escalation:        {rec.get('refusal_reason')}")

print("\n[2] EXTRACT & PAYMENT METHOD:")
ext = result.get("extracted", {})
if ext:
    for k in ["supplier_name", "supplier_identifier", "invoice_number", "invoice_date", "due_date", "total_ht", "vat_rate", "vat_amount", "total_ttc"]:
        print(f"  {k:22s}: {ext.get(k)}")
    print(f"  payment_method        : {ext.get('payment_method', 'UNKNOWN')} (explicit={ext.get('payment_method_explicit', False)})")
else:
    print("  (Skipped — stopped at RECOGNIZE)")

print("\n[3] VALIDATE:")
val = result.get("validation", {})
if val:
    print(f"  Status:     {val.get('status')}")
    print(f"  Confidence: {val.get('confidence')}")
    print(f"  Flags:      {val.get('flags')}")
    if val.get("errors"):
        print(f"  Errors:     {val.get('errors')}")
print(f"  Bank Statement Balance Continuity: {stmt_val.get('status')} (month_continuity_ok={stmt_val.get('month_continuity_ok')})")

print("\n[4] RECONCILE:")
recon = result.get("reconciliation", {})
if recon:
    print(f"  Predicted Status:  {recon.get('predicted_status')}")
    print(f"  Matched Txns:      {recon.get('matched_transaction_ids')}")
    print(f"  Paid / Remaining:  {recon.get('paid_amount')} / {recon.get('remaining_amount')} MAD")
    print(f"  Explanation:       {recon.get('explanation')}")
else:
    print("  (Skipped — stopped before RECONCILE)")

print(f"\n[5] EXPORTED WORKBOOK: {export_path}")
print("\n--- Sheet: Factures Rapprochées ---")
display(pd.read_excel(export_path, sheet_name="Factures Rapprochées"))
print("\n--- Sheet: Exceptions & Refus ---")
display(pd.read_excel(export_path, sheet_name="Exceptions & Refus"))"""))

    # ─── Cell 8: Run Benchmark per RUN_MODE ──────────────────────────────────────
    cells.append(md_cell("""## 7. Run Comparative Benchmark (Per Selected `RUN_MODE`)
- `EVAL`: runs all 3 configurations once on frozen `data/evaluation/` -> `results/run_final/`
- `DEV`: runs all 3 configurations on `data/dev/` -> `results/dev_run/`
- `BOTH`: runs `DEV` then `EVAL`"""))
    cells.append(code_cell(r"""if RUN_MODE in ("DEV", "BOTH"):
    print(">>> Running DEV benchmark...")
    !python src/main.py --benchmark --dataset dev

if RUN_MODE in ("EVAL", "BOTH"):
    print(">>> Running FINAL EVAL benchmark...")
    !python src/main.py --benchmark --dataset eval"""))

    # ─── Cell 9: Results Table, Provenance & Figures ─────────────────────────────
    cells.append(md_cell("""## 8. Measured Summary Table, Provenance & Required Figures"""))
    cells.append(code_cell(r"""import json
import pandas as pd
from pathlib import Path
from IPython.display import Image, display

dirs_to_show = []
if RUN_MODE in ("DEV", "BOTH"):
    dirs_to_show.append(("DEV", Path("results/dev_run")))
if RUN_MODE in ("EVAL", "BOTH"):
    dirs_to_show.append(("EVAL", Path("results/run_final")))

for label, run_dir in dirs_to_show:
    csv_path = run_dir / "summary_table.csv"
    res_path = run_dir / "benchmark_results.json"
    print(f"\n==================== {label} ({run_dir}) ====================")
    if csv_path.exists():
        display(pd.read_csv(csv_path))
    if res_path.exists():
        with open(res_path, encoding="utf-8") as f:
            br = json.load(f)
        print("PROVENANCE:", json.dumps(br.get("provenance", {}), indent=2))
        print("BANK STATEMENT VALIDATION:", json.dumps({
            "status": br.get("bank_statement_validation", {}).get("status"),
            "month_continuity_ok": br.get("bank_statement_validation", {}).get("month_continuity_ok"),
            "all_errors": br.get("bank_statement_validation", {}).get("all_errors"),
        }, indent=2))
    for fig_name in ["e2e_accuracy.png", "accuracy_by_case_type.png", "failure_breakdown.png"]:
        fig_p = run_dir / fig_name
        if fig_p.exists():
            print(f"\n--- {label}: {fig_name} ---")
            display(Image(filename=str(fig_p)))"""))

    # ─── Cell 10: Automated Unit Tests ───────────────────────────────────────────
    cells.append(md_cell("""## 9. Automated Unit Test Suite
Verifies number normalizer, classifier abstention & cross-version fallback, statement balance continuity, batch reconciliation, tie-break validation, zero overlap, and zero-fakery invariants."""))
    cells.append(code_cell(r"""!python -m pytest tests/ -v"""))

    notebook_content = {
        "cells": cells,
        "metadata": {
            "colab": {
                "name": "SmartCompta_AI_Colab.ipynb",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2, ensure_ascii=False)

    print(f"Notebook generated successfully at: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    make_notebook()
