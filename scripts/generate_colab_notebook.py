"""
Generate SmartCompta_AI_Colab.ipynb
Conforming to Charter Annex A and Zero-Fakery Protocol.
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
    cells.append(md_cell(r"""# SmartCompta AI — Synthetic Dataset Generator & End-to-End Pipeline
**Université Internationale de Rabat (UIR) — 4th Year Artificial Intelligence Project**  
**Academic Year:** 2026–2027  
**Authors:** Bartal Mohamed Amine · Guelzim Ali  
**Pair:** SmartCompta AI  

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bartal-Mohamed-Amine/SmartCompta_AI/blob/main/SmartCompta_AI_Colab.ipynb)

---

### Project Overview (Annex A — The Project Charter)
- **1 · Problem:** *"Every month I spend hours reading supplier invoices and bank statements, re-typing the data into Excel and checking line by line which invoice was paid — and I make data-entry errors, miss payments and am never sure a match is right."*
- **2 · Target User:** Accounting assistant or accountant in a small business (e.g. *Kawtar Benjelloun, Comptable chez Almadar Distribution SARL*).
- **3 · The 5 Capabilities:**
  1. `Recognize`: Document file $\rightarrow$ document type + PDF text layer (`pypdfium2`) / Tesseract OCR + confidence check
  2. `Extract`: Document text $\rightarrow$ invoice/bank fields (Gemini fixed-schema, cached to disk)
  3. `Validate`: Extracted data $\rightarrow$ checked records + error/confidence flags ($HT + TVA = TTC$, date sanity)
  4. `Reconcile`: Invoice + statement transactions $\rightarrow$ matched / partially matched / unmatched / manual review
  5. `Export`: Validated records + exceptions $\rightarrow$ monthly Excel workbook + exceptions sheet
- **4 · Evaluation Protocol:** Anonymized 24 evaluation cases (18 valid + 6 invalid) evaluated across 3 configurations:
  1. `Gemini-Alone Baseline`
  2. `SmartCompta AI (Full Pipeline)`
  3. `Ablation (Without Validation)`"""))

    # ─── Cell 2: Colab / Local Setup ─────────────────────────────────────────────
    cells.append(md_cell("## 1. Environment Setup (Local & Google Colab)"))
    cells.append(code_cell("""# Detect environment (Colab vs Local)
import sys, os, shutil
IN_COLAB = 'google.colab' in sys.modules

print(f"Running in Google Colab: {IN_COLAB}")

if IN_COLAB:
    # Pull latest source from GitHub
    if os.path.exists("src"):
        shutil.rmtree("src")
    if os.path.exists("tests"):
        shutil.rmtree("tests")
    if os.path.exists("scripts"):
        shutil.rmtree("scripts")
    !git clone --depth 1 https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI.git repo_tmp
    !cp -r repo_tmp/. .
    !rm -rf repo_tmp
    print("✓ Latest source code cloned from GitHub.")

    # Install system OCR and Python dependencies
    !apt-get update -qq && apt-get install -y -qq tesseract-ocr tesseract-ocr-fra
    !pip install -q "pillow<13.0,>=8.0" faker reportlab openpyxl scikit-learn pypdfium2 pytesseract requests pytest matplotlib
else:
    print("Local environment detected. Checking dependencies...")

import faker, reportlab, PIL, openpyxl, sklearn, pypdfium2, pytesseract, requests, matplotlib
print("✓ All dependencies are installed and ready.")"""))

    # ─── Cell 3: API Key & Cache Setup ───────────────────────────────────────────
    cells.append(md_cell("""## 2. Gemini API Key Configuration (Strict Mode)
Conforming to Charter Item 5 & 8 and Zero-Fakery Protocol:
- Live API calls are made with a rate limiter (<= 15 requests/min).
- Every call is cached with cryptographic provenance (`source: "real"`, model, timestamp).
- Strict mode is active: if no key is found or a call fails, execution halts loudly (no silent fallback or mock simulation)."""))
    cells.append(code_cell("""import os

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get('GEMINI_API_KEY')
    except Exception:
        api_key = None

if api_key:
    os.environ['GEMINI_API_KEY'] = str(api_key).strip()
    print("✓ Gemini API key configured from environment / Colab secrets.")
else:
    print("⚠ GEMINI_API_KEY is not set. Add it in Colab Secrets (key icon on the left) as 'GEMINI_API_KEY'.")"""))

    # ─── Cell 4: Synthetic Dataset Generation ────────────────────────────────────
    cells.append(md_cell("""## 3. Dataset Generation & Validation
Generates the synthetic dataset:
- 24 evaluation cases (18 valid invoices + 6 invalid documents: 2 non-accounting, 2 inconsistent totals, 2 unreadable)
- 4 monthly synthetic bank statements (34 transactions with running balance continuity)
- 300-sample independent classifier training dataset
- 171 automated validation and consistency checks
- Formatted Excel workbooks generation (`smartcompta_evaluation.xlsx` and `smartcompta_training.xlsx`)"""))
    cells.append(code_cell("""!python src/main.py --generate-all --overwrite"""))

    # ─── Cell 5: Inspect Generation Report ────────────────────────────────────────
    cells.append(md_cell("## 4. Inspection of Validation Results & Manifest"))
    cells.append(code_cell("""import json, pandas as pd
from pathlib import Path

report_path = Path("reports/generation_report.json")
if not report_path.exists():
    !python src/main.py --report

with open(report_path, encoding="utf-8") as f:
    report = json.load(f)

print("--- GENERATION & VALIDATION REPORT ---")
print(f"Overall Status:            {report['validation']['overall_status']}")
print(f"Dataset Checks Passed:     {report['validation']['dataset_checks_passed']}")
print(f"Consistency Checks Passed: {report['validation']['consistency_checks_passed']}")
print(f"Evaluation Cases:          {report['num_evaluation_cases']} (Valid: {report['num_valid_invoices']}, Invalid: {report['num_invalid_documents']})")
print(f"Bank Statements:           {report['num_bank_statements']} (Transactions: {report['num_transactions']})")
print(f"Training Samples:          {report['num_training_samples']}")

manifest_df = pd.read_csv("data/evaluation/manifests/evaluation_manifest.csv")
display(manifest_df[['document_id', 'document_type', 'expected_class', 'expected_validity', 'expected_reconciliation_status', 'image_quality']].head(10))"""))

    # ─── Cell 6: Non-LLM Classifier (Capability 1) ──────────────────────────────
    cells.append(md_cell("""## 5. Capability 1: Recognize (Non-LLM TF-IDF Classifier)
Charter Item 6: *\"scikit-learn TF-IDF + logistic-regression classifier (invoice / bank statement / other), both in capability 1. The classifier is trained only on the separate synthetic training set.\"*"""))
    cells.append(code_cell("""from src.models.classifier import DocumentClassifier

clf = DocumentClassifier(random_state=42)
metrics = clf.train()

print(f"Classifier Accuracy on Test Set (20% held-out): {metrics['accuracy']:.2%}")
print("\nClassification Report:")
print(metrics['classification_report_str'])

!python src/main.py --eval-classifier"""))

    # ─── Cell 7: End-to-End Capabilities 2, 3, 4 ─────────────────────────────────
    cells.append(md_cell("""## 6. Capabilities 2, 3 & 4: Extract, Validate, Reconcile
- **Extract (Gemini):** Fixed-schema JSON extraction without ground-truth parameter.
- **Validate:** Decimal arithmetic check $HT + TVA = TTC$, date chronology.
- **Reconcile:** Multi-scenario bank reconciliation matching."""))
    cells.append(code_cell("""# Test on an anonymized evaluation case
!python src/main.py --pipeline data/evaluation/anonymized_cases/case_01.pdf"""))

    # ─── Cell 8: Excel Export (Capability 5) ─────────────────────────────────────
    cells.append(md_cell("""## 7. Capability 5: Export to Excel
Converts validated records and exceptions into professional multi-sheet Excel spreadsheets."""))
    cells.append(code_cell("""import pandas as pd
from pathlib import Path

excel_path = Path("data/exports/smartcompta_evaluation.xlsx")
if not excel_path.exists():
    !python src/main.py --export-excel

df_factures = pd.read_excel(excel_path, sheet_name="Factures")
print(f"Factures Exportées ({len(df_factures)} lignes):")
display(df_factures[['Document ID', 'Fournisseur', 'Total HT', 'Montant TVA', 'Total TTC', 'Mode Paiement', 'Scénario Rapprochement']].head())

df_recon = pd.read_excel(excel_path, sheet_name="Rapprochement")
print(f"\nRapprochement Bancaire Exporté ({len(df_recon)} lignes):")
display(df_recon.head())"""))

    # ─── Cell 9: Comparative Benchmark (Zero-Fakery) ────────────────────────────
    cells.append(md_cell("""## 8. Honest Comparative Benchmark (Charter Items 7 & 8)
Executes the honest 3-configuration benchmark:
1. **Gemini-Alone Baseline**
2. **SmartCompta AI (Full Pipeline)**
3. **Ablation Pipeline (Validation Disabled)**
Saves `results/summary_table.csv`, `results/benchmark_results.json`, and 3 figures."""))
    cells.append(code_cell("""!python src/main.py --benchmark"""))

    # ─── Cell 10: Display Benchmark Results and Figures ─────────────────────────
    cells.append(md_cell("""## 9. Benchmark Summary Table and Visualizations"""))
    cells.append(code_cell("""import pandas as pd
from IPython.display import Image, display

csv_path = Path("results/summary_table.csv")
if csv_path.exists():
    df_results = pd.read_csv(csv_path)
    print("=== SUMMARY TABLE ===")
    display(df_results)

for fig_name in ["e2e_accuracy.png", "accuracy_by_case_type.png", "failure_breakdown.png"]:
    fig_p = Path("results") / fig_name
    if fig_p.exists():
        print(f"\n--- {fig_name} ---")
        display(Image(filename=str(fig_p)))"""))

    # ─── Cell 11: Unit Tests ────────────────────────────────────────────────────
    cells.append(md_cell("""## 10. Automated Test Suite (98 Unit Tests)
Runs tests verifying arithmetic precision, month continuity, payment method rules, Excel exporter, ML classifier, and leak-free invariance."""))
    cells.append(code_cell("""!python -m pytest tests/ -v"""))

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
