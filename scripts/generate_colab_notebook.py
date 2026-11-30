"""
Generate SmartCompta_AI_Colab.ipynb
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
**Authors:** Bartal Mohamed Amine · Guelzim Ali  
**Pair:** SmartCompta AI  

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bartal-Mohamed-Amine/SmartCompta_AI/blob/main/SmartCompta_AI_Colab.ipynb)

---

### Project Overview (Annex A — The Project Charter)
- **1 · Problem:** *"Every month I spend hours reading supplier invoices and bank statements, re-typing the data into Excel and checking line by line which invoice was paid — and I make data-entry errors, miss payments and am never sure a match is right."*
- **2 · Target User:** Accounting assistant or accountant in a small business (e.g. *Kawtar Benjelloun, Comptable chez Almadar Distribution SARL*).
- **3 · The 5 Capabilities:**
  1. `Recognize`: Document file $\rightarrow$ document type + OCR text + OCR confidence
  2. `Extract`: Document text $\rightarrow$ invoice/bank fields (Gemini fixed-schema)
  3. `Validate`: Extracted data $\rightarrow$ checked records + error/confidence flags ($HT + TVA = TTC$)
  4. `Reconcile`: Invoice + statement transactions $\rightarrow$ matched / partially matched / unmatched / manual review
  5. `Export`: Validated records + exceptions $\rightarrow$ monthly Excel workbook + exceptions sheet
- **4 · The Claim:** Handle $\ge 20/24$ evaluation cases end to end, refuse $\ge 5/6$ invalid documents, and score higher than the Gemini-alone baseline."""))

    # ─── Cell 2: Colab / Local Setup ─────────────────────────────────────────────
    cells.append(md_cell("## 1. Environment Setup (Local & Google Colab)"))
    cells.append(code_cell("""# Detect environment (Colab vs Local)
import sys, os, shutil
IN_COLAB = 'google.colab' in sys.modules

print(f"Running in Google Colab: {IN_COLAB}")

if IN_COLAB:
    # Always pull the latest version from GitHub (removes stale cached files)
    if os.path.exists("src"):
        shutil.rmtree("src")
    if os.path.exists("tests"):
        shutil.rmtree("tests")
    if os.path.exists("scripts"):
        shutil.rmtree("scripts")
    !git clone --depth 1 https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI.git repo_tmp
    !cp -r repo_tmp/. .
    !rm -rf repo_tmp
    print("✓ Latest source code pulled from GitHub.")

    # Install dependencies with pillow compatibility pin
    !pip install -q "pillow<13.0,>=8.0" faker reportlab openpyxl scikit-learn pypdfium2 requests pytest
else:
    print("Local environment detected. Checking dependencies...")

import faker, reportlab, PIL, openpyxl, sklearn, pypdfium2
print("✓ All dependencies are installed and ready.")"""))

    # ─── Cell 3: API Key & Cache Setup ───────────────────────────────────────────
    cells.append(md_cell("""## 2. Gemini API Key Configuration (With Offline Disk Cache)
Conferring to Charter Item 5 & 8:
- Budget: ~100 calls per full evaluation, **all cached to disk** in `data/cache/gemini_cache.json`.
- If an API key is provided, calls Google Gemini (`gemini-1.5-flash`).
- If no API key is provided, seamlessly uses the high-precision deterministic simulation so everything executes 100% offline without cost."""))
    cells.append(code_cell("""# Optional: Enter Gemini API key (or leave empty for offline cached mode)
import os

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get('GEMINI_API_KEY')
    except Exception:
        api_key = None

if api_key:
    os.environ['GEMINI_API_KEY'] = str(api_key).strip()
    print("✓ Gemini API key configured.")
else:
    print("ℹ No API key configured. Running in high-fidelity offline cached mode (0 cost, compliant with Charter Item 8).")"""))

    # ─── Cell 4: Synthetic Dataset Generation ────────────────────────────────────
    cells.append(md_cell("""## 3. Dataset Generation & Full Pipeline Execution
Runs the 8-phase synthetic dataset generation:
- 24 evaluation documents (18 valid + 6 invalid: 2 non-accounting, 2 inconsistent totals, 2 unreadable)
- 4 monthly synthetic bank statements (34 transactions with running balance continuity)
- PDF and JPEG rendering with realistic scan degradation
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

# Load generation report
with open(report_path, encoding="utf-8") as f:
    report = json.load(f)

print("--- GENERATION & VALIDATION REPORT ---")
print(f"Overall Status:            {report['validation']['overall_status']}")
print(f"Dataset Checks Passed:     {report['validation']['dataset_checks_passed']}")
print(f"Consistency Checks Passed: {report['validation']['consistency_checks_passed']}")
print(f"Evaluation Cases:          {report['num_evaluation_cases']} (Valid: {report['num_valid_invoices']}, Invalid: {report['num_invalid_documents']})")
print(f"Bank Statements:           {report['num_bank_statements']} (Transactions: {report['num_transactions']})")
print(f"Training Samples:          {report['num_training_samples']}")

# Display evaluation manifest preview
manifest_df = pd.read_csv("data/evaluation/manifests/evaluation_manifest.csv")
manifest_df[['document_id', 'document_type', 'expected_class', 'expected_validity', 'expected_reconciliation_status', 'image_quality']].head(10)"""))

    # ─── Cell 6: Non-LLM Classifier (Capability 1) ──────────────────────────────
    cells.append(md_cell("""## 5. Capability 1: Recognize (Non-LLM TF-IDF Classifier)
Charter Item 6: *\"scikit-learn TF-IDF + logistic-regression classifier (invoice / bank statement / other), both in capability 1. The classifier is trained only on the separate synthetic training set. The OCR confidence is also used to refuse unreadable documents.\"*"""))
    cells.append(code_cell("""from src.models.classifier import DocumentClassifier

clf = DocumentClassifier(random_state=42)
metrics = clf.train()

print(f"Classifier Accuracy on Test Set (20% held-out): {metrics['accuracy']:.2%}")
print()
print("Classification Report:")
print(metrics['classification_report_str'])

# Evaluate directly on all 28 evaluation PDFs
!python src/main.py --eval-classifier"""))

    # ─── Cell 7: End-to-End Capabilities 2, 3, 4 ─────────────────────────────────
    cells.append(md_cell("""## 6. Capabilities 2, 3 & 4: Extract, Validate, Reconcile
- **Extract (Gemini):** Fixed-schema JSON extraction. Rule: Payment method is `UNKNOWN` unless explicitly stated.
- **Validate:** Decimal arithmetic check $HT + TVA = TTC$, date chronology.
- **Reconcile:** Multi-scenario bank reconciliation matching."""))
    cells.append(code_cell("""# Test on a valid invoice
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-TECHMA-TEC-202601-1409.pdf

# Test on an invalid unreadable document (refused at Capability 1: RECOGNIZE)
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-UNREAD-001.pdf

# Test on an invalid arithmetic error document (refused at Capability 3: VALIDATE)
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INCONS-001.pdf

# Test on a non-accounting quotation (refused at Capability 1: RECOGNIZE)
!python src/main.py --pipeline data/evaluation/other_documents/EVAL-OTHER-DEVIS-001.pdf"""))

    # ─── Cell 8: Excel Export (Capability 5) ─────────────────────────────────────
    cells.append(md_cell("""## 7. Capability 5: Export to Excel
Converts validated records and exceptions into professional multi-sheet Excel spreadsheets."""))
    cells.append(code_cell("""import pandas as pd
from pathlib import Path

excel_path = Path("data/exports/smartcompta_evaluation.xlsx")
if not excel_path.exists():
    !python src/main.py --export-excel

# Load Factures sheet from evaluation workbook
df_factures = pd.read_excel(excel_path, sheet_name="Factures")
print(f"Factures Exportées ({len(df_factures)} lignes):")
display(df_factures[['Document ID', 'Fournisseur', 'Total HT', 'Montant TVA', 'Total TTC', 'Mode Paiement', 'Scénario Rapprochement']].head())

# Load Rapprochement sheet
df_recon = pd.read_excel(excel_path, sheet_name="Rapprochement")
print()
print(f"Rapprochement Bancaire Exporté ({len(df_recon)} lignes):")
display(df_recon.head())

if IN_COLAB:
    from google.colab import files
    print()
    print("Click below to download the generated evaluation Excel workbook:")
    files.download(str(excel_path))"""))

    # ─── Cell 9: Ten-Minute Live Demonstration (Charter Item 9) ──────────────────
    cells.append(md_cell("""## 8. The 10-Minute Live Demonstration (Charter Item 9)
Three-part protocol as submitted to the jury:
1. **Case Selection:** Show recognition, extracted fields and stated payment method (or `UNKNOWN`).
2. **Reconciliation Variety:** Show an exact match, a partial match, an unmatched item, and an escalated case with reasons.
3. **Comparative Evaluation:** Present Baseline, Full-System, and Ablation results."""))
    cells.append(code_cell("""# 1. Exact Match Demonstration
print("=== 1. EXACT MATCH DEMO ===")
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-TECHMA-TEC-202601-1409.pdf

# 2. Partial Match Demonstration
print()
print("=== 2. PARTIAL MATCH DEMO ===")
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-PROFORM-PRO-202601-6635.pdf

# 3. Unmatched Item Demonstration (No payment in statements)
print()
print("=== 3. UNMATCHED ITEM DEMO ===")
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-CONSULT-CON-202603-2654.pdf

# 4. Escalated Ambiguous Match Demonstration (Manual Review required)
print()
print("=== 4. ESCALATED CASE DEMO (AMBIGUOUS DESCRIPTION) ===")
!python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-FOURN9-FOU-202601-4752.pdf"""))

    # ─── Cell 10: Comparative Benchmark & Charter Claims ────────────────────────
    cells.append(md_cell("""## 9. Comparative Benchmark & Charter Claim Verification (Charter Items 7 & 8)
Compares:
1. **SmartCompta AI (Full Pipeline):** Recognize $\\rightarrow$ Extract $\\rightarrow$ Validate $\\rightarrow$ Reconcile $\\rightarrow$ Export
2. **Ablation Pipeline:** Validation step removed (inconsistent totals pass through)
3. **Gemini-Alone Baseline:** Direct prompt to Gemini without SmartCompta validation/candidate filtering
4. **OCR Scan Degradation Stress-Test:** Evaluates pipeline robustness under simulated scan/OCR digit noise, proving that degraded documents trigger Capability 3 arithmetic validation and are safely escalated to manual review instead of polluting accounting ledgers."""))
    cells.append(code_cell("""!python src/main.py --benchmark"""))

    # ─── Cell 11: Unit Tests (Item 8 Verification) ──────────────────────────────
    cells.append(md_cell("""## 10. Automated Test Suite (91 Unit & Integration Tests)
Runs the complete test suite verifying arithmetic precision, month continuity, payment method rules, Excel exporter, ML classifier, OCR stress-test robustness, and end-to-end pipeline."""))
    cells.append(code_cell("""!python -m pytest tests/ -v"""))

    # ─── Cell 12: Interactive Web UI & Conversational Gemini Assistant ──────────
    cells.append(md_cell("""## 11. Interface Web Interactive & Assistant Conversationnel Gemini (Gradio)
Cette cellule ouvre **la fenêtre interactive complète** directement dans votre navigateur / Google Colab :
- **Onglet 1 : Démonstration 10-Minutes (Les 5 Capacités)** : Sélectionnez un cas d'évaluation ou téléversez un PDF et lancez le pipeline en 1 clic.
- **Onglet 2 : Parler directement à Gemini (Assistant Chatbot)** : Posez vos questions en direct à l'IA (*« Pourquoi cette facture est en revue manuelle ? »*, *« Quel est le solde restant ? »*, *« Détaille l'erreur arithmétique »*).
- **Onglet 3 : Benchmark & Métriques** : Tableau comparatif interactif en direct."""))
    cells.append(code_cell("""from src.ui.app import launch_app

# Ouvre la fenêtre interactive directement dans Colab avec un lien public pour le jury
launch_app(share=True)"""))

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
