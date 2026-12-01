# SmartCompta AI — Automated Accounting AI Pipeline

**Université Internationale de Rabat (UIR) — 4th Year Artificial Intelligence Project**  
**Academic Year:** 2026–2027  

**Authors:** Bartal Mohamed Amine · Guelzim Ali  
**Pair:** SmartCompta AI  
**Charter Submission:** [PROJECT_CHARTER_ANNEX_A.md](PROJECT_CHARTER_ANNEX_A.md) | [PROJECT_CHARTER_ANNEX_A.pdf](PROJECT_CHARTER_ANNEX_A.pdf) (1-Page PDF)  
**Interactive Notebook:** [SmartCompta_AI_Colab.ipynb](SmartCompta_AI_Colab.ipynb) (Runs locally and on Google Colab)

---

## Project Overview

SmartCompta AI is an AI-powered system for automating supplier invoice and bank statement processing, strictly conforming to the 10 points of the Project Charter (Annex A) and evaluated under a zero-fakery protocol.

The system integrates:
- **Capability 1 (Recognize):** Document classification (`INVOICE`, `BANK_STATEMENT`, `OTHER`) via TF-IDF + Logistic Regression (Non-LLM), PDF text layer extraction via `pypdfium2` when present and good, and real OCR via Tesseract (`pytesseract`) on scan images or image-only PDFs, deriving readability from real OCR confidence.
- **Capability 2 (Extract):** Fixed-schema JSON extraction powered by Google Gemini (configurable via `GEMINI_MODEL`, defaulting to `gemini-3.5-flash`, with strict provenance and persistent disk caching).
- **Capability 3 (Validate):** Decimal arithmetic consistency checks ($HT + TVA = TTC$, date chronology, balance continuity).
- **Capability 4 (Reconcile):** Candidate transaction generation from bank statements + multi-scenario deterministic matching rules.
- **Capability 5 (Export):** Automated multi-sheet monthly Excel workbooks (`data/exports/*.xlsx`) with exceptions sheet.
- **Comparative Benchmark:** Real 3-configuration evaluation (Gemini-Alone Baseline vs Full Pipeline vs Ablation without Validation) on 24 anonymized cases.
- **24 evaluation cases:** 18 valid invoices + 6 invalid documents (2 non-accounting, 2 inconsistent totals, 2 unreadable) + 4 monthly bank statements (34 transactions).
- **Separate training set:** 300 independent samples across 3 classes with zero overlap.

---

## Requirements

- Python 3.11+ (tested on Python 3.13)
- Windows 10/11 or Linux / Google Colab

---

## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI.git
cd SmartCompta_AI
```

### Step 2 — Create a virtual environment

```powershell
python -m venv venv
```

### Step 3 — Activate the virtual environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

If you get a script execution error, run first:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 4 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

## Generating the Datasets

All commands are run from the **`SmartCompta_AI/`** directory.

### Generate everything

```powershell
python src/main.py --generate-all --overwrite
```

This runs:
1. Generates the 24 evaluation cases + 4 bank statements
2. Generates PDFs and images for all documents
3. Generates the 300-sample classifier training dataset
4. Runs all validation and consistency checks (171 checks)
5. Produces the generation report (`reports/generation_report.json`)
6. Exports datasets to styled Excel workbooks (`data/exports/*.xlsx`)
7. Trains and serializes the ML document classifier (`models/document_classifier.joblib`)
8. Benchmarks the automated reconciliation engine against ground truth

### Export datasets to Excel

```powershell
python src/main.py --export-excel
```

Generates:
- `data/exports/smartcompta_evaluation.xlsx` (5 sheets: Factures, Relevés Bancaires, Transactions Bancaires, Rapprochement, Manifeste)
- `data/exports/smartcompta_training.xlsx` (2 sheets: Échantillons Entraînement, Statistiques Classes)

---

## Running the Comparative Evaluation Benchmark

Conforming to Charter Annex A and Zero-Fakery Protocol:

```powershell
python src/main.py --benchmark
```

Runs the 3 evaluation configurations across the 24 anonymized cases:
1. **Gemini-Alone Baseline**: Direct fixed prompt to Gemini without SmartCompta validation or candidate filtering.
2. **SmartCompta AI (Full Pipeline)**: Recognize $\rightarrow$ Extract $\rightarrow$ Validate $\rightarrow$ Reconcile $\rightarrow$ Export.
3. **Ablation Pipeline (Without Validation)**: Same pipeline with Capability 3 (Validate) disabled.

All outputs are saved to:
- `results/benchmark_results.json`: Full case-by-case predictions, expected values, failure reasons, and run provenance.
- `results/summary_table.csv`: Side-by-side metrics across all configurations.
- `results/e2e_accuracy.png`: End-to-end accuracy bar chart.
- `results/accuracy_by_case_type.png`: Valid invoices vs invalid refusals.
- `results/failure_breakdown.png`: Failure breakdown by pipeline step (`RECOGNIZE`, `EXTRACT`, `VALIDATE`, `RECONCILE`).

---

## Running Unit Tests

The test suite covers arithmetic precision, bank continuity, payment method rules, Excel exporter, document classifier ML, reconciliation engine, leak-free invariance, and cache integrity:

```powershell
python -m pytest tests/ -v
```

97 unit tests are run across 5 test suites:
- `tests/test_accounting.py` (66 tests)
- `tests/test_classifier.py` (7 tests)
- `tests/test_excel_exporter.py` (6 tests)
- `tests/test_reconciliation_engine.py` (6 tests)
- `tests/test_pipeline_and_benchmark.py` (12 tests)

---

## Output Directory Structure

```
SmartCompta_AI/
│
├── data/
│   ├── evaluation/
│   │   ├── anonymized_cases/     ← Anonymized evaluation cases (case_01.pdf ... case_24.pdf, case_21/22.jpg)
│   │   ├── invoices/             ← Generated invoice PDFs & images
│   │   ├── bank_statements/      ← Bank statement PDFs & images (4 monthly)
│   │   ├── other_documents/      ← Non-accounting docs (devis, bon de livraison)
│   │   ├── ground_truth/         ← Isolated answer keys (scorer use ONLY)
│   │   │   ├── evaluation_invoices_ground_truth.json
│   │   │   ├── bank_transactions_ground_truth.json
│   │   │   ├── reconciliation_ground_truth.json
│   │   │   └── anonymized_mapping.json
│   │   └── manifests/            ← Evaluation manifest CSV
│   │
│   ├── training/                 ← 300 independent training samples
│   ├── cache/                    ← Gemini disk cache with provenance tags
│   └── exports/                  ← Formatted Excel (.xlsx) workbooks
│
├── models/
│   └── document_classifier.joblib ← Trained scikit-learn TF-IDF model
│
├── reports/
│   └── generation_report.json    ← Dataset validation report
│
├── results/                      ← Benchmark deliverables
│   ├── benchmark_results.json    ← Full run outputs + provenance
│   ├── summary_table.csv         ← Summary metrics table
│   ├── e2e_accuracy.png          ← Figure 1
│   ├── accuracy_by_case_type.png ← Figure 2
│   └── failure_breakdown.png     ← Figure 3
│
├── src/                          ← Source code
│   ├── accounting/               ← Rules & reconciliation engine
│   ├── evaluation/               ← Anonymizer, scorer, comparative benchmark
│   ├── gemini/                   ← Gemini API client with strict mode & rate limiter
│   ├── generators/               ← Data, PDF, image generators
│   ├── models/                   ← ML document classifier
│   ├── pipeline/                 ← 5-capability SmartCompta pipeline
│   ├── ui/                       ← Gradio interactive interface
│   ├── utils/                    ← Config, IDs, Excel exporter
│   └── validation/               ← Consistency & dataset checkers
│
└── tests/                        ← Unit & integration test suites (97 tests)
```

---

## Reconciliation Scenarios Covered

| Scenario | Description | Expected Status |
|---|---|---|
| EXACT_MATCH | Bank debit exactly matches invoice TTC | MATCHED |
| PARTIAL_MATCH | Bank debit covers only part of invoice | PARTIALLY_MATCHED |
| NO_PAYMENT | No corresponding bank transaction | UNMATCHED |
| AMBIGUOUS | Transaction exists but description is unclear | MANUAL_REVIEW |
| GROUPED_PAYMENT | One transaction covers multiple invoices | MANUAL_REVIEW |
| CASH_PAYMENT | Cash payment declared; no bank transaction expected | NOT_APPLICABLE |
| METHOD_NO_TRANSACTION | Payment method stated but no matching transaction | MANUAL_REVIEW |
| DECOY_ONLY | Similar-amount transaction but different supplier | UNMATCHED |

---

## Payment Method Rules

The system strictly distinguishes **payment method** from **payment status**:

| Payment Method | When Set |
|---|---|
| `CASH` | Only when explicitly written on the invoice |
| `CHEQUE` | Only when explicitly written on the invoice |
| `BANK_TRANSFER` | Only when explicitly written on the invoice |
| `UNKNOWN` | When no payment method is stated |

A bank transaction is **never** used to infer the payment method on an invoice.

---

## Known System Limitations

To uphold transparency and the zero-fakery protocol:
1. **Tesseract OCR Dependency:** Real OCR via `pytesseract` is implemented for `.jpg` scan images and image-only PDFs, deriving readability from actual Tesseract token confidence. However, it requires the `tesseract-ocr` system binary (`apt install tesseract-ocr` on Linux/Colab). When running locally on a host without `tesseract` installed, degraded scan JPGs (`case_21.jpg`, `case_22.jpg`) cannot be OCR'd and fail loudly as `OCR_UNAVAILABLE` rather than faking a refusal.
2. **Reconciliation Tie-Break:** Capability 4 flags ambiguous cases for manual review via deterministic rules rather than calling an interactive Gemini tie-break.

---

## Project Information

| Field | Value |
|---|---|
| Project | SmartCompta AI |
| Authors | Bartal Mohamed Amine, Guelzim Ali |
| Institution | Université Internationale de Rabat (UIR) |
| Year | 4th Year — Artificial Intelligence |
| Academic Year | 2026–2027 |
| Currency | MAD (Moroccan Dirham) |
| Language | French (documents) |
