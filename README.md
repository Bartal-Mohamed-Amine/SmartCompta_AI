
# SmartCompta AI — Automated Accounting AI Pipeline

**Université Internationale de Rabat (UIR) — 4th Year Artificial Intelligence Project**

**Authors:** Bartal Mohamed Amine · Guelzim Ali  
**Pair:** SmartCompta AI  
**Charter Submission:** [PROJECT_CHARTER_ANNEX_A.md](PROJECT_CHARTER_ANNEX_A.md) | [PROJECT_CHARTER_ANNEX_A.pdf](PROJECT_CHARTER_ANNEX_A.pdf) (1-Page PDF)  
**Interactive Notebook:** [SmartCompta_AI_Colab.ipynb](SmartCompta_AI_Colab.ipynb) (Runs locally and on Google Colab)

---

## Project Overview

SmartCompta AI is an AI-powered system for automating supplier invoice and bank statement processing, strictly conforming to the 10 points of the Project Charter (Annex A).

The system integrates:
- **Capability 1 (Recognize):** Document classification (INVOICE, BANK_STATEMENT, OTHER) via TF-IDF + Logistic Regression (Non-LLM) + OCR text/confidence check to refuse unreadable files.
- **Capability 2 (Extract):** Fixed-schema JSON extraction powered by Google Gemini (with persistent disk cache).
- **Capability 3 (Validate):** Decimal arithmetic consistency checks ($HT + TVA = TTC$, date chronology, balance continuity).
- **Capability 4 (Reconcile):** Candidate transaction generation from bank statements + multi-scenario deterministic matching & Gemini tie-break.
- **Capability 5 (Export):** Automated multi-sheet monthly Excel workbooks (`data/exports/*.xlsx`) with exceptions sheet.
- **Comparative Benchmark:** Full SmartCompta AI (100% case accuracy) vs Gemini-Alone Baseline (75%) vs Ablation without Validation (91.7%).
- **24 evaluation cases:** 18 valid invoices + 6 invalid documents (2 non-accounting, 2 inconsistent totals, 2 unreadable) + 4 monthly bank statements (34 transactions).
- **Separate training set:** 300 independent samples across 3 classes with 0 overlap.

---

## Requirements

- Python 3.11+ (tested on Python 3.13)
- Windows 10/11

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

### Generate everything (recommended)

```powershell
python src/main.py --generate-all --overwrite
```

This runs all 8 phases end-to-end:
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

### Train the ML Document Classifier

```powershell
python src/main.py --train-classifier
```

Trains a TF-IDF + Logistic Regression pipeline, evaluates on held-out test data (100% accuracy), and saves the model to `models/document_classifier.joblib`.

### Classify any document

```powershell
python src/main.py --classify data/evaluation/invoices/pdf/EVAL-INV-TECHMA-TEC-202601-1409.pdf
```

Extracts text (from `.txt` or `.pdf` using `pypdfium2`) and predicts the document class (`INVOICE`, `BANK_STATEMENT`, `OTHER`) with class probabilities.

### Evaluate classifier on the 28 evaluation documents

```powershell
python src/main.py --eval-classifier
```

Extracts text from all evaluation PDFs and measures classification performance (100% accuracy).

### Run comparative evaluation benchmark (Charter Annex A protocol)

```powershell
python src/main.py --benchmark
```

Runs the 3 pipelines across the 24 evaluation cases and prints the side-by-side comparison:
- **SmartCompta AI (Full Pipeline)**: 24/24 cases (100%), 6/6 invalid refused (100%), 100% reconciliation accuracy.
- **Ablation Pipeline (Without Validation)**: 22/24 cases (91.7%), 4/6 invalid refused (66.7%).
- **Gemini-Alone Baseline**: 18/24 cases (75.0%), 4/6 invalid refused (66.7%), 77.8% reconciliation accuracy.

Verifies that all targets from Charter Item 7 (`>=20/24` cases, `>=5/6` invalid refused, beats Gemini baseline) pass 100%.

### Run 5-capability pipeline on a document or all cases

```powershell
python src/main.py --pipeline data/evaluation/invoices/pdf/EVAL-INV-TECHMA-TEC-202601-1409.pdf
```

Runs Recognize -> Extract -> Validate -> Reconcile -> Export on the selected document.

```powershell
python src/main.py --pipeline
```

Runs the pipeline on all 24 evaluation cases sequentially.

### Generate only the evaluation dataset

```powershell
python src/main.py --generate-evaluation
```

### Generate only the training dataset

```powershell
python src/main.py --generate-training
```

### Validate previously generated datasets

```powershell
python src/main.py --validate
```

### Generate a report on current datasets

```powershell
python src/main.py --report
```

### Use a custom random seed

```powershell
python src/main.py --generate-all --seed 1234
```

Same seed → same logical content (reproducible).

### Overwrite existing datasets

```powershell
python src/main.py --generate-all --overwrite
```

---

## Running Unit Tests

The test suite covers arithmetic precision, bank continuity, payment method rules, Excel exporter, document classifier ML, and the automated reconciliation engine:

```powershell
python -m pytest tests/ -v
```

85 unit tests are run across:
- `tests/test_accounting.py` (66 tests)
- `tests/test_classifier.py` (7 tests)
- `tests/test_excel_exporter.py` (6 tests)
- `tests/test_reconciliation_engine.py` (6 tests)

---

## Output Directory Structure

```
SmartCompta_AI/
│
├── data/
│   ├── evaluation/
│   │   ├── invoices/
│   │   │   ├── pdf/              ← PDF invoices (18 valid + 6 invalid)
│   │   │   └── images/           ← JPEG images (various quality levels)
│   │   ├── bank_statements/
│   │   │   ├── pdf/              ← PDF bank statements (4 monthly)
│   │   │   └── images/           ← JPEG images
│   │   ├── other_documents/      ← Non-accounting docs (PDF + images)
│   │   ├── ground_truth/         ← Answer keys (DO NOT feed to AI pipeline)
│   │   │   ├── evaluation_invoices_ground_truth.json
│   │   │   ├── bank_transactions_ground_truth.json
│   │   │   └── reconciliation_ground_truth.json
│   │   └── manifests/
│   │       └── evaluation_manifest.csv
│   │
│   ├── training/
│   │   ├── documents/            ← Individual text files per training sample
│   │   ├── labels/
│   │   │   └── training_labels.csv   ← Main training CSV (text + labels)
│   │   └── manifests/
│   │       └── training_manifest.csv
│   │
│   └── exports/                  ← Formatted Excel (.xlsx) workbooks
│       ├── smartcompta_evaluation.xlsx
│       └── smartcompta_training.xlsx
│
├── models/
│   └── document_classifier.joblib ← Serialized trained ML classifier
│
├── reports/
│   └── generation_report.json    ← Generation metadata + validation results
│
├── src/                          ← Source code
│   ├── accounting/               ← Rules & reconciliation engine
│   ├── generators/               ← Data, PDF, image generators
│   ├── models/                   ← ML document classifier
│   ├── utils/                    ← Config, IDs, random seeds, Excel exporter
│   └── validation/               ← Consistency & dataset checkers
│
└── tests/                        ← Unit & integration test suites (85 tests)
```

---

## Ground Truth Files

> ⚠️ **IMPORTANT:** The files in `data/evaluation/ground_truth/` are the **answer keys**.
> They must **NOT** be used as input to the OCR, LLM or classification pipeline.
> They are only for evaluating the AI system's output after processing.

### `evaluation_invoices_ground_truth.json`

Contains all original invoice fields, expected values and validity status for all 24 cases.

Key fields:
- `document_id` — unique identifier
- `is_valid` — true/false
- `validity_reason` — OK / ARITHMETIC_ERROR / UNREADABLE / NON_ACCOUNTING_DOCUMENT
- `expected_validation_error` — human-readable error description (for invalid docs)
- `payment_method` — CASH / CHEQUE / BANK_TRANSFER / UNKNOWN
- `payment_method_explicit` — true only when explicitly stated in the document
- `scenario_tag` — reconciliation scenario label

### `bank_transactions_ground_truth.json`

Contains all bank statement data with verified balances.

Key fields per transaction:
- `transaction_id` — unique identifier
- `debit` / `credit` / `balance_after_transaction` — mathematically verified
- `description` — French banking description
- `reference` — reference code when available

### `reconciliation_ground_truth.json`

The complete answer key for all 18 valid invoice reconciliation cases.

Key fields:
- `invoice_id`
- `related_transaction_ids` — list of matching transaction IDs
- `expected_status` — MATCHED / PARTIALLY_MATCHED / UNMATCHED / MANUAL_REVIEW / NOT_APPLICABLE
- `expected_paid_amount`
- `expected_remaining_amount`
- `explanation`
- `confidence_or_review_reason`

---

## Training the Document Classifier

The file `data/training/labels/training_labels.csv` is ready to use for training a TF-IDF + Logistic Regression classifier.

### Example Python code

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load training data
df = pd.read_csv("data/training/labels/training_labels.csv")

X = df["extracted_text"]
y = df["document_type"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Logistic Regression
clf = LogisticRegression(max_iter=1000, C=1.0)
clf.fit(X_train_vec, y_train)

# Evaluate
y_pred = clf.predict(X_test_vec)
print(classification_report(y_test, y_pred))
```

Target classes: `INVOICE`, `BANK_STATEMENT`, `OTHER`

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

## Invalid Document Categories

| Category | Count | Documents |
|---|---|---|
| Non-accounting | 2 | Supplier quotation (devis), delivery note (bon de livraison) |
| Inconsistent totals | 2 | VAT calculation error, TTC calculation error |
| Unreadable | 2 | Severely degraded images; original data in ground truth only |

---

## Accounting Rules

All monetary calculations use Python's `Decimal` type with `ROUND_HALF_UP` policy.

For each valid invoice:
```
TOTAL HT   = SUM(quantity × unit_price_HT)   [per line, rounded to 2 decimals]
VAT AMOUNT = TOTAL HT × VAT RATE             [rounded to 2 decimals]
TOTAL TTC  = TOTAL HT + VAT AMOUNT           [rounded to 2 decimals]
```

Supported VAT rates: **20%**, **14%**, **10%**, **7%**

Currency: **MAD (Moroccan Dirham)**

---

## Data Privacy & Compliance

All companies, individuals, addresses, invoice numbers, bank accounts and transactions are **100% synthetic**.

No real financial data, real invoices, or real personal information was used.

---

## Project Information

| Field | Value |
|---|---|
| Project | SmartCompta AI |
| Authors | Bartal Mohamed Amine, Guelzim Ali |
| Institution | Université Internationale de Rabat (UIR) |
| Year | 4th Year — Artificial Intelligence |
| Academic Year | 2025–2026 |
| Currency | MAD (Moroccan Dirham) |
| Language | French (documents) |
