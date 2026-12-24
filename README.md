# SmartCompta AI — Automated Accounting AI Pipeline

[![Tests](https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI/actions/workflows/tests.yml)

Reads supplier invoices and bank statements, checks the arithmetic, matches each payment to its invoice, and refuses
to answer when it is not sure.

**17 of 24 cases handled correctly from start to finish, against 10 of 24 for Gemini alone** (frozen v1 run on
synthetic documents, see the [baseline snapshot](#measured-baseline-snapshot-resultsfrozen_run_v1-strict-mode-gemini-35-flash-lite)).

![End-to-end accuracy by configuration](results/e2e_accuracy.png)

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
- **Capability 1 (Recognize):** PDF text layer extraction via `pypdfium2` when sufficient and real Tesseract OCR (`fra+eng` via `pytesseract`) on scan images or image-only PDFs, readability gating from mean OCR confidence (`< 0.45`), and TF-IDF + Logistic Regression classification (`INVOICE`, `BANK_STATEMENT`, `OTHER`) with a DEV-calibrated `LOW_CONFIDENCE` abstention threshold (`< 0.55`).
- **Capability 2 (Extract):** Fixed-schema JSON extraction powered by Google Gemini (configurable via `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`, with strict provenance and persistent disk caching) covering both invoices and full bank statements (`opening_balance`, `closing_balance`, transactions).
- **Capability 3 (Validate):** Strict financial number normalizer (`13840,98`, `13 840,98`, `13.840,98`, `13,840.98`, currency suffixes; fails loudly on ambiguous inputs), Decimal arithmetic checks ($HT + TVA = TTC$), date chronology, and bank statement balance-continuity checks ($opening + credits - debits = closing$, running line balances, month continuity).
- **Capability 4 (Reconcile):** Batch-level period reconciliation with single-use transaction allocation, strict same-supplier grouped-payment matching, and Gemini tie-break (`<= 3` existing candidates) strictly validated against the candidate list in Python.
- **Capability 5 (Export):** Automated multi-sheet monthly Excel workbooks (`data/exports/*.xlsx`) with an exceptions & refusals sheet.
- **Separate DEV & EVAL Splits:** Fresh 24-case DEV set (`data/dev/`, `seed=2027`) with verified zero overlap against the 24 frozen evaluation cases (`data/evaluation/`).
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
# Develop & iterate on DEV set (results/dev_run/)
python src/main.py --generate-dev --overwrite
python src/main.py --benchmark --dataset dev

# Run final frozen evaluation once in Colab with Tesseract + GEMINI_API_KEY (results/run_final/)
python src/main.py --benchmark --dataset eval
```

Runs the 3 evaluation configurations across the 24 anonymized cases:
1. **Gemini-Alone Baseline**: Direct fixed prompt to Gemini without SmartCompta validation or candidate filtering.
2. **SmartCompta AI (Full Pipeline)**: Recognize $\rightarrow$ Extract $\rightarrow$ Validate $\rightarrow$ Batch Reconcile (+ Tie-Break) $\rightarrow$ Export.
3. **Ablation Pipeline (Without Validation)**: Same pipeline with Capability 3 (Validate) disabled.

Outputs are saved to `results/run_final/` (eval) or `results/dev_run/` (dev), while the pre-improvement baseline remains archived in `results/frozen_run_v1/`:
- `benchmark_results.json`: Full case-by-case predictions, expected values, failure reasons, statement validation, and run provenance.
- `summary_table.csv`: Side-by-side metrics across Baseline, Frozen v1, Final, and Ablation.
- `e2e_accuracy.png`, `accuracy_by_case_type.png`, `failure_breakdown.png`: Benchmark plots.
- `results/CHANGELOG_EVAL.md`: Audit log of DEV calibration, fixes, and Rule-9 checks.

### Measured Baseline Snapshot (`results/frozen_run_v1/`, Strict Mode, `gemini-3.5-flash-lite`)

*Run provenance:* `2026-12-01T01:23:19Z` | Commit `981c694` | Model `gemini-3.5-flash-lite` | Temperature `0.0` | Cache: 46 verified `source="real"` entries (66 cache hits, 0 failed API calls) | Host: Windows without `tesseract` binary (`case_21.jpg` & `case_22.jpg` failed loudly as `OCR_UNAVAILABLE` at `RECOGNIZE`).

| Configuration | End-to-End (/24) | Refusals (/6) | Classification % | Field-Level % | Payment Method % | Bank Txn Extraction (/34) | Reconciliation (/18) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemini-Alone Baseline** | 10 / 24 (41.7%) | 2 / 6 (33.3%) | 91.7% | 100.0% (126/126) | 100.0% | not measured | 8 / 18 (44.4%) |
| **SmartCompta AI (Frozen v1)** | 17 / 24 (70.8%) | 4 / 6 (66.7%) | 91.7% | 100.0% (126/126) | 100.0% | 33 / 34 (97.1%) | 13 / 18 (72.2%) |
| **SmartCompta AI (Final)** | *not yet measured* | *not yet measured* | *not yet measured* | *not yet measured* | *not yet measured* | *not yet measured* | *not yet measured* |
| **Ablation (Frozen v1)** | 15 / 24 (62.5%) | 2 / 6 (33.3%) | 83.3% | 100.0% (126/126) | 100.0% | 33 / 34 (97.1%) | 13 / 18 (72.2%) |

> **Colab Execution Status:** The updated `results/run_final/` and `results/dev_run/` live Gemini + Tesseract runs have **not yet been executed locally** (Windows host lacks `GEMINI_API_KEY` and `tesseract`). Run `SmartCompta_AI_Colab.ipynb` top-to-bottom in Google Colab to populate `results/run_final/`.

---

## Running Unit Tests

The test suite covers arithmetic precision, bank continuity, payment method rules, Excel exporter, document classifier ML, reconciliation engine, leak-free invariance, and cache integrity:

```powershell
python -m pytest tests/ -v
```

111 unit tests (+ 32 subtests) are run across 6 test suites:
- `tests/test_accounting.py` (66 tests)
- `tests/test_classifier.py` (7 tests)
- `tests/test_excel_exporter.py` (6 tests)
- `tests/test_number_normalizer.py` (5 tests / 32 subtests)
- `tests/test_reconciliation_engine.py` (10 tests)
- `tests/test_pipeline_and_benchmark.py` (17 tests)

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
│   ├── CHANGELOG_EVAL.md         ← Audit log of changes & reversions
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
└── tests/                        ← Unit & integration test suites (98 tests)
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

## Known System Limitations & Validation Scope

To uphold transparency and the zero-fakery protocol:
1. **PDF Text-Layer Heuristic vs. Real OCR Confidence:** When a PDF contains a digital text layer (`>= 20` chars, `alpha_ratio >= 0.25`), Capability 1 reports a character-ratio heuristic (`confidence_kind="pdf_text_layer_alpha_heuristic"`), **not** real OCR confidence. Real Tesseract OCR (`fra+eng`, `confidence_kind="tesseract_mean_word_confidence"`) runs only on `.jpg` scan images or image-only PDFs.
2. **Unreadable Scan Refusal Behavior (Empty-Text Refusal, Not Calibrated Threshold Separation):** In Google Colab DEV inspection with Tesseract (`fra+eng`), both `UNREADABLE` degraded JPG scans (`30` DPI blur + noise) returned `0` characters and `0.00` mean word confidence, while readable degraded JPG scans scored as low as `0.36`. Therefore, `6/6` (or `4/4`) invalid refusals on unreadable scans shows that **empty OCR output is refused** (`chars < 20`), **not** that `OCR_READABILITY_CONFIDENCE_THRESHOLD = 0.45` cleanly separates readable vs. unreadable non-empty OCR scans.
3. **Calibration Script Shortcut Disclosure:** The Colab DEV OCR calibration cell groups ground-truth unreadable vs. readable DEV `.jpg` images by `"UNREAD"` in the filename strictly for reporting/inspection; the SmartCompta pipeline itself (`Recognize`, `Extract`, `Validate`, `Reconcile`) contains zero filename inspection.
4. **Synthetic Classifier Generalization:** The TF-IDF + Logistic Regression classifier scores 100% on the 60 held-out synthetic training samples and 100% on the 28 evaluation documents. Both sets are generated from templates, so this primarily demonstrates that the three synthetic document classes are easy to separate rather than real-world out-of-distribution generalization.
5. **Validation Scope (What Is and Isn't Checked):** Capability 3 validates normalized number syntax, `round2(HT * vat_rate) == VAT`, `HT + VAT == TTC`, `invoice_date <= due_date`, bank statement `opening + credits - debits == closing`, running per-line balances, and month-to-month continuity. It does **not** re-sum individual invoice line items (not in extraction schema) and does **not** verify external tax identifiers (RC/ICE).
6. **Strict Same-Supplier Grouped-Payment Rule:** Batch reconciliation matches a grouped payment only when its debit equals the sum of `>= 2` unmatched invoices from the **same supplier** (`tol 0.01`) and the supplier appears in the description. Cross-supplier or unnamed grouped transfers are honestly not matched as grouped transfers.
7. **Final EVAL Run Pinning:** [SmartCompta_AI_Colab.ipynb](SmartCompta_AI_Colab.ipynb) defaults to `RUN_MODE="EVAL"` and clones `--branch eval-freeze` so Colab provenance matches the frozen tag. Live `results/run_final/` on `eval-freeze` awaits execution in Colab.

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
