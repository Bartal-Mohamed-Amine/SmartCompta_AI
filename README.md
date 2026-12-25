# SmartCompta AI

[![Tests](https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI/actions/workflows/tests.yml)

Give it a folder of supplier invoices and bank statements. It reads them, recalculates every total, finds the payment
for each invoice, and returns an Excel workbook. When it is not sure, it says so instead of guessing.

**20 of 24 cases handled correctly from start to finish, against 9 of 24 for Gemini alone.** All 6 invalid documents
were refused.

![The app after processing the 28 sample documents](docs/app.png)

## Try it

No API key needed.

```bash
git clone https://github.com/Bartal-Mohamed-Amine/SmartCompta_AI.git
cd SmartCompta_AI
pip install -r requirements.txt

python src/main.py --ui                                   # web app, then click "Charger l'exemple"
python src/main.py --process my_folder --output out.xlsx  # or from the command line
```

Images need [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) with the French language pack. To
read documents with Gemini instead of the built-in rules, set `GEMINI_API_KEY` in the environment or in a `.env` file.

## How it works

| Step | What happens | Language model? |
|---|---|---|
| 1. Recognize | Takes the PDF text, or runs Tesseract on images. A classifier sorts invoices, statements and the rest | No |
| 2. Extract | Turns the text into fields: supplier, number, dates, HT, TVA, TTC, payment method | Gemini, or local rules |
| 3. Validate | Checks HT + TVA = TTC, the dates, and that every statement balance adds up | No |
| 4. Reconcile | Matches each payment to one invoice: full, partial, grouped, or none | Only to break ties |
| 5. Export | Writes the workbook: invoices, exceptions, monthly summary, statement checks | No |

The language model reads. It never does the arithmetic, and it cannot name a payment that is not in the statement.

**The bank balance is used as a checksum.** In the final run Gemini misread one line of a statement, and the running
balance exposed it. The program now reads such a statement a second time with the rules and keeps that version only if
its balances add up.

## Results

Final run on 24 synthetic cases: 18 valid invoices and 6 documents that must be refused.

| Configuration | Cases correct | Invalid refused | Reconciliation |
|---|---:|---:|---:|
| Gemini alone | 9 / 24 | 2 / 6 | 7 / 18 |
| SmartCompta AI, validation removed | 18 / 24 | 4 / 6 | 15 / 18 |
| **SmartCompta AI** | **20 / 24** | **6 / 6** | **15 / 18** |

The target, written before any measurement, was at least 20 of 24 and 5 of 6. The run used `gemini-3.5-flash-lite` on
the frozen tag `eval-freeze`. The log, provenance and all four failures are in [`results/run_final`](results/run_final).

### Without an API key

The local rules came later. They were written on a separate set of 24 development cases.

| Offline mode | Cases correct | Invalid refused |
|---|---:|---:|
| Development set | 22 / 24 | 6 / 6 |
| Evaluation set | 24 / 24 | 6 / 6 |

**Do not read 24/24 as "better than Gemini".** Both sets come from the same four invoice templates, which suits rules,
and the failures of the final run were already known when the rules were written. A new layout would hurt the rules far
more than it would hurt Gemini.

On 18 valid invoices saved as images, some degraded on purpose, the offline mode accepted 12 with the right amounts,
refused 6, and accepted none with a wrong amount.

## Limits

- All documents are synthetic. Nothing here has been measured on real invoices.
- The classifier scores 100%, which mostly shows that template documents are easy to tell apart.
- The sample statements label some unrelated transfers `FOURNISSEUR-TIERS`, and the matching rules use that label. Real
  statements do not have it.
- Offline mode cannot reliably read bank statements saved as images. It reports them as inconsistent.
- Line items are not added up, and tax numbers are not checked against a registry.
- A match means the statement supports it. It is not proof of payment.

## Reproduce

```bash
python -m pytest -q
python src/main.py --benchmark --offline --dataset dev   # no key
python scripts/scan_check.py                             # needs Tesseract
python src/main.py --benchmark --dataset dev             # needs GEMINI_API_KEY
```

The full Gemini evaluation is in [`SmartCompta_AI_Colab.ipynb`](SmartCompta_AI_Colab.ipynb). Every change made between
runs, including the mistakes, is in [`results/CHANGELOG_EVAL.md`](results/CHANGELOG_EVAL.md).

## Authors

Bartal Mohamed Amine and Guelzim Ali. Artificial Intelligence project, 4th year, Université Internationale de Rabat,
2026–2027. [Project charter](PROJECT_CHARTER_ANNEX_A.md).
