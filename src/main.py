"""
SmartCompta AI — Main Entry Point
Orchestrates all dataset generation, validation and reporting.

Usage:
    python src/main.py --generate-all
    python src/main.py --generate-evaluation
    python src/main.py --generate-training
    python src/main.py --validate
    python src/main.py --report

Options:
    --seed INT          Random seed (default: 42)
    --overwrite         Allow overwriting existing datasets
"""

import sys
import os
import argparse
import json
import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

# Configure utf-8 encoding for standard output if supported
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Add the project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    DATA_DIR, EVAL_DIR, DEV_DIR, TRAIN_DIR, REPORTS_DIR,
    TRAIN_DOCS_DIR, TRAIN_LABELS_DIR, TRAIN_MANIFESTS_DIR,
    EVAL_GROUND_TRUTH_DIR, EVAL_MANIFESTS_DIR, EXPORTS_DIR,
    NUM_TRAINING_PER_CLASS, DEFAULT_SEED, DEV_SEED, get_dataset_paths,
)
from src.utils.random_seed import set_seed
from src.generators.evaluation_dataset_generator import EvaluationDatasetGenerator
from src.generators.training_dataset_generator import build_training_dataset
from src.validation.dataset_validator import DatasetValidator
from src.validation.consistency_checker import ConsistencyChecker
from src.utils.excel_exporter import ExcelExporter
from src.models.classifier import DocumentClassifier, DEFAULT_MODEL_PATH
from src.accounting.reconciliation_engine import ReconciliationEngine
from src.gemini.gemini_client import GeminiClient
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.evaluation.comparative_benchmark import ComparativeBenchmark


def ensure_dirs():
    dirs = [
        DATA_DIR, EVAL_DIR, TRAIN_DIR, REPORTS_DIR,
        TRAIN_DOCS_DIR, TRAIN_LABELS_DIR, TRAIN_MANIFESTS_DIR,
        EVAL_GROUND_TRUTH_DIR, EVAL_MANIFESTS_DIR,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def check_existing_dataset(overwrite: bool) -> bool:
    """Check if datasets already exist. Returns True if safe to proceed."""
    gt_dir = Path(EVAL_GROUND_TRUTH_DIR)
    gt_file = gt_dir / "evaluation_invoices_ground_truth.json"
    if gt_file.exists() and not overwrite:
        print(
            "\n[WARN] Existing dataset detected.\n"
            "  Use --overwrite to regenerate.\n"
            "  Proceeding without --overwrite will skip generation.\n"
        )
        return False
    return True


def cmd_generate_evaluation(seed: int, overwrite: bool):
    """Generate the evaluation dataset."""
    if not check_existing_dataset(overwrite):
        return
    ensure_dirs()
    set_seed(seed)
    print(f"\n=== Generating Evaluation Dataset (seed={seed}) ===\n")
    gen = EvaluationDatasetGenerator(seed=seed)
    result = gen.generate()
    print(f"\n[OK] Evaluation dataset generated successfully.")
    return result


def cmd_generate_training(seed: int, overwrite: bool):
    """Generate the training dataset."""
    labels_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
    if labels_path.exists() and not overwrite:
        print(f"\n[WARN] Training dataset exists. Use --overwrite to regenerate.")
        return

    ensure_dirs()
    set_seed(seed)
    print(f"\n=== Generating Training Dataset (seed={seed}, n_per_class={NUM_TRAINING_PER_CLASS}) ===\n")

    samples = build_training_dataset(seed=seed, n_per_class=NUM_TRAINING_PER_CLASS)

    # Write training_labels.csv
    labels_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
    fieldnames = ["document_id", "document_type", "extracted_text", "source_template"]
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    print(f"  Written: {labels_path} ({len(samples)} samples)")

    # Write training_manifest.csv
    manifest_path = Path(TRAIN_MANIFESTS_DIR) / "training_manifest.csv"
    man_fields = ["document_id", "document_type", "source_template"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=man_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    print(f"  Written: {manifest_path}")

    # Also write individual text files for each sample
    docs_dir = Path(TRAIN_DOCS_DIR)
    for s in samples:
        txt_path = docs_dir / f"{s['document_id']}.txt"
        txt_path.write_text(s["extracted_text"], encoding="utf-8")

    print(f"\n[OK] Training dataset generated: {len(samples)} samples across 3 classes.")
    return samples


def cmd_validate(seed: int):
    """Run all validation checks on generated datasets."""
    print(f"\n=== Validating Generated Datasets ===\n")

    validator = DatasetValidator()
    val_result = validator.validate_all()
    print(val_result.summary())

    checker = ConsistencyChecker()
    con_result = checker.check_all()
    print(con_result.summary())

    all_ok = val_result.is_valid and con_result.is_valid
    if all_ok:
        print("\n[OK] All validation checks PASSED.")
    else:
        print(f"\n[FAIL] Validation FAILED.")
        if not val_result.is_valid:
            print(f"  Dataset validator errors: {len(val_result.errors)}")
        if not con_result.is_valid:
            print(f"  Consistency checker errors: {len(con_result.errors)}")

    return val_result, con_result


def cmd_report(seed: int) -> dict:
    """Generate and save a generation report."""
    print(f"\n=== Generating Report ===\n")

    report = {
        "generation_date": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "project": "SmartCompta AI — Synthetic Dataset Generator",
        "authors": ["Bartal Mohamed Amine", "Guelzim Ali"],
        "institution": "Université Internationale de Rabat (UIR)",
        "year": "4th Year — Artificial Intelligence",
    }

    # Count evaluation files
    gt_dir = Path(EVAL_GROUND_TRUTH_DIR)
    inv_gt_path = gt_dir / "evaluation_invoices_ground_truth.json"
    bank_gt_path = gt_dir / "bank_transactions_ground_truth.json"
    recon_gt_path = gt_dir / "reconciliation_ground_truth.json"

    if inv_gt_path.exists():
        with open(inv_gt_path, encoding="utf-8") as f:
            invoices = json.load(f)
        report["num_evaluation_cases"] = len(invoices)
        report["num_valid_invoices"] = sum(1 for i in invoices if i.get("is_valid"))
        report["num_invalid_documents"] = sum(1 for i in invoices if not i.get("is_valid"))
        report["num_non_accounting"] = sum(1 for i in invoices if "NON_ACCOUNTING" in i.get("scenario_tag", ""))
        report["num_inconsistent"] = sum(1 for i in invoices if "INCONS" in i.get("document_id", ""))
        report["num_unreadable"] = sum(1 for i in invoices if "UNREAD" in i.get("document_id", ""))

    if bank_gt_path.exists():
        with open(bank_gt_path, encoding="utf-8") as f:
            statements = json.load(f)
        report["num_bank_statements"] = len(statements)
        report["num_transactions"] = sum(len(s.get("transactions", [])) for s in statements)

    if recon_gt_path.exists():
        with open(recon_gt_path, encoding="utf-8") as f:
            recon = json.load(f)
        from collections import Counter
        status_counts = Counter(r.get("expected_status", "") for r in recon)
        report["reconciliation_status_distribution"] = dict(status_counts)

    # Training counts
    labels_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
    if labels_path.exists():
        with open(labels_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        from collections import Counter
        class_counts = Counter(r.get("document_type", "") for r in rows)
        report["num_training_samples"] = len(rows)
        report["training_class_distribution"] = dict(class_counts)

    # Run validation
    validator = DatasetValidator()
    val_result = validator.validate_all()
    checker = ConsistencyChecker()
    con_result = checker.check_all()

    report["validation"] = {
        "dataset_checks_passed": val_result.checks_passed,
        "dataset_checks_failed": val_result.checks_failed,
        "consistency_checks_passed": con_result.checks_passed,
        "consistency_checks_failed": con_result.checks_failed,
        "overall_status": "PASS" if (val_result.is_valid and con_result.is_valid) else "FAIL",
        "errors": val_result.errors + con_result.errors,
        "warnings": val_result.warnings + con_result.warnings,
    }

    # Save report
    ensure_dirs()
    report_path = Path(REPORTS_DIR) / "generation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  Report saved: {report_path}")

    # Print summary
    print("\n--- Generation Report Summary ---")
    for k, v in report.items():
        if k not in {"errors", "warnings", "validation"}:
            print(f"  {k}: {v}")
    print(f"  Validation: {report.get('validation', {}).get('overall_status', 'N/A')}")

    return report


def cmd_export_excel() -> Dict[str, Path]:
    """Export evaluation and training datasets into Excel format."""
    print(f"\n=== Exporting Datasets to Excel (.xlsx) ===\n")
    exporter = ExcelExporter()
    exports = exporter.export_all()
    print(f"\n[OK] Excel exports generated successfully:")
    for k, p in exports.items():
        print(f"  {k}: {p}")
    return exports


def cmd_train_classifier(seed: int) -> Dict[str, Any]:
    """Train the document classifier using TF-IDF and Logistic Regression."""
    print(f"\n=== Training Document Classifier (seed={seed}) ===\n")
    clf = DocumentClassifier(random_state=seed)
    metrics = clf.train(random_state=seed)
    clf.save()

    print(f"  Training samples: {metrics['num_train']}")
    print(f"  Testing samples:  {metrics['num_test']}")
    print(f"  Test Accuracy:    {metrics['accuracy']:.4f}\n")
    print("Classification Report:")
    print(metrics["classification_report_str"])
    print("[OK] Classifier trained and saved.")
    return metrics


def cmd_classify_file(file_path: str, seed: int):
    """Classify a given document file (.txt or .pdf)."""
    p = Path(file_path)
    if not p.exists():
        print(f"[FAIL] File not found: {file_path}")
        sys.exit(1)

    clf = DocumentClassifier(random_state=seed)
    if not DEFAULT_MODEL_PATH.exists():
        print(f"  Model not found at {DEFAULT_MODEL_PATH}. Training first...")
        clf.train(random_state=seed)
        clf.save()
    else:
        clf.load()

    result = clf.predict_file(p)
    print(f"\n=== Document Classification Result ===")
    print(f"  File:       {result['file_name']}")
    print(f"  Prediction: {result['predicted_class']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Class probabilities:")
    for cls, prob in result["probabilities"].items():
        print(f"    - {cls:15s}: {prob:.2%}")
    return result


def cmd_eval_classifier(seed: int) -> Dict[str, Any]:
    """Evaluate the trained classifier against evaluation documents."""
    print(f"\n=== Evaluating Classifier Against Evaluation Dataset ===\n")
    clf = DocumentClassifier(random_state=seed)
    if not DEFAULT_MODEL_PATH.exists():
        print(f"  Model not found at {DEFAULT_MODEL_PATH}. Training first...")
        clf.train(random_state=seed)
        clf.save()
    else:
        clf.load()

    manifest_path = Path(EVAL_MANIFESTS_DIR) / "evaluation_manifest.csv"
    if not manifest_path.exists():
        print(f"[FAIL] Evaluation manifest not found at {manifest_path}")
        sys.exit(1)

    with open(manifest_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    from src.utils.config import EVAL_INVOICE_PDF_DIR, EVAL_BANK_PDF_DIR, EVAL_OTHER_DIR

    candidate_dirs = [EVAL_INVOICE_PDF_DIR, EVAL_BANK_PDF_DIR, EVAL_OTHER_DIR]

    y_true = []
    y_pred = []
    results = []

    for r in rows:
        pdf_name = r.get("pdf_filename", "")
        expected_type = r.get("expected_class", r.get("document_type", ""))

        doc_path = None
        for cdir in candidate_dirs:
            p = cdir / pdf_name
            if p.exists():
                doc_path = p
                break

        if not doc_path:
            continue

        pred_res = clf.predict_file(doc_path)
        pred_type = pred_res["predicted_class"]

        y_true.append(expected_type)
        y_pred.append(pred_type)
        results.append({
            "document_id": r["document_id"],
            "expected": expected_type,
            "predicted": pred_type,
            "confidence": pred_res["confidence"],
            "correct": expected_type == pred_type,
        })

    from sklearn.metrics import accuracy_score, classification_report
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    print(f"  Evaluated documents: {len(y_true)}")
    print(f"  Accuracy:            {acc:.2%}\n")
    print("Classification Report on Evaluation Set:")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "accuracy": acc,
        "results": results,
    }


def cmd_reconcile() -> Dict[str, Any]:
    """Run automated reconciliation engine and benchmark against ground truth."""
    print(f"\n=== Running Automated Reconciliation Engine & Benchmark ===\n")
    engine = ReconciliationEngine()
    bm = engine.benchmark()

    print(f"  Invoices Evaluated: {bm['total_evaluated']}")
    print(f"  Correct Matches:    {bm['correct_predictions']}")
    print(f"  Benchmark Accuracy: {bm['accuracy']:.2%}\n")

    print("Reconciliation Confusion Matrix:")
    statuses = bm["statuses"]
    header = f"{'True \\ Pred':18s}" + "".join(f"{s[:10]:>12s}" for s in statuses)
    print(header)
    print("-" * len(header))
    for s_true in statuses:
        row = f"{s_true:18s}" + "".join(f"{bm['confusion_matrix'][s_true][s_pred]:>12d}" for s_pred in statuses)
        print(row)

    print(f"\n[OK] Reconciliation benchmark completed: {bm['correct_predictions']}/{bm['total_evaluated']} passed.")
    return bm


def cmd_generate_dev(seed: int, overwrite: bool):
    """Generate the separate DEV dataset into data/dev/ and verify zero overlap with eval."""
    from src.evaluation.anonymizer import anonymize_evaluation_cases, verify_zero_overlap
    dev_paths = get_dataset_paths("dev")
    gt_file = dev_paths["ground_truth_dir"] / "evaluation_invoices_ground_truth.json"
    if gt_file.exists() and not overwrite:
        print("\n[WARN] Existing DEV dataset detected. Use --overwrite to regenerate.\n")
        return None
    set_seed(seed)
    print(f"\n=== Generating DEV Dataset (seed={seed}) ===\n")
    gen = EvaluationDatasetGenerator(seed=seed, dataset="dev")
    result = gen.generate()
    anonymize_evaluation_cases(dataset="dev")
    overlap_res = verify_zero_overlap()
    print(f"\n[OK] DEV dataset generated. Zero-overlap check: {overlap_res}")
    if not overlap_res["zero_overlap"]:
        raise RuntimeError(f"DEV/EVAL overlap detected: {overlap_res['overlaps']}")
    return result


def cmd_run_benchmark(dataset: str = "eval", offline: bool = False) -> Dict[str, Any]:
    """Run honest comparative benchmark (SmartCompta AI vs Gemini Baseline vs Ablation)."""
    print(f"\n=== Running Comparative Evaluation Benchmark (dataset={dataset.upper()}) ===\n")
    if offline:
        return ComparativeBenchmark(dataset=dataset, extractor="offline").run_offline()
    return ComparativeBenchmark(dataset=dataset).run_all()


def cmd_run_pipeline(
    file_path: Optional[str] = None, dataset: str = "eval", offline: bool = False
) -> Dict[str, Any]:
    """Run the 5-capability pipeline on a single document or all cases in a dataset."""
    cb = ComparativeBenchmark(dataset=dataset, extractor="offline" if offline else "gemini")
    pipeline = cb.pipeline
    bank_txns = cb.extract_all_bank_statements()

    if file_path:
        p = Path(file_path)
        print(f"\n=== Running 5-Capability Pipeline on: {p.name} ===")
        res = pipeline.process_case(p.stem, p, bank_txns)
        print(f"  Step Completed: {res.get('step_completed')}")
        print(f"  Outcome:        {res.get('outcome')}")
        if res.get("refusal_reason"):
            print(f"  Refusal Reason: {res.get('refusal_reason')}")
        if res.get("extracted"):
            print(f"  Extracted Data: {json.dumps(res.get('extracted'), indent=2, ensure_ascii=False)}")
        return res
    else:
        print(f"\n=== Running 5-Capability Pipeline on All 24 {dataset.upper()} Cases (Batch) ===")
        by_id = pipeline.process_batch(cb.cases, bank_txns)
        outcomes = [by_id[c["case_id"]] for c in cb.cases]
        for res in outcomes:
            print(f"  [{res['case_id']}] -> {res.get('outcome')} ({res.get('step_completed')})")
        print(f"\n[OK] Pipeline executed on {len(outcomes)} documents.")
        return {"outcomes": outcomes}


def cmd_process(folder: str, output: str, offline: bool) -> None:
    """Process a folder of invoices and bank statements and write the Excel workbook."""
    from src.pipeline.folder import list_documents, process_documents
    files = list_documents(Path(folder))
    if not files:
        sys.exit(f"No PDF or image found in {folder}")
    if not offline and not GeminiClient().has_api_key:
        print("No GEMINI_API_KEY found: using the offline rule-based extractor.")
        offline = True
    result = process_documents(SmartComptaPipeline(extractor="offline" if offline else "gemini"), files)
    for case in result.cases:
        print(f"  {case['case_id']:<40} {case.get('refusal_category') or case['outcome']}")
    checks = result.statement_checks
    print(f"  {len(result.statements)} bank statement(s), balances: {checks['status'] if result.statements else 'none'}")
    for error in checks["all_errors"]:
        print(f"    {error}")
    print(f"\n[OK] Workbook written to {result.save_workbook(Path(output))}")


def cmd_generate_all(seed: int, overwrite: bool):
    """Generate all datasets, run validation, export Excel, train classifier and reconcile."""
    ensure_dirs()
    set_seed(seed)

    print("\n" + "="*60)
    print("  SmartCompta AI — Complete Dataset Generator & Pipeline")
    print("  Université Internationale de Rabat — 2026")
    print("="*60)

    # Phase 1: Evaluation dataset
    eval_result = cmd_generate_evaluation(seed, overwrite)

    # Phase 2: Training dataset
    training_result = cmd_generate_training(seed, overwrite)

    # Phase 3: Validate
    val_result, con_result = cmd_validate(seed)

    # Phase 4: Report
    report = cmd_report(seed)

    # Phase 5: Excel exports
    excel_result = cmd_export_excel()

    # Phase 6: Train document classifier
    classifier_result = cmd_train_classifier(seed)

    # Phase 7: Evaluate classifier on evaluation documents
    eval_clf_result = cmd_eval_classifier(seed)

    # Phase 8: Reconciliation benchmark
    recon_result = cmd_reconcile()

    # Phase 9: Comparative benchmark against baseline & ablation
    benchmark_result = cmd_run_benchmark()

    print("\n" + "="*60)
    print("  SmartCompta AI Complete Pipeline Finished!")
    print(f"  Dataset Validation:      {report.get('validation', {}).get('overall_status', 'N/A')}")
    print(f"  Classifier Test Acc:     {classifier_result['accuracy']:.2%}")
    print(f"  Classifier Eval Acc:     {eval_clf_result['accuracy']:.2%}")
    print(f"  Reconciliation Benchmark: {recon_result['accuracy']:.2%}")
    full_p = benchmark_result["configurations"]["full_pipeline"]
    print(f"  Full Pipeline Cases:     {full_p['e2e_correct_cases']}/24 ({full_p['e2e_accuracy']:.1%})")
    print(f"  Invalid Refusals:        {full_p['invalid_correctly_refused']}/6 ({full_p['invalid_refusal_rate']:.1%})")
    print("="*60)

    if not (val_result.is_valid and con_result.is_valid):
        print("\n[WARN] Some validation checks failed. See report for details.")
        sys.exit(1)
    else:
        print("\n[OK] All checks passed. 100% of pipeline is ready and verified.")


def main():
    parser = argparse.ArgumentParser(
        description="SmartCompta AI — Synthetic Dataset Generator & Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--generate-all", action="store_true",
        help="Generate all datasets (evaluation + training), validate, export Excel, train ML classifier and benchmark"
    )
    parser.add_argument(
        "--generate-evaluation", action="store_true",
        help="Generate only the evaluation dataset"
    )
    parser.add_argument(
        "--generate-dev", action="store_true",
        help="Generate the fresh DEV dataset into data/dev/ and verify zero overlap with eval"
    )
    parser.add_argument(
        "--dataset", type=str, choices=["eval", "dev"], default="eval",
        help="Dataset split to run benchmark or pipeline on (default: eval)"
    )
    parser.add_argument(
        "--generate-training", action="store_true",
        help="Generate only the training dataset"
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Validate previously generated datasets"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Generate a report on the current datasets"
    )
    parser.add_argument(
        "--export-excel", action="store_true",
        help="Export evaluation and training datasets to formatted Excel spreadsheets"
    )
    parser.add_argument(
        "--train-classifier", action="store_true",
        help="Train the TF-IDF + Logistic Regression document classifier"
    )
    parser.add_argument(
        "--classify", type=str, metavar="FILE",
        help="Predict document class for a single file (.txt or .pdf)"
    )
    parser.add_argument(
        "--eval-classifier", action="store_true",
        help="Evaluate the document classifier against evaluation set documents"
    )
    parser.add_argument(
        "--reconcile", action="store_true",
        help="Run automated bank reconciliation and benchmark against ground truth"
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run comparative evaluation benchmark (SmartCompta AI vs Gemini Baseline vs Ablation)"
    )
    parser.add_argument(
        "--pipeline", type=str, nargs="?", const="ALL", metavar="FILE",
        help="Run 5-capability pipeline on a single file or ALL evaluation cases"
    )
    parser.add_argument(
        "--process", type=str, metavar="FOLDER",
        help="Process a folder of invoices and bank statements into one Excel workbook"
    )
    parser.add_argument(
        "--output", type=str, default="smartcompta.xlsx", metavar="FILE",
        help="Workbook written by --process (default: smartcompta.xlsx)"
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="With --process, --benchmark or --pipeline: use the rule-based extractor, no API key needed"
    )
    parser.add_argument(
        "--ui", action="store_true",
        help="Launch interactive Gradio Web UI dashboard and Gemini chatbot"
    )
    parser.add_argument(
        "--share", action="store_true",
        help="Create a public Gradio live link (useful for Colab)"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing datasets without warning"
    )

    args = parser.parse_args()

    # At least one action required
    actions = [
        args.generate_all, args.generate_evaluation, args.generate_dev, args.generate_training,
        args.validate, args.report, args.export_excel, args.train_classifier,
        bool(args.classify), args.eval_classifier, args.reconcile,
        args.benchmark, bool(args.pipeline), args.ui, bool(args.process)
    ]
    if not any(actions):
        parser.print_help()
        sys.exit(1)

    seed = args.seed

    if args.ui:
        from src.ui.app import launch_app
        print("\n=== Launching SmartCompta AI Interactive Web UI & Gemini Chatbot ===\n")
        launch_app(share=args.share)
    elif args.generate_all:
        cmd_generate_all(seed, args.overwrite)
    else:
        if args.generate_evaluation:
            cmd_generate_evaluation(seed, args.overwrite)
        if args.generate_dev:
            dev_seed = DEV_SEED if seed == DEFAULT_SEED else seed
            cmd_generate_dev(dev_seed, args.overwrite)
        if args.generate_training:
            cmd_generate_training(seed, args.overwrite)
        if args.validate:
            cmd_validate(seed)
        if args.report:
            cmd_report(seed)
        if args.export_excel:
            cmd_export_excel()
        if args.train_classifier:
            cmd_train_classifier(seed)
        if args.classify:
            cmd_classify_file(args.classify, seed)
        if args.eval_classifier:
            cmd_eval_classifier(seed)
        if args.reconcile:
            cmd_reconcile()
        if args.benchmark:
            cmd_run_benchmark(dataset=args.dataset, offline=args.offline)
        if args.process:
            cmd_process(args.process, args.output, args.offline)
        if args.pipeline:
            cmd_run_pipeline(None if args.pipeline == "ALL" else args.pipeline, dataset=args.dataset, offline=args.offline)


if __name__ == "__main__":
    main()
