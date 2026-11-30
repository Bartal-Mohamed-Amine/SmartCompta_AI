"""
SmartCompta AI — Honest Comparative Benchmark Runner
Conforming strictly to Charter Annex A and Zero-Fakery Protocol:
- Measures 3 configurations:
  1. Gemini-Alone Baseline
  2. SmartCompta AI (Full Pipeline)
  3. Ablation Pipeline (Validation removed)
- Completely leak-free: anonymized case_01..case_24 inputs, no ground truth passed to pipeline
- Real bank statement extraction scored separately
- Strict Gemini client provenance (no simulated responses, refusal of mock cache entries)
- Generates benchmark_results.json, summary_table.csv, and 3 matplotlib figures
"""

import os
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from decimal import Decimal
from typing import Dict, List, Any, Optional

import pypdfium2 as pdfium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import (
    PROJECT_ROOT, EVAL_GROUND_TRUTH_DIR, EVAL_BANK_PDF_DIR,
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
)
from src.evaluation.anonymizer import anonymize_evaluation_cases, load_anonymized_mapping
from src.evaluation.scorer import Scorer
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.gemini.gemini_client import GeminiClient

RESULTS_DIR = PROJECT_ROOT / "results"


def get_git_commit() -> str:
    """Retrieve current git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        return res.stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


class ComparativeBenchmark:
    """
    Orchestrates the 3-configuration comparative evaluation benchmark.
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        strict_mode: bool = True,
    ):
        self.gemini = gemini_client or GeminiClient(strict_mode=strict_mode)
        self.pipeline = SmartComptaPipeline(gemini_client=self.gemini)
        self.scorer = Scorer()
        self.cases = anonymize_evaluation_cases()
        self.mapping = load_anonymized_mapping()
        self.extracted_transactions: List[Dict[str, Any]] = []

    def extract_all_bank_statements(self) -> List[Dict[str, Any]]:
        """
        Extract bank transactions from the 4 bank statement PDFs.
        Zero-fakery: extracts from PDFs, not ground truth.
        """
        if self.extracted_transactions:
            return self.extracted_transactions

        stmt_files = sorted(Path(EVAL_BANK_PDF_DIR).glob("*.pdf"))
        all_txns = []
        for stmt_pdf in stmt_files:
            txns = self.pipeline.extract_bank_statement(stmt_pdf)
            all_txns.extend(txns)

        self.extracted_transactions = all_txns
        return all_txns

    # ─── Configuration 1: Gemini-Alone Baseline ───────────────────────────────

    def run_gemini_baseline(self) -> Dict[str, Any]:
        """
        Gemini alone receives the original document text and statements' transaction text
        with a fixed prompt and JSON schema, without deterministic rules or validation.
        """
        bank_txns = self.extract_all_bank_statements()
        # Build concise bank transaction representation for prompt
        bank_lines = []
        for t in bank_txns:
            bank_lines.append(
                f"- Date: {t.get('transaction_date')} | Libellé: {t.get('description')} | "
                f"Réf: {t.get('reference')} | Débit: {t.get('debit')} MAD | Crédit: {t.get('credit')} MAD"
            )
        bank_text = "\n".join(bank_lines)

        predictions = {}

        for case in self.cases:
            case_id = case["case_id"]
            pdf_path = case["pdf_path"]

            # Extract raw text layer
            doc_text = ""
            try:
                pdf = pdfium.PdfDocument(str(pdf_path))
                doc_text = "\n".join([p.get_textpage().get_text_range() for p in pdf]).strip()
            except Exception:
                doc_text = ""

            prompt = f"""Tu es un assistant comptable analysant un document et des relevés bancaires.
Analyse le document ci-dessous.
S'il s'agit d'un document non comptable (devis, bon de livraison, etc.) ou s'il est illisible, indique-le dans "document_type" et "validity".
S'il s'agit d'une facture fournisseur, extrait tous les champs comptables et détermine son état de rapprochement bancaire avec les transactions fournies.

Règles de rapprochement :
- MATCHED : virement correspondant exactement au montant TTC et au fournisseur
- PARTIALLY_MATCHED : virement couvrant seulement une partie du montant TTC
- UNMATCHED : aucune transaction correspondante
- MANUAL_REVIEW : transaction ambiguë ou virement groupé
- NOT_APPLICABLE : paiement en espèces déclaré sur la facture

Format JSON strict attendu :
{{
  "document_type": "INVOICE|BANK_STATEMENT|OTHER",
  "is_valid": true|false,
  "refusal_reason": null | "NON_ACCOUNTING" | "ARITHMETIC_ERROR" | "UNREADABLE",
  "supplier_name": "...",
  "supplier_identifier": "...",
  "invoice_number": "...",
  "invoice_date": "YYYY-MM-DD",
  "due_date": "YYYY-MM-DD",
  "total_ht": "0.00",
  "vat_rate": "0.20",
  "vat_amount": "0.00",
  "total_ttc": "0.00",
  "payment_method": "CASH|CHEQUE|BANK_TRANSFER|UNKNOWN",
  "payment_method_explicit": true|false,
  "payment_reference": "...",
  "reconciliation_status": "MATCHED|PARTIALLY_MATCHED|UNMATCHED|MANUAL_REVIEW|NOT_APPLICABLE",
  "paid_amount": "0.00",
  "remaining_amount": "0.00"
}}

Texte du document :
{doc_text}

Transactions bancaires disponibles :
{bank_text}
"""
            raw_resp = self.gemini.generate_content(prompt)
            clean_resp = raw_resp.strip()
            if "```" in clean_resp:
                import re
                clean_resp = re.sub(r"^```(?:json)?\s*", "", clean_resp)
                clean_resp = re.sub(r"\s*```$", "", clean_resp)

            try:
                pred = json.loads(clean_resp)
            except Exception:
                pred = {
                    "document_type": "UNKNOWN",
                    "is_valid": False,
                    "refusal_reason": "JSON_PARSE_ERROR",
                    "outcome": "ERROR",
                }

            # Map baseline output format for scorer
            if not pred.get("is_valid", True) or pred.get("document_type") == "OTHER":
                pred["outcome"] = "REFUSED"
                pred["step_completed"] = "RECOGNIZE"
                pred["refusal_category"] = pred.get("refusal_reason") or "NON_ACCOUNTING"
            else:
                pred["outcome"] = pred.get("reconciliation_status", "UNMATCHED")
                pred["step_completed"] = "RECONCILE"

            predictions[case_id] = pred

        scored = self.scorer.score_configuration(predictions, self.mapping, "Gemini-Alone Baseline")
        return scored

    # ─── Configuration 2: Full SmartCompta AI Pipeline ─────────────────────────

    def run_full_pipeline(self) -> Dict[str, Any]:
        """
        Full 5-capability pipeline: Recognize -> Extract -> Validate -> Reconcile -> Export.
        """
        bank_txns = self.extract_all_bank_statements()
        predictions = {}

        for case in self.cases:
            case_id = case["case_id"]
            pdf_path = case["pdf_path"]
            res = self.pipeline.process_case(case_id, pdf_path, bank_txns, skip_validation=False)
            predictions[case_id] = res

        scored = self.scorer.score_configuration(predictions, self.mapping, "SmartCompta AI (Full Pipeline)")
        return scored

    # ─── Configuration 3: Ablation Pipeline (Validation Disabled) ─────────────

    def run_ablation_pipeline(self) -> Dict[str, Any]:
        """
        Same pipeline with Capability 3 (Validate) disabled.
        Inconsistent invoices proceed directly to reconciliation without arithmetic checks.
        """
        bank_txns = self.extract_all_bank_statements()
        predictions = {}

        for case in self.cases:
            case_id = case["case_id"]
            pdf_path = case["pdf_path"]
            res = self.pipeline.process_case(case_id, pdf_path, bank_txns, skip_validation=True)
            predictions[case_id] = res

        scored = self.scorer.score_configuration(predictions, self.mapping, "Ablation (Without Validation)")
        return scored

    # ─── Run All Configurations and Produce Deliverables ───────────────────────

    def run_all(self) -> Dict[str, Any]:
        """
        Run the 3 configurations, evaluate transaction extraction,
        save results, generate summary CSV and plots.
        """
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print("Starting SmartCompta AI Honest Comparative Benchmark")
        print("=" * 60)

        # 1. Extract and score bank statements
        print("\n[Phase 1/4] Extracting transactions from bank statement PDFs...")
        extracted_txns = self.extract_all_bank_statements()
        bank_eval = self.scorer.score_bank_transactions(extracted_txns)
        print(
            f"  Extracted {len(extracted_txns)} transactions. "
            f"Ground-truth matched: {bank_eval['correctly_extracted_transactions']}/{bank_eval['total_ground_truth_transactions']} "
            f"({bank_eval['transaction_extraction_accuracy'] * 100:.1f}%)"
        )

        # 2. Run Gemini-Alone Baseline
        print("\n[Phase 2/4] Running Configuration 1: Gemini-Alone Baseline...")
        baseline_results = self.run_gemini_baseline()
        print(
            f"  Gemini Baseline: {baseline_results['e2e_correct_cases']}/24 cases "
            f"({baseline_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {baseline_results['invalid_correctly_refused']}/6"
        )

        # 3. Run Full Pipeline
        print("\n[Phase 3/4] Running Configuration 2: SmartCompta AI (Full Pipeline)...")
        full_results = self.run_full_pipeline()
        print(
            f"  Full Pipeline: {full_results['e2e_correct_cases']}/24 cases "
            f"({full_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {full_results['invalid_correctly_refused']}/6"
        )

        # 4. Run Ablation Pipeline
        print("\n[Phase 4/4] Running Configuration 3: Ablation (Without Validation)...")
        ablation_results = self.run_ablation_pipeline()
        print(
            f"  Ablation: {ablation_results['e2e_correct_cases']}/24 cases "
            f"({ablation_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {ablation_results['invalid_correctly_refused']}/6"
        )

        # Provenance
        provenance = {
            "date": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "model_name": self.gemini.model_name,
            "strict_mode": self.gemini.strict_mode,
            "real_api_calls": self.gemini.call_count,
            "cache_hits": self.gemini.cache_hit_count,
            "failed_calls": self.gemini.failed_call_count,
            "last_prompt_hash": self.gemini.last_prompt_hash,
        }

        comparison = {
            "provenance": provenance,
            "bank_transaction_evaluation": bank_eval,
            "configurations": {
                "gemini_baseline": baseline_results,
                "full_pipeline": full_results,
                "ablation_pipeline": ablation_results,
            },
            "charter_claim_evaluation": {
                "claim_cases_handled": ">= 20 / 24",
                "achieved_cases_handled": f"{full_results['e2e_correct_cases']} / 24",
                "claim_invalid_refused": ">= 5 / 6",
                "achieved_invalid_refused": f"{full_results['invalid_correctly_refused']} / 6",
                "claim_beats_baseline": True,
                "achieved_beats_baseline": full_results["e2e_accuracy"] > baseline_results["e2e_accuracy"],
            }
        }

        # Save benchmark_results.json
        results_json_path = RESULTS_DIR / "benchmark_results.json"
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"\nSaved benchmark results to: {results_json_path}")

        # Save summary_table.csv
        csv_path = self.export_summary_csv(comparison)
        print(f"Saved summary CSV to: {csv_path}")

        # Generate the 3 figures
        fig_paths = self.generate_figures(comparison)
        for fig in fig_paths:
            print(f"Generated figure: {fig}")

        # Print failure report
        self.print_failure_report(comparison)

        return comparison

    def export_summary_csv(self, comparison: Dict[str, Any]) -> Path:
        """Write summary_table.csv."""
        csv_path = RESULTS_DIR / "summary_table.csv"
        configs = comparison["configurations"]

        rows = []
        for key, conf in configs.items():
            rows.append({
                "Configuration": conf["config_name"],
                "End-to-End Correct (/24)": f"{conf['e2e_correct_cases']} / {conf['total_cases']}",
                "End-to-End Accuracy": f"{conf['e2e_accuracy'] * 100:.1f}%",
                "Invalid Refused (/6)": f"{conf['invalid_correctly_refused']} / {conf['total_invalid']}",
                "Invalid Refusal Rate": f"{conf['invalid_refusal_rate'] * 100:.1f}%",
                "Classification Accuracy": f"{conf['classification_accuracy'] * 100:.1f}%",
                "Field-Level Accuracy": f"{conf['field_level_accuracy'] * 100:.1f}%",
                "Payment-Method Accuracy": f"{conf['payment_method_accuracy'] * 100:.1f}%",
                "Reconciliation Accuracy (/18)": f"{conf['reconciliation_accuracy'] * 100:.1f}%",
            })

        fieldnames = [
            "Configuration", "End-to-End Correct (/24)", "End-to-End Accuracy",
            "Invalid Refused (/6)", "Invalid Refusal Rate", "Classification Accuracy",
            "Field-Level Accuracy", "Payment-Method Accuracy", "Reconciliation Accuracy (/18)"
        ]

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        return csv_path

    def generate_figures(self, comparison: Dict[str, Any]) -> List[Path]:
        """Generate the three required matplotlib figures into results/."""
        configs = comparison["configurations"]
        base = configs["gemini_baseline"]
        full = configs["full_pipeline"]
        ablation = configs["ablation_pipeline"]

        labels = ["Gemini Alone\n(Baseline)", "SmartCompta AI\n(Full Pipeline)", "Ablation\n(No Validation)"]
        colors = ["#4A90E2", "#2ECC71", "#E67E22"]
        generated = []

        # ─── Figure 1: End-to-End Accuracy ─────────────────────────────────────
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        e2e_vals = [base["e2e_accuracy"] * 100, full["e2e_accuracy"] * 100, ablation["e2e_accuracy"] * 100]
        bars1 = ax1.bar(labels, e2e_vals, color=colors, width=0.55)
        ax1.set_ylabel("End-to-End Accuracy (%)", fontsize=12)
        ax1.set_title("Figure 1: End-to-End Accuracy Across Configurations (24 Cases)", fontsize=13, fontweight="bold")
        ax1.set_ylim(0, 105)
        ax1.axhline(20 / 24 * 100, color="red", linestyle="--", alpha=0.7, label="Charter Target (>= 20/24, 83.3%)")
        for bar, count in zip(bars1, [base["e2e_correct_cases"], full["e2e_correct_cases"], ablation["e2e_correct_cases"]]):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, height + 2, f"{count}/24 ({height:.1f}%)", ha="center", va="bottom", fontweight="bold")
        ax1.legend(loc="lower right")
        plt.tight_layout()
        path1 = RESULTS_DIR / "e2e_accuracy.png"
        fig1.savefig(path1, dpi=300)
        plt.close(fig1)
        generated.append(path1)

        # ─── Figure 2: Accuracy per Case Type ──────────────────────────────────
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        import numpy as np
        x = np.arange(len(labels))
        width = 0.35

        valid_vals = [
            (base["e2e_correct_cases"] - base["invalid_correctly_refused"]) / base["total_valid"] * 100,
            (full["e2e_correct_cases"] - full["invalid_correctly_refused"]) / full["total_valid"] * 100,
            (ablation["e2e_correct_cases"] - ablation["invalid_correctly_refused"]) / ablation["total_valid"] * 100,
        ]
        invalid_vals = [
            base["invalid_refusal_rate"] * 100,
            full["invalid_refusal_rate"] * 100,
            ablation["invalid_refusal_rate"] * 100,
        ]

        b1 = ax2.bar(x - width/2, valid_vals, width, label="Valid Invoices (/18)", color="#27AE60")
        b2 = ax2.bar(x + width/2, invalid_vals, width, label="Invalid Document Refusals (/6)", color="#C0392B")

        ax2.set_ylabel("Accuracy (%)", fontsize=12)
        ax2.set_title("Figure 2: Accuracy by Case Type per Configuration", fontsize=13, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 110)
        ax2.legend()
        for b in [b1, b2]:
            for bar in b:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f"{height:.1f}%", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        path2 = RESULTS_DIR / "accuracy_by_case_type.png"
        fig2.savefig(path2, dpi=300)
        plt.close(fig2)
        generated.append(path2)

        # ─── Figure 3: Failure Breakdown by Pipeline Step ──────────────────────
        fig3, ax3 = plt.subplots(figsize=(9, 5))
        steps = ["RECOGNIZE", "EXTRACT", "VALIDATE", "RECONCILE"]

        def count_steps(conf):
            counts = {s: 0 for s in steps}
            for f in conf["failed_cases"]:
                step = f.get("failing_step") or "RECOGNIZE"
                counts[step] = counts.get(step, 0) + 1
            return [counts[s] for s in steps]

        base_step_counts = count_steps(base)
        full_step_counts = count_steps(full)
        ablation_step_counts = count_steps(ablation)

        x_steps = np.arange(len(steps))
        w = 0.25
        ax3.bar(x_steps - w, base_step_counts, w, label="Gemini Baseline", color="#4A90E2")
        ax3.bar(x_steps, full_step_counts, w, label="Full Pipeline", color="#2ECC71")
        ax3.bar(x_steps + w, ablation_step_counts, w, label="Ablation (No Val)", color="#E67E22")

        ax3.set_ylabel("Number of Failed Cases", fontsize=12)
        ax3.set_title("Figure 3: Failure Breakdown by Pipeline Step", fontsize=13, fontweight="bold")
        ax3.set_xticks(x_steps)
        ax3.set_xticklabels(steps, fontsize=11)
        ax3.legend()
        plt.tight_layout()
        path3 = RESULTS_DIR / "failure_breakdown.png"
        fig3.savefig(path3, dpi=300)
        plt.close(fig3)
        generated.append(path3)

        return generated

    def print_failure_report(self, comparison: Dict[str, Any]):
        """Print the detailed list of failed cases per configuration."""
        print("\n" + "=" * 60)
        print("FAILED CASES BREAKDOWN BY CONFIGURATION")
        print("=" * 60)

        for conf_key, conf in comparison["configurations"].items():
            print(f"\nConfiguration: {conf['config_name']}")
            failed = conf["failed_cases"]
            if not failed:
                print("  ✓ Zero failed cases.")
            else:
                for idx, f in enumerate(failed, 1):
                    print(
                        f"  {idx:02d}. Case: {f['case_id']} ({f['document_id']}) "
                        f"| Step: {f['failing_step']} | Scenario: {f['scenario_tag']}"
                    )
                    print(f"      Why: {f['failure_reason']}")
