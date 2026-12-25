"""
SmartCompta AI — Honest Comparative Benchmark Runner
Conforming strictly to Charter Annex A and Zero-Fakery Protocol:
- Supports running on 'eval' (output -> results/run_final/) or 'dev' (output -> results/dev_run/).
- Never modifies results/frozen_run_v1/ (reads frozen v1 only for side-by-side table).
- Saves predictions BEFORE scoring.
- Uses batch-level reconciliation + Gemini tie-break (<=3 candidates) and statement balance continuity validation.
- Records full provenance (commit, model, prompt hashes, real API calls, cache hits, tie-break calls, failures).
"""

import re
import csv
import json
import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.config import PROJECT_ROOT, get_dataset_paths
from src.evaluation.anonymizer import anonymize_evaluation_cases, load_anonymized_mapping
from src.evaluation.scorer import Scorer
from src.pipeline.smartcompta_pipeline import (
    SmartComptaPipeline, OCREngineUnavailableError
)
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
    Orchestrates the 3-configuration comparative evaluation benchmark on 'eval' or 'dev'.
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        strict_mode: bool = True,
        dataset: str = "eval",
        output_dir: Optional[Path] = None,
        extractor: str = "gemini",
    ):
        self.extractor = extractor
        self.dataset = dataset.strip().lower()
        self.paths = get_dataset_paths(self.dataset)
        if extractor == "offline":
            default_out = RESULTS_DIR / f"offline_{self.dataset}"
        else:
            default_out = RESULTS_DIR / ("run_final" if self.dataset == "eval" else "dev_run")
        self.output_dir = Path(output_dir or default_out)

        self.gemini = None if extractor == "offline" else (gemini_client or GeminiClient(strict_mode=strict_mode))
        self.pipeline = SmartComptaPipeline(gemini_client=self.gemini, extractor=extractor)
        self.scorer = Scorer(dataset=self.dataset)
        self.cases = anonymize_evaluation_cases(dataset=self.dataset)
        self.mapping = load_anonymized_mapping(dataset=self.dataset)
        self.extracted_statements: List[Dict[str, Any]] = []
        self.extracted_transactions: List[Dict[str, Any]] = []
        self.statement_validation: Dict[str, Any] = {}
        self.prompt_hashes: Dict[str, str] = {}

    def extract_all_bank_statements(self) -> List[Dict[str, Any]]:
        """
        Extract full bank statement objects (opening/closing balances + transactions)
        from the 4 bank statement PDFs and run statement balance-continuity validation.
        """
        if self.extracted_transactions:
            return self.extracted_transactions

        stmt_files = sorted(Path(self.paths["bank_pdf_dir"]).glob("*.pdf"))
        all_stmts = []
        all_txns = []
        for stmt_pdf in stmt_files:
            stmt_obj = self.pipeline.extract_bank_statement_full(stmt_pdf)
            all_stmts.append(stmt_obj)
            all_txns.extend(stmt_obj.get("transactions", []))

        self.extracted_statements = all_stmts
        self.extracted_transactions = all_txns
        self.statement_validation = self.pipeline.validate_bank_statements(all_stmts)
        return all_txns

    def _get_raw_bank_statements_text(self) -> str:
        """Read raw text of all 4 bank statement PDFs for Gemini-Alone Baseline."""
        stmt_files = sorted(Path(self.paths["bank_pdf_dir"]).glob("*.pdf"))
        chunks = []
        for stmt_pdf in stmt_files:
            text, _, _ = self.pipeline.read_document_text(stmt_pdf)
            chunks.append(f"=== {stmt_pdf.name} ===\n{text}")
        return "\n\n".join(chunks)

    def _save_predictions(self, tag: str, predictions: Dict[str, Any]):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"predictions_{tag}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False, indent=2, default=str)

    # ─── Configuration 1: Gemini-Alone Baseline ───────────────────────────────

    def run_gemini_baseline(self) -> Dict[str, Any]:
        """
        Gemini alone receives document text + raw bank statements' text with a fixed
        prompt and JSON schema, without classifier, validation, or deterministic candidate filtering.
        """
        bank_text = self._get_raw_bank_statements_text()
        predictions = {}
        gemini_calls_made = 0

        baseline_template_hash = hashlib.sha256(
            b"BASELINE_V2_RAW_STATEMENTS_SCHEMA_HEADER_FOOTER_ID"
        ).hexdigest()[:16]
        self.prompt_hashes["baseline_template"] = baseline_template_hash

        for case in self.cases:
            case_id = case["case_id"]
            file_path = case["pdf_path"]

            try:
                doc_text, ocr_conf, text_source = self.pipeline.read_document_text(file_path)
            except OCREngineUnavailableError as e:
                predictions[case_id] = {
                    "outcome": "ERROR",
                    "step_completed": "RECOGNIZE",
                    "refusal_category": "OCR_UNAVAILABLE",
                    "refusal_reason": f"OCR_UNAVAILABLE: {e}",
                }
                continue

            prompt = f"""Tu es un assistant comptable analysant un document et des relevés bancaires.
Analyse le document ci-dessous.
S'il s'agit d'un document non comptable (devis, bon de livraison, etc.) ou s'il est illisible, indique-le dans "document_type", "is_valid" et "refusal_reason".
S'il s'agit d'une facture fournisseur, extrait tous les champs comptables et détermine son état de rapprochement bancaire avec les relevés fournis.

Règles :
- The supplier identifier (RC:, ICE:, IF:) is often printed in the header or footer; look there as well.
- Le mode de paiement (payment_method) doit être 'CASH', 'CHEQUE', 'BANK_TRANSFER' UNIQUEMENT s'il est explicitement écrit dans le document, sinon 'UNKNOWN' (avec payment_method_explicit=false).
- Statuts de rapprochement :
  - MATCHED : virement correspondant exactement au montant TTC et au fournisseur
  - PARTIALLY_MATCHED : virement couvrant seulement une partie du montant TTC
  - UNMATCHED : aucune transaction correspondante
  - MANUAL_REVIEW : transaction ambiguë ou virement groupé
  - NOT_APPLICABLE : paiement en espèces déclaré sur la facture, ou document invalide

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

Relevés bancaires :
{bank_text}
"""
            raw_resp = self.gemini.generate_content(prompt)
            gemini_calls_made += 1
            clean_resp = raw_resp.strip()
            if "```" in clean_resp:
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

            if not pred.get("is_valid", True) or pred.get("document_type") == "OTHER":
                pred["outcome"] = "REFUSED"
                pred["step_completed"] = "RECOGNIZE"
                pred["refusal_category"] = pred.get("refusal_reason") or (
                    "NON_ACCOUNTING" if pred.get("document_type") == "OTHER" else ""
                )
            else:
                pred["outcome"] = pred.get("reconciliation_status", "UNMATCHED")
                pred["step_completed"] = "RECONCILE"

            predictions[case_id] = pred

        self._save_predictions("gemini_baseline", predictions)
        return self.scorer.score_configuration(
            predictions,
            self.mapping,
            "Gemini-Alone Baseline",
            gemini_used=(gemini_calls_made > 0),
        )

    # ─── Configuration 2: Full SmartCompta AI Pipeline ─────────────────────────

    def run_full_pipeline(self) -> Dict[str, Any]:
        """
        Full 5-capability pipeline using batch-level reconciliation + Gemini tie-break.
        """
        bank_txns = self.extract_all_bank_statements()
        self.pipeline.reconciliation_engine.reset_tiebreak_stats()

        predictions = self.pipeline.process_batch(
            self.cases, bank_txns, skip_validation=False, use_gemini_tiebreak=True
        )
        self._save_predictions("full_pipeline", predictions)

        gemini_used = any(bool(res.get("extracted")) for res in predictions.values())
        scored = self.scorer.score_configuration(
            predictions,
            self.mapping,
            "SmartCompta AI (Final)",
            gemini_used=gemini_used,
        )
        scored["tie_break_provenance"] = self.pipeline.reconciliation_engine.get_tiebreak_provenance()
        return scored

    # ─── Configuration 3: Ablation Pipeline (Validation Disabled) ─────────────

    def run_ablation_pipeline(self) -> Dict[str, Any]:
        """
        Same batch pipeline with Capability 3 (Validate) disabled.
        """
        bank_txns = self.extract_all_bank_statements()
        self.pipeline.reconciliation_engine.reset_tiebreak_stats()

        predictions = self.pipeline.process_batch(
            self.cases, bank_txns, skip_validation=True, use_gemini_tiebreak=True
        )
        self._save_predictions("ablation_pipeline", predictions)

        gemini_used = any(bool(res.get("extracted")) for res in predictions.values())
        scored = self.scorer.score_configuration(
            predictions,
            self.mapping,
            "Ablation (Without Validation)",
            gemini_used=gemini_used,
        )
        scored["tie_break_provenance"] = self.pipeline.reconciliation_engine.get_tiebreak_provenance()
        return scored

    # ─── Offline Run (No Language Model) ──────────────────────────────────────

    def run_offline(self) -> Dict[str, Any]:
        """
        Score the pipeline with the rule-based extractor, with and without validation. There is no Gemini baseline
        here: this answers "what does the project do without an API key", not the charter claim.
        """
        if self.extractor != "offline":
            raise ValueError("run_offline() needs ComparativeBenchmark(extractor='offline')")
        bank_txns = self.extract_all_bank_statements()
        configurations = {}
        for tag, label, skip in (
            ("full_pipeline", "SmartCompta AI (offline)", False),
            ("ablation_pipeline", "Offline without validation", True),
        ):
            predictions = self.pipeline.process_batch(self.cases, bank_txns, skip_validation=skip)
            self._save_predictions(tag, predictions)
            configurations[tag] = self.scorer.score_configuration(
                predictions, self.mapping, label, gemini_used=False, extraction_ran=True
            )

        results = {
            "provenance": {
                "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "dataset": self.dataset,
                "git_commit": get_git_commit(),
                "extractor": self.pipeline.offline_extractor.name,
                "real_api_calls": 0,
            },
            "bank_transaction_evaluation": self.scorer.score_bank_transactions(bank_txns),
            "bank_statement_validation": self.statement_validation,
            "configurations": configurations,
        }
        with open(self.output_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        for conf in configurations.values():
            print(
                f"  {conf['config_name']}: {conf['e2e_correct_cases']}/{conf['total_cases']} cases, "
                f"{conf['invalid_correctly_refused']}/{conf['total_invalid']} refusals"
            )
        self.print_failure_report(results)
        return results

    # ─── Run All Configurations and Produce Deliverables ───────────────────────

    def run_all(self) -> Dict[str, Any]:
        """
        Run the 3 configurations, validate bank statements, score transactions,
        save results into self.output_dir, generate summary CSV and plots.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print(f"Starting SmartCompta AI Comparative Benchmark (dataset={self.dataset.upper()})")
        print(f"Model: {self.gemini.model_name} | Strict Mode: {self.gemini.strict_mode}")
        print(f"Output Dir: {self.output_dir}")
        print("=" * 60)

        # 1. Extract & validate bank statements
        print("\n[Phase 1/4] Extracting & validating bank statement PDFs...")
        extracted_txns = self.extract_all_bank_statements()
        bank_eval = self.scorer.score_bank_transactions(extracted_txns)
        print(
            f"  Extracted {len(extracted_txns)} transactions. "
            f"Ground-truth matched: {bank_eval['correctly_extracted_transactions']}/{bank_eval['total_ground_truth_transactions']} "
            f"({bank_eval['transaction_extraction_accuracy'] * 100:.1f}%) | "
            f"Balance Continuity: {self.statement_validation.get('status', 'N/A')}"
        )

        # 2. Gemini-Alone Baseline
        print("\n[Phase 2/4] Running Configuration 1: Gemini-Alone Baseline...")
        baseline_results = self.run_gemini_baseline()
        print(
            f"  Gemini Baseline: {baseline_results['e2e_correct_cases']}/24 cases "
            f"({baseline_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {baseline_results['invalid_correctly_refused']}/6"
        )

        # 3. Full Pipeline
        print("\n[Phase 3/4] Running Configuration 2: SmartCompta AI (Full Pipeline)...")
        full_results = self.run_full_pipeline()
        print(
            f"  Full Pipeline: {full_results['e2e_correct_cases']}/24 cases "
            f"({full_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {full_results['invalid_correctly_refused']}/6 | "
            f"Tie-Break: {full_results.get('tie_break_provenance')}"
        )

        # 4. Ablation Pipeline
        print("\n[Phase 4/4] Running Configuration 3: Ablation (Without Validation)...")
        ablation_results = self.run_ablation_pipeline()
        print(
            f"  Ablation: {ablation_results['e2e_correct_cases']}/24 cases "
            f"({ablation_results['e2e_accuracy'] * 100:.1f}%), "
            f"Invalid Refusals: {ablation_results['invalid_correctly_refused']}/6"
        )

        provenance = {
            "date": datetime.now(timezone.utc).isoformat(),
            "dataset": self.dataset,
            "git_commit": get_git_commit(),
            "model_name": self.gemini.model_name,
            "temperature": 0.0,
            "strict_mode": self.gemini.strict_mode,
            "real_api_calls": self.gemini.call_count,
            "cache_hits": self.gemini.cache_hit_count,
            "failed_calls": self.gemini.failed_call_count,
            "tie_break_full": full_results.get("tie_break_provenance", {}),
            "tie_break_ablation": ablation_results.get("tie_break_provenance", {}),
            "last_prompt_hash": self.gemini.last_prompt_hash,
            "prompt_hashes": self.prompt_hashes,
        }

        comparison = {
            "provenance": provenance,
            "bank_transaction_evaluation": bank_eval,
            "bank_statement_validation": self.statement_validation,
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
                "achieved_beats_baseline": (
                    (full_results["e2e_accuracy"] or 0.0) > (baseline_results["e2e_accuracy"] or 0.0)
                ),
            }
        }

        results_json_path = self.output_dir / "benchmark_results.json"
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"\nSaved benchmark results to: {results_json_path}")

        csv_path = self.export_summary_csv(comparison)
        print(f"Saved summary CSV to: {csv_path}")

        fig_paths = self.generate_figures(comparison)
        for fig in fig_paths:
            print(f"Generated figure: {fig}")

        self.print_failure_report(comparison)
        return comparison

    def _fmt_pct(self, val: Optional[float]) -> str:
        if val is None:
            return "not measured"
        return f"{val * 100:.1f}%"

    def _fmt_frac(self, num: Optional[int], den: Optional[int], acc: Optional[float]) -> str:
        if acc is None or num is None or not den:
            return "not measured"
        return f"{num}/{den} ({acc * 100:.1f}%)"

    def _row_from_conf(self, label: str, conf: Dict[str, Any], txn_str: str) -> Dict[str, str]:
        f_num = conf.get("field_level_correct")
        f_den = conf.get("field_level_total")
        if f_num is None and conf.get("field_level_accuracy") is not None:
            # Backward compatibility for frozen_run_v1 JSON which didn't store field_level_correct
            total_valid = conf.get("total_valid", 18)
            f_den = total_valid * 7
            f_num = round(conf["field_level_accuracy"] * f_den)

        return {
            "Configuration": label,
            "End-to-End (/24)": (
                f"{conf['e2e_correct_cases']} / {conf['total_cases']} ({self._fmt_pct(conf.get('e2e_accuracy'))})"
                if conf.get("e2e_accuracy") is not None else "not measured"
            ),
            "Refusals (/6)": f"{conf['invalid_correctly_refused']} / {conf['total_invalid']} ({self._fmt_pct(conf.get('invalid_refusal_rate'))})",
            "Classification": self._fmt_pct(conf.get("classification_accuracy")),
            "Field-Level": self._fmt_frac(f_num, f_den, conf.get("field_level_accuracy")),
            "Payment Method": self._fmt_pct(conf.get("payment_method_accuracy")),
            "Bank Transactions (/34)": txn_str,
            "Reconciliation (/18)": (
                f"{conf.get('reconciliation_correct', round((conf.get('reconciliation_accuracy') or 0) * conf.get('total_valid', 18)))} / {conf.get('total_valid', 18)} ({self._fmt_pct(conf.get('reconciliation_accuracy'))})"
                if conf.get("reconciliation_accuracy") is not None else "not measured"
            ),
        }

    def export_summary_csv(self, comparison: Dict[str, Any]) -> Path:
        """
        Write summary_table.csv.
        On EVAL, includes frozen_run_v1 next to baseline, final, and ablation (4 rows).
        """
        csv_path = self.output_dir / "summary_table.csv"
        configs = comparison["configurations"]
        bank_eval = comparison.get("bank_transaction_evaluation", {})
        txn_cnt = bank_eval.get("correctly_extracted_transactions")
        txn_tot = bank_eval.get("total_ground_truth_transactions")
        txn_acc = bank_eval.get("transaction_extraction_accuracy")
        txn_str = self._fmt_frac(txn_cnt, txn_tot, txn_acc)

        rows = [
            self._row_from_conf("Gemini-Alone Baseline", configs["gemini_baseline"], "not measured"),
        ]

        # On eval, include frozen_run_v1 right alongside final
        frozen_path = RESULTS_DIR / "frozen_run_v1" / "benchmark_results.json"
        if self.dataset == "eval" and frozen_path.exists():
            with open(frozen_path, "r", encoding="utf-8") as f:
                frozen = json.load(f)
            f_bank = frozen.get("bank_transaction_evaluation", {})
            f_txn_str = self._fmt_frac(
                f_bank.get("correctly_extracted_transactions"),
                f_bank.get("total_ground_truth_transactions"),
                f_bank.get("transaction_extraction_accuracy"),
            )
            f_full = frozen["configurations"]["full_pipeline"]
            rows.append(self._row_from_conf("SmartCompta AI (Frozen v1)", f_full, f_txn_str))

        rows.append(self._row_from_conf("SmartCompta AI (Final)", configs["full_pipeline"], txn_str))
        rows.append(self._row_from_conf("Ablation (Without Validation)", configs["ablation_pipeline"], txn_str))

        fieldnames = [
            "Configuration", "End-to-End (/24)", "Refusals (/6)", "Classification",
            "Field-Level", "Payment Method", "Bank Transactions (/34)", "Reconciliation (/18)"
        ]

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        return csv_path

    def generate_figures(self, comparison: Dict[str, Any]) -> List[Path]:
        """Generate the three required matplotlib figures into self.output_dir."""
        configs = comparison["configurations"]
        base = configs["gemini_baseline"]
        full = configs["full_pipeline"]
        ablation = configs["ablation_pipeline"]

        labels = ["Gemini Alone\n(Baseline)", "SmartCompta AI\n(Full Pipeline)", "Ablation\n(No Validation)"]
        colors = ["#4A90E2", "#2ECC71", "#E67E22"]
        generated = []

        # Figure 1: End-to-End Accuracy
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        e2e_vals = [
            (base["e2e_accuracy"] or 0.0) * 100,
            (full["e2e_accuracy"] or 0.0) * 100,
            (ablation["e2e_accuracy"] or 0.0) * 100,
        ]
        bars1 = ax1.bar(labels, e2e_vals, color=colors, width=0.55)
        ax1.set_ylabel("End-to-End Accuracy (%)", fontsize=12)
        ax1.set_title(f"Figure 1: End-to-End Accuracy ({self.dataset.upper()} — 24 Cases)", fontsize=13, fontweight="bold")
        ax1.set_ylim(0, 108)
        ax1.axhline(20 / 24 * 100, color="red", linestyle="--", alpha=0.7, label="Charter Target (>= 20/24, 83.3%)")
        for bar, count in zip(bars1, [base["e2e_correct_cases"], full["e2e_correct_cases"], ablation["e2e_correct_cases"]]):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, height + 2, f"{count}/24 ({height:.1f}%)", ha="center", va="bottom", fontweight="bold")
        ax1.legend(loc="upper right")
        plt.tight_layout()
        path1 = self.output_dir / "e2e_accuracy.png"
        fig1.savefig(path1, dpi=300)
        plt.close(fig1)
        generated.append(path1)

        # Figure 2: Accuracy per Case Type
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        x = np.arange(len(labels))
        width = 0.35

        valid_vals = [
            (base["valid_correct_cases"] / base["total_valid"] * 100) if base["total_valid"] else 0.0,
            (full["valid_correct_cases"] / full["total_valid"] * 100) if full["total_valid"] else 0.0,
            (ablation["valid_correct_cases"] / ablation["total_valid"] * 100) if ablation["total_valid"] else 0.0,
        ]
        invalid_vals = [
            (base["invalid_refusal_rate"] or 0.0) * 100,
            (full["invalid_refusal_rate"] or 0.0) * 100,
            (ablation["invalid_refusal_rate"] or 0.0) * 100,
        ]

        b1 = ax2.bar(x - width/2, valid_vals, width, label="Valid Invoices (/18)", color="#27AE60")
        b2 = ax2.bar(x + width/2, invalid_vals, width, label="Invalid Document Refusals (/6)", color="#C0392B")

        ax2.set_ylabel("Accuracy (%)", fontsize=12)
        ax2.set_title(f"Figure 2: Accuracy by Case Type ({self.dataset.upper()})", fontsize=13, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, 112)
        ax2.legend()
        for b in [b1, b2]:
            for bar in b:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f"{height:.1f}%", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        path2 = self.output_dir / "accuracy_by_case_type.png"
        fig2.savefig(path2, dpi=300)
        plt.close(fig2)
        generated.append(path2)

        # Figure 3: Failure Breakdown by Pipeline Step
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
        ax3.set_title(f"Figure 3: Failure Breakdown by Pipeline Step ({self.dataset.upper()})", fontsize=13, fontweight="bold")
        ax3.set_xticks(x_steps)
        ax3.set_xticklabels(steps, fontsize=11)
        ax3.legend()
        plt.tight_layout()
        path3 = self.output_dir / "failure_breakdown.png"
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
                print("  Zero failed cases.")
            else:
                for idx, f in enumerate(failed, 1):
                    print(
                        f"  {idx:02d}. Case: {f['case_id']} ({f['document_id']}) "
                        f"| Step: {f['failing_step']} | Scenario: {f['scenario_tag']}"
                    )
                    print(f"      Why: {f['failure_reason']}")
