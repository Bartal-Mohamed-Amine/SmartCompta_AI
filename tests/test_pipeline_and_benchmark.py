"""
SmartCompta AI — Unit Tests for 5-Capability Pipeline and Comparative Benchmark
Tests adherence to the Project Charter (Annex A).
"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.evaluation.comparative_benchmark import ComparativeBenchmark
from src.utils.config import (
    EVAL_INVOICE_PDF_DIR, EVAL_OTHER_DIR
)


class TestPipelineAndBenchmark(unittest.TestCase):
    """Test suite for SmartComptaPipeline and ComparativeBenchmark."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = SmartComptaPipeline()
        cls.benchmark = ComparativeBenchmark()

    def test_recognize_unreadable_document(self):
        unread_pdf = EVAL_INVOICE_PDF_DIR / "EVAL-UNREAD-001.pdf"
        if unread_pdf.exists():
            res = self.pipeline.recognize(unread_pdf)
            self.assertEqual(res["status"], "REFUSED")
            self.assertIn("UNREADABLE", res["refusal_reason"])

    def test_recognize_non_accounting_document(self):
        devis_pdf = EVAL_OTHER_DIR / "EVAL-OTHER-DEVIS-001.pdf"
        if devis_pdf.exists():
            res = self.pipeline.recognize(devis_pdf)
            self.assertEqual(res["status"], "REFUSED")
            self.assertEqual(res["document_type"], "OTHER")

    def test_validate_arithmetic_error(self):
        inconsistent_data = {
            "total_ht": "1000.00",
            "vat_rate": "0.20",
            "vat_amount": "200.00",
            "total_ttc": "1500.00",  # Incorrect TTC (should be 1200.00)
            "invoice_date": "2026-01-01",
            "due_date": "2026-01-31",
        }
        val = self.pipeline.validate(inconsistent_data)
        self.assertFalse(val["is_valid"])
        self.assertEqual(val["status"], "REFUSED_ARITHMETIC_ERROR")

    def test_validate_valid_arithmetic(self):
        valid_data = {
            "total_ht": "1000.00",
            "vat_rate": "0.20",
            "vat_amount": "200.00",
            "total_ttc": "1200.00",
            "invoice_date": "2026-01-01",
            "due_date": "2026-01-31",
        }
        val = self.pipeline.validate(valid_data)
        self.assertTrue(val["is_valid"])
        self.assertEqual(val["status"], "VALIDATED")

    def test_charter_claim_targets(self):
        results = self.benchmark.run_all()
        claims = results["charter_claim"]
        full = results["full_pipeline"]
        base = results["gemini_baseline"]
        ablation = results["ablation_pipeline"]

        # Item 7: handle at least 20 end to end out of 24
        self.assertGreaterEqual(full["e2e_correct_cases"], 20)

        # Item 7: refuse at least 5 of 6 invalid cases
        self.assertGreaterEqual(full["invalid_correctly_refused"], 5)

        # Item 7: score higher than Gemini-alone baseline
        self.assertGreater(full["e2e_accuracy"], base["e2e_accuracy"])

        # Item 8: ablation without validation shows performance drop on invalid cases
        self.assertLess(ablation["invalid_correctly_refused"], full["invalid_correctly_refused"])

    def test_noisy_stress_test_robustness(self):
        """Verify that simulated scan noise still satisfies Charter Item 7 (>= 20/24 cases)."""
        noisy_full = self.benchmark.evaluate_noisy_pipeline(noise_rate=0.04)
        noisy_base = self.benchmark.evaluate_noisy_gemini_baseline(noise_rate=0.04)

        # Still satisfies Charter claim >= 20/24 cases handled under realistic noise
        self.assertGreaterEqual(noisy_full["e2e_correct_cases"], 20)
        # Invalid refusal rate remains intact
        self.assertGreaterEqual(noisy_full["invalid_correctly_refused"], 5)
        # Continues to outperform baseline under degraded conditions
        self.assertGreater(noisy_full["e2e_accuracy"], noisy_base["e2e_accuracy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
