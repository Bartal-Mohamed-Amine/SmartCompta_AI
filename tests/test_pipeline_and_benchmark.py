"""
SmartCompta AI — Unit Tests for 5-Capability Pipeline, Gemini Strict Mode, and Scorer
Tests zero-fakery constraints, leak removal, and filename invariance.
"""

import inspect
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from src.utils.config import PROJECT_ROOT, EVAL_OTHER_DIR, EVAL_INVOICE_PDF_DIR
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.gemini.gemini_client import (
    GeminiClient, GeminiAuthError, GeminiModelNotFoundError, NonRealCacheEntryError, DEFAULT_GEMINI_MODEL
)
from src.evaluation.anonymizer import anonymize_evaluation_cases, load_anonymized_mapping
from src.evaluation.scorer import Scorer


class TestPipelineAndBenchmark(unittest.TestCase):
    """Test suite ensuring strict honest evaluation and zero-fakery compliance."""

    @classmethod
    def setUpClass(cls):
        # Non-strict client for basic unit test scaffolding
        cls.test_gemini = GeminiClient(strict_mode=False, api_key="mock_key_for_unit_tests")
        cls.pipeline = SmartComptaPipeline(gemini_client=cls.test_gemini)
        cls.scorer = Scorer()

    def test_extract_has_no_ground_truth_parameter(self):
        """Rule 3 & Task A: verify extract() does not take ground_truth argument."""
        sig = inspect.signature(self.pipeline.extract)
        self.assertNotIn("ground_truth", sig.parameters)
        self.assertIn("recognize_result", sig.parameters)

    def test_process_case_has_no_ground_truth_parameter(self):
        """Rule 3 & Task A: verify process_case() does not take ground_truth or inject_ocr_noise."""
        sig = inspect.signature(self.pipeline.process_case)
        self.assertNotIn("ground_truth", sig.parameters)
        self.assertNotIn("inject_ocr_noise", sig.parameters)
        self.assertIn("case_id", sig.parameters)
        self.assertIn("file_path", sig.parameters)
        self.assertIn("bank_transactions", sig.parameters)

    def test_filename_invariance(self):
        """Task H: verify pipeline recognition output does not depend on filenames."""
        devis_pdf = EVAL_OTHER_DIR / "EVAL-OTHER-DEVIS-001.pdf"
        if devis_pdf.exists():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path_a = Path(tmpdir) / "neutral_alpha.pdf"
                tmp_path_b = Path(tmpdir) / "totally_different_name.pdf"
                shutil.copy2(devis_pdf, tmp_path_a)
                shutil.copy2(devis_pdf, tmp_path_b)

                res_a = self.pipeline.recognize(tmp_path_a)
                res_b = self.pipeline.recognize(tmp_path_b)

                self.assertEqual(res_a["status"], res_b["status"])
                self.assertEqual(res_a["document_type"], res_b["document_type"])
                self.assertEqual(res_a["refusal_reason"], res_b["refusal_reason"])

    def test_benchmark_refuses_mock_cache_entries(self):
        """Task B & Rule 7: benchmark strictly refuses mock or unverified cache entries."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_cache_file = Path(tmpdir) / "test_cache.json"
            # Write a mock cache entry
            client = GeminiClient(
                strict_mode=True,
                api_key="mock_test_key",
                cache_file=test_cache_file,
            )
            req_hash = client.hash_request("test prompt", "")
            client.cache[req_hash] = {
                "source": "mock",
                "model": "gemini-1.5-flash",
                "timestamp": "2026-01-01T00:00:00Z",
                "response_text": '{"result": "mock"}',
            }
            client._save_cache()

            # Attempting to read in strict mode must raise NonRealCacheEntryError
            with self.assertRaises(NonRealCacheEntryError):
                client.generate_content("test prompt")

    def test_strict_mode_fails_without_api_key(self):
        """Rule 2 & Task B: missing API key in strict mode raises GeminiAuthError."""
        client = GeminiClient(
            strict_mode=True,
            api_key=None,
            cache_file=Path(tempfile.gettempdir()) / "nonexistent_cache.json",
        )
        # Clear any environment variables temporarily
        old_key = client.api_key
        client.api_key = None
        with self.assertRaises(GeminiAuthError):
            client.generate_content("Extract invoice fields")

    def test_validate_arithmetic_error(self):
        """Capability 3: Decimal validation correctly catches HT + TVA != TTC."""
        inconsistent_data = {
            "total_ht": "1000.00",
            "vat_rate": "0.20",
            "vat_amount": "200.00",
            "total_ttc": "1500.00",  # Incorrect TTC
            "invoice_date": "2026-01-01",
            "due_date": "2026-01-31",
        }
        val = self.pipeline.validate(inconsistent_data)
        self.assertFalse(val["is_valid"])
        self.assertEqual(val["status"], "REFUSED_ARITHMETIC_ERROR")
        self.assertEqual(val["refusal_category"], "ARITHMETIC_ERROR")

    def test_validate_valid_arithmetic(self):
        """Capability 3: Valid arithmetic passes consistency check."""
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

    def test_anonymized_mapping_structure(self):
        """Task A: 24 anonymized cases exist and map to ground truth without pipeline seeing them."""
        cases = anonymize_evaluation_cases()
        self.assertEqual(len(cases), 24)
        mapping = load_anonymized_mapping()
        self.assertEqual(len(mapping), 24)
        for c in cases:
            self.assertTrue(c["pdf_path"].exists())
            self.assertIn(c["case_id"], mapping)

    def test_scorer_scores_invalid_cases_by_category(self):
        """Task D: Invalid case is correct ONLY if refused and reason category matches."""
        gt_inv = {
            "document_id": "EVAL-TEST-001",
            "is_valid": False,
            "validity_reason": "ARITHMETIC_ERROR:TTC_ERROR",
        }
        # Correct refusal with matching category
        pred_correct = {
            "outcome": "REFUSED_ARITHMETIC_ERROR",
            "step_completed": "VALIDATE",
            "refusal_category": "ARITHMETIC_ERROR",
            "refusal_reason": "ARITHMETIC_ERROR: total_ttc does not match",
        }
        score_res = self.scorer.score_single_case(pred_correct, gt_inv, None)
        self.assertTrue(score_res["correct"])

        # Refused but wrong category
        pred_wrong_cat = {
            "outcome": "REFUSED",
            "step_completed": "RECOGNIZE",
            "refusal_category": "NON_ACCOUNTING",
            "refusal_reason": "NON_ACCOUNTING_DOCUMENT",
        }
        score_res_wrong = self.scorer.score_single_case(pred_wrong_cat, gt_inv, None)
        self.assertFalse(score_res_wrong["correct"])
        self.assertIn("category mismatch", score_res_wrong["failure_reason"])

    def test_model_env_var_config(self):
        """Follow-up 2: Verify GEMINI_MODEL env var configures the pinned model."""
        old_val = os.environ.get("GEMINI_MODEL")
        try:
            os.environ["GEMINI_MODEL"] = "gemini-3.5-flash"
            c = GeminiClient(strict_mode=False, api_key="mock_key")
            self.assertEqual(c.model_name, "gemini-3.5-flash")
            del os.environ["GEMINI_MODEL"]
            c_default = GeminiClient(strict_mode=False, api_key="mock_key")
            self.assertEqual(c_default.model_name, DEFAULT_GEMINI_MODEL)
        finally:
            if old_val is not None:
                os.environ["GEMINI_MODEL"] = old_val
            elif "GEMINI_MODEL" in os.environ:
                del os.environ["GEMINI_MODEL"]

    def test_unreadable_cases_staged_as_jpg(self):
        """Follow-up 3: Unreadable scan cases are anonymized as .jpg scans for OCR."""
        cases = anonymize_evaluation_cases()
        mapping = load_anonymized_mapping()
        case_map = {c["case_id"]: c["pdf_path"] for c in cases}
        for case_id, info in mapping.items():
            if info.get("validity_reason") == "UNREADABLE":
                self.assertEqual(case_map[case_id].suffix.lower(), ".jpg")
            else:
                self.assertEqual(case_map[case_id].suffix.lower(), ".pdf")

    def test_scorer_returns_none_when_gemini_unused(self):
        """Follow-up 1: Metrics depending on Gemini return None ('not measured') if Gemini was not used."""
        mapping = load_anonymized_mapping()
        res = self.scorer.score_configuration({}, mapping, "No-Gemini", gemini_used=False)
        self.assertIsNone(res["e2e_accuracy"])
        self.assertIsNone(res["field_level_accuracy"])
        self.assertIsNone(res["payment_method_accuracy"])
        self.assertIsNone(res["reconciliation_accuracy"])


if __name__ == "__main__":
    unittest.main()
