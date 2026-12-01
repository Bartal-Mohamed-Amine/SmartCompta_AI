"""
SmartCompta AI — Unit Tests for Document Classifier
Tests for training, inference, serialization, and evaluation of the TF-IDF + Logistic Regression classifier.
"""

import sys
import unittest
import tempfile
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier import DocumentClassifier, DEFAULT_MODEL_PATH
from src.utils.config import EVAL_INVOICE_PDF_DIR, EVAL_BANK_PDF_DIR


class TestDocumentClassifier(unittest.TestCase):
    """Test suite for DocumentClassifier."""

    @classmethod
    def setUpClass(cls):
        cls.classifier = DocumentClassifier(random_state=42)
        cls.metrics = cls.classifier.train(random_state=42)

    def test_classifier_is_trained(self):
        self.assertTrue(self.classifier.is_trained)
        self.assertEqual(len(self.classifier.classes_), 3)
        self.assertIn("INVOICE", self.classifier.classes_)
        self.assertIn("BANK_STATEMENT", self.classifier.classes_)
        self.assertIn("OTHER", self.classifier.classes_)

    def test_training_metrics(self):
        self.assertGreaterEqual(self.metrics["accuracy"], 0.95)
        self.assertEqual(self.metrics["num_train"], 240)
        self.assertEqual(self.metrics["num_test"], 60)
        self.assertIn("classification_report", self.metrics)

    def test_predict_text(self):
        invoice_sample = "FACTURE N° INV-2026-001 SOCIETE TECH SARL MONTANT TOTAL TTC 15000 MAD"
        bank_sample = "RELEVE BANCAIRE BANQUE CENTRALE SOLDE CREDITEUR VIREMENT COMPTE COURANT"
        other_sample = "BON DE LIVRAISON ET DEVIS ESTIMATIF NON VALABLE COMME FACTURE"

        preds = self.classifier.predict([invoice_sample, bank_sample, other_sample])
        self.assertEqual(preds[0], "INVOICE")
        self.assertEqual(preds[1], "BANK_STATEMENT")
        self.assertEqual(preds[2], "OTHER")

    def test_predict_proba(self):
        text = "FACTURE COMMERCIALE TOTAL HT TVA TOTAL TTC MAD"
        res = self.classifier.predict_single(text)
        self.assertEqual(res["predicted_class"], "INVOICE")
        self.assertGreater(res["confidence"], 0.5)
        self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=4)

    def test_save_and_load_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "test_model.joblib"
            self.classifier.save(model_file)
            self.assertTrue(model_file.exists())

            new_clf = DocumentClassifier()
            new_clf.load(model_file)
            self.assertTrue(new_clf.is_trained)

            test_text = "RELEVE DE COMPTE BANCAIRE SOLDE DEBUT SOLDE FIN"
            p1 = self.classifier.predict_single(test_text)
            p2 = new_clf.predict_single(test_text)
            self.assertEqual(p1["predicted_class"], p2["predicted_class"])

    def test_predict_document_pdf(self):
        # Test on an existing generated PDF
        pdf_files = list(EVAL_INVOICE_PDF_DIR.glob("*.pdf"))
        self.assertGreater(len(pdf_files), 0)

        sample_pdf = pdf_files[0]
        result = self.classifier.predict_file(sample_pdf)
        self.assertIn("predicted_class", result)
        self.assertIn("confidence", result)
        self.assertEqual(result["predicted_class"], "INVOICE")

    def test_untrained_error_handling(self):
        untrained = DocumentClassifier()
        untrained.pipeline = None  # simulate uninitialized
        with self.assertRaises(RuntimeError):
            untrained.predict(["some text"])

    def test_load_retrains_on_sklearn_version_mismatch(self):
        import pickle
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_pkl = Path(tmpdir) / "old_sklearn_model.joblib"
            with open(bad_pkl, "wb") as f:
                pickle.dump({
                    "pipeline": self.classifier.pipeline,
                    "classes": self.classifier.classes_,
                    "random_state": 42,
                    "sklearn_version": "0.0.0-incompatible",
                }, f)
            reloaded = DocumentClassifier()
            reloaded.load(bad_pkl)
            self.assertTrue(reloaded.is_trained)
            res = reloaded.predict_single("FACTURE N° INV-001 TOTAL TTC MAD")
            self.assertEqual(res["predicted_class"], "INVOICE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
