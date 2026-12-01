"""
SmartCompta AI — Document Classifier Module
Implements TF-IDF + Logistic Regression classification for accounting and non-accounting documents.
Classes: INVOICE, BANK_STATEMENT, OTHER
"""

import os
import csv
import json
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

import sklearn

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)

from src.utils.config import PROJECT_ROOT, TRAIN_LABELS_DIR, TRAINING_CLASSES

MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "document_classifier.joblib"


class DocumentClassifier:
    """
    TF-IDF + Logistic Regression Classifier for document classification.
    Distinguishes between INVOICE, BANK_STATEMENT, and OTHER.
    """

    def __init__(self, random_state: int = 42, max_iter: int = 1000, C: float = 1.0):
        self.random_state = random_state
        self.max_iter = max_iter
        self.C = C
        self.classes_ = list(TRAINING_CLASSES)
        self.pipeline: Optional[Pipeline] = None
        self._build_pipeline()

    def _build_pipeline(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                lowercase=True,
            )),
            ("clf", LogisticRegression(
                max_iter=self.max_iter,
                C=self.C,
                random_state=self.random_state,
                class_weight="balanced",
            )),
        ])

    def train(
        self,
        data_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        test_size: float = 0.2,
        random_state: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Train the classifier on the training labels dataset.
        Returns evaluation metrics dictionary.
        """
        seed = random_state if random_state is not None else self.random_state

        if data_source is None:
            data_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
            if not data_path.exists():
                raise FileNotFoundError(
                    f"Training labels not found at {data_path}. Generate training dataset first."
                )
            df = pd.read_csv(data_path)
        elif isinstance(data_source, (str, Path)):
            df = pd.read_csv(data_source)
        elif isinstance(data_source, pd.DataFrame):
            df = data_source
        else:
            raise TypeError("data_source must be a file path or pandas DataFrame")

        if "extracted_text" not in df.columns or "document_type" not in df.columns:
            raise ValueError("Dataframe must contain 'extracted_text' and 'document_type' columns")

        X = df["extracted_text"].astype(str)
        y = df["document_type"].astype(str)

        # Stratified train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )

        # Fit model
        self.pipeline.fit(X_train, y_train)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)

        # Evaluate on test set
        y_pred = self.pipeline.predict(X_test)
        report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_str = classification_report(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=self.classes_).tolist()
        acc = accuracy_score(y_test, y_pred)

        metrics = {
            "accuracy": float(acc),
            "classification_report": report_dict,
            "classification_report_str": report_str,
            "confusion_matrix": cm,
            "classes": self.classes_,
            "num_train": len(X_train),
            "num_test": len(X_test),
        }

        return metrics

    def predict(self, texts: List[str]) -> List[str]:
        """Predict document type for a list of texts."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call train() or load() first.")
        return list(self.pipeline.predict(texts))

    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """Predict class probabilities for a list of texts."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call train() or load() first.")
        probas = self.pipeline.predict_proba(texts)
        results = []
        for p in probas:
            results.append({cls: float(prob) for cls, prob in zip(self.classes_, p)})
        return results

    def predict_single(self, text: str) -> Dict[str, Any]:
        """Predict class and probabilities for a single text."""
        preds = self.predict([text])
        probas = self.predict_proba([text])
        return {
            "predicted_class": preds[0],
            "probabilities": probas[0],
            "confidence": probas[0][preds[0]],
        }

    def predict_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Extract text from a file (.txt, .pdf) and predict its document type.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extracted_text = ""
        suffix = path.suffix.lower()

        if suffix in (".txt", ".csv", ".json"):
            extracted_text = path.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".pdf":
            extracted_text = self._extract_text_from_pdf(path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Supported: .txt, .pdf")

        result = self.predict_single(extracted_text)
        result["file_name"] = path.name
        result["file_path"] = str(path)
        result["text_preview"] = extracted_text[:200].replace("\n", " ")
        return result

    def _extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract text from PDF pages using pypdfium2."""
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(pdf_path))
            texts = []
            for page in pdf:
                textpage = page.get_textpage()
                texts.append(textpage.get_text_range())
            return "\n".join(texts)
        except Exception as e:
            return ""

    @property
    def is_trained(self) -> bool:
        return self.pipeline is not None and hasattr(self.pipeline.named_steps["clf"], "classes_")

    def save(self, model_path: Optional[Union[str, Path]] = None) -> Path:
        """Save the trained pipeline to disk."""
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Nothing to save.")
        target = Path(model_path or DEFAULT_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump({
                "pipeline": self.pipeline,
                "classes": self.classes_,
                "random_state": self.random_state,
                "sklearn_version": sklearn.__version__,
            }, f)
        print(f"  [Classifier] Saved model to: {target} (sklearn {sklearn.__version__})")
        return target

    def load(self, model_path: Optional[Union[str, Path]] = None):
        """
        Load a trained pipeline from disk.
        If pickled under a different scikit-learn version or incompatible with runtime
        sklearn (e.g., LogisticRegression.multi_class across 1.6 vs 1.9), automatically
        retrains cleanly on training_labels.csv and refreshes the saved model.
        """
        target = Path(model_path or DEFAULT_MODEL_PATH)
        if not target.exists():
            raise FileNotFoundError(f"Model file not found at: {target}")

        needs_retrain = False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with open(target, "rb") as f:
                    data = pickle.load(f)
            saved_ver = data.get("sklearn_version")
            if saved_ver and saved_ver != sklearn.__version__:
                needs_retrain = True
            elif any("InconsistentVersionWarning" in type(w.message).__name__ for w in caught):
                needs_retrain = True
            else:
                self.pipeline = data["pipeline"]
                self.classes_ = data.get("classes", list(TRAINING_CLASSES))
                self.random_state = data.get("random_state", 42)
                # Verify predict_proba compatibility (catches missing multi_class across sklearn versions)
                self.pipeline.predict_proba(["FACTURE TEST MAD"])
        except Exception:
            needs_retrain = True

        if needs_retrain:
            print(
                f"  [Classifier] Model at {target} incompatible with runtime sklearn "
                f"{sklearn.__version__}; retraining cleanly from training_labels.csv..."
            )
            self._build_pipeline()
            self.train(random_state=self.random_state)
            self.save(target)
        else:
            print(f"  [Classifier] Loaded model from: {target}")
        return self
