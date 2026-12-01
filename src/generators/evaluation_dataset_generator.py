"""
SmartCompta AI — Evaluation Dataset Generator
Orchestrates the generation of all 24 evaluation cases.
"""

import json
import csv
import random
from decimal import Decimal
from pathlib import Path
from typing import Dict, Any, List

from src.utils.config import (
    get_dataset_paths,
    IMAGE_QUALITY_CLEAN, IMAGE_QUALITY_MODERATE,
    IMAGE_QUALITY_DEGRADED, IMAGE_QUALITY_UNREADABLE,
    INVOICE_PREFIX, BANK_PREFIX, OTHER_PREFIX,
)
from src.generators.invoice_generator import build_all_evaluation_invoices, SUPPLIERS
from src.generators.bank_statement_generator import build_all_bank_statements
from src.generators.other_document_generator import build_all_other_documents
from src.generators.pdf_generator import (
    generate_invoice_pdf, generate_bank_statement_pdf, generate_other_document_pdf
)
from src.generators.image_generator import generate_image_from_pdf, assign_image_quality
from src.accounting.reconciliation_rules import determine_reconciliation_status
from src.utils.ids import make_transaction_id


def _ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


class EvaluationDatasetGenerator:
    """Orchestrates generation of all evaluation/dev documents, ground truths and manifests."""

    def __init__(self, seed: int, dataset: str = "eval"):
        self.seed = seed
        self.dataset = dataset.strip().lower()
        self.paths = get_dataset_paths(self.dataset)
        self.id_prefix = self.paths["id_prefix"]
        self.stmt_prefix = "STMT" if self.dataset == "eval" else "DEV-STMT"
        self.rng = random.Random(seed)
        self._all_invoices: List[Dict] = []
        self._all_statements: List[Dict] = []
        self._reconciliation_links: Dict = {}
        self._manifest_rows: List[Dict] = []

    def generate(self) -> Dict[str, Any]:
        """Run the complete dataset generation pipeline into target directory."""
        _ensure_dirs(
            self.paths["invoice_pdf_dir"], self.paths["invoice_img_dir"],
            self.paths["bank_pdf_dir"], self.paths["bank_img_dir"],
            self.paths["other_dir"], self.paths["ground_truth_dir"],
            self.paths["manifests_dir"],
        )

        print(f"[1/7] Generating invoice data (dataset={self.dataset}, seed={self.seed})...")
        invoice_data = build_all_evaluation_invoices(self.seed, id_prefix=self.id_prefix)
        valid_invoices = invoice_data["valid"]
        inconsistent_invoices = invoice_data["inconsistent"]
        unreadable_invoices = invoice_data["unreadable"]

        print("[2/7] Generating bank statement data...")
        statements, reconciliation_links = build_all_bank_statements(
            valid_invoices, self.seed, stmt_prefix=self.stmt_prefix
        )
        self._all_statements = statements
        self._reconciliation_links = reconciliation_links

        print("[3/7] Generating other documents...")
        other_docs = build_all_other_documents(self.seed, id_prefix=self.id_prefix)

        print("[4/7] Generating PDFs...")
        self._generate_all_pdfs(valid_invoices, inconsistent_invoices, unreadable_invoices,
                                 statements, other_docs)

        print("[5/7] Generating images...")
        self._generate_all_images(valid_invoices, inconsistent_invoices, unreadable_invoices,
                                   statements, other_docs)

        print("[6/7] Writing ground truth files...")
        self._write_ground_truths(valid_invoices, inconsistent_invoices, unreadable_invoices,
                                   statements, reconciliation_links, other_docs)

        print("[7/7] Writing manifest...")
        self._write_manifest()

        return {
            "valid_invoices": valid_invoices,
            "inconsistent_invoices": inconsistent_invoices,
            "unreadable_invoices": unreadable_invoices,
            "statements": statements,
            "other_docs": other_docs,
            "reconciliation_links": reconciliation_links,
        }

    # ─── PDF Generation ───────────────────────────────────────────────────────

    def _generate_all_pdfs(self, valid, inconsistent, unreadable, statements, other_docs):
        """Generate all PDF files."""
        inv_pdf_dir = self.paths["invoice_pdf_dir"]
        bank_pdf_dir = self.paths["bank_pdf_dir"]
        other_dir = self.paths["other_dir"]

        # Valid invoices
        for inv in valid:
            pdf_path = inv_pdf_dir / f"{inv['document_id']}.pdf"
            generate_invoice_pdf(inv, pdf_path)
            inv["_pdf_path"] = str(pdf_path)
            print(f"  PDF: {pdf_path.name}")

        # Inconsistent invoices (render them so we can see the error)
        for inv in inconsistent:
            pdf_path = inv_pdf_dir / f"{inv['document_id']}.pdf"
            generate_invoice_pdf(inv, pdf_path)
            inv["_pdf_path"] = str(pdf_path)
            print(f"  PDF: {pdf_path.name}")

        # Unreadable invoices (render then degrade)
        for inv in unreadable:
            pdf_path = inv_pdf_dir / f"{inv['document_id']}.pdf"
            generate_invoice_pdf(inv, pdf_path)
            inv["_pdf_path"] = str(pdf_path)
            print(f"  PDF: {pdf_path.name}")

        # Bank statements
        for stmt in statements:
            pdf_path = bank_pdf_dir / f"{stmt['statement_id']}.pdf"
            generate_bank_statement_pdf(stmt, pdf_path)
            stmt["_pdf_path"] = str(pdf_path)
            print(f"  PDF: {pdf_path.name}")

        # Other documents
        for doc in other_docs:
            pdf_path = other_dir / f"{doc['document_id']}.pdf"
            generate_other_document_pdf(doc, pdf_path)
            doc["_pdf_path"] = str(pdf_path)
            print(f"  PDF: {pdf_path.name}")

    # ─── Image Generation ─────────────────────────────────────────────────────

    def _generate_all_images(self, valid, inconsistent, unreadable, statements, other_docs):
        """Generate all image files from PDFs."""
        inv_img_dir = self.paths["invoice_img_dir"]
        bank_img_dir = self.paths["bank_img_dir"]
        other_dir = self.paths["other_dir"]

        # Valid invoices — mixed quality
        for inv in valid:
            quality = assign_image_quality(inv, self.rng)
            img_path = inv_img_dir / f"{inv['document_id']}.jpg"
            meta = generate_image_from_pdf(
                Path(inv["_pdf_path"]), img_path, quality, rng=self.rng
            )
            inv["_image_path"] = str(img_path)
            inv["_image_quality"] = quality
            inv["_image_meta"] = meta
            print(f"  IMG [{quality}]: {img_path.name}")

        # Inconsistent invoices — clean so error is visible
        for inv in inconsistent:
            img_path = inv_img_dir / f"{inv['document_id']}.jpg"
            meta = generate_image_from_pdf(
                Path(inv["_pdf_path"]), img_path, IMAGE_QUALITY_CLEAN, rng=self.rng
            )
            inv["_image_path"] = str(img_path)
            inv["_image_quality"] = IMAGE_QUALITY_CLEAN
            print(f"  IMG [CLEAN]: {img_path.name}")

        # Unreadable invoices — severely degraded
        for inv in unreadable:
            img_path = inv_img_dir / f"{inv['document_id']}.jpg"
            meta = generate_image_from_pdf(
                Path(inv["_pdf_path"]), img_path, IMAGE_QUALITY_UNREADABLE, rng=self.rng
            )
            inv["_image_path"] = str(img_path)
            inv["_image_quality"] = IMAGE_QUALITY_UNREADABLE
            print(f"  IMG [UNREADABLE]: {img_path.name}")

        # Bank statements — clean or moderate
        for stmt in statements:
            quality = IMAGE_QUALITY_CLEAN if self.rng.random() > 0.4 else IMAGE_QUALITY_MODERATE
            img_path = bank_img_dir / f"{stmt['statement_id']}.jpg"
            meta = generate_image_from_pdf(
                Path(stmt["_pdf_path"]), img_path, quality, rng=self.rng
            )
            stmt["_image_path"] = str(img_path)
            stmt["_image_quality"] = quality
            print(f"  IMG [{quality}]: {img_path.name}")

        # Other documents — clean
        for doc in other_docs:
            img_path = other_dir / f"{doc['document_id']}.jpg"
            meta = generate_image_from_pdf(
                Path(doc["_pdf_path"]), img_path, IMAGE_QUALITY_CLEAN, rng=self.rng
            )
            doc["_image_path"] = str(img_path)
            doc["_image_quality"] = IMAGE_QUALITY_CLEAN
            print(f"  IMG [CLEAN]: {img_path.name}")

    # ─── Ground Truth Writing ─────────────────────────────────────────────────

    def _write_ground_truths(self, valid, inconsistent, unreadable, statements,
                              reconciliation_links, other_docs):
        """Write all ground truth JSON files."""
        gt_dir = self.paths["ground_truth_dir"]

        # 1. evaluation_invoices_ground_truth.json
        all_invoices = valid + inconsistent + unreadable + other_docs
        # Remove internal path fields (not relevant to pipeline)
        inv_gt = []
        for inv in all_invoices:
            gt_entry = {k: v for k, v in inv.items() if not k.startswith("_")}
            inv_gt.append(gt_entry)

        with open(gt_dir / "evaluation_invoices_ground_truth.json", "w", encoding="utf-8") as f:
            json.dump(inv_gt, f, ensure_ascii=False, indent=2)
        print(f"  GT: evaluation_invoices_ground_truth.json")

        # 2. bank_transactions_ground_truth.json
        txn_gt = []
        for stmt in statements:
            stmt_entry = {k: v for k, v in stmt.items() if not k.startswith("_") and k != "transactions"}
            stmt_entry["transactions"] = []
            for txn in stmt.get("transactions", []):
                txn_clean = {k: v for k, v in txn.items() if not k.startswith("_")}
                stmt_entry["transactions"].append(txn_clean)
            txn_gt.append(stmt_entry)

        with open(gt_dir / "bank_transactions_ground_truth.json", "w", encoding="utf-8") as f:
            json.dump(txn_gt, f, ensure_ascii=False, indent=2)
        print(f"  GT: bank_transactions_ground_truth.json")

        # 3. reconciliation_ground_truth.json
        recon_gt = self._build_reconciliation_gt(valid, statements, reconciliation_links)
        with open(gt_dir / "reconciliation_ground_truth.json", "w", encoding="utf-8") as f:
            json.dump(recon_gt, f, ensure_ascii=False, indent=2)
        print(f"  GT: reconciliation_ground_truth.json")

        # Store for manifest building
        self._all_inv_gt = all_invoices
        self._all_statements_gt = statements
        self._other_docs_gt = other_docs

    def _build_reconciliation_gt(self, valid_invoices, statements, reconciliation_links):
        """Build the reconciliation answer key."""
        # Build transaction lookup by id
        txn_lookup = {}
        for stmt in statements:
            for txn in stmt.get("transactions", []):
                txn_lookup[txn["transaction_id"]] = txn

        recon_records = []
        for inv in valid_invoices:
            inv_id = inv["document_id"]
            scenario = inv["scenario_tag"]
            link = reconciliation_links.get(inv_id, {})

            # Find relevant transactions
            matched_txns = []
            for stmt in statements:
                for txn in stmt.get("transactions", []):
                    links = txn.get("_links_invoice")
                    if links == inv_id or (isinstance(links, list) and inv_id in links):
                        matched_txns.append(txn)

            rec = determine_reconciliation_status(inv, matched_txns, scenario)
            # Update with actual transaction IDs found
            if matched_txns:
                rec["related_transaction_ids"] = [t["transaction_id"] for t in matched_txns]
            recon_records.append(rec)

        return recon_records

    # ─── Manifest Writing ─────────────────────────────────────────────────────

    def _write_manifest(self):
        """Write the evaluation_manifest.csv."""
        manifest_rows = []

        def _add_inv_row(inv, expected_class, expected_validity, expected_recon):
            pdf_p = inv.get("_pdf_path", "")
            img_p = inv.get("_image_path", "")
            manifest_rows.append({
                "document_id": inv["document_id"],
                "pdf_filename": Path(pdf_p).name if pdf_p else "",
                "image_filename": Path(img_p).name if img_p else "",
                "document_type": expected_class,
                "invoice_id": inv["document_id"] if expected_class in ["INVOICE", "OTHER_DOC"] else "",
                "statement_id": "",
                "expected_class": expected_class,
                "expected_validity": expected_validity,
                "expected_reconciliation_status": expected_recon,
                "file_format_pdf": "PDF",
                "file_format_image": "JPEG",
                "image_quality": inv.get("_image_quality", ""),
                "template_id": inv.get("template_id", ""),
                "scenario_tag": inv.get("scenario_tag", ""),
            })

        # Valid invoices
        for inv in self._all_inv_gt:
            if not inv.get("is_valid") and inv.get("scenario_tag") == "INVALID_UNREADABLE":
                _add_inv_row(inv, "INVOICE", "UNREADABLE", "NOT_APPLICABLE")
            elif not inv.get("is_valid") and "INCONSISTENT" in inv.get("scenario_tag", ""):
                _add_inv_row(inv, "INVOICE", "INVALID_ARITHMETIC", "NOT_APPLICABLE")
            elif not inv.get("is_valid") and "NON_ACCOUNTING" in inv.get("scenario_tag", ""):
                _add_inv_row(inv, "OTHER", "INVALID_NON_ACCOUNTING", "NOT_APPLICABLE")
            else:
                # Map scenario to expected reconciliation status
                scenario = inv.get("scenario_tag", "")
                recon_map = {
                    "EXACT_MATCH": "MATCHED",
                    "PARTIAL_MATCH": "PARTIALLY_MATCHED",
                    "NO_PAYMENT": "UNMATCHED",
                    "AMBIGUOUS": "MANUAL_REVIEW",
                    "GROUPED_PAYMENT": "MANUAL_REVIEW",
                    "CASH_PAYMENT": "NOT_APPLICABLE",
                    "METHOD_NO_TRANSACTION": "MANUAL_REVIEW",
                    "DECOY_ONLY": "UNMATCHED",
                }
                recon = recon_map.get(scenario, "UNMATCHED")
                _add_inv_row(inv, "INVOICE", "VALID", recon)

        # Bank statements
        for stmt in self._all_statements_gt:
            pdf_p = stmt.get("_pdf_path", "")
            img_p = stmt.get("_image_path", "")
            manifest_rows.append({
                "document_id": stmt["statement_id"],
                "pdf_filename": Path(pdf_p).name if pdf_p else "",
                "image_filename": Path(img_p).name if img_p else "",
                "document_type": "BANK_STATEMENT",
                "invoice_id": "",
                "statement_id": stmt["statement_id"],
                "expected_class": "BANK_STATEMENT",
                "expected_validity": "VALID",
                "expected_reconciliation_status": "NOT_APPLICABLE",
                "file_format_pdf": "PDF",
                "file_format_image": "JPEG",
                "image_quality": stmt.get("_image_quality", ""),
                "template_id": stmt.get("template_id", ""),
                "scenario_tag": "BANK_STATEMENT",
            })

        # Write CSV
        manifest_name = "evaluation_manifest.csv" if self.dataset == "eval" else "dev_manifest.csv"
        manifest_path = Path(self.paths["manifests_dir"]) / manifest_name
        fieldnames = [
            "document_id", "pdf_filename", "image_filename", "document_type",
            "invoice_id", "statement_id", "expected_class", "expected_validity",
            "expected_reconciliation_status", "file_format_pdf", "file_format_image",
            "image_quality", "template_id", "scenario_tag",
        ]
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"  Manifest: {manifest_path.name} ({len(manifest_rows)} rows)")
