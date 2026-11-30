"""
SmartCompta AI — Excel Exporter Module
Exports evaluation and training datasets to professionally formatted Excel spreadsheets.
"""

import json
import csv
from pathlib import Path
from decimal import Decimal
from typing import Dict, List, Any, Optional

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from src.utils.config import (
    EVAL_GROUND_TRUTH_DIR, EVAL_MANIFESTS_DIR,
    TRAIN_LABELS_DIR, EXPORTS_DIR,
)

# ─── Styles ──────────────────────────────────────────────────────────────────
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
HEADER_FILL_PRIMARY = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FILL_ACCENT = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
HEADER_FILL_GREEN = PatternFill(start_color="2E7D32", end_color="2E7D32", fill_type="solid")
HEADER_FILL_GOLD = PatternFill(start_color="B78103", end_color="B78103", fill_type="solid")

TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1F4E78")
BOLD_FONT = Font(name="Calibri", size=11, bold=True)
REGULAR_FONT = Font(name="Calibri", size=11)

THIN_BORDER_SIDE = Side(border_style="thin", color="D9D9D9")
BORDER_ALL = Border(
    left=THIN_BORDER_SIDE, right=THIN_BORDER_SIDE,
    top=THIN_BORDER_SIDE, bottom=THIN_BORDER_SIDE
)

ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")

CURRENCY_FORMAT = '#,##0.00\\ "MAD"'
NUMBER_FORMAT = '#,##0.00'
PERCENT_FORMAT = '0.00%'


def _style_header(ws, col_count: int, fill: PatternFill = HEADER_FILL_PRIMARY, row_idx: int = 1):
    for col in range(1, col_count + 1):
        cell = ws.cell(row=row_idx, column=col)
        cell.font = HEADER_FONT
        cell.fill = fill
        cell.alignment = ALIGN_CENTER
        cell.border = BORDER_ALL
    ws.row_dimensions[row_idx].height = 26


def _autofit_columns(ws, min_width: int = 12, max_width: int = 50):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        lengths = []
        for cell in col:
            val = str(cell.value or "")
            lengths.append(len(val))
        best_width = max(max(lengths, default=min_width) + 3, min_width)
        ws.column_dimensions[col_letter].width = min(best_width, max_width)


def _to_float_or_str(val: Any) -> Any:
    if val is None or val == "":
        return ""
    try:
        return float(val)
    except (ValueError, TypeError):
        return str(val)


class ExcelExporter:
    """Exports datasets to formatted Excel files."""

    def __init__(self, exports_dir: Optional[Path] = None):
        self.exports_dir = Path(exports_dir or EXPORTS_DIR)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def export_evaluation(self, output_filename: str = "smartcompta_evaluation.xlsx") -> Path:
        """Export all evaluation ground truths and manifests into one multi-sheet workbook."""
        wb = openpyxl.Workbook()
        # Remove default sheet
        wb.remove(wb.active)

        # 1. Factures
        self._add_invoices_sheet(wb)

        # 2. Relevés Bancaires
        self._add_bank_statements_sheet(wb)

        # 3. Transactions Bancaires
        self._add_transactions_sheet(wb)

        # 4. Rapprochement
        self._add_reconciliation_sheet(wb)

        # 5. Manifeste
        self._add_manifest_sheet(wb)

        out_path = self.exports_dir / output_filename
        wb.save(out_path)
        print(f"  [Excel] Exported evaluation workbook: {out_path}")
        return out_path

    def _add_invoices_sheet(self, wb):
        ws = wb.create_sheet(title="Factures")
        ws.sheet_properties.tabColor = "1F4E78"
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"

        headers = [
            "Document ID", "Est Valide", "Motif / Raison", "Fournisseur",
            "Identifiant Fournisseur", "N° Facture", "Date Facture", "Échéance",
            "Description", "Quantité", "Prix Unit. HT", "Total HT", "Taux TVA",
            "Montant TVA", "Total TTC", "Devise", "Mode Paiement",
            "Mode Explicite", "Scénario Rapprochement", "Erreur Attendue"
        ]
        ws.append(headers)
        _style_header(ws, len(headers), HEADER_FILL_PRIMARY)

        inv_file = Path(EVAL_GROUND_TRUTH_DIR) / "evaluation_invoices_ground_truth.json"
        if not inv_file.exists():
            return

        with open(inv_file, encoding="utf-8") as f:
            invoices = json.load(f)

        for row_idx, inv in enumerate(invoices, start=2):
            total_ht = _to_float_or_str(inv.get("total_ht"))
            vat_rate = _to_float_or_str(inv.get("vat_rate"))
            vat_amount = _to_float_or_str(inv.get("vat_amount"))
            total_ttc = _to_float_or_str(inv.get("total_ttc"))
            unit_price = _to_float_or_str(inv.get("unit_price_ht"))
            qty = _to_float_or_str(inv.get("quantity"))

            row = [
                inv.get("document_id", ""),
                "OUI" if inv.get("is_valid") else "NON",
                inv.get("validity_reason", ""),
                inv.get("supplier_name", ""),
                inv.get("supplier_identifier", ""),
                inv.get("invoice_number", ""),
                inv.get("invoice_date", ""),
                inv.get("due_date", ""),
                inv.get("description", ""),
                qty,
                unit_price,
                total_ht,
                vat_rate,
                vat_amount,
                total_ttc,
                inv.get("currency", "MAD"),
                inv.get("payment_method", ""),
                "OUI" if inv.get("payment_method_explicit") else "NON",
                inv.get("scenario_tag", ""),
                inv.get("expected_validation_error", "") or "",
            ]
            ws.append(row)

            # Cell formatting
            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx in (2, 7, 8, 16, 17, 18):
                    cell.alignment = ALIGN_CENTER
                elif col_idx in (10,):
                    cell.alignment = ALIGN_RIGHT
                elif col_idx in (11, 12, 14, 15):
                    cell.alignment = ALIGN_RIGHT
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = CURRENCY_FORMAT
                elif col_idx == 13:
                    cell.alignment = ALIGN_RIGHT
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = PERCENT_FORMAT
                else:
                    cell.alignment = ALIGN_LEFT

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(invoices)+1}"
        _autofit_columns(ws)

    def _add_bank_statements_sheet(self, wb):
        ws = wb.create_sheet(title="Relevés Bancaires")
        ws.sheet_properties.tabColor = "2F5597"
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"

        headers = [
            "Relevé ID", "Banque", "Titulaire Compte", "N° Compte / RIB",
            "Code SWIFT", "Période Début", "Période Fin", "Solde Initial",
            "Total Débits", "Total Crédits", "Solde Clôture", "Nb Transactions", "Devise"
        ]
        ws.append(headers)
        _style_header(ws, len(headers), HEADER_FILL_ACCENT)

        bank_file = Path(EVAL_GROUND_TRUTH_DIR) / "bank_transactions_ground_truth.json"
        if not bank_file.exists():
            return

        with open(bank_file, encoding="utf-8") as f:
            statements = json.load(f)

        for row_idx, stmt in enumerate(statements, start=2):
            txns = stmt.get("transactions", [])
            tot_debits = sum(float(t.get("debit", 0)) for t in txns)
            tot_credits = sum(float(t.get("credit", 0)) for t in txns)
            open_bal = _to_float_or_str(stmt.get("opening_balance"))
            close_bal = _to_float_or_str(stmt.get("closing_balance"))

            row = [
                stmt.get("statement_id", ""),
                stmt.get("bank_name", ""),
                stmt.get("account_holder", ""),
                stmt.get("account_id", ""),
                stmt.get("swift", ""),
                stmt.get("period_start", ""),
                stmt.get("period_end", ""),
                open_bal,
                tot_debits,
                tot_credits,
                close_bal,
                len(txns),
                stmt.get("currency", "MAD"),
            ]
            ws.append(row)

            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx in (1, 5, 6, 7, 12, 13):
                    cell.alignment = ALIGN_CENTER
                elif col_idx in (8, 9, 10, 11):
                    cell.alignment = ALIGN_RIGHT
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = CURRENCY_FORMAT
                else:
                    cell.alignment = ALIGN_LEFT

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(statements)+1}"
        _autofit_columns(ws)

    def _add_transactions_sheet(self, wb):
        ws = wb.create_sheet(title="Transactions Bancaires")
        ws.sheet_properties.tabColor = "0288D1"
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"

        headers = [
            "Relevé ID", "Transaction ID", "Date Opération", "Date Valeur",
            "Libellé / Description", "Débit", "Crédit", "Solde Après Opération",
            "Référence", "Paiement Fournisseur"
        ]
        ws.append(headers)
        _style_header(ws, len(headers), HEADER_FILL_ACCENT)

        bank_file = Path(EVAL_GROUND_TRUTH_DIR) / "bank_transactions_ground_truth.json"
        if not bank_file.exists():
            return

        with open(bank_file, encoding="utf-8") as f:
            statements = json.load(f)

        row_idx = 2
        for stmt in statements:
            stmt_id = stmt.get("statement_id", "")
            for txn in stmt.get("transactions", []):
                debit = _to_float_or_str(txn.get("debit"))
                credit = _to_float_or_str(txn.get("credit"))
                balance_after = _to_float_or_str(txn.get("balance_after_transaction"))
                is_supp = "OUI" if txn.get("is_supplier_payment") else "NON"

                row = [
                    stmt_id,
                    txn.get("transaction_id", ""),
                    txn.get("transaction_date", ""),
                    txn.get("value_date", ""),
                    txn.get("description", ""),
                    debit,
                    credit,
                    balance_after,
                    txn.get("reference", ""),
                    is_supp,
                ]
                ws.append(row)

                for col_idx in range(1, len(headers) + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.font = REGULAR_FONT
                    cell.border = BORDER_ALL
                    if col_idx in (1, 2, 3, 4, 10):
                        cell.alignment = ALIGN_CENTER
                    elif col_idx in (6, 7, 8):
                        cell.alignment = ALIGN_RIGHT
                        if isinstance(cell.value, (int, float)):
                            cell.number_format = CURRENCY_FORMAT
                    else:
                        cell.alignment = ALIGN_LEFT
                row_idx += 1

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{row_idx-1}"
        _autofit_columns(ws)

    def _add_reconciliation_sheet(self, wb):
        ws = wb.create_sheet(title="Rapprochement")
        ws.sheet_properties.tabColor = "B78103"
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"

        headers = [
            "Facture ID", "Statut Attendu", "Transactions Liées",
            "Montant Réglé", "Reste à Payer", "Explication", "Confiance / Motif"
        ]
        ws.append(headers)
        _style_header(ws, len(headers), HEADER_FILL_GOLD)

        recon_file = Path(EVAL_GROUND_TRUTH_DIR) / "reconciliation_ground_truth.json"
        if not recon_file.exists():
            return

        with open(recon_file, encoding="utf-8") as f:
            recon = json.load(f)

        for row_idx, r in enumerate(recon, start=2):
            txns_str = ", ".join(r.get("related_transaction_ids", []))
            paid = _to_float_or_str(r.get("expected_paid_amount"))
            remaining = _to_float_or_str(r.get("expected_remaining_amount"))

            row = [
                r.get("invoice_id", ""),
                r.get("expected_status", ""),
                txns_str,
                paid,
                remaining,
                r.get("explanation", ""),
                r.get("confidence_or_review_reason", ""),
            ]
            ws.append(row)

            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx in (1, 2):
                    cell.alignment = ALIGN_CENTER
                elif col_idx in (4, 5):
                    cell.alignment = ALIGN_RIGHT
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = CURRENCY_FORMAT
                else:
                    cell.alignment = ALIGN_LEFT

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(recon)+1}"
        _autofit_columns(ws)

    def _add_manifest_sheet(self, wb):
        ws = wb.create_sheet(title="Manifeste Évaluation")
        ws.sheet_properties.tabColor = "2E7D32"
        ws.views.sheetView[0].showGridLines = True
        ws.freeze_panes = "A2"

        headers = [
            "Document ID", "Fichier PDF", "Fichier Image", "Type Document",
            "Classe Attendue", "Validité Attendue", "Statut Rapprochement",
            "Qualité Image", "Modèle (Template)", "Scénario"
        ]
        ws.append(headers)
        _style_header(ws, len(headers), HEADER_FILL_GREEN)

        manifest_file = Path(EVAL_MANIFESTS_DIR) / "evaluation_manifest.csv"
        if not manifest_file.exists():
            return

        with open(manifest_file, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        for row_idx, r in enumerate(rows, start=2):
            row = [
                r.get("document_id", ""),
                r.get("pdf_filename", ""),
                r.get("image_filename", ""),
                r.get("document_type", ""),
                r.get("expected_class", ""),
                r.get("expected_validity", ""),
                r.get("expected_reconciliation_status", ""),
                r.get("image_quality", ""),
                r.get("template_id", ""),
                r.get("scenario_tag", ""),
            ]
            ws.append(row)

            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx in (1, 4, 5, 6, 7, 8, 9):
                    cell.alignment = ALIGN_CENTER
                else:
                    cell.alignment = ALIGN_LEFT

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows)+1}"
        _autofit_columns(ws)

    def export_training(self, output_filename: str = "smartcompta_training.xlsx") -> Path:
        """Export training dataset labels and statistics into an Excel workbook."""
        wb = openpyxl.Workbook()
        wb.remove(wb.active)

        # 1. Training Samples
        ws1 = wb.create_sheet(title="Échantillons Entraînement")
        ws1.sheet_properties.tabColor = "1F4E78"
        ws1.views.sheetView[0].showGridLines = True
        ws1.freeze_panes = "A2"

        headers1 = ["Document ID", "Type Document", "Modèle Source", "Extrait Texte (Aperçu)", "Longueur Texte"]
        ws1.append(headers1)
        _style_header(ws1, len(headers1), HEADER_FILL_PRIMARY)

        labels_path = Path(TRAIN_LABELS_DIR) / "training_labels.csv"
        rows = []
        if labels_path.exists():
            with open(labels_path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

        for row_idx, r in enumerate(rows, start=2):
            text = r.get("extracted_text", "")
            preview = text[:150].replace("\n", " ") + ("..." if len(text) > 150 else "")
            row = [
                r.get("document_id", ""),
                r.get("document_type", ""),
                r.get("source_template", ""),
                preview,
                len(text),
            ]
            ws1.append(row)

            for col_idx in range(1, len(headers1) + 1):
                cell = ws1.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx in (1, 2, 3):
                    cell.alignment = ALIGN_CENTER
                elif col_idx == 5:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = '#,##0'
                else:
                    cell.alignment = ALIGN_LEFT

        ws1.auto_filter.ref = f"A1:{get_column_letter(len(headers1))}{len(rows)+1}"
        _autofit_columns(ws1)

        # 2. Stats
        ws2 = wb.create_sheet(title="Statistiques Classes")
        ws2.sheet_properties.tabColor = "2E7D32"
        ws2.views.sheetView[0].showGridLines = True
        ws2.freeze_panes = "A2"

        headers2 = ["Classe Document", "Nombre Échantillons", "Pourcentage"]
        ws2.append(headers2)
        _style_header(ws2, len(headers2), HEADER_FILL_GREEN)

        from collections import Counter
        counts = Counter(r.get("document_type", "") for r in rows)
        total_samples = len(rows) or 1

        for row_idx, (cls_name, count) in enumerate(counts.items(), start=2):
            pct = count / total_samples
            row = [cls_name, count, pct]
            ws2.append(row)

            for col_idx in range(1, len(headers2) + 1):
                cell = ws2.cell(row=row_idx, column=col_idx)
                cell.font = REGULAR_FONT
                cell.border = BORDER_ALL
                if col_idx == 1:
                    cell.alignment = ALIGN_LEFT
                elif col_idx == 2:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = '#,##0'
                elif col_idx == 3:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = PERCENT_FORMAT

        _autofit_columns(ws2)

        out_path = self.exports_dir / output_filename
        wb.save(out_path)
        print(f"  [Excel] Exported training workbook: {out_path}")
        return out_path

    def export_all(self) -> Dict[str, Path]:
        """Export both evaluation and training workbooks."""
        p1 = self.export_evaluation()
        p2 = self.export_training()
        return {"evaluation": p1, "training": p2}
