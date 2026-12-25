"""
Monthly Excel workbook: reconciled invoices, exceptions, a summary per month and the bank statement checks.

Amounts and dates are written as real numbers and dates, and the summary uses formulas over the invoice sheet, so it
stays right when the accountant corrects a line by hand.
"""

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.utils.number_normalizer import NumberNormalizationError, normalize_number

INVOICES, EXCEPTIONS, SUMMARY, STATEMENTS = (
    "Factures Rapprochées", "Exceptions & Refus", "Synthèse mensuelle", "Relevés bancaires"
)
INVOICE_HEADERS = [
    "Case ID", "Fournisseur", "N° Facture", "Date", "Échéance", "Total HT", "TVA", "Total TTC", "Mode Paiement",
    "Statut Rapprochement", "Montant Réglé", "Solde Restant", "Motif / Confiance",
]
MONEY = "#,##0.00"
DATE = "dd/mm/yyyy"
STATUS_FILL = {
    "MATCHED": "DDEFE3", "PARTIALLY_MATCHED": "FBEFCF", "MANUAL_REVIEW": "F8DEDA",
    "UNMATCHED": "ECEEF1", "NOT_APPLICABLE": "E1EAF5",
}
_EARLY_EXIT = ("REFUSED", "REFUSED_ARITHMETIC_ERROR", "ERROR", "ESCALATED")


def _number(value: Any) -> Any:
    try:
        return float(normalize_number(value))
    except NumberNormalizationError:
        return None if value in (None, "") else str(value)


def _date(value: Any) -> Any:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return value or None


def _append(ws, values: List[Any]) -> int:
    """Append a row. Text stays text: a supplier called "=HYPERLINK(...)" must not become a live formula."""
    row = ws.max_row + 1
    for col, value in enumerate(values, 1):
        cell = ws.cell(row=row, column=col, value=value)
        if isinstance(value, str):
            cell.data_type = "s"
    return row


def _finish(ws, widths: List[int]) -> None:
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", start_color="1F3A34")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"
    for col, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(col)].width = width


def build_workbook(
    cases: List[Dict[str, Any]],
    output_path: Path,
    statements: Optional[List[Dict[str, Any]]] = None,
    statement_checks: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write the workbook and return its path. `cases` are results of SmartComptaPipeline.process_batch()."""
    wb = Workbook()
    invoices = wb.active
    invoices.title = INVOICES
    exceptions = wb.create_sheet(EXCEPTIONS)
    invoices.append(INVOICE_HEADERS)
    exceptions.append(["Case ID", "Étape", "Catégorie", "Motif / Erreurs"])
    months = set()

    for case in cases:
        case_id, outcome = case.get("case_id", ""), case.get("outcome", "")
        category = case.get("refusal_category")
        data, recon = case.get("extracted") or {}, case.get("reconciliation") or {}

        if category or outcome in _EARLY_EXIT:
            reason = case.get("refusal_reason") or "; ".join(case.get("errors", []))
            _append(exceptions, [case_id, case.get("step_completed", "UNKNOWN"), category or outcome, reason])
            continue

        row = _append(invoices, [
            case_id, data.get("supplier_name"), data.get("invoice_number"),
            _date(data.get("invoice_date")), _date(data.get("due_date")),
            _number(data.get("total_ht")), _number(data.get("vat_amount")), _number(data.get("total_ttc")),
            data.get("payment_method"), outcome,
            _number(recon.get("paid_amount", "0.00")), _number(recon.get("remaining_amount", "0.00")),
            recon.get("explanation"),
        ])
        for col in (4, 5):
            invoices.cell(row, col).number_format = DATE
        for col in (6, 7, 8, 11, 12):
            invoices.cell(row, col).number_format = MONEY
        if outcome in STATUS_FILL:
            invoices.cell(row, 10).fill = PatternFill("solid", start_color=STATUS_FILL[outcome])
        issued = _date(data.get("invoice_date"))
        if isinstance(issued, date):
            months.add((issued.year, issued.month))

        if outcome == "MANUAL_REVIEW":
            _append(exceptions, [case_id, "RECONCILE", "MANUAL_REVIEW", recon.get("explanation")])
        missing = (case.get("validation") or {}).get("flags", {}).get("missing_fields")
        if missing:
            _append(exceptions, [case_id, "EXTRACT", "MISSING_FIELDS", ", ".join(missing)])

    last = max(invoices.max_row, 2)
    invoices.auto_filter.ref = f"A1:{get_column_letter(len(INVOICE_HEADERS))}{last}"
    _finish(invoices, [12, 34, 20, 12, 12, 14, 13, 14, 16, 22, 14, 14, 70])
    _finish(exceptions, [12, 14, 24, 100])

    summary = wb.create_sheet(SUMMARY)
    summary.append(["Mois", "Factures", "Total HT", "TVA", "Total TTC", "Réglé", "Reste à payer"])
    for year, month in sorted(months):
        row = summary.max_row + 1
        summary.cell(row, 1, date(year, month, 1)).number_format = "mm/yyyy"
        period = f"'{INVOICES}'!$D$2:$D${last},\">=\"&$A{row},'{INVOICES}'!$D$2:$D${last},\"<\"&EDATE($A{row},1)"
        summary.cell(row, 2, f"=COUNTIFS({period})")
        for col, source in zip(range(3, 8), "FGHKL"):
            summary.cell(row, col, f"=SUMIFS('{INVOICES}'!${source}$2:${source}${last},{period})").number_format = MONEY
    if months:
        total = summary.max_row + 1
        summary.cell(total, 1, "Total")
        for col in range(2, 8):
            letter = get_column_letter(col)
            summary.cell(total, col, f"=SUM({letter}2:{letter}{total - 1})").number_format = MONEY if col > 2 else "0"
        for cell in summary[total]:
            cell.font = Font(bold=True)
    _finish(summary, [12, 10, 16, 16, 16, 16, 16])

    if statements:
        sheet = wb.create_sheet(STATEMENTS)
        sheet.append(["Relevé", "Opérations", "Solde ouverture", "Solde clôture", "Contrôle", "Lecture", "Écarts"])
        checks = {c["statement_id"]: c for c in (statement_checks or {}).get("per_statement", [])}
        for st in statements:
            check = checks.get(st["statement_id"], {})
            row = _append(sheet, [
                st["statement_id"], len(st.get("transactions", [])), _number(st.get("opening_balance")),
                _number(st.get("closing_balance")), "Soldes cohérents" if check.get("is_valid") else "À vérifier",
                st.get("extraction_source"), "; ".join(check.get("errors", [])),
            ])
            for col in (3, 4):
                sheet.cell(row, col).number_format = MONEY
        _finish(sheet, [22, 12, 18, 18, 18, 16, 80])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return output_path
