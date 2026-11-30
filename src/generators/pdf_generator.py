"""
SmartCompta AI — PDF Generator
Generates PDF invoices and bank statements using ReportLab.
Four distinct invoice templates and two bank statement templates.
All documents are in French with MAD currency.
"""

import os
from decimal import Decimal
from datetime import date
from pathlib import Path
from typing import Dict, Any, List, Optional

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.colors import (
    HexColor, black, white, grey, lightgrey,
    Color
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.pdfgen import canvas as pdfgen_canvas
from reportlab.lib import colors

from src.accounting.invoice_rules import format_mad


# ─── Color Palettes per Template ─────────────────────────────────────────────

TEMPLATE_COLORS = {
    1: {  # Simple professional — blue/white
        "primary": HexColor("#1A3A6B"),
        "secondary": HexColor("#4A90D9"),
        "accent": HexColor("#E8F0FB"),
        "text": HexColor("#222222"),
        "light": HexColor("#F5F7FA"),
    },
    2: {  # Modern business — teal/charcoal
        "primary": HexColor("#0D7377"),
        "secondary": HexColor("#14A085"),
        "accent": HexColor("#E0F5F5"),
        "text": HexColor("#2C3E50"),
        "light": HexColor("#F0FAFA"),
    },
    3: {  # Traditional table — dark red/cream
        "primary": HexColor("#8B1A1A"),
        "secondary": HexColor("#C0392B"),
        "accent": HexColor("#FDF3F3"),
        "text": HexColor("#1A1A1A"),
        "light": HexColor("#FEF9F9"),
    },
    4: {  # Compact dense — dark grey/yellow accent
        "primary": HexColor("#2C2C2C"),
        "secondary": HexColor("#F39C12"),
        "accent": HexColor("#FEF9E7"),
        "text": HexColor("#1A1A1A"),
        "light": HexColor("#F8F8F8"),
    },
}

BANK_TEMPLATE_COLORS = {
    1: {  # Formal bank statement — navy
        "primary": HexColor("#0F2B5B"),
        "secondary": HexColor("#2E5A9C"),
        "accent": HexColor("#E8EEF8"),
        "positive": HexColor("#1A7A3A"),
        "negative": HexColor("#8B1A1A"),
    },
    2: {  # Modern bank statement — green
        "primary": HexColor("#1B5E20"),
        "secondary": HexColor("#388E3C"),
        "accent": HexColor("#E8F5E9"),
        "positive": HexColor("#0D47A1"),
        "negative": HexColor("#B71C1C"),
    },
}


def _fmt_date(d: str) -> str:
    """Convert ISO date to French format DD/MM/YYYY."""
    if not d:
        return ""
    try:
        dt = date.fromisoformat(d)
        return dt.strftime("%d/%m/%Y")
    except Exception:
        return d


def _fmt_mad(value_str: str) -> str:
    """Format a decimal string as French MAD amount."""
    try:
        return format_mad(Decimal(value_str))
    except Exception:
        return f"{value_str} MAD"


def _get_styles(template_id: int) -> dict:
    colors_ = TEMPLATE_COLORS.get(template_id, TEMPLATE_COLORS[1])
    primary = colors_["primary"]
    text = colors_["text"]
    return {
        "title": ParagraphStyle(
            "Title",
            fontName="Helvetica-Bold",
            fontSize=22,
            textColor=primary,
            spaceAfter=4,
            leading=26,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            fontName="Helvetica",
            fontSize=10,
            textColor=primary,
            spaceAfter=2,
        ),
        "header_label": ParagraphStyle(
            "HeaderLabel",
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=primary,
            spaceAfter=1,
        ),
        "header_value": ParagraphStyle(
            "HeaderValue",
            fontName="Helvetica",
            fontSize=9,
            textColor=text,
            spaceAfter=1,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="Helvetica",
            fontSize=9,
            textColor=text,
            spaceAfter=2,
            leading=12,
        ),
        "small": ParagraphStyle(
            "Small",
            fontName="Helvetica",
            fontSize=7.5,
            textColor=grey,
        ),
        "total_label": ParagraphStyle(
            "TotalLabel",
            fontName="Helvetica-Bold",
            fontSize=10,
            textColor=primary,
            alignment=TA_RIGHT,
        ),
        "total_value": ParagraphStyle(
            "TotalValue",
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=primary,
            alignment=TA_RIGHT,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=white,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            fontName="Helvetica",
            fontSize=8.5,
            textColor=text,
        ),
        "note": ParagraphStyle(
            "Note",
            fontName="Helvetica-Oblique",
            fontSize=8,
            textColor=grey,
        ),
        "footer": ParagraphStyle(
            "Footer",
            fontName="Helvetica",
            fontSize=7,
            textColor=grey,
            alignment=TA_CENTER,
        ),
    }


# ─── Template 1: Simple Professional ─────────────────────────────────────────

def _build_invoice_template1(invoice: Dict[str, Any], output_path: Path) -> None:
    """Simple professional invoice — logo top-left, invoice details top-right."""
    c = TEMPLATE_COLORS[1]
    styles = _get_styles(1)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.8*cm, leftMargin=1.8*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
        title=f"Facture {invoice['invoice_number']}",
        author=invoice["supplier_name"],
    )
    story = []
    W = A4[0] - 3.6*cm

    # ── Header: Supplier (left) + Invoice Info (right) ──
    supplier_block = [
        Paragraph(invoice["supplier_name"], styles["title"]),
        Paragraph(invoice["supplier_address"], styles["body"]),
        Paragraph(f"RC: {invoice['supplier_identifier']}", styles["small"]),
        Paragraph(f"IBAN: {invoice.get('supplier_iban','')}", styles["small"]),
    ]
    invoice_block = [
        Paragraph("FACTURE", ParagraphStyle("FTitle", fontName="Helvetica-Bold",
                                             fontSize=20, textColor=c["primary"],
                                             alignment=TA_RIGHT)),
        Paragraph(f"N° {invoice['invoice_number']}", ParagraphStyle("FNum", fontName="Helvetica-Bold",
                                                                      fontSize=11, textColor=c["secondary"],
                                                                      alignment=TA_RIGHT)),
        Paragraph(f"Date: {_fmt_date(invoice['invoice_date'])}", ParagraphStyle("FDate", fontName="Helvetica",
                                                                                  fontSize=9, textColor=c["text"],
                                                                                  alignment=TA_RIGHT)),
        Paragraph(f"Échéance: {_fmt_date(invoice['due_date'])}", ParagraphStyle("FDue", fontName="Helvetica",
                                                                                   fontSize=9, textColor=c["text"],
                                                                                   alignment=TA_RIGHT)),
    ]

    header_table = Table(
        [[supplier_block, invoice_block]],
        colWidths=[W * 0.58, W * 0.42],
    )
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=c["primary"]))
    story.append(Spacer(1, 0.3*cm))

    # ── Bill To ──
    story.append(Paragraph("FACTURÉ À :", styles["header_label"]))
    story.append(Paragraph(invoice.get("customer_name", ""), styles["body"]))
    story.append(Paragraph(invoice.get("customer_address", ""), styles["body"]))
    story.append(Spacer(1, 0.4*cm))

    # ── Line Items Table ──
    table_data = [[
        Paragraph("Description", styles["table_header"]),
        Paragraph("Qté", styles["table_header"]),
        Paragraph("P.U. HT", styles["table_header"]),
        Paragraph("Total HT", styles["table_header"]),
    ]]

    lines = invoice.get("lines", [])
    if not lines:
        lines = [{
            "description": invoice.get("description", ""),
            "quantity": invoice.get("quantity", "1"),
            "unit_price_ht": invoice.get("unit_price_ht", "0"),
            "line_total_ht": invoice.get("total_ht", "0"),
        }]

    for line in lines:
        table_data.append([
            Paragraph(line["description"], styles["table_cell"]),
            Paragraph(line["quantity"], styles["table_cell"]),
            Paragraph(_fmt_mad(line["unit_price_ht"]), styles["table_cell"]),
            Paragraph(_fmt_mad(line["line_total_ht"]), styles["table_cell"]),
        ])

    items_table = Table(
        table_data,
        colWidths=[W * 0.46, W * 0.1, W * 0.22, W * 0.22],
    )
    items_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c["primary"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, c["accent"]]),
        ("GRID", (0, 0), (-1, -1), 0.5, c["secondary"]),
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
    ]))
    story.append(items_table)
    story.append(Spacer(1, 0.4*cm))

    # ── Totals ──
    vat_pct = int(float(invoice["vat_rate"]) * 100)
    totals_data = [
        ["", "Total HT :", _fmt_mad(invoice["total_ht"])],
        ["", f"TVA ({vat_pct}%) :", _fmt_mad(invoice["vat_amount"])],
        ["", "TOTAL TTC :", _fmt_mad(invoice["total_ttc"])],
    ]
    totals_table = Table(totals_data, colWidths=[W * 0.5, W * 0.27, W * 0.23])
    totals_table.setStyle(TableStyle([
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
        ("FONTSIZE", (0, 2), (-1, 2), 11),
        ("BACKGROUND", (0, 2), (-1, 2), c["accent"]),
        ("LINEABOVE", (1, 2), (-1, 2), 1.5, c["primary"]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(totals_table)
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=c["secondary"]))
    story.append(Spacer(1, 0.3*cm))

    # ── Payment Info ──
    if invoice.get("payment_method_explicit"):
        pm = invoice["payment_method"]
        pm_labels = {
            "CASH": "Espèces",
            "CHEQUE": "Chèque",
            "BANK_TRANSFER": "Virement bancaire",
        }
        story.append(Paragraph(f"Mode de règlement : {pm_labels.get(pm, pm)}", styles["body"]))
        if invoice.get("payment_reference"):
            story.append(Paragraph(f"Référence : {invoice['payment_reference']}", styles["body"]))
        if invoice.get("supplier_iban"):
            story.append(Paragraph(f"IBAN fournisseur : {invoice['supplier_iban']}", styles["body"]))

    # ── Footer ──
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(
        f"{invoice['supplier_name']} — {invoice['supplier_address']} — RC: {invoice['supplier_identifier']}",
        styles["footer"]
    ))
    story.append(Paragraph(
        "Document généré synthétiquement — SmartCompta AI — UIR 2026",
        styles["footer"]
    ))

    doc.build(story)


# ─── Template 2: Modern Business ─────────────────────────────────────────────

def _build_invoice_template2(invoice: Dict[str, Any], output_path: Path) -> None:
    """Modern business invoice — colored header band, supplier centered."""
    c = TEMPLATE_COLORS[2]
    styles = _get_styles(2)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.5*cm, leftMargin=1.5*cm,
        topMargin=1.0*cm, bottomMargin=1.5*cm,
        title=f"Facture {invoice['invoice_number']}",
        author=invoice["supplier_name"],
    )
    story = []
    W = A4[0] - 3.0*cm

    # ── Colored header band ──
    header_data = [[
        Paragraph(invoice["supplier_name"],
                  ParagraphStyle("S2H", fontName="Helvetica-Bold", fontSize=16,
                                 textColor=white)),
        Paragraph("FACTURE",
                  ParagraphStyle("S2F", fontName="Helvetica-Bold", fontSize=24,
                                 textColor=white, alignment=TA_RIGHT)),
    ]]
    header_tbl = Table(header_data, colWidths=[W * 0.6, W * 0.4])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), c["primary"]),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (0, -1), 10),
        ("RIGHTPADDING", (1, 0), (1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Sub-header: addresses + invoice details ──
    addr_data = [[
        [
            Paragraph(invoice.get("customer_name", ""), styles["header_label"]),
            Paragraph(invoice.get("customer_address", ""), styles["body"]),
        ],
        [
            Paragraph(f"N° Facture : {invoice['invoice_number']}", styles["header_label"]),
            Paragraph(f"Date : {_fmt_date(invoice['invoice_date'])}", styles["body"]),
            Paragraph(f"Échéance : {_fmt_date(invoice['due_date'])}", styles["body"]),
            Paragraph(f"Monnaie : {invoice.get('currency','MAD')}", styles["body"]),
        ],
    ]]
    addr_tbl = Table(addr_data, colWidths=[W * 0.5, W * 0.5])
    addr_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), c["accent"]),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(addr_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Line Items ──
    table_data = [[
        Paragraph("Description", styles["table_header"]),
        Paragraph("Unité", styles["table_header"]),
        Paragraph("Quantité", styles["table_header"]),
        Paragraph("Prix Unitaire HT", styles["table_header"]),
        Paragraph("Montant HT", styles["table_header"]),
    ]]
    lines = invoice.get("lines", [])
    if not lines:
        lines = [{"description": invoice.get("description",""), "unit": "unité",
                  "quantity": invoice.get("quantity","1"),
                  "unit_price_ht": invoice.get("unit_price_ht","0"),
                  "line_total_ht": invoice.get("total_ht","0")}]
    for line in lines:
        table_data.append([
            Paragraph(line["description"], styles["table_cell"]),
            Paragraph(line.get("unit", "unité"), styles["table_cell"]),
            Paragraph(str(line["quantity"]), styles["table_cell"]),
            Paragraph(_fmt_mad(line["unit_price_ht"]), styles["table_cell"]),
            Paragraph(_fmt_mad(line["line_total_ht"]), styles["table_cell"]),
        ])

    items_table = Table(
        table_data,
        colWidths=[W * 0.34, W * 0.1, W * 0.12, W * 0.22, W * 0.22],
    )
    items_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c["secondary"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#CCCCCC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, c["accent"]]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(items_table)
    story.append(Spacer(1, 0.4*cm))

    # ── Totals ──
    vat_pct = int(float(invoice["vat_rate"]) * 100)
    tot_data = [
        [Paragraph("Sous-total HT", styles["body"]), Paragraph(_fmt_mad(invoice["total_ht"]),
                                                                 ParagraphStyle("R", fontName="Helvetica",
                                                                                fontSize=9, alignment=TA_RIGHT))],
        [Paragraph(f"TVA {vat_pct}%", styles["body"]), Paragraph(_fmt_mad(invoice["vat_amount"]),
                                                                   ParagraphStyle("R", fontName="Helvetica",
                                                                                  fontSize=9, alignment=TA_RIGHT))],
        [Paragraph("TOTAL À PAYER TTC", ParagraphStyle("TL", fontName="Helvetica-Bold",
                                                         fontSize=11, textColor=c["primary"])),
         Paragraph(_fmt_mad(invoice["total_ttc"]),
                   ParagraphStyle("TV", fontName="Helvetica-Bold", fontSize=12,
                                  textColor=c["primary"], alignment=TA_RIGHT))],
    ]
    tot_tbl = Table(tot_data, colWidths=[W * 0.6, W * 0.4])
    tot_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 2), (-1, 2), c["accent"]),
        ("LINEABOVE", (0, 2), (-1, 2), 2, c["primary"]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tot_tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Payment Method ──
    if invoice.get("payment_method_explicit"):
        pm = invoice["payment_method"]
        pm_labels = {"CASH": "Espèces", "CHEQUE": "Chèque", "BANK_TRANSFER": "Virement bancaire"}
        story.append(Paragraph(f"Mode de paiement : {pm_labels.get(pm, pm)}", styles["body"]))
        if invoice.get("payment_reference"):
            story.append(Paragraph(f"Référence paiement : {invoice['payment_reference']}", styles["body"]))

    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(invoice["supplier_address"] + f" | RC: {invoice['supplier_identifier']}", styles["footer"]))
    story.append(Paragraph("Document synthétique — SmartCompta AI — UIR 2026", styles["footer"]))

    doc.build(story)


# ─── Template 3: Traditional Table-Based ─────────────────────────────────────

def _build_invoice_template3(invoice: Dict[str, Any], output_path: Path) -> None:
    """Traditional table-based invoice — classic bordered layout."""
    c = TEMPLATE_COLORS[3]
    styles = _get_styles(3)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title=f"Facture {invoice['invoice_number']}",
    )
    story = []
    W = A4[0] - 4*cm

    # ── Title box ──
    story.append(Paragraph("FACTURE FOURNISSEUR", ParagraphStyle(
        "T3H", fontName="Helvetica-Bold", fontSize=18, textColor=c["primary"],
        alignment=TA_CENTER, spaceAfter=4
    )))
    story.append(HRFlowable(width="100%", thickness=3, color=c["primary"]))
    story.append(Spacer(1, 0.3*cm))

    # ── Info Table ──
    info_data = [
        [Paragraph("ÉMETTEUR", styles["header_label"]),
         Paragraph("DESTINATAIRE", styles["header_label"]),
         Paragraph("INFORMATIONS FACTURE", styles["header_label"])],
        [
            [Paragraph(invoice["supplier_name"], styles["body"]),
             Paragraph(invoice["supplier_address"], styles["small"]),
             Paragraph(f"RC: {invoice['supplier_identifier']}", styles["small"])],
            [Paragraph(invoice.get("customer_name",""), styles["body"]),
             Paragraph(invoice.get("customer_address",""), styles["small"])],
            [Paragraph(f"N° : {invoice['invoice_number']}", styles["body"]),
             Paragraph(f"Date : {_fmt_date(invoice['invoice_date'])}", styles["body"]),
             Paragraph(f"Échéance : {_fmt_date(invoice['due_date'])}", styles["body"])],
        ],
    ]
    info_tbl = Table(info_data, colWidths=[W/3, W/3, W/3])
    info_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c["primary"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("GRID", (0, 0), (-1, -1), 0.5, c["secondary"]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 1), (-1, 1), c["accent"]),
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Items ──
    hdr = [Paragraph(h, styles["table_header"]) for h in
           ["Désignation", "Qté", "P.U. HT", "Total HT"]]
    rows = [hdr]
    lines = invoice.get("lines", [])
    if not lines:
        lines = [{"description": invoice.get("description",""), "quantity": invoice.get("quantity","1"),
                  "unit_price_ht": invoice.get("unit_price_ht","0"), "line_total_ht": invoice.get("total_ht","0")}]
    for line in lines:
        rows.append([
            Paragraph(line["description"], styles["table_cell"]),
            Paragraph(str(line["quantity"]), styles["table_cell"]),
            Paragraph(_fmt_mad(line["unit_price_ht"]), styles["table_cell"]),
            Paragraph(_fmt_mad(line["line_total_ht"]), styles["table_cell"]),
        ])
    tbl = Table(rows, colWidths=[W * 0.46, W * 0.1, W * 0.22, W * 0.22])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c["secondary"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("BOX", (0, 0), (-1, -1), 1, c["primary"]),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, c["secondary"]),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, c["accent"]]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Totals ──
    vat_pct = int(float(invoice["vat_rate"]) * 100)
    tot_rows = [
        [Paragraph("Total HT", styles["body"]), Paragraph(_fmt_mad(invoice["total_ht"]),
                                                            ParagraphStyle("R3", fontName="Helvetica", fontSize=9, alignment=TA_RIGHT))],
        [Paragraph(f"TVA {vat_pct}%", styles["body"]), Paragraph(_fmt_mad(invoice["vat_amount"]),
                                                                   ParagraphStyle("R3", fontName="Helvetica", fontSize=9, alignment=TA_RIGHT))],
        [Paragraph("NET À PAYER TTC", ParagraphStyle("T3T", fontName="Helvetica-Bold", fontSize=11, textColor=c["primary"])),
         Paragraph(_fmt_mad(invoice["total_ttc"]),
                   ParagraphStyle("T3V", fontName="Helvetica-Bold", fontSize=12, textColor=c["primary"], alignment=TA_RIGHT))],
    ]
    tot_tbl = Table(tot_rows, colWidths=[W * 0.65, W * 0.35])
    tot_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 1, c["secondary"]),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, c["accent"]),
        ("BACKGROUND", (0, 2), (-1, 2), c["accent"]),
        ("LINEABOVE", (0, 2), (-1, 2), 2, c["primary"]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tot_tbl)

    if invoice.get("payment_method_explicit"):
        pm = invoice["payment_method"]
        pm_labels = {"CASH": "Espèces", "CHEQUE": "Chèque", "BANK_TRANSFER": "Virement bancaire"}
        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(f"Règlement : {pm_labels.get(pm, pm)}", styles["body"]))

    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=c["secondary"]))
    story.append(Paragraph(f"{invoice['supplier_name']} | {invoice['supplier_address']}", styles["footer"]))
    story.append(Paragraph("Document synthétique — SmartCompta AI — UIR 2026", styles["footer"]))

    doc.build(story)


# ─── Template 4: Compact Dense ───────────────────────────────────────────────

def _build_invoice_template4(invoice: Dict[str, Any], output_path: Path) -> None:
    """Compact invoice with dense information layout."""
    c = TEMPLATE_COLORS[4]
    styles = _get_styles(4)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.2*cm, leftMargin=1.2*cm,
        topMargin=1.2*cm, bottomMargin=1.2*cm,
        title=f"Facture {invoice['invoice_number']}",
    )
    story = []
    W = A4[0] - 2.4*cm

    # ── Compact header ──
    top_data = [[
        Paragraph(invoice["supplier_name"],
                  ParagraphStyle("T4S", fontName="Helvetica-Bold", fontSize=13, textColor=c["primary"])),
        Paragraph(f"<b>FACTURE N°</b> {invoice['invoice_number']}",
                  ParagraphStyle("T4F", fontName="Helvetica-Bold", fontSize=12,
                                 textColor=c["secondary"], alignment=TA_RIGHT)),
    ]]
    top_tbl = Table(top_data, colWidths=[W * 0.6, W * 0.4])
    top_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 2, c["secondary"]),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
    ]))
    story.append(top_tbl)
    story.append(Spacer(1, 0.2*cm))

    # ── Compact info row ──
    info_text = (f"Émetteur: {invoice['supplier_address']} | RC: {invoice['supplier_identifier']} | "
                 f"Date: {_fmt_date(invoice['invoice_date'])} | Échéance: {_fmt_date(invoice['due_date'])} | "
                 f"Client: {invoice.get('customer_name','')}")
    story.append(Paragraph(info_text, ParagraphStyle("T4I", fontName="Helvetica", fontSize=7.5,
                                                       textColor=grey, spaceAfter=4)))
    story.append(HRFlowable(width="100%", thickness=1, color=c["secondary"]))
    story.append(Spacer(1, 0.2*cm))

    # ── Compact items ──
    hdr = [Paragraph(h, ParagraphStyle("T4H", fontName="Helvetica-Bold", fontSize=8, textColor=white))
           for h in ["Article / Prestation", "Qté", "P.U. HT (MAD)", "Total HT (MAD)"]]
    rows = [hdr]
    lines = invoice.get("lines", [])
    if not lines:
        lines = [{"description": invoice.get("description",""), "quantity": invoice.get("quantity","1"),
                  "unit_price_ht": invoice.get("unit_price_ht","0"), "line_total_ht": invoice.get("total_ht","0")}]
    for line in lines:
        rows.append([
            Paragraph(line["description"], ParagraphStyle("T4C", fontName="Helvetica", fontSize=8)),
            Paragraph(str(line["quantity"]), ParagraphStyle("T4C", fontName="Helvetica", fontSize=8, alignment=TA_RIGHT)),
            Paragraph(_fmt_mad(line["unit_price_ht"]), ParagraphStyle("T4C", fontName="Helvetica", fontSize=8, alignment=TA_RIGHT)),
            Paragraph(_fmt_mad(line["line_total_ht"]), ParagraphStyle("T4C", fontName="Helvetica", fontSize=8, alignment=TA_RIGHT)),
        ])
    tbl = Table(rows, colWidths=[W * 0.46, W * 0.1, W * 0.22, W * 0.22])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c["primary"]),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.3, HexColor("#BBBBBB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, c["accent"]]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Totals compact ──
    vat_pct = int(float(invoice["vat_rate"]) * 100)
    tot_text = (
        f"HT : {_fmt_mad(invoice['total_ht'])}    "
        f"TVA {vat_pct}% : {_fmt_mad(invoice['vat_amount'])}    "
    )
    story.append(Paragraph(tot_text, ParagraphStyle("T4Tot", fontName="Helvetica", fontSize=9, alignment=TA_RIGHT)))
    story.append(Paragraph(
        f"TOTAL TTC : {_fmt_mad(invoice['total_ttc'])}",
        ParagraphStyle("T4TTC", fontName="Helvetica-Bold", fontSize=13,
                       textColor=c["secondary"], alignment=TA_RIGHT)
    ))

    if invoice.get("payment_method_explicit"):
        pm = invoice["payment_method"]
        pm_labels = {"CASH": "Espèces", "CHEQUE": "Chèque", "BANK_TRANSFER": "Virement bancaire"}
        story.append(Spacer(1, 0.15*cm))
        story.append(Paragraph(
            f"Paiement : {pm_labels.get(pm, pm)}" +
            (f" | Réf : {invoice['payment_reference']}" if invoice.get('payment_reference') else ""),
            ParagraphStyle("T4P", fontName="Helvetica", fontSize=8, textColor=c["text"])
        ))

    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(f"{invoice['supplier_name']} — RC: {invoice['supplier_identifier']}", styles["footer"]))
    story.append(Paragraph("Synthétique — SmartCompta AI — UIR 2026", styles["footer"]))

    doc.build(story)


# ─── Dispatch Invoice Template ────────────────────────────────────────────────

INVOICE_BUILDERS = {
    1: _build_invoice_template1,
    2: _build_invoice_template2,
    3: _build_invoice_template3,
    4: _build_invoice_template4,
}


def generate_invoice_pdf(invoice: Dict[str, Any], output_path: Path) -> Path:
    """Generate PDF for a given invoice using its template_id."""
    template_id = invoice.get("template_id", 1)
    builder = INVOICE_BUILDERS.get(template_id, _build_invoice_template1)
    builder(invoice, output_path)
    return output_path


# ─── Bank Statement PDF ───────────────────────────────────────────────────────

def generate_bank_statement_pdf(statement: Dict[str, Any], output_path: Path) -> Path:
    """Generate a PDF bank statement."""
    template_id = statement.get("template_id", 1)
    c = BANK_TEMPLATE_COLORS.get(template_id, BANK_TEMPLATE_COLORS[1])

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.5*cm, leftMargin=1.5*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
        title=f"Relevé {statement['statement_number']}",
    )
    story = []
    W = A4[0] - 3.0*cm

    primary = c["primary"]
    secondary = c["secondary"]
    accent = c["accent"]
    pos_color = c["positive"]
    neg_color = c["negative"]

    styles = {
        "title": ParagraphStyle("BT", fontName="Helvetica-Bold", fontSize=18, textColor=primary),
        "sub": ParagraphStyle("BS", fontName="Helvetica", fontSize=9, textColor=grey),
        "label": ParagraphStyle("BL", fontName="Helvetica-Bold", fontSize=9, textColor=primary),
        "body": ParagraphStyle("BB", fontName="Helvetica", fontSize=9, textColor=black),
        "footer": ParagraphStyle("BF", fontName="Helvetica", fontSize=7, textColor=grey, alignment=TA_CENTER),
        "th": ParagraphStyle("BTH", fontName="Helvetica-Bold", fontSize=8, textColor=white),
        "td": ParagraphStyle("BTD", fontName="Helvetica", fontSize=8, textColor=black),
        "td_neg": ParagraphStyle("BTDN", fontName="Helvetica-Bold", fontSize=8, textColor=neg_color),
        "td_pos": ParagraphStyle("BTDP", fontName="Helvetica-Bold", fontSize=8, textColor=pos_color),
    }

    # ── Header ──
    story.append(Paragraph(statement["bank_name"], styles["title"]))
    story.append(Paragraph("RELEVÉ DE COMPTE", ParagraphStyle("BRT", fontName="Helvetica-Bold",
                                                                fontSize=14, textColor=secondary, spaceAfter=4)))
    story.append(HRFlowable(width="100%", thickness=2, color=primary))
    story.append(Spacer(1, 0.3*cm))

    # ── Account Info ──
    info_data = [
        [Paragraph("Titulaire :", styles["label"]),
         Paragraph(statement["account_holder"], styles["body"]),
         Paragraph("N° Relevé :", styles["label"]),
         Paragraph(statement["statement_number"], styles["body"])],
        [Paragraph("Compte :", styles["label"]),
         Paragraph(statement["account_id"], styles["body"]),
         Paragraph("Période :", styles["label"]),
         Paragraph(f"{_fmt_date(statement['period_start'])} au {_fmt_date(statement['period_end'])}", styles["body"])],
        [Paragraph("SWIFT :", styles["label"]),
         Paragraph(statement.get("swift",""), styles["body"]),
         Paragraph("Devise :", styles["label"]),
         Paragraph(statement.get("currency","MAD"), styles["body"])],
    ]
    info_tbl = Table(info_data, colWidths=[W*0.15, W*0.35, W*0.15, W*0.35])
    info_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), accent),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(info_tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Opening Balance ──
    bal_data = [
        [Paragraph("SOLDE D'OUVERTURE", styles["label"]),
         Paragraph(_fmt_mad(statement["opening_balance"]),
                   ParagraphStyle("OBV", fontName="Helvetica-Bold", fontSize=11,
                                  textColor=pos_color, alignment=TA_RIGHT))],
    ]
    bal_tbl = Table(bal_data, colWidths=[W * 0.6, W * 0.4])
    bal_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), accent),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (0, -1), 8),
        ("LINEBELOW", (0, 0), (-1, 0), 1, primary),
    ]))
    story.append(bal_tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Transactions ──
    tx_hdr = [Paragraph(h, styles["th"]) for h in
              ["Date", "Date Valeur", "Libellé", "Débit (MAD)", "Crédit (MAD)", "Solde (MAD)"]]
    tx_rows = [tx_hdr]
    for txn in statement.get("transactions", []):
        debit_val = Decimal(txn["debit"])
        credit_val = Decimal(txn["credit"])
        balance_val = Decimal(txn["balance_after_transaction"])
        debit_str = _fmt_mad(txn["debit"]) if debit_val > 0 else ""
        credit_str = _fmt_mad(txn["credit"]) if credit_val > 0 else ""
        bal_style = styles["td_pos"] if balance_val >= 0 else styles["td_neg"]

        tx_rows.append([
            Paragraph(_fmt_date(txn["transaction_date"]), styles["td"]),
            Paragraph(_fmt_date(txn["value_date"]), styles["td"]),
            Paragraph(txn["description"][:55], styles["td"]),
            Paragraph(debit_str, ParagraphStyle("TDN", fontName="Helvetica", fontSize=8,
                                                 textColor=neg_color, alignment=TA_RIGHT)) if debit_val > 0 else Paragraph("", styles["td"]),
            Paragraph(credit_str, ParagraphStyle("TDP", fontName="Helvetica", fontSize=8,
                                                  textColor=pos_color, alignment=TA_RIGHT)) if credit_val > 0 else Paragraph("", styles["td"]),
            Paragraph(_fmt_mad(txn["balance_after_transaction"]), bal_style),
        ])

    tx_tbl = Table(
        tx_rows,
        colWidths=[W*0.1, W*0.1, W*0.38, W*0.14, W*0.14, W*0.14],
    )
    row_colors = [white, HexColor("#F5F5F5")]
    tx_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), row_colors),
        ("GRID", (0, 0), (-1, -1), 0.3, HexColor("#CCCCCC")),
        ("ALIGN", (3, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story.append(tx_tbl)
    story.append(Spacer(1, 0.3*cm))

    # ── Closing Balance ──
    clos_data = [
        [Paragraph("SOLDE DE CLÔTURE", styles["label"]),
         Paragraph(_fmt_mad(statement["closing_balance"]),
                   ParagraphStyle("CBV", fontName="Helvetica-Bold", fontSize=12,
                                  textColor=pos_color, alignment=TA_RIGHT))],
    ]
    clos_tbl = Table(clos_data, colWidths=[W * 0.6, W * 0.4])
    clos_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), accent),
        ("LINEABOVE", (0, 0), (-1, 0), 2, primary),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (0, -1), 8),
    ]))
    story.append(clos_tbl)
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=secondary))
    story.append(Paragraph(
        f"{statement['bank_name']} | Compte: {statement['account_id']} | SWIFT: {statement.get('swift','')}",
        styles["footer"]
    ))
    story.append(Paragraph("Relevé synthétique — SmartCompta AI — UIR 2026", styles["footer"]))

    doc.build(story)
    return output_path


# ─── Non-Accounting Document PDFs ────────────────────────────────────────────

def generate_other_document_pdf(doc_data: Dict[str, Any], output_path: Path) -> Path:
    """Generate PDF for a non-accounting document (quotation or delivery note)."""
    doc_type = doc_data.get("document_type_raw", "AUTRE")
    c = TEMPLATE_COLORS[2]

    doc_title_map = {
        "DEVIS": "DEVIS FOURNISSEUR",
        "BON_DE_LIVRAISON": "BON DE LIVRAISON",
    }
    doc_title = doc_title_map.get(doc_type, "DOCUMENT COMMERCIAL")

    simple_doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title=doc_title,
    )
    story = []
    W = A4[0] - 4*cm
    styles = _get_styles(2)

    story.append(Paragraph(doc_title, ParagraphStyle("OT", fontName="Helvetica-Bold",
                                                       fontSize=20, textColor=c["primary"],
                                                       alignment=TA_CENTER)))
    story.append(HRFlowable(width="100%", thickness=2, color=c["primary"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(doc_data["supplier_name"], styles["header_label"]))
    story.append(Paragraph(doc_data["supplier_address"], styles["body"]))
    story.append(Spacer(1, 0.2*cm))

    if doc_type == "DEVIS":
        story.append(Paragraph(f"Devis N° : {doc_data.get('quotation_number','')}", styles["body"]))
        story.append(Paragraph(f"Date : {_fmt_date(doc_data.get('quotation_date',''))}", styles["body"]))
        story.append(Paragraph(f"Valable jusqu'au : {_fmt_date(doc_data.get('valid_until',''))}", styles["body"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph(f"Désignation : {doc_data.get('description','')}", styles["body"]))
        story.append(Paragraph(f"Quantité : {doc_data.get('quantity','')}", styles["body"]))
        story.append(Paragraph(f"Prix estimé HT : {_fmt_mad(doc_data.get('total_ht','0'))}", styles["body"]))
        story.append(Paragraph(f"TVA : {_fmt_mad(doc_data.get('vat_amount','0'))}", styles["body"]))
        story.append(Paragraph(f"Total estimé TTC : {_fmt_mad(doc_data.get('total_ttc','0'))}", styles["body"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Ce document est un DEVIS et ne constitue pas une facture.", styles["note"]))
    else:
        story.append(Paragraph(f"BL N° : {doc_data.get('delivery_number','')}", styles["body"]))
        story.append(Paragraph(f"Date livraison : {_fmt_date(doc_data.get('delivery_date',''))}", styles["body"]))
        story.append(Paragraph(f"Bon de commande : {doc_data.get('purchase_order_reference','')}", styles["body"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph(f"Articles livrés : {doc_data.get('description','')}", styles["body"]))
        story.append(Paragraph(f"Quantité : {doc_data.get('quantity','')}", styles["body"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Ce document est un BON DE LIVRAISON et non une facture.", styles["note"]))
        story.append(Paragraph("Aucun montant à régler sur ce document.", styles["note"]))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph("Document synthétique — SmartCompta AI — UIR 2026",
                            ParagraphStyle("OF", fontName="Helvetica", fontSize=7, textColor=grey, alignment=TA_CENTER)))
    simple_doc.build(story)
    return output_path
