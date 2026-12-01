"""
SmartCompta AI — Invoice Generator
Generates synthetic French-language supplier invoices with Moroccan MAD currency.
All arithmetic uses Decimal for precision.
"""

import random
from decimal import Decimal
from datetime import date, timedelta
from typing import Dict, List, Any, Optional

from src.utils.config import (
    CURRENCY, VAT_RATES,
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
    BANK_MONTHS,
)
from src.utils.ids import make_invoice_id, short_hash
from src.utils.random_seed import get_rng, get_faker
from src.accounting.invoice_rules import (
    round2, compute_total_ht, compute_vat_amount,
    compute_total_ttc, introduce_vat_error, introduce_ttc_error,
)


# ─── Synthetic Supplier Pool ─────────────────────────────────────────────────

SUPPLIERS = [
    {
        "code": "TECHMA",
        "name": "TECHMA SOLUTIONS SARL",
        "address": "12 Rue des Innovations, Casablanca 20000, Maroc",
        "identifier": "RC-125433-CASABLANCA",
        "iban": "MA40 0001 0001 0000 1111 2222 300",
    },
    {
        "code": "IMPRES",
        "name": "IMPRES GRAPHIQUE SA",
        "address": "45 Boulevard Hassan II, Rabat 10000, Maroc",
        "identifier": "RC-098712-RABAT",
        "iban": "MA40 0002 0002 0000 2222 3333 400",
    },
    {
        "code": "LOGIS",
        "name": "LOGIS TRANSPORT & LIVRAISON",
        "address": "7 Zone Industrielle Ain Sebaâ, Casablanca 20250, Maroc",
        "identifier": "RC-204561-CASABLANCA",
        "iban": "MA40 0003 0003 0000 3333 4444 500",
    },
    {
        "code": "NETPRO",
        "name": "NETPRO SERVICES INFORMATIQUES",
        "address": "23 Avenue Mohammed V, Marrakech 40000, Maroc",
        "identifier": "RC-187234-MARRAKECH",
        "iban": "MA40 0004 0004 0000 4444 5555 600",
    },
    {
        "code": "PROFORM",
        "name": "PROFORMA BUREAUTIQUE SARL",
        "address": "88 Rue Zerktouni, Fès 30000, Maroc",
        "identifier": "RC-156789-FES",
        "iban": "MA40 0005 0005 0000 5555 6666 700",
    },
    {
        "code": "ELECMAR",
        "name": "ELECMAR ÉQUIPEMENTS ÉLECTRIQUES",
        "address": "15 Rue de l'Industrie, Tanger 90000, Maroc",
        "identifier": "RC-234098-TANGER",
        "iban": "MA40 0006 0006 0000 6666 7777 800",
    },
    {
        "code": "CONSULT",
        "name": "CONSULT STRATÉGIE & DÉVELOPPEMENT",
        "address": "56 Avenue des FAR, Agadir 80000, Maroc",
        "identifier": "RC-312456-AGADIR",
        "iban": "MA40 0007 0007 0000 7777 8888 900",
    },
    {
        "code": "MEDIAG",
        "name": "MEDIAGROUP COMMUNICATION",
        "address": "34 Rue Ibn Tachfine, Casablanca 20100, Maroc",
        "identifier": "RC-141256-CASABLANCA",
        "iban": "MA40 0008 0008 0000 8888 9999 000",
    },
    {
        "code": "FOURN9",
        "name": "ATLAS FOURNITURES INDUSTRIELLES",
        "address": "2 Zone Franche Oued Zem, Beni Mellal 23000, Maroc",
        "identifier": "RC-098432-BENI-MELLAL",
        "iban": "MA40 0009 0009 0000 9999 0000 100",
    },
    {
        "code": "VERDE",
        "name": "VERDE NETTOYAGE & FACILITY",
        "address": "11 Quartier Industriel Maarif, Casablanca 20300, Maroc",
        "identifier": "RC-178945-CASABLANCA",
        "iban": "MA40 0010 0010 0000 1010 1111 200",
    },
]

# ─── Service/Product Descriptions ─────────────────────────────────────────────

INVOICE_LINES = [
    {"desc": "Maintenance informatique mensuelle", "unit": "mois", "price_range": (1500, 5000)},
    {"desc": "Fournitures de bureau", "unit": "lot", "price_range": (200, 800)},
    {"desc": "Transport et livraison", "unit": "colis", "price_range": (150, 600)},
    {"desc": "Prestation de conseil", "unit": "jour", "price_range": (2000, 8000)},
    {"desc": "Impression documents", "unit": "lot", "price_range": (500, 2500)},
    {"desc": "Nettoyage locaux", "unit": "mois", "price_range": (1200, 3500)},
    {"desc": "Abonnement logiciel", "unit": "mois", "price_range": (800, 4000)},
    {"desc": "Équipements électriques", "unit": "unité", "price_range": (1000, 6000)},
    {"desc": "Formation professionnelle", "unit": "session", "price_range": (3000, 12000)},
    {"desc": "Services de communication", "unit": "mois", "price_range": (2500, 7000)},
    {"desc": "Pièces détachées machine", "unit": "unité", "price_range": (500, 3000)},
    {"desc": "Audit et expertise comptable", "unit": "dossier", "price_range": (5000, 20000)},
]

CUSTOMER_INFO = {
    "name": "SOCIÉTÉ ALMADAR COMMERCE",
    "identifier": "RC-999001-CASABLANCA",
    "address": "78 Boulevard Anfa, Casablanca 20050, Maroc",
}


# ─── Invoice Number Registry ──────────────────────────────────────────────────

class InvoiceNumberRegistry:
    """Tracks generated invoice numbers per supplier to ensure uniqueness."""

    def __init__(self):
        self._registry: Dict[str, set] = {}

    def clear(self):
        self._registry.clear()

    def generate(self, supplier_code: str, year: int, month: int, rng: random.Random) -> str:
        key = supplier_code
        if key not in self._registry:
            self._registry[key] = set()

        while True:
            seq = rng.randint(1000, 9999)
            number = f"{supplier_code[:3].upper()}-{year}{month:02d}-{seq}"
            if number not in self._registry[key]:
                self._registry[key].add(number)
                return number


_registry = InvoiceNumberRegistry()


# ─── Helper Functions ─────────────────────────────────────────────────────────

def _random_date_in_month(year: int, month: int, rng: random.Random) -> date:
    """Return a random business date within the given month."""
    if month == 12:
        end_month = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end_month = date(year, month + 1, 1) - timedelta(days=1)
    start_month = date(year, month, 1)
    day_range = (end_month - start_month).days
    return start_month + timedelta(days=rng.randint(0, day_range))


def _format_date_fr(d: date) -> str:
    """Format date as DD/MM/YYYY (French style)."""
    return d.strftime("%d/%m/%Y")


def _payment_terms_days(rng: random.Random) -> int:
    """Return a realistic payment term in days."""
    return rng.choice([15, 30, 45, 60])


def _build_invoice_line(line_def: dict, quantity: int, rng: random.Random) -> Dict[str, Any]:
    lo, hi = line_def["price_range"]
    unit_price = round2(Decimal(str(rng.randint(lo * 100, hi * 100) / 100)))
    return {
        "description": line_def["desc"],
        "unit": line_def["unit"],
        "quantity": Decimal(str(quantity)),
        "unit_price_ht": unit_price,
        "line_total_ht": round2(Decimal(str(quantity)) * unit_price),
    }


# ─── Main Invoice Factory ─────────────────────────────────────────────────────

def generate_valid_invoice(
    supplier: dict,
    year: int,
    month: int,
    payment_method: str,
    payment_method_explicit: bool,
    scenario_tag: str,
    template_id: int,
    rng: random.Random,
    extra_fields: Optional[Dict] = None,
    id_prefix: str = "EVAL",
) -> Dict[str, Any]:
    """
    Generate one valid invoice with correct arithmetic.
    """
    # Dates
    inv_date = _random_date_in_month(year, month, rng)
    due_date = inv_date + timedelta(days=_payment_terms_days(rng))

    # Invoice number
    invoice_number = _registry.generate(supplier["code"], year, month, rng)

    # Lines (1–3 lines)
    n_lines = rng.randint(1, 3)
    line_defs = rng.sample(INVOICE_LINES, k=n_lines)
    lines = []
    for ld in line_defs:
        qty = rng.randint(1, 10)
        lines.append(_build_invoice_line(ld, qty, rng))

    # Totals
    line_tuples = [(l["quantity"], l["unit_price_ht"]) for l in lines]
    total_ht = compute_total_ht(line_tuples)
    vat_rate_float = rng.choice(VAT_RATES)
    vat_rate = Decimal(str(vat_rate_float))
    vat_amount = compute_vat_amount(total_ht, vat_rate)
    total_ttc = compute_total_ttc(total_ht, vat_amount)

    doc_id = make_invoice_id(supplier["code"], invoice_number, prefix=id_prefix)

    # Payment reference (only when method is known)
    payment_reference = None
    payment_date = None
    if payment_method == PAYMENT_METHOD_TRANSFER and payment_method_explicit:
        payment_reference = f"VIR-{short_hash(invoice_number)}"
    elif payment_method == PAYMENT_METHOD_CHEQUE and payment_method_explicit:
        payment_reference = f"CHQ-{rng.randint(100000, 999999)}"

    invoice = {
        "document_id": doc_id,
        "supplier_name": supplier["name"],
        "supplier_address": supplier["address"],
        "supplier_identifier": supplier["identifier"],
        "supplier_iban": supplier.get("iban", ""),
        "invoice_number": invoice_number,
        "invoice_date": inv_date.isoformat(),
        "due_date": due_date.isoformat(),
        "currency": CURRENCY,
        "lines": [
            {
                "description": l["description"],
                "unit": l["unit"],
                "quantity": str(l["quantity"]),
                "unit_price_ht": str(l["unit_price_ht"]),
                "line_total_ht": str(l["line_total_ht"]),
            }
            for l in lines
        ],
        "description": lines[0]["description"] if n_lines == 1 else
                       f"{lines[0]['description']} et autres",
        "quantity": str(sum(l["quantity"] for l in lines)),
        "unit_price_ht": str(lines[0]["unit_price_ht"]),
        "total_ht": str(total_ht),
        "vat_rate": str(vat_rate),
        "vat_amount": str(vat_amount),
        "total_ttc": str(total_ttc),
        "payment_method": payment_method,
        "payment_method_explicit": payment_method_explicit,
        "payment_reference": payment_reference,
        "payment_date": payment_date,
        "customer_name": CUSTOMER_INFO["name"],
        "customer_identifier": CUSTOMER_INFO["identifier"],
        "customer_address": CUSTOMER_INFO["address"],
        "template_id": template_id,
        "scenario_tag": scenario_tag,
        "is_valid": True,
        "validity_reason": "OK",
    }

    if extra_fields:
        invoice.update(extra_fields)

    return invoice


def generate_inconsistent_invoice(
    supplier: dict,
    year: int,
    month: int,
    error_type: str,
    index: int,
    template_id: int,
    rng: random.Random,
    id_prefix: str = "EVAL",
) -> Dict[str, Any]:
    """
    Generate an invoice with deliberate arithmetic errors.
    error_type: 'VAT_ERROR' or 'TTC_ERROR'
    """
    from src.utils.ids import make_inconsistent_id

    inv_date = _random_date_in_month(year, month, rng)
    due_date = inv_date + timedelta(days=_payment_terms_days(rng))
    invoice_number = _registry.generate(supplier["code"], year, month, rng)

    # Build one line
    ld = rng.choice(INVOICE_LINES)
    qty = rng.randint(1, 5)
    line = _build_invoice_line(ld, qty, rng)
    total_ht = line["line_total_ht"]
    vat_rate = Decimal(str(rng.choice(VAT_RATES)))
    correct_vat = compute_vat_amount(total_ht, vat_rate)
    correct_ttc = compute_total_ttc(total_ht, correct_vat)

    doc_id = make_inconsistent_id(index + 1, prefix=id_prefix)

    if error_type == "VAT_ERROR":
        # Wrong VAT amount, TTC derived from wrong VAT
        delta = Decimal(str(round(rng.uniform(50, 200), 2)))
        wrong_vat = round2(correct_vat + delta)
        wrong_ttc = compute_total_ttc(total_ht, wrong_vat)
        stated_vat = wrong_vat
        stated_ttc = wrong_ttc
        expected_error = (
            f"VAT inconsistency: expected {correct_vat} MAD "
            f"(rate={float(vat_rate)*100:.0f}%, HT={total_ht} MAD), "
            f"stated {stated_vat} MAD (delta={delta} MAD)."
        )
    else:  # TTC_ERROR
        # Correct VAT but wrong TTC
        delta = Decimal(str(round(rng.uniform(100, 500), 2)))
        stated_vat = correct_vat
        stated_ttc = round2(correct_ttc + delta)
        expected_error = (
            f"TTC inconsistency: expected {correct_ttc} MAD "
            f"(HT={total_ht} + VAT={correct_vat}), "
            f"stated {stated_ttc} MAD (delta={delta} MAD)."
        )

    return {
        "document_id": doc_id,
        "supplier_name": supplier["name"],
        "supplier_address": supplier["address"],
        "supplier_identifier": supplier["identifier"],
        "invoice_number": invoice_number,
        "invoice_date": inv_date.isoformat(),
        "due_date": due_date.isoformat(),
        "currency": CURRENCY,
        "description": line["description"],
        "quantity": str(line["quantity"]),
        "unit_price_ht": str(line["unit_price_ht"]),
        "total_ht": str(total_ht),
        "vat_rate": str(vat_rate),
        "vat_amount": str(stated_vat),
        "total_ttc": str(stated_ttc),
        "correct_vat_amount": str(correct_vat),
        "correct_total_ttc": str(correct_ttc),
        "payment_method": PAYMENT_METHOD_UNKNOWN,
        "payment_method_explicit": False,
        "payment_reference": None,
        "payment_date": None,
        "customer_name": CUSTOMER_INFO["name"],
        "template_id": template_id,
        "scenario_tag": "INVALID_INCONSISTENT",
        "is_valid": False,
        "validity_reason": f"ARITHMETIC_ERROR:{error_type}",
        "expected_validation_error": expected_error,
        "error_type": error_type,
    }


def generate_unreadable_invoice_metadata(
    supplier: dict,
    year: int,
    month: int,
    index: int,
    rng: random.Random,
    id_prefix: str = "EVAL",
) -> Dict[str, Any]:
    """
    Generate metadata for an invoice that will be rendered unreadable.
    The source data is preserved in ground truth but hidden from the pipeline.
    """
    from src.utils.ids import make_unreadable_id

    inv_date = _random_date_in_month(year, month, rng)
    due_date = inv_date + timedelta(days=_payment_terms_days(rng))
    invoice_number = _registry.generate(supplier["code"], year, month, rng)

    ld = rng.choice(INVOICE_LINES)
    qty = rng.randint(1, 3)
    line = _build_invoice_line(ld, qty, rng)
    total_ht = line["line_total_ht"]
    vat_rate = Decimal(str(rng.choice(VAT_RATES)))
    vat_amount = compute_vat_amount(total_ht, vat_rate)
    total_ttc = compute_total_ttc(total_ht, vat_amount)

    doc_id = make_unreadable_id(index + 1, prefix=id_prefix)

    return {
        "document_id": doc_id,
        "supplier_name": supplier["name"],
        "supplier_address": supplier["address"],
        "supplier_identifier": supplier["identifier"],
        "invoice_number": invoice_number,
        "invoice_date": inv_date.isoformat(),
        "due_date": due_date.isoformat(),
        "currency": CURRENCY,
        "description": line["description"],
        "quantity": str(line["quantity"]),
        "unit_price_ht": str(line["unit_price_ht"]),
        "total_ht": str(total_ht),
        "vat_rate": str(vat_rate),
        "vat_amount": str(vat_amount),
        "total_ttc": str(total_ttc),
        "payment_method": PAYMENT_METHOD_UNKNOWN,
        "payment_method_explicit": False,
        "payment_reference": None,
        "payment_date": None,
        "customer_name": CUSTOMER_INFO["name"],
        "template_id": 1,
        "scenario_tag": "INVALID_UNREADABLE",
        "is_valid": False,
        "validity_reason": "UNREADABLE",
        "expected_validation_error": "Document illisible: dégradation visuelle sévère. Escalade vers révision manuelle.",
        "hidden_from_pipeline": True,
    }


def build_all_evaluation_invoices(seed: int, id_prefix: str = "EVAL") -> Dict[str, Any]:
    """
    Build all 24 evaluation/dev invoice/document records (data only, no PDFs yet).
    Returns dict with 'valid', 'inconsistent', 'unreadable' lists.
    """
    _registry.clear()
    rng = random.Random(seed)

    # 18 valid invoices across 10 suppliers, 4 months, 8 reconciliation scenarios
    # Scenario distribution:
    #  EXACT_MATCH          → 4 invoices
    #  PARTIAL_MATCH        → 2 invoices
    #  NO_PAYMENT           → 2 invoices
    #  AMBIGUOUS            → 2 invoices
    #  GROUPED_PAYMENT      → 2 invoices
    #  CASH_PAYMENT         → 2 invoices
    #  METHOD_NO_TRANSACTION→ 2 invoices
    #  DECOY_ONLY           → 2 invoices

    scenarios = [
        # (scenario_tag, payment_method, payment_method_explicit, supplier_idx, month_idx, template_id)
        ("EXACT_MATCH", PAYMENT_METHOD_TRANSFER, True, 0, 0, 1),
        ("EXACT_MATCH", PAYMENT_METHOD_TRANSFER, True, 1, 1, 2),
        ("EXACT_MATCH", PAYMENT_METHOD_TRANSFER, True, 2, 2, 3),
        ("EXACT_MATCH", PAYMENT_METHOD_UNKNOWN, False, 3, 3, 4),
        ("PARTIAL_MATCH", PAYMENT_METHOD_TRANSFER, True, 4, 0, 1),
        ("PARTIAL_MATCH", PAYMENT_METHOD_UNKNOWN, False, 5, 1, 2),
        ("NO_PAYMENT", PAYMENT_METHOD_UNKNOWN, False, 6, 2, 3),
        ("NO_PAYMENT", PAYMENT_METHOD_CHEQUE, True, 7, 3, 4),
        ("AMBIGUOUS", PAYMENT_METHOD_UNKNOWN, False, 8, 0, 1),
        ("AMBIGUOUS", PAYMENT_METHOD_UNKNOWN, False, 9, 1, 2),
        ("GROUPED_PAYMENT", PAYMENT_METHOD_TRANSFER, True, 0, 2, 3),
        ("GROUPED_PAYMENT", PAYMENT_METHOD_TRANSFER, True, 1, 3, 4),
        ("CASH_PAYMENT", PAYMENT_METHOD_CASH, True, 2, 0, 1),
        ("CASH_PAYMENT", PAYMENT_METHOD_CASH, True, 3, 1, 2),
        ("METHOD_NO_TRANSACTION", PAYMENT_METHOD_TRANSFER, True, 4, 2, 3),
        ("METHOD_NO_TRANSACTION", PAYMENT_METHOD_CHEQUE, True, 5, 3, 4),
        ("DECOY_ONLY", PAYMENT_METHOD_UNKNOWN, False, 6, 0, 1),
        ("DECOY_ONLY", PAYMENT_METHOD_UNKNOWN, False, 7, 1, 2),
    ]

    valid_invoices = []
    for i, (scenario, pm, pm_explicit, sup_idx, month_idx, tmpl) in enumerate(scenarios):
        supplier = SUPPLIERS[sup_idx]
        m = BANK_MONTHS[month_idx]
        inv = generate_valid_invoice(
            supplier=supplier,
            year=m["year"],
            month=m["month"],
            payment_method=pm,
            payment_method_explicit=pm_explicit,
            scenario_tag=scenario,
            template_id=tmpl,
            rng=rng,
            id_prefix=id_prefix,
        )
        valid_invoices.append(inv)

    # 2 inconsistent invoices
    inconsistent_invoices = []
    for i, error_type in enumerate(["VAT_ERROR", "TTC_ERROR"]):
        sup = SUPPLIERS[(i + 2) % len(SUPPLIERS)]
        m = BANK_MONTHS[i % 4]
        inv = generate_inconsistent_invoice(
            supplier=sup,
            year=m["year"],
            month=m["month"],
            error_type=error_type,
            index=i,
            template_id=(i % 4) + 1,
            rng=rng,
            id_prefix=id_prefix,
        )
        inconsistent_invoices.append(inv)

    # 2 unreadable invoices
    unreadable_invoices = []
    for i in range(2):
        sup = SUPPLIERS[(i + 4) % len(SUPPLIERS)]
        m = BANK_MONTHS[(i + 2) % 4]
        inv = generate_unreadable_invoice_metadata(
            supplier=sup,
            year=m["year"],
            month=m["month"],
            index=i,
            rng=rng,
            id_prefix=id_prefix,
        )
        unreadable_invoices.append(inv)

    return {
        "valid": valid_invoices,
        "inconsistent": inconsistent_invoices,
        "unreadable": unreadable_invoices,
    }
