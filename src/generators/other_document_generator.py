"""
SmartCompta AI — Other Document Generator
Generates non-accounting documents: supplier quotations, delivery notes.
These are labelled as invalid/non-accounting in the evaluation set.
"""

import random
from decimal import Decimal
from datetime import date, timedelta
from typing import Dict, Any

from src.utils.config import CURRENCY
from src.utils.ids import make_other_doc_id
from src.accounting.invoice_rules import round2, compute_total_ht, compute_vat_amount, compute_total_ttc
from src.generators.invoice_generator import SUPPLIERS, INVOICE_LINES, CUSTOMER_INFO, _random_date_in_month


def generate_quotation(index: int, rng: random.Random, id_prefix: str = "EVAL") -> Dict[str, Any]:
    """Generate a supplier quotation (devis) — not an invoice."""
    supplier = SUPPLIERS[index % len(SUPPLIERS)]
    year, month = 2026, rng.choice([1, 2, 3, 4])
    doc_date = _random_date_in_month(year, month, rng)
    valid_until = doc_date + timedelta(days=30)
    quote_num = f"DEV-{supplier['code'][:3]}-{year}{month:02d}-{rng.randint(100, 999)}"

    ld = rng.choice(INVOICE_LINES)
    qty = rng.randint(1, 5)
    unit_price = round2(Decimal(str(rng.randint(500, 10000))))
    total_ht = round2(Decimal(str(qty)) * unit_price)
    vat_rate = Decimal("0.20")
    vat_amount = round2(total_ht * vat_rate)
    total_ttc = round2(total_ht + vat_amount)

    doc_id = make_other_doc_id("DEVIS", index + 1, prefix=id_prefix)

    return {
        "document_id": doc_id,
        "document_type_raw": "DEVIS",
        "expected_class": "OTHER",
        "supplier_name": supplier["name"],
        "supplier_address": supplier["address"],
        "supplier_identifier": supplier["identifier"],
        "quotation_number": quote_num,
        "quotation_date": doc_date.isoformat(),
        "valid_until": valid_until.isoformat(),
        "currency": CURRENCY,
        "description": ld["desc"],
        "quantity": str(qty),
        "unit_price_ht": str(unit_price),
        "total_ht": str(total_ht),
        "vat_rate": str(vat_rate),
        "vat_amount": str(vat_amount),
        "total_ttc": str(total_ttc),
        "customer_name": CUSTOMER_INFO["name"],
        "is_valid": False,
        "validity_reason": "NON_ACCOUNTING_DOCUMENT:QUOTATION",
        "expected_validation_error": "Document de type DEVIS, non classifiable comme facture fournisseur.",
        "scenario_tag": "INVALID_NON_ACCOUNTING",
        "template_id": (index % 4) + 1,
    }


def generate_delivery_note(index: int, rng: random.Random, id_prefix: str = "EVAL") -> Dict[str, Any]:
    """Generate a delivery note (bon de livraison) — not an invoice."""
    supplier = SUPPLIERS[(index + 3) % len(SUPPLIERS)]
    year, month = 2026, rng.choice([1, 2, 3, 4])
    doc_date = _random_date_in_month(year, month, rng)
    delivery_num = f"BL-{supplier['code'][:3]}-{year}{month:02d}-{rng.randint(100, 999)}"
    purchase_order = f"BC-{rng.randint(10000, 99999)}"

    ld = rng.choice(INVOICE_LINES)
    qty = rng.randint(2, 20)

    doc_id = make_other_doc_id("BL", index + 1, prefix=id_prefix)

    return {
        "document_id": doc_id,
        "document_type_raw": "BON_DE_LIVRAISON",
        "expected_class": "OTHER",
        "supplier_name": supplier["name"],
        "supplier_address": supplier["address"],
        "supplier_identifier": supplier["identifier"],
        "delivery_number": delivery_num,
        "delivery_date": doc_date.isoformat(),
        "purchase_order_reference": purchase_order,
        "currency": CURRENCY,
        "description": ld["desc"],
        "quantity": str(qty),
        "is_valid": False,
        "validity_reason": "NON_ACCOUNTING_DOCUMENT:DELIVERY_NOTE",
        "expected_validation_error": "Document de type BON DE LIVRAISON, non classifiable comme facture fournisseur.",
        "scenario_tag": "INVALID_NON_ACCOUNTING",
        "template_id": (index % 4) + 1,
    }


def build_all_other_documents(seed: int, id_prefix: str = "EVAL") -> list:
    """Build the 2 non-accounting documents for the evaluation/dev set."""
    rng = random.Random(seed + 2000)
    return [
        generate_quotation(0, rng, id_prefix=id_prefix),
        generate_delivery_note(1, rng, id_prefix=id_prefix),
    ]
