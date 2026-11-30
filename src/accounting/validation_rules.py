"""
SmartCompta AI — Validation Rules
Field-level validation for invoices and other document types.
"""

from decimal import Decimal
from datetime import date
from typing import Dict, Any, List, Tuple

from src.accounting.invoice_rules import verify_invoice_arithmetic
from src.utils.config import (
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
)

VALID_PAYMENT_METHODS = {
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
}

REQUIRED_INVOICE_FIELDS = [
    "document_id", "supplier_name", "supplier_address",
    "supplier_identifier", "invoice_number", "invoice_date",
    "due_date", "currency", "description", "quantity",
    "unit_price_ht", "total_ht", "vat_rate", "vat_amount",
    "total_ttc", "payment_method",
]


def validate_invoice(invoice: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate a single invoice record.
    Returns (is_valid, errors).
    """
    errors = []

    # Required fields
    for field in REQUIRED_INVOICE_FIELDS:
        if field not in invoice or invoice[field] is None:
            errors.append(f"Missing required field: {field}")

    if errors:
        return False, errors

    # Date ordering
    try:
        inv_date = date.fromisoformat(str(invoice["invoice_date"]))
        due_date = date.fromisoformat(str(invoice["due_date"]))
        if inv_date > due_date:
            errors.append(f"invoice_date {inv_date} is after due_date {due_date}")
    except (ValueError, TypeError) as e:
        errors.append(f"Invalid date format: {e}")

    # Payment method
    pm = invoice.get("payment_method", "")
    if pm not in VALID_PAYMENT_METHODS:
        errors.append(f"Invalid payment_method: {pm}")

    # Arithmetic
    try:
        total_ht = Decimal(str(invoice["total_ht"]))
        vat_rate = Decimal(str(invoice["vat_rate"]))
        vat_amount = Decimal(str(invoice["vat_amount"]))
        total_ttc = Decimal(str(invoice["total_ttc"]))

        ok, arith_errors = verify_invoice_arithmetic(total_ht, vat_rate, vat_amount, total_ttc)
        if not ok:
            errors.extend(arith_errors)
    except Exception as e:
        errors.append(f"Arithmetic validation error: {e}")

    # Currency
    if invoice.get("currency") != "MAD":
        errors.append(f"Currency must be MAD, got {invoice.get('currency')}")

    return len(errors) == 0, errors


def validate_payment_method_rule(invoice: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Verify that payment_method is UNKNOWN when not explicitly stated.
    This check is semantic, not arithmetic.
    """
    pm = invoice.get("payment_method", "")
    has_explicit = invoice.get("payment_method_explicit", False)

    if pm != PAYMENT_METHOD_UNKNOWN and not has_explicit:
        return False, (
            f"payment_method is {pm} but payment_method_explicit is False. "
            "Payment method must only be set when explicitly stated in the document."
        )
    return True, "OK"
