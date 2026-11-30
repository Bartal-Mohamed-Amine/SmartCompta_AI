"""
SmartCompta AI — Invoice Accounting Rules
Implements precise decimal arithmetic for all invoice calculations.
"""

from decimal import Decimal, ROUND_HALF_UP
from typing import List, Tuple


QUANTIZE_2 = Decimal("0.01")


def round2(value: Decimal) -> Decimal:
    """Round a Decimal to 2 decimal places using ROUND_HALF_UP."""
    return value.quantize(QUANTIZE_2, rounding=ROUND_HALF_UP)


def compute_line_ht(quantity: Decimal, unit_price_ht: Decimal) -> Decimal:
    """Compute the HT amount for a single invoice line."""
    return round2(quantity * unit_price_ht)


def compute_total_ht(lines: List[Tuple[Decimal, Decimal]]) -> Decimal:
    """
    Compute TOTAL HT from a list of (quantity, unit_price_ht) tuples.
    Each line is rounded independently before summing.
    """
    total = Decimal("0")
    for qty, price in lines:
        total += compute_line_ht(qty, price)
    return round2(total)


def compute_vat_amount(total_ht: Decimal, vat_rate: Decimal) -> Decimal:
    """Compute VAT amount = total_ht * vat_rate, rounded to 2 decimals."""
    return round2(total_ht * vat_rate)


def compute_total_ttc(total_ht: Decimal, vat_amount: Decimal) -> Decimal:
    """Compute TTC = HT + VAT."""
    return round2(total_ht + vat_amount)


def verify_invoice_arithmetic(
    total_ht: Decimal,
    vat_rate: Decimal,
    vat_amount: Decimal,
    total_ttc: Decimal,
) -> Tuple[bool, List[str]]:
    """
    Verify invoice arithmetic consistency.
    Returns (is_valid, list_of_errors).
    """
    errors = []

    expected_vat = compute_vat_amount(total_ht, vat_rate)
    if expected_vat != vat_amount:
        errors.append(
            f"VAT inconsistency: expected {expected_vat}, got {vat_amount}"
        )

    expected_ttc = compute_total_ttc(total_ht, vat_amount)
    if expected_ttc != total_ttc:
        errors.append(
            f"TTC inconsistency: expected {expected_ttc}, got {total_ttc}"
        )

    return len(errors) == 0, errors


def introduce_vat_error(total_ht: Decimal, vat_rate: Decimal, error_delta: Decimal) -> Tuple[Decimal, Decimal]:
    """
    Deliberately introduce a VAT error.
    Returns (wrong_vat_amount, wrong_total_ttc).
    """
    correct_vat = compute_vat_amount(total_ht, vat_rate)
    wrong_vat = round2(correct_vat + error_delta)
    wrong_ttc = compute_total_ttc(total_ht, wrong_vat)
    return wrong_vat, wrong_ttc


def introduce_ttc_error(total_ht: Decimal, vat_amount: Decimal, error_delta: Decimal) -> Decimal:
    """
    Deliberately introduce a TTC calculation error.
    Returns wrong_total_ttc.
    """
    correct_ttc = compute_total_ttc(total_ht, vat_amount)
    return round2(correct_ttc + error_delta)


def format_mad(value: Decimal) -> str:
    """Format a Decimal value as a French-style MAD amount."""
    # French format: 1 250,00 MAD
    formatted = f"{float(value):,.2f}".replace(",", " ").replace(".", ",")
    return f"{formatted} MAD"


def parse_mad(text: str) -> Decimal:
    """Parse a French-formatted MAD string back to Decimal."""
    cleaned = text.replace(" MAD", "").replace(" ", "").replace(",", ".")
    return Decimal(cleaned)
