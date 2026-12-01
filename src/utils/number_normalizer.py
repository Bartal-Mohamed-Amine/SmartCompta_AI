"""
SmartCompta AI — Strict Financial Number Normalizer (Step 1)
Normalizes French, European, US, and space-grouped numeric strings (with optional
currency suffixes) into exact Decimal values. Fails loudly on ambiguous or malformed inputs.
"""

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional


class NumberNormalizationError(ValueError):
    """Raised when a numeric input is empty, malformed, or format-ambiguous."""
    pass


# Allowed currency tokens (longest first for clean suffix/prefix stripping)
CURRENCY_TOKENS = (
    "MAD", "DHS", "DH", "EUR", "USD", "GBP", "CHF", "TND", "DZD", "€", "$", "£"
)

_SPACE_CHARS_RE = re.compile(r"[\u00a0\u202f\u2009\t ]+")


def _strip_currency_and_sign(raw: str, allow_currency: bool = True) -> tuple[str, str]:
    """Strip leading sign and optional known currency prefix/suffix."""
    s = _SPACE_CHARS_RE.sub(" ", raw.strip())
    if not s:
        raise NumberNormalizationError("Empty numeric string.")

    sign = ""
    if s[0] in ("+", "-"):
        sign = "-" if s[0] == "-" else ""
        s = s[1:].strip()

    if allow_currency:
        upper = s.upper()
        for tok in CURRENCY_TOKENS:
            if upper.endswith(tok):
                # Ensure currency token isn't glued inside a word; digit or space before it
                prefix = s[: len(s) - len(tok)].strip()
                if prefix:
                    s = prefix
                    upper = s.upper()
                    break
        for tok in ("€", "$", "£", "MAD", "DH", "EUR", "USD"):
            if upper.startswith(tok):
                rest = s[len(tok) :].strip()
                if rest:
                    s = rest
                    break
        # Handle negative sign after currency prefix e.g. "$ -1,234.56"
        if s and s[0] in ("+", "-"):
            if sign:
                raise NumberNormalizationError(f"Multiple signs in numeric string: {raw!r}")
            sign = "-" if s[0] == "-" else ""
            s = s[1:].strip()

    if not s:
        raise NumberNormalizationError(f"No digits remaining in numeric string: {raw!r}")

    return sign, s


def _validate_space_groups(int_str: str, original: str) -> str:
    """Validate space-separated thousands grouping like '13 840' and strip spaces."""
    if " " not in int_str:
        return int_str
    parts = int_str.split(" ")
    if not parts[0].isdigit() or not (1 <= len(parts[0]) <= 3):
        raise NumberNormalizationError(
            f"Malformed space-separated integer grouping in {original!r}"
        )
    for part in parts[1:]:
        if not part.isdigit() or len(part) != 3:
            raise NumberNormalizationError(
                f"Malformed space-separated thousands group {part!r} in {original!r}"
            )
    return "".join(parts)


def _validate_grouped_integer(s: str, sep: str, original: str) -> str:
    """Validate strictly grouped thousands (e.g., '13.840' or '1,234,567') and strip sep."""
    parts = s.split(sep)
    if not parts[0].isdigit() or not (1 <= len(parts[0]) <= 3):
        raise NumberNormalizationError(
            f"Malformed thousands prefix in {original!r}"
        )
    # Leading zero before separator is invalid for thousands grouping (e.g. '0,123' or '01.234')
    if len(parts[0]) > 1 and parts[0].startswith("0"):
        raise NumberNormalizationError(f"Malformed leading zero in {original!r}")
    if parts[0] == "0":
        raise NumberNormalizationError(f"Zero cannot lead a thousands group in {original!r}")
    for part in parts[1:]:
        if not part.isdigit() or len(part) != 3:
            raise NumberNormalizationError(
                f"Invalid thousands group {part!r} in {original!r}"
            )
    return "".join(parts)


def normalize_number(
    value: Any,
    allow_currency: bool = True,
    max_decimals: Optional[int] = None,
) -> Decimal:
    """
    Normalize a financial or numeric input into an exact Decimal.

    Supported formats:
      - "13840,98"      -> Decimal("13840.98")
      - "13 840,98"     -> Decimal("13840.98")
      - "13.840,98"     -> Decimal("13840.98")
      - "13,840.98"     -> Decimal("13840.98")
      - "13840.98"      -> Decimal("13840.98")
      - "13 840,98 MAD" -> Decimal("13840.98")

    Fails loudly (raises NumberNormalizationError) on:
      - None, bool, empty strings, non-numeric text ("N/A", "abc")
      - Ambiguous single-separator 3-digit strings like "13,840" or "13.840"
        (where non-zero integer part + single separator + 3 digits could be
        either thousands or 3-decimal fraction)
      - Mixed invalid grouping ("1,23.45", "13.84,98", "1 2345")
    """
    if isinstance(value, bool) or value is None:
        raise NumberNormalizationError(f"Invalid numeric value: {value!r}")

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise NumberNormalizationError(f"Non-finite Decimal: {value!r}")
        return value

    if isinstance(value, int):
        return Decimal(value)

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise NumberNormalizationError(f"Non-finite float: {value!r}")
        return Decimal(str(value))

    if not isinstance(value, str):
        raise NumberNormalizationError(f"Unsupported type {type(value).__name__}: {value!r}")

    sign, s = _strip_currency_and_sign(value, allow_currency=allow_currency)

    # Reject any remaining disallowed characters (only digits, space, '.', ',' allowed)
    if not re.fullmatch(r"[0-9 .,]+", s):
        raise NumberNormalizationError(f"Unrecognized characters in numeric value: {value!r}")

    # Spaces inside fractional tail (after a decimal sep) are invalid
    has_comma = "," in s
    has_dot = "." in s

    normalized_str: str

    if has_comma and has_dot:
        # Both present: the rightmost separator is the decimal separator
        last_comma = s.rfind(",")
        last_dot = s.rfind(".")
        if last_comma > last_dot:
            # European: dots are thousands, comma is decimal ("13.840,98")
            int_raw, frac_raw = s[:last_comma], s[last_comma + 1 :]
            if "," in int_raw or " " in frac_raw or " " in int_raw:
                # Note: disallow mixing spaces and dots simultaneously unless strict; safer to reject
                raise NumberNormalizationError(f"Malformed mixed separators in {value!r}")
            if not frac_raw.isdigit():
                raise NumberNormalizationError(f"Malformed fractional part in {value!r}")
            int_clean = _validate_grouped_integer(int_raw, ".", value)
            normalized_str = f"{sign}{int_clean}.{frac_raw}"
        else:
            # US/English: commas are thousands, dot is decimal ("13,840.98")
            int_raw, frac_raw = s[:last_dot], s[last_dot + 1 :]
            if "." in int_raw or " " in frac_raw or " " in int_raw:
                raise NumberNormalizationError(f"Malformed mixed separators in {value!r}")
            if not frac_raw.isdigit():
                raise NumberNormalizationError(f"Malformed fractional part in {value!r}")
            int_clean = _validate_grouped_integer(int_raw, ",", value)
            normalized_str = f"{sign}{int_clean}.{frac_raw}"

    elif has_comma:
        # Only commas (and possibly spaces)
        if s.count(",") > 1:
            if " " in s:
                raise NumberNormalizationError(f"Mixed spaces and multiple commas in {value!r}")
            int_clean = _validate_grouped_integer(s, ",", value)
            normalized_str = f"{sign}{int_clean}"
        else:
            int_raw, frac_raw = s.split(",")
            if " " in frac_raw or not frac_raw.isdigit() or not int_raw:
                raise NumberNormalizationError(f"Malformed comma decimal in {value!r}")
            int_has_spaces = " " in int_raw
            int_clean = _validate_space_groups(int_raw, value)
            # Check ambiguity: e.g. "13,840" (no space grouping, non-zero int, exact 3 trailing digits)
            if len(frac_raw) == 3 and not int_has_spaces and int_clean != "0":
                raise NumberNormalizationError(
                    f"Ambiguous comma-separated value {value!r}: "
                    "cannot distinguish thousands separator from 3-decimal fraction."
                )
            normalized_str = f"{sign}{int_clean}.{frac_raw}"

    elif has_dot:
        # Only dots (and possibly spaces)
        if s.count(".") > 1:
            if " " in s:
                raise NumberNormalizationError(f"Mixed spaces and multiple dots in {value!r}")
            int_clean = _validate_grouped_integer(s, ".", value)
            normalized_str = f"{sign}{int_clean}"
        else:
            int_raw, frac_raw = s.split(".")
            if " " in frac_raw or not frac_raw.isdigit() or not int_raw:
                raise NumberNormalizationError(f"Malformed dot decimal in {value!r}")
            int_has_spaces = " " in int_raw
            int_clean = _validate_space_groups(int_raw, value)
            # Check ambiguity: e.g. "13.840" (no space grouping, non-zero int, exact 3 trailing digits)
            if len(frac_raw) == 3 and not int_has_spaces and int_clean != "0":
                raise NumberNormalizationError(
                    f"Ambiguous dot-separated value {value!r}: "
                    "cannot distinguish EU thousands separator from 3-decimal fraction."
                )
            normalized_str = f"{sign}{int_clean}.{frac_raw}"

    else:
        # Digits and optional spaces only
        int_clean = _validate_space_groups(s, value)
        if not int_clean.isdigit():
            raise NumberNormalizationError(f"Malformed integer {value!r}")
        normalized_str = f"{sign}{int_clean}"

    try:
        dec = Decimal(normalized_str)
    except (InvalidOperation, ValueError) as exc:
        raise NumberNormalizationError(f"Could not convert {value!r} to Decimal: {exc}") from exc

    if max_decimals is not None:
        exp = dec.as_tuple().exponent
        if isinstance(exp, int) and -exp > max_decimals:
            raise NumberNormalizationError(
                f"Value {value!r} exceeds maximum {max_decimals} decimal places."
            )

    return dec
