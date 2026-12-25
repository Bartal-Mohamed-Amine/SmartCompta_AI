"""Duplicate invoice detection: the same supplier invoice received twice (e-mail and paper, original and copy)."""

import re
from typing import Any, Dict, List


def _key(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def find_duplicate_invoices(invoices: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Return {case_id of the copy: case_id of the first occurrence}.

    Two invoices are the same when supplier and invoice number both match, ignoring case, spaces and punctuation.
    Equal amounts are not enough: a monthly subscription has the same total every month.
    """
    seen: Dict[tuple, str] = {}
    duplicates: Dict[str, str] = {}
    for inv in invoices:
        supplier = _key(inv.get("supplier_identifier")) or _key(inv.get("supplier_name"))
        number = _key(inv.get("invoice_number"))
        if not supplier or not number:
            continue
        case_id = str(inv.get("case_id"))
        first = seen.setdefault((supplier, number), case_id)
        if first != case_id:
            duplicates[case_id] = first
    return duplicates
