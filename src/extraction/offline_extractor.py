"""
Rule-based extraction for French invoices and bank statements. No API key, no network.

It returns the same dictionaries as the Gemini extraction, so everything after it is unchanged. A field that cannot be
found is returned as None and the validation step deals with it: nothing is guessed.

The bank statement parser uses the running balance as a checksum. Text taken from a PDF loses its columns, so a line
does not say whether an amount was a debit or a credit. The balance does: previous - amount == new balance is a debit,
previous + amount == new balance is a credit. A line where neither holds is reported, not repaired.

The rules were written against the DEV documents only.
"""

import re
import unicodedata
from datetime import date
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from src.utils.number_normalizer import NumberNormalizationError, normalize_number

_AMOUNT = r"\d{1,3}(?:[ .\u00a0\u202f]\d{3})+[.,]\d{2}|\d+[.,]\d{2}"
_DATE = r"\d{2}[/.-]\d{2}[/.-]\d{4}"
_TAX_ID = re.compile(r"\b(?:RC|ICE|IF)\s*:\s*([A-Z0-9][A-Z0-9-]*)", re.I)
_CENT = Decimal("0.01")


def _fold(text: str) -> str:
    """Drop accents one character at a time, so positions stay aligned with the original text."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFKD", ch)[0]
        out.append(base if len(base) == 1 else ch)
    return "".join(out)


def _iso(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    day, month, year = re.split(r"[/.-]", raw)
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def _money(raw: Optional[str]) -> Optional[Decimal]:
    if not raw:
        return None
    try:
        return normalize_number(raw)
    except NumberNormalizationError:
        return None


def _first(pattern: str, text: str, flags: int = re.I) -> Optional[str]:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


class OfflineExtractor:
    """Deterministic counterpart of the Gemini extraction step."""

    name = "offline-rules"

    # ─── Invoices ─────────────────────────────────────────────────────────────

    def extract_invoice(self, text: str) -> Dict[str, Any]:
        flat = _fold(text)

        method, explicit = self._payment_method(flat)
        rate = _first(r"\bTVA\s*\(?\s*(\d{1,2}(?:[.,]\d{1,2})?)\s*%", flat)
        # Totals come after the item table, so the last match wins over the column headers.
        ht = self._last_amount(r"(?:SOUS-?\s*TOTAL|TOTAL)?\s*\bHT\b", flat)
        vat = self._last_amount(r"\bTVA\s*\(?\s*\d{1,2}(?:[.,]\d{1,2})?\s*%\s*\)?", flat)
        ttc = self._last_amount(r"TTC\b", flat)

        return {
            "supplier_name": self._supplier_name(text),
            "supplier_identifier": self._supplier_identifier(flat),
            "invoice_number": self._invoice_number(flat),
            "invoice_date": _iso(_first(rf"\bDATE\s*:?\s*({_DATE})", flat)),
            "due_date": _iso(_first(rf"\bECHEANCE\s*:?\s*({_DATE})", flat)),
            "total_ht": str(ht) if ht is not None else None,
            "vat_rate": str(Decimal(rate.replace(",", ".")) / 100) if rate else None,
            "vat_amount": str(vat) if vat is not None else None,
            "total_ttc": str(ttc) if ttc is not None else None,
            "payment_method": method,
            "payment_method_explicit": explicit,
            "payment_reference": self._payment_reference(flat),
        }

    @staticmethod
    def _last_amount(label: str, flat: str) -> Optional[Decimal]:
        found = re.findall(rf"{label}\s*:?\s*({_AMOUNT})\b", flat, re.I)
        return _money(found[-1]) if found else None

    @staticmethod
    def _invoice_number(flat: str) -> Optional[str]:
        number = r"([A-Z0-9]+(?:[-/][A-Z0-9]+)+|\d{3,})"
        for pattern in (
            rf"\bFACTURE\s*N\s*[°ºo]?\s*:?\s*{number}",
            rf"\bN\s*[°ºo]\s*(?:DE\s+)?(?:FACTURE)?\s*:?\s*{number}",
        ):
            hit = _first(pattern, flat)
            if hit:
                return hit
        return None

    @staticmethod
    def _supplier_identifier(flat: str) -> Optional[str]:
        m = _TAX_ID.search(flat)
        return m.group(1).upper() if m else None

    @staticmethod
    def _payment_reference(flat: str) -> Optional[str]:
        return _first(r"\bREF(?:ERENCE)?\.?\s*(?:DE\s+)?(?:PAIEMENT)?\s*:\s*([A-Z0-9][A-Z0-9/-]{3,})", flat)

    @staticmethod
    def _payment_method(flat: str) -> Tuple[str, bool]:
        """Only a labelled payment line counts. A bank account number in the footer is not a payment method."""
        stated = _first(
            r"\b(?:MODE\s+DE\s+(?:REGLEMENT|PAIEMENT)|REGLEMENT|PAIEMENT)\s*:\s*(VIREMENT|CHEQUE|ESPECES?|CASH)", flat
        )
        if not stated:
            return "UNKNOWN", False
        stated = stated.upper()
        if stated.startswith("VIR"):
            return "BANK_TRANSFER", True
        return ("CHEQUE", True) if stated.startswith("CHEQ") else ("CASH", True)

    @staticmethod
    def _supplier_name(text: str) -> Optional[str]:
        """Footer signature first ("NAME — address — RC: …"), then whatever stands before the word FACTURE."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for line in reversed(lines):
            if "SYNTH" in _fold(line).upper():
                continue
            parts = [p.strip() for p in re.split(r"\s[—|]\s", line)]
            if len(parts) > 1 and not re.match(r"\d", parts[0]) and re.search(r"\bRC\s*:|Maroc", line) \
                    and ":" not in parts[0]:
                return parts[0]

        head: List[str] = []
        for line in lines[:3]:
            before, found, _ = line.partition("FACTURE")
            if re.match(r"\d", line):
                break
            if before.strip():
                head.append(before.strip())
            if found:
                return " ".join(head) or None
        # The word FACTURE was not where expected (typical of a scan): keep the first line only.
        return head[0] if head else None

    # ─── Bank statements ──────────────────────────────────────────────────────

    def extract_statement(self, text: str, statement_id: str) -> Dict[str, Any]:
        flat = re.sub(r"\s+", " ", _fold(text))
        # Narrow columns wrap "02/01/2026" into "02/01/202 6".
        flat = re.sub(r"\b(\d{2}/\d{2}/\d{3}) (\d)\b", r"\1\2", flat)

        opening = _money(_first(rf"SOLDE D.?\s?OUVERTURE\s*:?\s*({_AMOUNT})", flat))
        closing_m = re.search(rf"SOLDE DE CLOTURE\s*:?\s*({_AMOUNT})", flat, re.I)
        closing = _money(closing_m.group(1)) if closing_m else None

        body = flat[: closing_m.start()] if closing_m else flat
        transactions, unresolved = self._statement_lines(body, opening)
        for idx, txn in enumerate(transactions, 1):
            txn["transaction_id"] = f"TXN-{statement_id}-{idx:04d}"

        return {
            "statement_id": statement_id,
            "statement_number": _first(r"\bN\s*[°ºo]\s*RELEVE\s*:?\s*([A-Z0-9-]+)", flat) or statement_id,
            "opening_balance": str(opening) if opening is not None else None,
            "closing_balance": str(closing) if closing is not None else None,
            "transactions": transactions,
            "unresolved_lines": unresolved,
        }

    @staticmethod
    def _statement_lines(body: str, opening: Optional[Decimal]) -> Tuple[List[Dict[str, Any]], List[str]]:
        starts = list(re.finditer(rf"({_DATE}) ({_DATE}) ", body))
        transactions: List[Dict[str, Any]] = []
        unresolved: List[str] = []
        previous = opening

        for i, start in enumerate(starts):
            end = starts[i + 1].start() if i + 1 < len(starts) else len(body)
            chunk = body[start.end(): end].strip()
            # label, amount, MAD, balance, MAD
            m = re.match(rf"(?P<head>.+?[.,]\d{{2}}) ?MAD (?P<balance>{_AMOUNT}) ?MAD", chunk, re.I)
            balance = _money(m.group("balance")) if m else None
            if not m or balance is None or previous is None:
                unresolved.append(chunk)
                previous = balance if balance is not None else previous
                continue

            delta = balance - previous
            amount, label = None, ""
            # "FACT 125 539,00" can be read as 125 539,00 or 539,00. Try both and keep the one the balance confirms.
            for hit in re.finditer(r"(?<![\w-])\d", m.group("head")):
                tail = m.group("head")[hit.start():]
                if re.fullmatch(_AMOUNT, tail):
                    value = _money(tail)
                    if value is not None and abs(abs(delta) - value) <= _CENT:
                        amount, label = value, m.group("head")[: hit.start()].strip()
                        break
            previous = balance
            if amount is None:
                unresolved.append(chunk)
                continue

            last_word = label.split()[-1] if label else ""
            transactions.append({
                "transaction_date": _iso(start.group(1)),
                "value_date": _iso(start.group(2)),
                "description": label,
                "reference": last_word if re.search(r"\d", last_word) else "",
                "debit": str(amount) if delta < 0 else "0.00",
                "credit": str(amount) if delta > 0 else "0.00",
                "balance_after_transaction": str(balance),
            })
        return transactions, unresolved
