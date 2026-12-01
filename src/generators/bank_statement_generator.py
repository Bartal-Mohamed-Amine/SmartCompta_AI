"""
SmartCompta AI — Bank Statement Generator
Generates four consecutive monthly bank statements with consistent balances.
"""

import random
from decimal import Decimal
from datetime import date, timedelta
from typing import Dict, List, Any, Optional

from src.utils.config import (
    CURRENCY, BANK_MONTHS,
    BANK_ACCOUNT_HOLDER, BANK_NAME, BANK_ACCOUNT_ID, BANK_SWIFT,
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_MANUAL, STATUS_UNMATCHED,
)
from src.utils.ids import make_bank_statement_id, make_transaction_id
from src.accounting.transaction_rules import assign_running_balances, round2
from src.accounting.invoice_rules import round2 as inv_round2


# ─── Banking Description Templates ───────────────────────────────────────────

DEBIT_TEMPLATES = [
    "VIR SEPA {supplier_abbr} REGLEMENT FACT {ref}",
    "VIREMENT FOURNISSEUR {supplier_abbr} REF {ref}",
    "REGLEMENT FACTURE {invoice_num}",
    "CHEQUE N°{cheque_num} {supplier_abbr}",
    "PRLV FOURNISSEUR {supplier_abbr}",
    "VIR {supplier_abbr} {month_abbr}",
    "REGLEMENT {supplier_abbr} FACT {ref}",
    "VIR SEPA {ref}",           # ambiguous - no supplier name
    "VIREMENT {amount_hint}",   # ambiguous - only amount hint
    "PAIEMENT FOURNISSEUR",     # ambiguous - no details
]

CREDIT_TEMPLATES = [
    "VERSEMENT CLIENT {client_abbr}",
    "VIREMENT RECU {client_abbr}",
    "REGLEMENT CLIENT {ref}",
    "VIREMENT ENTRANT {ref}",
    "DEPOT ESPECES",
    "REMISE CHEQUE {ref}",
    "VIREMENT RECU DE {client_abbr}",
]

NEUTRAL_TEMPLATES = [
    "FRAIS BANCAIRES {month_abbr}",
    "COMMISSION VIREMENT",
    "FRAIS DE TENUE DE COMPTE",
    "COTISATION ASSURANCE PRO",
    "INTERETS DEBITEURS",
]

MONTHS_FR = ["JAN", "FEV", "MAR", "AVR", "MAI", "JUN",
             "JUL", "AOU", "SEP", "OCT", "NOV", "DEC"]


def _month_abbr(month: int) -> str:
    return MONTHS_FR[month - 1]


# ─── Transaction Builder ──────────────────────────────────────────────────────

def _make_debit_txn(
    stmt_id: str,
    idx: int,
    txn_date: date,
    amount: Decimal,
    description: str,
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    value_date = txn_date + timedelta(days=random.randint(0, 2))
    return {
        "transaction_id": make_transaction_id(stmt_id, idx),
        "transaction_date": txn_date.isoformat(),
        "value_date": value_date.isoformat(),
        "description": description,
        "debit": str(amount),
        "credit": "0.00",
        "balance_after_transaction": "0.00",  # filled later
        "reference": reference or "",
        "is_supplier_payment": True,
    }


def _make_credit_txn(
    stmt_id: str,
    idx: int,
    txn_date: date,
    amount: Decimal,
    description: str,
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    value_date = txn_date + timedelta(days=random.randint(0, 2))
    return {
        "transaction_id": make_transaction_id(stmt_id, idx),
        "transaction_date": txn_date.isoformat(),
        "value_date": value_date.isoformat(),
        "description": description,
        "debit": "0.00",
        "credit": str(amount),
        "balance_after_transaction": "0.00",  # filled later
        "reference": reference or "",
        "is_supplier_payment": False,
    }


def _random_date_in_month(year: int, month: int, rng: random.Random, exclude: set = None) -> date:
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)
    start = date(year, month, 1)
    day_range = (end - start).days
    for _ in range(50):
        d = start + timedelta(days=rng.randint(0, day_range))
        if exclude is None or d not in exclude:
            return d
    return start + timedelta(days=rng.randint(0, day_range))


# ─── Statement Generator ──────────────────────────────────────────────────────

def build_all_bank_statements(
    valid_invoices: List[Dict[str, Any]],
    seed: int,
    stmt_prefix: str = "STMT",
) -> List[Dict[str, Any]]:
    """
    Build four consecutive monthly bank statements that contain the
    transactions matching the reconciliation scenarios defined for the
    18 valid invoices.
    Returns a list of statement dicts with embedded transaction lists.
    Also returns a reconciliation_links dict: invoice_id -> transaction details.
    """
    rng = random.Random(seed + 1000)

    # Initial opening balance
    opening_balance = round2(Decimal("125000.00"))

    statements = []

    # Pre-build transaction schedules per month from invoice scenarios
    # Map: month_key → list of planned transactions
    planned: Dict[str, List[Dict]] = {
        f"{m['year']}-{m['month']:02d}": [] for m in BANK_MONTHS
    }

    # Reconciliation link map: invoice_id -> transaction_info
    reconciliation_links: Dict[str, Any] = {}

    for inv in valid_invoices:
        scenario = inv["scenario_tag"]
        inv_date = date.fromisoformat(inv["invoice_date"])
        total_ttc = Decimal(inv["total_ttc"])
        sup_code = inv["supplier_identifier"].split("-")[1][:6].upper()
        inv_num = inv["invoice_number"].split("-")[-1]
        month_key = f"{inv_date.year}-{inv_date.month:02d}"
        # Payment typically lands same or next month
        pay_month_key = month_key

        if scenario == "EXACT_MATCH":
            # Create an exact debit transaction
            ref = inv.get("payment_reference") or f"REF{inv_num}"
            desc = f"VIR SEPA {sup_code} REGLEMENT FACT {ref}"
            pay_date_offset = rng.randint(1, 20)
            pay_date = date.fromisoformat(inv["invoice_date"]) + timedelta(days=pay_date_offset)
            # Ensure within same month
            if pay_date.month != inv_date.month or pay_date.year != inv_date.year:
                pay_month_key = f"{pay_date.year}-{pay_date.month:02d}"

            planned[pay_month_key if pay_month_key in planned else month_key].append({
                "type": "debit",
                "amount": total_ttc,
                "description": desc,
                "reference": ref,
                "txn_date": pay_date,
                "links_invoice": inv["document_id"],
                "scenario": "EXACT_MATCH",
            })
            reconciliation_links[inv["document_id"]] = {
                "scenario": "EXACT_MATCH",
                "planned_month": pay_month_key,
            }

        elif scenario == "PARTIAL_MATCH":
            # Pay only a fraction
            partial_pct = rng.choice([Decimal("0.50"), Decimal("0.60"), Decimal("0.75")])
            partial_amount = round2(total_ttc * partial_pct)
            ref = f"PART{inv_num}"
            desc = f"VIR FOURNISSEUR {sup_code} PAIEMENT PARTIEL {ref}"
            pay_date = date.fromisoformat(inv["invoice_date"]) + timedelta(days=rng.randint(5, 25))
            if pay_date.month != inv_date.month or pay_date.year != inv_date.year:
                pay_month_key = f"{pay_date.year}-{pay_date.month:02d}"

            planned[pay_month_key if pay_month_key in planned else month_key].append({
                "type": "debit",
                "amount": partial_amount,
                "description": desc,
                "reference": ref,
                "txn_date": pay_date,
                "links_invoice": inv["document_id"],
                "scenario": "PARTIAL_MATCH",
                "partial_amount": str(partial_amount),
                "total_ttc": str(total_ttc),
            })
            reconciliation_links[inv["document_id"]] = {
                "scenario": "PARTIAL_MATCH",
                "partial_amount": str(partial_amount),
                "planned_month": pay_month_key,
            }

        elif scenario == "NO_PAYMENT":
            # No transaction generated
            reconciliation_links[inv["document_id"]] = {
                "scenario": "NO_PAYMENT",
                "planned_month": None,
            }

        elif scenario == "AMBIGUOUS":
            # Transaction exists but description is ambiguous (no supplier name)
            ref = f"VIR{inv_num}"
            desc = f"VIR SEPA {ref}"  # No supplier name → ambiguous
            pay_date = date.fromisoformat(inv["invoice_date"]) + timedelta(days=rng.randint(5, 20))
            if pay_date.month != inv_date.month or pay_date.year != inv_date.year:
                pay_month_key = f"{pay_date.year}-{pay_date.month:02d}"

            planned[pay_month_key if pay_month_key in planned else month_key].append({
                "type": "debit",
                "amount": total_ttc,
                "description": desc,
                "reference": ref,
                "txn_date": pay_date,
                "links_invoice": inv["document_id"],
                "scenario": "AMBIGUOUS",
            })
            reconciliation_links[inv["document_id"]] = {
                "scenario": "AMBIGUOUS",
                "planned_month": pay_month_key,
            }

        elif scenario == "GROUPED_PAYMENT":
            # Same transaction covers this invoice and possibly the next one
            # We'll create the actual grouped txn when we process pairs
            reconciliation_links[inv["document_id"]] = {
                "scenario": "GROUPED_PAYMENT",
                "planned_month": month_key,
            }

        elif scenario == "CASH_PAYMENT":
            # No bank transaction
            reconciliation_links[inv["document_id"]] = {
                "scenario": "CASH_PAYMENT",
                "planned_month": None,
            }

        elif scenario == "METHOD_NO_TRANSACTION":
            # Payment method stated but no matching transaction generated
            reconciliation_links[inv["document_id"]] = {
                "scenario": "METHOD_NO_TRANSACTION",
                "planned_month": None,
            }

        elif scenario == "DECOY_ONLY":
            # Generate a decoy transaction with similar amount but different supplier/reference
            decoy_amount = round2(total_ttc + Decimal(str(rng.randint(-500, 500))))
            if decoy_amount <= Decimal("0"):
                decoy_amount = total_ttc
            decoy_ref = f"DCY{rng.randint(1000,9999)}"
            decoy_desc = f"VIR SEPA FOURNISSEUR-TIERS {decoy_ref}"  # different supplier
            pay_date = date.fromisoformat(inv["invoice_date"]) + timedelta(days=rng.randint(2, 15))
            if pay_date.month != inv_date.month or pay_date.year != inv_date.year:
                pay_month_key = f"{pay_date.year}-{pay_date.month:02d}"

            planned[pay_month_key if pay_month_key in planned else month_key].append({
                "type": "debit",
                "amount": decoy_amount,
                "description": decoy_desc,
                "reference": decoy_ref,
                "txn_date": pay_date,
                "links_invoice": None,  # decoy – not linked
                "scenario": "DECOY",
            })
            reconciliation_links[inv["document_id"]] = {
                "scenario": "DECOY_ONLY",
                "planned_month": pay_month_key,
            }

    # Handle GROUPED_PAYMENT: group the two grouped invoices under one transaction
    grouped_invs = [inv for inv in valid_invoices if inv["scenario_tag"] == "GROUPED_PAYMENT"]
    if len(grouped_invs) >= 2:
        g1, g2 = grouped_invs[0], grouped_invs[1]
        total_grouped = round2(Decimal(g1["total_ttc"]) + Decimal(g2["total_ttc"]))
        ref = f"GRPVIR{rng.randint(1000,9999)}"
        desc = f"VIREMENT GROUPE FOURNISSEURS {ref}"
        pay_date = date.fromisoformat(g1["invoice_date"]) + timedelta(days=rng.randint(5, 20))
        mk = f"{pay_date.year}-{pay_date.month:02d}"
        if mk not in planned:
            mk = list(planned.keys())[0]
        planned[mk].append({
            "type": "debit",
            "amount": total_grouped,
            "description": desc,
            "reference": ref,
            "txn_date": pay_date,
            "links_invoice": [g1["document_id"], g2["document_id"]],
            "scenario": "GROUPED_PAYMENT",
            "covers_invoices": [g1["document_id"], g2["document_id"]],
        })
        reconciliation_links[g1["document_id"]]["grouped_transaction_ref"] = ref
        reconciliation_links[g2["document_id"]]["grouped_transaction_ref"] = ref

    # Build monthly statements
    current_opening = opening_balance

    for m_def in BANK_MONTHS:
        year, month = m_def["year"], m_def["month"]
        mk = f"{year}-{month:02d}"
        stmt_id = make_bank_statement_id(year, month, prefix=stmt_prefix)
        statement_number = f"{stmt_prefix}-{year}-{month:02d}-001"

        # Collect transactions for this month
        raw_txns = planned.get(mk, [])

        all_txns_for_month = []
        idx = 1

        # Add planned transactions
        for pt in raw_txns:
            txn_date = pt["txn_date"] if isinstance(pt["txn_date"], date) else date.fromisoformat(str(pt["txn_date"]))
            if pt["type"] == "debit":
                txn = _make_debit_txn(stmt_id, idx, txn_date, pt["amount"], pt["description"], pt.get("reference", ""))
            else:
                txn = _make_credit_txn(stmt_id, idx, txn_date, pt["amount"], pt["description"], pt.get("reference", ""))
            # Carry scenario metadata
            txn["_scenario"] = pt.get("scenario", "")
            txn["_links_invoice"] = pt.get("links_invoice")
            txn["_covers_invoices"] = pt.get("covers_invoices", [])
            all_txns_for_month.append(txn)
            idx += 1

        # Add filler credit transactions (client payments received)
        n_credits = rng.randint(3, 6)
        for _ in range(n_credits):
            credit_date = _random_date_in_month(year, month, rng)
            credit_amount = round2(Decimal(str(rng.randint(5000, 80000))))
            client_ref = f"CLI{rng.randint(100,999)}"
            desc = rng.choice([
                f"VERSEMENT CLIENT {client_ref}",
                f"VIREMENT RECU {client_ref}",
                f"REGLEMENT CLIENT {client_ref}",
            ])
            txn = _make_credit_txn(stmt_id, idx, credit_date, credit_amount, desc, client_ref)
            txn["_scenario"] = "INCOME"
            txn["_links_invoice"] = None
            all_txns_for_month.append(txn)
            idx += 1

        # Add bank charges
        charge_date = _random_date_in_month(year, month, rng)
        charge_amount = round2(Decimal(str(rng.randint(150, 600))))
        charge_desc = f"FRAIS BANCAIRES {_month_abbr(month)} {year}"
        txn = _make_debit_txn(stmt_id, idx, charge_date, charge_amount, charge_desc, "")
        txn["_scenario"] = "BANK_CHARGE"
        txn["_links_invoice"] = None
        all_txns_for_month.append(txn)
        idx += 1

        # Sort chronologically
        all_txns_for_month.sort(key=lambda t: t["transaction_date"])

        # Assign running balances (convert Decimal strings)
        def to_dec(t):
            return {**t, "debit": Decimal(t["debit"]), "credit": Decimal(t["credit"])}

        def from_dec(t):
            return {**t,
                    "debit": str(t["debit"]),
                    "credit": str(t["credit"]),
                    "balance_after_transaction": str(t["balance_after_transaction"])}

        txns_dec = [to_dec(t) for t in all_txns_for_month]
        assign_running_balances(current_opening, txns_dec)
        all_txns_for_month = [from_dec(t) for t in txns_dec]

        closing_balance = Decimal(all_txns_for_month[-1]["balance_after_transaction"]) if all_txns_for_month else current_opening

        # Build period strings
        if month == 12:
            last_day = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = date(year, month + 1, 1) - timedelta(days=1)
        period_start = date(year, month, 1)
        period_end = last_day

        stmt = {
            "statement_id": stmt_id,
            "statement_number": statement_number,
            "bank_name": BANK_NAME,
            "account_holder": BANK_ACCOUNT_HOLDER,
            "account_id": BANK_ACCOUNT_ID,
            "swift": BANK_SWIFT,
            "currency": CURRENCY,
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
            "opening_balance": str(current_opening),
            "closing_balance": str(closing_balance),
            "transactions": all_txns_for_month,
            "template_id": ((len(statements) % 2) + 1),  # 2 visual templates
        }

        statements.append(stmt)
        current_opening = closing_balance

    return statements, reconciliation_links
