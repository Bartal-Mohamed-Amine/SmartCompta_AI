"""
SmartCompta AI — Bank Transaction Rules
Implements balance computation and consistency checks for bank statements.
"""

from decimal import Decimal, ROUND_HALF_UP
from typing import List, Dict, Tuple, Any


QUANTIZE_2 = Decimal("0.01")


def round2(value: Decimal) -> Decimal:
    return value.quantize(QUANTIZE_2, rounding=ROUND_HALF_UP)


def compute_closing_balance(
    opening_balance: Decimal,
    transactions: List[Dict[str, Any]],
) -> Decimal:
    """
    Compute the closing balance from opening balance and a list of transactions.
    Each transaction must have 'debit' and 'credit' keys (Decimal).
    """
    balance = opening_balance
    for txn in transactions:
        balance = round2(balance + txn["credit"] - txn["debit"])
    return balance


def assign_running_balances(
    opening_balance: Decimal,
    transactions: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Assign balance_after_transaction to each transaction in order.
    Returns the mutated list (also mutates in place).
    """
    balance = opening_balance
    for txn in transactions:
        balance = round2(balance + txn["credit"] - txn["debit"])
        txn["balance_after_transaction"] = balance
    return transactions


def verify_statement_balances(
    opening_balance: Decimal,
    transactions: List[Dict[str, Any]],
    stated_closing_balance: Decimal,
) -> Tuple[bool, List[str]]:
    """
    Verify that all running balances and the closing balance are consistent.
    Returns (is_valid, errors).
    """
    errors = []
    balance = opening_balance

    for i, txn in enumerate(transactions):
        balance = round2(balance + txn["credit"] - txn["debit"])
        stated = txn.get("balance_after_transaction")
        if stated is not None and stated != balance:
            errors.append(
                f"Transaction {i} ({txn.get('transaction_id', '?')}): "
                f"balance_after expected {balance}, got {stated}"
            )

    if balance != stated_closing_balance:
        errors.append(
            f"Closing balance mismatch: computed {balance}, stated {stated_closing_balance}"
        )

    return len(errors) == 0, errors


def verify_month_continuity(
    statements: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """
    Verify that closing balance of month N equals opening balance of month N+1.
    """
    errors = []
    for i in range(len(statements) - 1):
        closing = statements[i]["closing_balance"]
        next_opening = statements[i + 1]["opening_balance"]
        if closing != next_opening:
            errors.append(
                f"Month continuity error between statement {i} and {i+1}: "
                f"closing={closing}, next_opening={next_opening}"
            )
    return len(errors) == 0, errors
