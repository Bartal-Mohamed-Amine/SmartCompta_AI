"""
SmartCompta AI — Reconciliation Rules
Defines and validates reconciliation scenarios between invoices and bank transactions.
"""

from decimal import Decimal
from typing import Dict, List, Any, Optional, Tuple

from src.utils.config import (
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_UNKNOWN,
)
from src.accounting.invoice_rules import round2


def determine_reconciliation_status(
    invoice: Dict[str, Any],
    matched_transactions: List[Dict[str, Any]],
    scenario: str,
) -> Dict[str, Any]:
    """
    Determine the expected reconciliation status for an invoice given its scenario.
    Returns a reconciliation record.

    Scenarios:
      - EXACT_MATCH
      - PARTIAL_MATCH
      - NO_PAYMENT
      - AMBIGUOUS
      - GROUPED_PAYMENT
      - CASH_PAYMENT
      - METHOD_NO_TRANSACTION
      - DECOY_ONLY
    """
    invoice_id = invoice["document_id"]
    total_ttc = Decimal(str(invoice["total_ttc"]))
    payment_method = invoice.get("payment_method", PAYMENT_METHOD_UNKNOWN)

    result = {
        "invoice_id": invoice_id,
        "related_transaction_ids": [],
        "expected_status": STATUS_UNMATCHED,
        "expected_paid_amount": Decimal("0"),
        "expected_remaining_amount": total_ttc,
        "explanation": "",
        "confidence_or_review_reason": "",
    }

    if scenario == "EXACT_MATCH":
        txn = matched_transactions[0]
        paid = Decimal(str(txn["debit"]))
        result.update({
            "related_transaction_ids": [txn["transaction_id"]],
            "expected_status": STATUS_MATCHED,
            "expected_paid_amount": paid,
            "expected_remaining_amount": Decimal("0"),
            "explanation": "Virement correspondant exactement au montant TTC.",
            "confidence_or_review_reason": "HIGH",
        })

    elif scenario == "PARTIAL_MATCH":
        txn = matched_transactions[0]
        paid = Decimal(str(txn["debit"]))
        remaining = total_ttc - paid
        result.update({
            "related_transaction_ids": [txn["transaction_id"]],
            "expected_status": STATUS_PARTIAL,
            "expected_paid_amount": paid,
            "expected_remaining_amount": remaining,
            "explanation": f"Paiement partiel: {paid} MAD réglés sur {total_ttc} MAD.",
            "confidence_or_review_reason": "MEDIUM",
        })

    elif scenario == "NO_PAYMENT":
        result.update({
            "related_transaction_ids": [],
            "expected_status": STATUS_UNMATCHED,
            "expected_paid_amount": Decimal("0"),
            "expected_remaining_amount": total_ttc,
            "explanation": "Aucun virement correspondant trouvé dans les relevés.",
            "confidence_or_review_reason": "HIGH",
        })

    elif scenario == "AMBIGUOUS":
        txn_ids = [t["transaction_id"] for t in matched_transactions]
        result.update({
            "related_transaction_ids": txn_ids,
            "expected_status": STATUS_MANUAL,
            "expected_paid_amount": Decimal("0"),
            "expected_remaining_amount": total_ttc,
            "explanation": "Description bancaire ambiguë, impossible d'identifier le fournisseur avec certitude.",
            "confidence_or_review_reason": "Description insuffisante pour match automatique.",
        })

    elif scenario == "GROUPED_PAYMENT":
        txn = matched_transactions[0]
        paid_per_invoice = Decimal(str(txn["debit"])) / len(txn.get("covers_invoices", [1]))
        result.update({
            "related_transaction_ids": [txn["transaction_id"]],
            "expected_status": STATUS_MANUAL,
            "expected_paid_amount": Decimal("0"),
            "expected_remaining_amount": total_ttc,
            "explanation": "Virement groupé couvrant plusieurs factures: allocation incertaine.",
            "confidence_or_review_reason": "Paiement groupé, répartition manuelle requise.",
        })

    elif scenario == "CASH_PAYMENT":
        result.update({
            "related_transaction_ids": [],
            "expected_status": STATUS_NA,
            "expected_paid_amount": total_ttc,
            "expected_remaining_amount": Decimal("0"),
            "explanation": "Paiement en espèces déclaré sur la facture. Aucune transaction bancaire attendue.",
            "confidence_or_review_reason": "Méthode de paiement explicite: CASH",
        })

    elif scenario == "METHOD_NO_TRANSACTION":
        result.update({
            "related_transaction_ids": [],
            "expected_status": STATUS_MANUAL,
            "expected_paid_amount": Decimal("0"),
            "expected_remaining_amount": total_ttc,
            "explanation": "Méthode de paiement indiquée (virement/chèque) mais aucune transaction correspondante.",
            "confidence_or_review_reason": "Méthode connue mais transaction absente.",
        })

    elif scenario == "DECOY_ONLY":
        result.update({
            "related_transaction_ids": [],
            "expected_status": STATUS_UNMATCHED,
            "expected_paid_amount": Decimal("0"),
            "expected_remaining_amount": total_ttc,
            "explanation": "Transactions leurres détectées mais non valides: montant similaire sans référence fournisseur.",
            "confidence_or_review_reason": "HIGH",
        })

    # Serialise Decimals to strings formatted with 2 decimal places for JSON compatibility
    result["expected_paid_amount"] = str(round2(Decimal(str(result["expected_paid_amount"]))))
    result["expected_remaining_amount"] = str(round2(Decimal(str(result["expected_remaining_amount"]))))

    return result
