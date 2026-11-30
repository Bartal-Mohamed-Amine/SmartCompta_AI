"""
SmartCompta AI — ID Generation Utilities
Generates unique, deterministic identifiers for all document types.
"""

import hashlib
import uuid


def make_invoice_id(supplier_code: str, invoice_number: str) -> str:
    """Generate a deterministic document_id for an invoice."""
    raw = f"EVAL-INV-{supplier_code}-{invoice_number}"
    return raw.upper().replace(" ", "-")


def make_bank_statement_id(year: int, month: int) -> str:
    """Generate a deterministic id for a monthly bank statement."""
    return f"STMT-{year:04d}-{month:02d}"


def make_transaction_id(statement_id: str, index: int) -> str:
    """Generate a unique transaction id within a statement."""
    return f"TXN-{statement_id}-{index:04d}"


def make_training_id(doc_type: str, index: int) -> str:
    """Generate a unique id for a training document."""
    prefix = doc_type[:3].upper()
    return f"TRN-{prefix}-{index:05d}"


def make_other_doc_id(doc_type: str, index: int) -> str:
    """Generate a unique id for an other/invalid document."""
    return f"EVAL-OTHER-{doc_type.upper()}-{index:03d}"


def make_unreadable_id(index: int) -> str:
    return f"EVAL-UNREAD-{index:03d}"


def make_inconsistent_id(index: int) -> str:
    return f"EVAL-INCONS-{index:03d}"


def short_hash(text: str, length: int = 6) -> str:
    """Return a short hex hash of a string."""
    return hashlib.md5(text.encode()).hexdigest()[:length].upper()
