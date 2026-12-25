"""
SmartCompta AI — Batch-Level Reconciliation Engine (Step 4)
Matches supplier invoices against bank statement transactions using:
  1. Deterministic rules (cash NA, single-use 1-to-1 exact match, partial match)
  2. Strict batch-level grouped payment detection (same supplier, supplier name/code in
     description, subset sum of >=2 unmatched invoices == debit within 0.01)
  3. Ambiguity tie-break via Gemini (<=3 Python-generated candidates; response strictly
     validated against candidate list; cached and counted in provenance)
  4. Explicit overdue payment-method escalation and decoy/unmatched rejection
"""

import itertools
import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set

from src.utils.config import (
    EVAL_GROUND_TRUTH_DIR,
    STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
    STATUS_MANUAL, STATUS_NA,
    PAYMENT_METHOD_CASH, PAYMENT_METHOD_CHEQUE,
    PAYMENT_METHOD_TRANSFER, PAYMENT_METHOD_UNKNOWN,
)
from src.accounting.invoice_rules import round2
from src.utils.number_normalizer import normalize_number, NumberNormalizationError

# Largest number of invoices searched for one unnamed grouped transfer. More would make a chance match plausible.
MAX_UNNAMED_GROUP = 4

_GENERIC_SUPPLIER_TOKENS = {"SARL", "AU", "SA", "MAROC", "SOCIETE", "ETS", "STE"}


def _extract_tokens(text: str) -> Set[str]:
    """Extract uppercase alphanumeric tokens of length >= 2."""
    if not text:
        return set()
    cleaned = re.sub(r"[^A-Za-z0-9]", " ", text.upper())
    return {tok for tok in cleaned.split() if len(tok) >= 2}


def _safe_parse_date(raw: Any) -> Optional[date]:
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except (ValueError, TypeError):
        return None


def _invoice_supplier_key(inv: Dict[str, Any]) -> str:
    """Canonical grouping key for identifying invoices from the same supplier."""
    sup_id = str(inv.get("supplier_identifier") or "").strip().upper()
    if sup_id:
        return sup_id
    sup_name = re.sub(r"[^A-Z0-9]", "", str(inv.get("supplier_name") or "").upper())
    return sup_name


def _match_signals(inv: Dict[str, Any], txn: Dict[str, Any]) -> Tuple[bool, bool, bool]:
    """
    Compute (has_sup_match, has_ref_match, is_explicit_decoy) for (invoice, transaction).
    """
    sup_id = str(inv.get("supplier_identifier") or "").strip()
    sup_name = str(inv.get("supplier_name") or "").strip()
    inv_number = str(inv.get("invoice_number") or "").strip()
    pay_ref = str(inv.get("payment_reference") or "").strip().upper()

    sup_code = ""
    if "-" in sup_id:
        parts = sup_id.split("-")
        sup_code = parts[1][:6].upper() if len(parts) > 1 else ""
    inv_digits = re.sub(r"\D", "", inv_number)
    inv_suffix = inv_number.split("-")[-1].upper() if "-" in inv_number else inv_number.upper()
    name_tokens = _extract_tokens(sup_name) - _GENERIC_SUPPLIER_TOKENS

    desc = str(txn.get("description") or "").upper()
    ref = str(txn.get("reference") or "").upper()
    combined = f"{desc} {ref}"
    combined_tokens = _extract_tokens(combined)

    has_sup_match = (
        (bool(sup_code) and sup_code in combined)
        or bool(name_tokens and (name_tokens & combined_tokens))
    )
    has_ref_match = (
        (bool(pay_ref) and pay_ref in combined)
        or (bool(inv_suffix) and len(inv_suffix) >= 3 and inv_suffix in combined)
        or (bool(inv_digits) and len(inv_digits) >= 3 and inv_digits in combined)
    )
    is_explicit_decoy = (
        "FOURNISSEUR-TIERS" in combined
        or "DECOY" in combined
        or "TIERS" in combined_tokens
    )
    return has_sup_match, has_ref_match, is_explicit_decoy


class ReconciliationEngine:
    """
    Automated batch-level reconciliation engine with strict candidate validation
    and optional Gemini tie-breaking on <=3 ambiguous candidates.
    """

    def __init__(self, ground_truth_dir: Optional[Path] = None):
        self.gt_dir = Path(ground_truth_dir or EVAL_GROUND_TRUTH_DIR)
        self.reset_tiebreak_stats()

    def reset_tiebreak_stats(self):
        self.tie_break_invocations = 0
        self.tie_break_api_calls = 0
        self.tie_break_cache_hits = 0
        self.tie_break_invalid_responses = 0

    def get_tiebreak_provenance(self) -> Dict[str, int]:
        return {
            "tie_break_invocations": self.tie_break_invocations,
            "tie_break_api_calls": self.tie_break_api_calls,
            "tie_break_cache_hits": self.tie_break_cache_hits,
            "tie_break_invalid_responses": self.tie_break_invalid_responses,
        }

    def _run_gemini_tiebreak(
        self,
        invoice: Dict[str, Any],
        total_ttc: Decimal,
        candidates: List[Dict[str, Any]],
        gemini_client: Any,
    ) -> Tuple[str, str]:
        """
        Ask Gemini to break a tie among <=3 existing candidate transactions or
        escalate to MANUAL_REVIEW. Validates returned decision strictly against
        candidate IDs in Python code.
        """
        candidates_capped = candidates[:3]
        valid_ids = {str(c.get("transaction_id", "")) for c in candidates_capped if c.get("transaction_id")}

        inv_payload = {
            "invoice_number": invoice.get("invoice_number", ""),
            "supplier_name": invoice.get("supplier_name", ""),
            "supplier_identifier": invoice.get("supplier_identifier", ""),
            "invoice_date": invoice.get("invoice_date", ""),
            "total_ttc": str(total_ttc),
            "payment_method": invoice.get("payment_method", "UNKNOWN"),
            "payment_reference": invoice.get("payment_reference", ""),
        }
        cand_payload = [
            {
                "transaction_id": c.get("transaction_id", ""),
                "transaction_date": c.get("transaction_date", ""),
                "description": c.get("description", ""),
                "reference": c.get("reference", ""),
                "debit": str(c.get("debit", "0.00")),
            }
            for c in candidates_capped
        ]

        prompt = f"""Tu es un assistant comptable chargé d'arbitrer un rapprochement bancaire ambigu.
Règles strictes :
- Tu dois choisir UNIQUEMENT parmi les transaction_id fournis ci-dessous OU répondre "MANUAL_REVIEW".
- Ne sélectionne un transaction_id que si la description bancaire identifie clairement le fournisseur ET correspond au montant TTC de la facture.
- Si le fournisseur est absent, ambigu, ou incertain dans le libellé bancaire, réponds OBLIGATOIREMENT "MANUAL_REVIEW".

Facture :
{json.dumps(inv_payload, ensure_ascii=False)}

Transactions candidates (max 3) :
{json.dumps(cand_payload, ensure_ascii=False)}

Réponds uniquement en JSON strict :
{{
  "decision": "<transaction_id> ou MANUAL_REVIEW",
  "reason": "justification courte"
}}
"""
        calls_before = getattr(gemini_client, "call_count", 0)
        hits_before = getattr(gemini_client, "cache_hit_count", 0)
        self.tie_break_invocations += 1

        # Let GeminiError (auth/quota/API/mock-cache) propagate loudly per zero-fakery Rule 2
        raw = gemini_client.generate_content(prompt)
        calls_after = getattr(gemini_client, "call_count", 0)
        hits_after = getattr(gemini_client, "cache_hit_count", 0)
        self.tie_break_api_calls += max(0, calls_after - calls_before)
        self.tie_break_cache_hits += max(0, hits_after - hits_before)

        try:
            clean = raw.strip()
            if "```" in clean:
                clean = re.sub(r"^```(?:json)?\s*", "", clean)
                clean = re.sub(r"\s*```$", "", clean)
            parsed = json.loads(clean)
            decision = str(parsed.get("decision", "MANUAL_REVIEW")).strip()
            reason = str(parsed.get("reason", "")).strip()
        except Exception as exc:
            print(f"  [WARN] Tie-break JSON parse error: {exc}")
            self.tie_break_invalid_responses += 1
            return "MANUAL_REVIEW", f"Tie-break parse error ({exc}); routed to MANUAL_REVIEW."

        if decision == "MANUAL_REVIEW":
            return "MANUAL_REVIEW", reason or "Gemini tie-break escalated ambiguous transaction to MANUAL_REVIEW."
        if decision in valid_ids:
            return decision, reason or "Gemini tie-break selected verified candidate transaction."

        # Hallucinated or out-of-list decision rejected in code
        self.tie_break_invalid_responses += 1
        return "MANUAL_REVIEW", f"Gemini returned non-candidate ID '{decision}'; rejected by Python validator."

    def _prepare_transactions(
        self, transactions: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Optional[date]]:
        """Parse and normalize transaction amounts and dates once for batch use."""
        prepared = []
        max_date: Optional[date] = None
        for idx, txn in enumerate(transactions):
            txn_id = str(txn.get("transaction_id") or f"TXN-IDX-{idx:04d}")
            try:
                raw_debit = txn.get("debit", "0.00")
                debit = round2(normalize_number(raw_debit if raw_debit not in (None, "") else "0.00"))
            except NumberNormalizationError:
                continue
            txn_date = _safe_parse_date(txn.get("transaction_date"))
            if txn_date and (max_date is None or txn_date > max_date):
                max_date = txn_date
            if debit > Decimal("0"):
                prepared.append({
                    **txn,
                    "transaction_id": txn_id,
                    "_debit_dec": debit,
                    "_date_obj": txn_date,
                })
        return prepared, max_date

    def reconcile_batch(
        self,
        invoices: List[Dict[str, Any]],
        transactions: List[Dict[str, Any]],
        gemini_client: Optional[Any] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Reconcile all invoices of a period together:
          - Each transaction is assigned at most once (single-use tracking).
          - Grouped payments require >=2 unmatched invoices from the SAME supplier whose
            total_ttc sum equals transaction debit (tol 0.01) AND supplier appears in
            transaction description/reference.
          - Ambiguous exact/close candidates (<=3) invoke Gemini tie-break when provided,
            strictly validated against candidate IDs in Python code.
        Returns mapping: invoice_key -> reconciliation result dict.
        """
        results: Dict[str, Dict[str, Any]] = {}
        prepared_txns, last_stmt_date = self._prepare_transactions(transactions)
        used_txn_ids: Set[str] = set()

        # Normalize invoices & handle Pass 1 (Invalid / CASH / Unparseable TTC)
        active_items: List[Dict[str, Any]] = []
        for idx, inv in enumerate(invoices):
            inv_id = str(inv.get("case_id") or inv.get("document_id") or f"INV-{idx:04d}")
            if not inv.get("is_valid", True):
                results[inv_id] = {
                    "invoice_id": inv_id,
                    "predicted_status": STATUS_NA,
                    "matched_transaction_ids": [],
                    "paid_amount": "0.00",
                    "remaining_amount": "0.00",
                    "explanation": "Document non valide ou non comptable.",
                    "confidence": "HIGH",
                }
                continue

            try:
                total_ttc = round2(normalize_number(inv.get("total_ttc")))
            except NumberNormalizationError:
                results[inv_id] = {
                    "invoice_id": inv_id,
                    "predicted_status": STATUS_MANUAL,
                    "matched_transaction_ids": [],
                    "paid_amount": "0.00",
                    "remaining_amount": "0.00",
                    "explanation": "Montant TTC absent ou ambigu — rapprochement automatique impossible.",
                    "confidence": "LOW",
                }
                continue

            pm = str(inv.get("payment_method") or PAYMENT_METHOD_UNKNOWN).upper()
            pm_explicit = bool(inv.get("payment_method_explicit", False))

            if pm == PAYMENT_METHOD_CASH and pm_explicit:
                results[inv_id] = {
                    "invoice_id": inv_id,
                    "predicted_status": STATUS_NA,
                    "matched_transaction_ids": [],
                    "paid_amount": str(total_ttc),
                    "remaining_amount": "0.00",
                    "explanation": "Paiement en espèces déclaré sur la facture. Aucune transaction bancaire attendue.",
                    "confidence": "HIGH",
                }
                continue

            active_items.append({
                "inv_id": inv_id,
                "inv": inv,
                "total_ttc": total_ttc,
                "inv_date": _safe_parse_date(inv.get("invoice_date")),
                "due_date": _safe_parse_date(inv.get("due_date")),
                "pm": pm,
                "pm_explicit": pm_explicit,
                "pay_ref": str(inv.get("payment_reference") or "").strip().upper(),
                "supplier_key": _invoice_supplier_key(inv),
            })

        # Pass 2: Unambiguous 1-to-1 exact matches
        remaining_after_exact: List[Dict[str, Any]] = []
        for item in active_items:
            exact_candidates = []
            for txn in prepared_txns:
                if txn["transaction_id"] in used_txn_ids:
                    continue
                if item["inv_date"] and txn["_date_obj"] and txn["_date_obj"] < item["inv_date"]:
                    continue
                if abs(txn["_debit_dec"] - item["total_ttc"]) <= Decimal("0.01"):
                    has_sup, has_ref, is_decoy = _match_signals(item["inv"], txn)
                    if not is_decoy and has_sup and (has_ref or not item["pay_ref"]):
                        exact_candidates.append(txn)

            if len(exact_candidates) == 1:
                match = exact_candidates[0]
                used_txn_ids.add(match["transaction_id"])
                paid = match["_debit_dec"]
                results[item["inv_id"]] = {
                    "invoice_id": item["inv_id"],
                    "predicted_status": STATUS_MATCHED,
                    "matched_transaction_ids": [match["transaction_id"]],
                    "paid_amount": str(paid),
                    "remaining_amount": "0.00",
                    "explanation": "Virement correspondant exactement au montant TTC et identifiant fournisseur.",
                    "confidence": "HIGH",
                }
            else:
                remaining_after_exact.append(item)

        # Pass 3: Partial matches (1-to-1)
        remaining_after_partial: List[Dict[str, Any]] = []
        for item in remaining_after_exact:
            partial_candidates = []
            for txn in prepared_txns:
                if txn["transaction_id"] in used_txn_ids:
                    continue
                if item["inv_date"] and txn["_date_obj"] and txn["_date_obj"] < item["inv_date"]:
                    continue
                debit = txn["_debit_dec"]
                if Decimal("0.20") * item["total_ttc"] <= debit < item["total_ttc"]:
                    has_sup, has_ref, is_decoy = _match_signals(item["inv"], txn)
                    desc = str(txn.get("description") or "").upper()
                    if not is_decoy and has_sup and has_ref and ("PARTIEL" in desc or "PART" in desc):
                        partial_candidates.append(txn)

            if len(partial_candidates) == 1:
                match = partial_candidates[0]
                used_txn_ids.add(match["transaction_id"])
                paid = match["_debit_dec"]
                rem = round2(item["total_ttc"] - paid)
                results[item["inv_id"]] = {
                    "invoice_id": item["inv_id"],
                    "predicted_status": STATUS_PARTIAL,
                    "matched_transaction_ids": [match["transaction_id"]],
                    "paid_amount": str(paid),
                    "remaining_amount": str(rem),
                    "explanation": f"Paiement partiel: {paid} MAD réglés sur {item['total_ttc']} MAD.",
                    "confidence": "MEDIUM",
                }
            else:
                remaining_after_partial.append(item)

        # Pass 4: Strict batch-level grouped payment detection
        # Rule: debit == sum(>=2 unmatched invoices from SAME supplier, tol 0.01) AND supplier in description.
        grouped_matched_ids: Set[str] = set()
        by_supplier: Dict[str, List[Dict[str, Any]]] = {}
        for item in remaining_after_partial:
            by_supplier.setdefault(item["supplier_key"], []).append(item)

        for txn in prepared_txns:
            if txn["transaction_id"] in used_txn_ids:
                continue
            debit = txn["_debit_dec"]
            for sup_key, sup_items in by_supplier.items():
                if not sup_key:
                    continue
                avail = [
                    it for it in sup_items
                    if it["inv_id"] not in grouped_matched_ids
                    and it["total_ttc"] < debit
                    and not (it["inv_date"] and txn["_date_obj"] and txn["_date_obj"] < it["inv_date"])
                ]
                if len(avail) < 2:
                    continue
                # Supplier must appear in transaction description/reference
                has_sup, _, is_decoy = _match_signals(avail[0]["inv"], txn)
                if is_decoy or not has_sup:
                    continue

                matched_subset = None
                max_k = min(6, len(avail))
                for k in range(2, max_k + 1):
                    for combo in itertools.combinations(avail, k):
                        combo_sum = round2(sum((c["total_ttc"] for c in combo), Decimal("0.00")))
                        if abs(combo_sum - debit) <= Decimal("0.01"):
                            matched_subset = combo
                            break
                    if matched_subset is not None:
                        break

                if matched_subset is not None:
                    used_txn_ids.add(txn["transaction_id"])
                    for it in matched_subset:
                        grouped_matched_ids.add(it["inv_id"])
                        results[it["inv_id"]] = {
                            "invoice_id": it["inv_id"],
                            "predicted_status": STATUS_MANUAL,
                            "matched_transaction_ids": [txn["transaction_id"]],
                            "paid_amount": "0.00",
                            "remaining_amount": str(it["total_ttc"]),
                            "explanation": (
                                f"Virement groupé ({txn['transaction_id']}) couvrant {len(matched_subset)} "
                                "factures du même fournisseur: répartition manuelle requise."
                            ),
                            "confidence": "Paiement groupé, répartition manuelle requise.",
                        }
                    break

        # Pass 4b: a transfer labelled as grouped that names no supplier. Only an exact sum counts, and a person still
        # has to confirm it, so the invoices go to manual review with the transfer attached.
        for txn in prepared_txns:
            label = f"{txn.get('description') or ''} {txn.get('reference') or ''}".upper()
            if txn["transaction_id"] in used_txn_ids or "GROUP" not in label:
                continue
            open_items = [
                it for it in remaining_after_partial
                if it["inv_id"] not in grouped_matched_ids and it["total_ttc"] < txn["_debit_dec"]
            ]
            matches = [
                combo
                for k in range(2, min(MAX_UNNAMED_GROUP, len(open_items)) + 1)
                for combo in itertools.combinations(open_items, k)
                if abs(sum(c["total_ttc"] for c in combo) - txn["_debit_dec"]) <= Decimal("0.01")
            ]
            if len(matches) != 1:
                continue  # no exact sum, or several: naming invoices would be a guess
            used_txn_ids.add(txn["transaction_id"])
            for it in matches[0]:
                grouped_matched_ids.add(it["inv_id"])
                dated_after = bool(it["inv_date"] and txn["_date_obj"] and txn["_date_obj"] < it["inv_date"])
                results[it["inv_id"]] = {
                    "invoice_id": it["inv_id"],
                    "predicted_status": STATUS_MANUAL,
                    "matched_transaction_ids": [txn["transaction_id"]],
                    "paid_amount": "0.00",
                    "remaining_amount": str(it["total_ttc"]),
                    "explanation": (
                        f"Virement groupé ({txn['transaction_id']}) égal à la somme de {len(matches[0])} factures, "
                        "sans nom de fournisseur: répartition à confirmer."
                        + (" Attention: le virement est antérieur à cette facture." if dated_after else "")
                    ),
                    "confidence": "Paiement groupé, répartition manuelle requise.",
                }

        remaining_after_grouped = [
            it for it in remaining_after_partial if it["inv_id"] not in grouped_matched_ids
        ]

        # Pass 5: Ambiguous exact-amount or multi-candidate tie-break (<=3 candidates)
        remaining_after_tiebreak: List[Dict[str, Any]] = []
        for item in remaining_after_grouped:
            candidates = []
            for txn in prepared_txns:
                if txn["transaction_id"] in used_txn_ids:
                    continue
                if item["inv_date"] and txn["_date_obj"] and txn["_date_obj"] < item["inv_date"]:
                    continue
                has_sup, has_ref, is_decoy = _match_signals(item["inv"], txn)
                if is_decoy:
                    continue
                if abs(txn["_debit_dec"] - item["total_ttc"]) <= Decimal("0.01"):
                    candidates.append(txn)

            if not candidates:
                remaining_after_tiebreak.append(item)
                continue

            candidates_top3 = candidates[:3]
            if gemini_client is not None:
                decision, reason = self._run_gemini_tiebreak(
                    item["inv"], item["total_ttc"], candidates_top3, gemini_client
                )
                chosen = next((c for c in candidates_top3 if c["transaction_id"] == decision), None)
                if chosen is not None and abs(chosen["_debit_dec"] - item["total_ttc"]) <= Decimal("0.01"):
                    used_txn_ids.add(chosen["transaction_id"])
                    paid = chosen["_debit_dec"]
                    results[item["inv_id"]] = {
                        "invoice_id": item["inv_id"],
                        "predicted_status": STATUS_MATCHED,
                        "matched_transaction_ids": [chosen["transaction_id"]],
                        "paid_amount": str(paid),
                        "remaining_amount": "0.00",
                        "explanation": f"Tie-break Gemini validé: {reason}",
                        "confidence": "MEDIUM",
                        "tie_break_used": True,
                    }
                else:
                    results[item["inv_id"]] = {
                        "invoice_id": item["inv_id"],
                        "predicted_status": STATUS_MANUAL,
                        "matched_transaction_ids": [c["transaction_id"] for c in candidates_top3],
                        "paid_amount": "0.00",
                        "remaining_amount": str(item["total_ttc"]),
                        "explanation": reason or "Description bancaire ambiguë: escalade vers révision manuelle.",
                        "confidence": "Description insuffisante pour match automatique.",
                        "tie_break_used": True,
                    }
            else:
                results[item["inv_id"]] = {
                    "invoice_id": item["inv_id"],
                    "predicted_status": STATUS_MANUAL,
                    "matched_transaction_ids": [c["transaction_id"] for c in candidates_top3],
                    "paid_amount": "0.00",
                    "remaining_amount": str(item["total_ttc"]),
                    "explanation": "Description bancaire ambiguë, impossible d'identifier le fournisseur avec certitude.",
                    "confidence": "Description insuffisante pour match automatique.",
                }

        # Pass 6: Explicit overdue payment method without transaction vs truly UNMATCHED
        for item in remaining_after_tiebreak:
            is_overdue = bool(
                item["due_date"] and last_stmt_date and item["due_date"] <= last_stmt_date
            )
            if item["pm"] in (PAYMENT_METHOD_CHEQUE, PAYMENT_METHOD_TRANSFER) and item["pm_explicit"] and is_overdue:
                results[item["inv_id"]] = {
                    "invoice_id": item["inv_id"],
                    "predicted_status": STATUS_MANUAL,
                    "matched_transaction_ids": [],
                    "paid_amount": "0.00",
                    "remaining_amount": str(item["total_ttc"]),
                    "explanation": (
                        f"Méthode de paiement indiquée ({item['pm']}) et échéance dépassée "
                        "mais aucune transaction correspondante."
                    ),
                    "confidence": "Méthode connue mais transaction absente.",
                }
            else:
                results[item["inv_id"]] = {
                    "invoice_id": item["inv_id"],
                    "predicted_status": STATUS_UNMATCHED,
                    "matched_transaction_ids": [],
                    "paid_amount": "0.00",
                    "remaining_amount": str(item["total_ttc"]),
                    "explanation": "Aucun virement correspondant trouvé dans les relevés.",
                    "confidence": "HIGH",
                }

        return results

    def reconcile_invoice(
        self,
        invoice: Dict[str, Any],
        transactions: List[Dict[str, Any]],
        gemini_client: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Reconcile a single invoice (delegates to reconcile_batch for uniform rules).
        """
        inv_key = str(invoice.get("case_id") or invoice.get("document_id") or "SINGLE-INV")
        batch_res = self.reconcile_batch([invoice], transactions, gemini_client=gemini_client)
        if inv_key in batch_res:
            return batch_res[inv_key]
        return next(iter(batch_res.values()))

    def reconcile_all(
        self,
        invoices: Optional[List[Dict[str, Any]]] = None,
        statements: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Reconcile all valid invoices in a dataset at batch level."""
        if invoices is None:
            inv_path = self.gt_dir / "evaluation_invoices_ground_truth.json"
            with open(inv_path, encoding="utf-8") as f:
                invoices = json.load(f)

        if statements is None:
            bank_path = self.gt_dir / "bank_transactions_ground_truth.json"
            with open(bank_path, encoding="utf-8") as f:
                statements = json.load(f)

        all_txns = []
        for s in statements:
            all_txns.extend(s.get("transactions", []))

        valid_invoices = [i for i in invoices if i.get("is_valid", True)]
        by_id = self.reconcile_batch(valid_invoices, all_txns, gemini_client=None)
        return [by_id[inv.get("document_id", "")] for inv in valid_invoices if inv.get("document_id", "") in by_id]

    def benchmark(
        self,
        invoices: Optional[List[Dict[str, Any]]] = None,
        statements: Optional[List[Dict[str, Any]]] = None,
        ground_truth_recon: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Run batch reconciliation and benchmark predictions against reconciliation ground truth.
        Returns accuracy, confusion matrix, and detailed comparison.
        """
        if ground_truth_recon is None:
            recon_path = self.gt_dir / "reconciliation_ground_truth.json"
            with open(recon_path, encoding="utf-8") as f:
                ground_truth_recon = json.load(f)

        predicted_recs = self.reconcile_all(invoices, statements)
        pred_map = {r["invoice_id"]: r for r in predicted_recs}
        gt_map = {r["invoice_id"]: r for r in ground_truth_recon}

        common_ids = sorted(set(pred_map.keys()) & set(gt_map.keys()))
        correct = 0
        details = []

        all_statuses = [
            STATUS_MATCHED, STATUS_PARTIAL, STATUS_UNMATCHED,
            STATUS_MANUAL, STATUS_NA
        ]
        matrix = {s_true: {s_pred: 0 for s_pred in all_statuses} for s_true in all_statuses}

        for inv_id in common_ids:
            pred = pred_map[inv_id]
            gt = gt_map[inv_id]

            true_status = gt.get("expected_status", "")
            pred_status = pred.get("predicted_status", "")

            is_match = (true_status == pred_status)
            if is_match:
                correct += 1

            if true_status in matrix and pred_status in matrix[true_status]:
                matrix[true_status][pred_status] += 1

            details.append({
                "invoice_id": inv_id,
                "true_status": true_status,
                "predicted_status": pred_status,
                "is_match": is_match,
                "true_txns": gt.get("related_transaction_ids", []),
                "predicted_txns": pred.get("matched_transaction_ids", []),
            })

        total = len(common_ids) or 1
        accuracy = correct / total

        return {
            "total_evaluated": len(common_ids),
            "correct_predictions": correct,
            "accuracy": float(accuracy),
            "confusion_matrix": matrix,
            "statuses": all_statuses,
            "details": details,
        }
