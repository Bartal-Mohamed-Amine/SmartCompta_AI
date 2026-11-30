"""
SmartCompta AI — Training Dataset Generator
Generates synthetic text samples for TF-IDF + Logistic Regression classifier.
Target classes: INVOICE, BANK_STATEMENT, OTHER
Anti-leakage: uses separate template families from evaluation dataset.
"""

import random
from typing import List, Dict, Any

from src.utils.config import TRAINING_CLASSES, NUM_TRAINING_PER_CLASS
from src.utils.ids import make_training_id


# ─── INVOICE Text Templates ───────────────────────────────────────────────────

INVOICE_TEMPLATES = [
    # Template family A: formal
    lambda s, r: f"""FACTURE
N° {s['inv_num']}
Date : {s['date']}
Fournisseur : {s['supplier']}
Client : {s['client']}
Description : {s['desc']}
Quantité : {s['qty']} | Prix unitaire HT : {s['price']} MAD
Total HT : {s['ht']} MAD
TVA {s['vat_pct']}% : {s['vat']} MAD
TOTAL TTC : {s['ttc']} MAD
Mode de règlement : {s['payment']}
Référence : {s['ref']}
Échéance : {s['due']}
""",
    # Template family B: compact
    lambda s, r: f"""Facture fournisseur {s['inv_num']} du {s['date']}
Émetteur: {s['supplier']} | Destinataire: {s['client']}
{s['desc']} x{s['qty']} à {s['price']} MAD
Sous-total HT: {s['ht']} MAD — TVA {s['vat_pct']}%: {s['vat']} MAD — NET TTC: {s['ttc']} MAD
Paiement: {s['payment']} | Réf: {s['ref']} | Échéance: {s['due']}
RC Fournisseur: {s['rc']}
""",
    # Template family C: table-style
    lambda s, r: f"""== FACTURE ==
Numéro facture: {s['inv_num']}
Fournisseur: {s['supplier']}
Adresse: {s['addr']}
RC: {s['rc']}
Client: {s['client']}
Date émission: {s['date']} | Date échéance: {s['due']}
-----------------------------------------
Désignation         Qté    PU HT    Total HT
{s['desc'][:20]:<20} {s['qty']:>5} {s['price']:>8} {s['ht']:>8}
-----------------------------------------
Total HT: {s['ht']} MAD
TVA {s['vat_pct']}%: {s['vat']} MAD
TOTAL TTC: {s['ttc']} MAD
Mode règlement: {s['payment']}
""",
    # Template family D: minimal
    lambda s, r: f"""FACTURE N° {s['inv_num']} — {s['date']}
{s['supplier']} → {s['client']}
Prestation: {s['desc']}
HT {s['ht']} | TVA {s['vat_pct']}% {s['vat']} | TTC {s['ttc']} MAD
Réf. {s['ref']} | Échéance {s['due']}
""",
    # Template family E: verbose
    lambda s, r: f"""SOCIÉTÉ {s['supplier']}
Registered Company No: {s['rc']}
Address: {s['addr']}

INVOICE / FACTURE
Invoice Number: {s['inv_num']}
Invoice Date: {s['date']}
Payment Due: {s['due']}

Billed To:
{s['client']}

Services Rendered / Prestations:
{s['desc']}
Quantity: {s['qty']} units at {s['price']} MAD per unit

SUBTOTAL (HT): {s['ht']} MAD
VAT ({s['vat_pct']}%): {s['vat']} MAD
TOTAL PAYABLE (TTC): {s['ttc']} MAD

Payment Method: {s['payment']}
Payment Reference: {s['ref']}
""",
]


# ─── BANK STATEMENT Text Templates ────────────────────────────────────────────

BANK_TEMPLATES = [
    # Template family A: standard
    lambda s, r: f"""RELEVÉ DE COMPTE
Banque: {s['bank']}
Titulaire: {s['holder']}
Compte: {s['account']}
Période: {s['period_start']} au {s['period_end']}
Devise: MAD
Solde d'ouverture: {s['opening']} MAD
-----------------------------------------
{s['transactions_text']}
-----------------------------------------
Solde de clôture: {s['closing']} MAD
""",
    # Template family B: compact
    lambda s, r: f"""Relevé bancaire — {s['bank']}
Compte {s['account']} — {s['holder']}
Du {s['period_start']} au {s['period_end']}
Solde initial: {s['opening']} MAD | Solde final: {s['closing']} MAD
{s['transactions_text']}
""",
    # Template family C: formal
    lambda s, r: f"""== RELEVÉ MENSUEL ==
Établissement: {s['bank']}
Numéro de compte: {s['account']}
Titulaire du compte: {s['holder']}
Mois: {s['period_start']}
Devise: Dirham Marocain (MAD)
Solde au {s['period_start']}: {s['opening']} MAD
Transactions du mois:
{s['transactions_text']}
Solde au {s['period_end']}: {s['closing']} MAD
""",
    # Template family D: minimal
    lambda s, r: f"""BANQUE {s['bank']} | Cpte {s['account']}
Titulaire: {s['holder']}
Période: {s['period_start']} - {s['period_end']}
Solde ouv.: {s['opening']} | Clôture: {s['closing']} MAD
{s['transactions_text']}
""",
    # Template family E: verbose
    lambda s, r: f"""STATEMENT OF ACCOUNT / RELEVÉ DE COMPTE
Bank: {s['bank']}
Account Holder: {s['holder']}
Account Number: {s['account']}
Statement Period: {s['period_start']} to {s['period_end']}
Currency: MAD (Moroccan Dirham)

Opening Balance: {s['opening']} MAD

TRANSACTIONS:
{s['transactions_text']}

Closing Balance: {s['closing']} MAD
""",
]


# ─── OTHER Document Text Templates ────────────────────────────────────────────

OTHER_TEMPLATES = [
    # Quotation / Devis
    lambda s, r: f"""DEVIS N° {s['num']}
Établi par: {s['supplier']}
Pour: {s['client']}
Date: {s['date']} | Valable jusqu'au: {s['valid']}
Désignation: {s['desc']}
Quantité estimée: {s['qty']}
Estimation HT: {s['ht']} MAD | TVA {s['vat_pct']}%: {s['vat']} MAD | TTC estimé: {s['ttc']} MAD
Ce devis est soumis à votre accord. Il ne constitue pas une facture.
Signature fournisseur: ___________
""",
    # Delivery Note
    lambda s, r: f"""BON DE LIVRAISON N° {s['num']}
Fournisseur: {s['supplier']}
Client: {s['client']}
Date livraison: {s['date']}
Bon de commande référence: {s['ref']}
Articles livrés:
{s['desc']} — Quantité: {s['qty']}
Reçu en bon état: OUI / NON
Signature réceptionneur: ___________
Ce document ne constitue pas une facture.
""",
    # Purchase Order
    lambda s, r: f"""BON DE COMMANDE N° {s['num']}
Acheteur: {s['client']}
Fournisseur: {s['supplier']}
Date commande: {s['date']}
Désignation: {s['desc']}
Quantité commandée: {s['qty']}
Prix unitaire indicatif: {s['price']} MAD
Montant estimé: {s['ht']} MAD HT
Délai de livraison souhaité: {s['delay']} jours
Bon de commande à valider avant exécution.
""",
    # Internal memo
    lambda s, r: f"""NOTE INTERNE
De: Direction {s['dept']}
À: Service Comptabilité
Objet: Validation paiement fournisseur {s['supplier']}
Date: {s['date']}
Référence dossier: {s['ref']}
Montant à approuver: {s['ht']} MAD HT
Remarques: {s['note']}
Validation: OUI / NON — Responsable: ___________
""",
    # Contract
    lambda s, r: f"""CONTRAT DE PRESTATION DE SERVICES
Entre: {s['supplier']} (Prestataire) et {s['client']} (Client)
Date de signature: {s['date']}
Durée du contrat: {s['duration']} mois
Objet: {s['desc']}
Montant mensuel: {s['price']} MAD HT par mois
Conditions générales: Paiement à {s['payment_days']} jours date de facture.
Ce contrat ne remplace pas les factures mensuelles correspondantes.
Lu et approuvé: ___________
""",
    # Certificate of compliance
    lambda s, r: f"""CERTIFICAT DE CONFORMITÉ
Émis par: {s['supplier']}
Pour: {s['client']}
Article / Service: {s['desc']}
Quantité contrôlée: {s['qty']}
Date de contrôle: {s['date']}
Résultat: CONFORME
Ce document atteste la conformité du produit livré.
Il ne constitue pas un justificatif de paiement ou une facture.
""",
]


# ─── Synthetic Data Pools ─────────────────────────────────────────────────────

TRAIN_SUPPLIERS = [
    "MAROC TECH SOLUTIONS", "SAHARA IMPORT EXPORT", "ATLAS DISTRIBUTION",
    "RIAD SERVICES SARL", "CASABLANCA LOGISTICS", "FLANDRE ELECTRONIQUE MA",
    "MAGHREB CONSULTING GROUP", "ORIENT EXPRESS COMMERCE", "ISTIQLAL INDUSTRIES",
    "ZEPHYR INFORMATIQUE", "NEPTUNE FOURNITURES", "OLYMPUS EQUIPEMENTS",
    "PRIMA DISTRIBUTION", "DELTA SERVICES PRO", "VERTEX SOLUTIONS",
    "ALPEX INTERNATIONAL", "BETA COMMERCE SARL", "GAMMA TECH INDUSTRIES",
]

TRAIN_CLIENTS = [
    "ENTREPRISE NADORI", "SOCIÉTÉ LALAMI FRÈRES", "GROUPE ALAMI HOLDING",
    "COMPAGNIE TAZI & ASSOCIÉS", "SOCIÉTÉ BENSOUDA COMMERCE", "ÉTABLISSEMENTS FILALI",
    "COOPÉRATIVE AMAZIGH", "SOCIÉTÉ ALAOUI IMPORT", "GROUPE BENKIRANE SA",
]

TRAIN_DESCS = [
    "Maintenance préventive équipements", "Fournitures de bureau et papeterie",
    "Transport et logistique", "Formation certifiante ISO", "Nettoyage industriel",
    "Conseil en gestion", "Développement informatique", "Publicité et marketing",
    "Gardiennage et sécurité", "Travaux de peinture", "Réparation matériel",
    "Abonnement logiciel ERP", "Audit qualité", "Expertise technique",
    "Services de traduction", "Impression et édition", "Restauration d'entreprise",
    "Fournitures médicales", "Équipements de protection", "Services juridiques",
]

TRAIN_BANKS = [
    "BANQUE CENTRALE DU MAROC", "BANQUE POPULAIRE RÉGION CENTRE",
    "ATTIJARIWAFA BANK", "BMCE BANK OF AFRICA", "CRÉDIT DU MAROC",
    "SOCIÉTÉ GÉNÉRALE MAROC", "CIH BANK", "CFG BANK",
]

TRAIN_BANK_DESCS = [
    "VIR SEPA FOURNISSEUR {ref}", "VIREMENT RECU {ref}",
    "REGLEMENT FACTURE {ref}", "CHEQUE N°{cheque}",
    "PRLV FOURNISSEUR {ref}", "FRAIS BANCAIRES",
    "VERSEMENT CLIENT {ref}", "VIREMENT ENTRANT {ref}",
    "DEPOT ESPECES", "COMMISSION VIREMENT",
    "REMISE CHEQUE {ref}", "FRAIS TENUE COMPTE",
    "COTISATION ASSURANCE", "INTERETS CREDITEURS",
]

ACCOUNTS = [f"MA40 {str(i).zfill(4)} {str(i*2).zfill(4)} 0000 1234 5678" for i in range(1, 50)]

MONTHS_FR_FULL = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre"
]

DEPARTMENTS = ["Achats", "Finance", "Direction Générale", "Logistique", "Commercial"]


def _rand_amount(rng: random.Random, lo: int = 100, hi: int = 50000) -> str:
    return f"{rng.randint(lo, hi):,}".replace(",", " ")


def _rand_date(rng: random.Random, year: int = 2026) -> str:
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return f"{d:02d}/{m:02d}/{year}"


def _rand_inv_num(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"


def _rand_vat(rng: random.Random) -> tuple:
    rates = [7, 10, 14, 20]
    pct = rng.choice(rates)
    ht = rng.randint(500, 40000)
    vat = round(ht * pct / 100, 2)
    ttc = ht + vat
    return str(ht), str(pct), str(round(vat, 2)), str(round(ttc, 2))


def _make_transaction_lines(rng: random.Random, n: int = None) -> str:
    if n is None:
        n = rng.randint(3, 10)
    lines = []
    for _ in range(n):
        desc = rng.choice(TRAIN_BANK_DESCS).format(
            ref=f"REF{rng.randint(1000,9999)}",
            cheque=rng.randint(100000, 999999)
        )
        debit = _rand_amount(rng, 100, 20000) if rng.random() > 0.4 else ""
        credit = _rand_amount(rng, 1000, 80000) if not debit and rng.random() > 0.3 else ""
        balance = _rand_amount(rng, 10000, 200000)
        line = f"{_rand_date(rng)}  {desc:<35}  {debit:>12}  {credit:>12}  {balance:>12}"
        lines.append(line)
    return "\n".join(lines)


def _generate_invoice_sample(idx: int, rng: random.Random, template_idx: int) -> Dict[str, Any]:
    supplier = rng.choice(TRAIN_SUPPLIERS)
    client = rng.choice(TRAIN_CLIENTS)
    desc = rng.choice(TRAIN_DESCS)
    ht, vat_pct, vat, ttc = _rand_vat(rng)
    payments = ["Virement bancaire", "Chèque", "Espèces"]
    s = {
        "inv_num": _rand_inv_num(rng, supplier[:3].upper()),
        "date": _rand_date(rng),
        "due": _rand_date(rng),
        "supplier": supplier,
        "client": client,
        "desc": desc,
        "qty": str(rng.randint(1, 20)),
        "price": str(rng.randint(100, 5000)),
        "ht": ht,
        "vat_pct": vat_pct,
        "vat": vat,
        "ttc": ttc,
        "payment": rng.choice(payments),
        "ref": f"REF{rng.randint(10000, 99999)}",
        "rc": f"RC-{rng.randint(100000, 999999)}-CASABLANCA",
        "addr": f"{rng.randint(1, 200)} Rue {rng.choice(['Hassan II', 'Mohammed V', 'Zerktouni', 'Anfa'])}, Casablanca",
    }
    tmpl_fn = INVOICE_TEMPLATES[template_idx % len(INVOICE_TEMPLATES)]
    text = tmpl_fn(s, rng)
    return {
        "document_id": make_training_id("INVOICE", idx),
        "document_type": "INVOICE",
        "extracted_text": text.strip(),
        "source_template": f"TRAIN_INVOICE_T{template_idx % len(INVOICE_TEMPLATES) + 1}",
        "generation_metadata": {"supplier": supplier, "template_idx": template_idx},
    }


def _generate_bank_sample(idx: int, rng: random.Random, template_idx: int) -> Dict[str, Any]:
    bank = rng.choice(TRAIN_BANKS)
    holder = rng.choice(TRAIN_CLIENTS)
    account = rng.choice(ACCOUNTS)
    m = rng.randint(1, 12)
    year = rng.randint(2024, 2026)
    period_start = f"01/{m:02d}/{year}"
    period_end = f"28/{m:02d}/{year}"
    opening = _rand_amount(rng, 10000, 300000)
    closing = _rand_amount(rng, 10000, 300000)
    s = {
        "bank": bank,
        "holder": holder,
        "account": account,
        "period_start": period_start,
        "period_end": period_end,
        "opening": opening,
        "closing": closing,
        "transactions_text": _make_transaction_lines(rng, rng.randint(4, 12)),
    }
    tmpl_fn = BANK_TEMPLATES[template_idx % len(BANK_TEMPLATES)]
    text = tmpl_fn(s, rng)
    return {
        "document_id": make_training_id("BANK", idx),
        "document_type": "BANK_STATEMENT",
        "extracted_text": text.strip(),
        "source_template": f"TRAIN_BANK_T{template_idx % len(BANK_TEMPLATES) + 1}",
        "generation_metadata": {"bank": bank, "template_idx": template_idx},
    }


def _generate_other_sample(idx: int, rng: random.Random, template_idx: int) -> Dict[str, Any]:
    supplier = rng.choice(TRAIN_SUPPLIERS)
    client = rng.choice(TRAIN_CLIENTS)
    desc = rng.choice(TRAIN_DESCS)
    ht, vat_pct, vat, ttc = _rand_vat(rng)
    s = {
        "num": _rand_inv_num(rng, "DOC"),
        "supplier": supplier,
        "client": client,
        "desc": desc,
        "date": _rand_date(rng),
        "valid": _rand_date(rng),
        "qty": str(rng.randint(1, 50)),
        "price": str(rng.randint(100, 5000)),
        "ht": ht,
        "vat_pct": vat_pct,
        "vat": vat,
        "ttc": ttc,
        "ref": f"REF{rng.randint(10000, 99999)}",
        "delay": str(rng.choice([7, 14, 21, 30])),
        "note": "À traiter en urgence" if rng.random() > 0.5 else "Vérification préalable requise",
        "dept": rng.choice(DEPARTMENTS),
        "duration": str(rng.randint(3, 24)),
        "payment_days": str(rng.choice([30, 45, 60])),
    }
    tmpl_fn = OTHER_TEMPLATES[template_idx % len(OTHER_TEMPLATES)]
    text = tmpl_fn(s, rng)
    return {
        "document_id": make_training_id("OTHER", idx),
        "document_type": "OTHER",
        "extracted_text": text.strip(),
        "source_template": f"TRAIN_OTHER_T{template_idx % len(OTHER_TEMPLATES) + 1}",
        "generation_metadata": {"doc_type": template_idx % len(OTHER_TEMPLATES), "template_idx": template_idx},
    }


def build_training_dataset(seed: int, n_per_class: int = NUM_TRAINING_PER_CLASS) -> List[Dict[str, Any]]:
    """
    Generate training samples for all three classes.
    Returns a flat list of sample dicts.
    Anti-leakage: uses TRAIN_ prefixed IDs, separate template families.
    """
    rng = random.Random(seed + 5000)
    samples = []

    for i in range(n_per_class):
        samples.append(_generate_invoice_sample(i, rng, i))

    for i in range(n_per_class):
        samples.append(_generate_bank_sample(i, rng, i))

    for i in range(n_per_class):
        samples.append(_generate_other_sample(i, rng, i))

    # Shuffle for good measure
    rng.shuffle(samples)
    return samples
