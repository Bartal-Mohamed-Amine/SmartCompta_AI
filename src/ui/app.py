"""
SmartCompta AI — Interactive Web Application (Gradio)
Provides an interactive demonstration dashboard and conversational assistant
for evaluating supplier invoices, verifying arithmetic, performing bank reconciliation,
and chatting directly with Google Gemini.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import gradio as gr

from src.utils.config import (
    PROJECT_ROOT, EVAL_GROUND_TRUTH_DIR, EVAL_INVOICE_PDF_DIR,
    EVAL_BANK_PDF_DIR, EVAL_OTHER_DIR, EXPORTS_DIR
)
from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.evaluation.comparative_benchmark import ComparativeBenchmark
from src.gemini.gemini_client import GeminiClient

pipeline = SmartComptaPipeline(gemini_client=GeminiClient(strict_mode=False))
benchmark_runner = ComparativeBenchmark(strict_mode=False)
gemini_client = pipeline.gemini

# Pre-load evaluation cases from mapping
mapping = benchmark_runner.mapping
all_transactions = benchmark_runner.extract_all_bank_statements()

CASE_CHOICES = []
DOC_MAP = {}
for case_id, info in sorted(mapping.items()):
    doc_id = info.get("document_id", "")
    scen = info.get("scenario_tag", "")
    label = f"{case_id} ({doc_id}) — {scen}"
    CASE_CHOICES.append(label)
    DOC_MAP[label] = (case_id, doc_id)


def get_doc_path(case_id: str, doc_id: str) -> Optional[Path]:
    anon_p = PROJECT_ROOT / "data" / "evaluation" / "anonymized_cases" / f"{case_id}.pdf"
    if anon_p.exists():
        return anon_p
    for d in [EVAL_INVOICE_PDF_DIR, EVAL_BANK_PDF_DIR, EVAL_OTHER_DIR]:
        matches = list(d.glob(f"*{doc_id}*.pdf"))
        if matches:
            return matches[0]
        p = d / f"{doc_id}.pdf"
        if p.exists():
            return p
    return None


def run_pipeline_demo(selected_case: str, uploaded_pdf):
    if uploaded_pdf is not None:
        file_path = Path(uploaded_pdf.name if hasattr(uploaded_pdf, "name") else str(uploaded_pdf))
        case_id = file_path.stem
    elif selected_case in DOC_MAP:
        case_id, doc_id = DOC_MAP[selected_case]
        file_path = get_doc_path(case_id, doc_id)
    else:
        return "Veuillez sélectionner un cas ou téléverser un fichier PDF.", "", "", ""

    if not file_path or not file_path.exists():
        return f"Fichier introuvable pour {case_id}", "", "", ""

    res = pipeline.process_case(case_id, file_path, all_transactions)

    # 1. Card Recognize
    rec = pipeline.recognize(file_path)
    conf_val = rec.get("ocr_confidence")
    conf_label = (
        "Heuristique ratio texte PDF (non OCR)"
        if rec.get("text_source") == "pdf_text_layer"
        else "Confiance moyenne OCR Tesseract"
    )
    conf_str = f"{conf_val:.1%}" if isinstance(conf_val, (int, float)) else "N/A"
    rec_md = f"""### 🏷️ 1. Reconnaissance du Document (Non-LLM)
- **Type Détecté :** `{rec.get('document_type')}`
- **{conf_label} :** `{conf_str}`
- **Statut Étape 1 :** `{rec.get('status')}`
"""
    if rec.get("refusal_reason"):
        rec_md += f"\n> **⚠️ Motif Refus / Escalade :** {rec.get('refusal_reason')}"

    # 2. Card Extract
    ext = res.get("extracted", {})
    if ext:
        ext_md = f"""### 📄 2. Extraction Structurée (Google Gemini)
- **Fournisseur :** `{ext.get('supplier_name', 'N/A')}`
- **N° Facture :** `{ext.get('invoice_number', 'N/A')}`
- **Date d'Émission :** `{ext.get('invoice_date', 'N/A')}`
- **Total HT :** `{ext.get('total_ht', 0)} MAD`
- **TVA :** `{ext.get('vat_amount', 0)} MAD` (Taux: `{ext.get('vat_rate', 0)}`)
- **Total TTC :** `{ext.get('total_ttc', 0)} MAD`
- **Mode de Paiement :** `{ext.get('payment_method', 'UNKNOWN')}` *(Explicite: {ext.get('payment_method_explicit', False)})*
"""
    else:
        ext_md = "### 📄 2. Extraction Structurée\n*Document refusé avant extraction (non-comptable ou illisible).*"

    # 3. Card Validate
    if ext:
        val = pipeline.validate(ext)
        status_icon = "✅" if val.get("is_valid") else "❌"
        val_md = f"""### ⚖️ 3. Validation Arithmétique & Cohérence
- **Statut :** {status_icon} `{val.get('status')}`
- **Contrôle $HT + TVA = TTC$ :** `{'VALIDE' if val.get('is_valid') else 'ANOMALIE ARITHMÉTIQUE'}`
"""
        if val.get("errors"):
            val_md += "\n**Erreurs détectées :**\n"
            for err in val.get("errors", []):
                val_md += f"- ⚠️ {err}\n"
    else:
        val_md = "### ⚖️ 3. Validation Arithmétique\n*Non applicable (document refusé).* "

    # 4. Card Reconcile
    recon = res.get("reconciliation", {})
    if recon:
        st = recon.get("predicted_status", "N/A")
        recon_icon = {
            "MATCHED": "🟢",
            "PARTIALLY_MATCHED": "🟡",
            "UNMATCHED": "⚪",
            "MANUAL_REVIEW": "🔴",
            "NOT_APPLICABLE": "🔵"
        }.get(st, "ℹ️")

        recon_md = f"""### 🏦 4. Rapprochement Bancaire Automatisé
- **Statut Prédit :** {recon_icon} `{st}`
- **Montant Réglé :** `{recon.get('paid_amount', 0)} MAD`
- **Reste à Payer :** `{recon.get('remaining_amount', 0)} MAD`
- **Transactions Liées :** `{', '.join(recon.get('matched_transaction_ids', [])) or 'Aucune'}`
- **Explication :** {recon.get('explanation', 'N/A')}
- **Confiance Rapprochement :** `{recon.get('confidence', 'MEDIUM')}`
"""
    else:
        recon_md = f"""### 🏦 4. Rapprochement Bancaire
- **Statut :** `{res.get('outcome')}`
- **Raison :** {res.get('refusal_reason', 'Document non éligible au rapprochement bancaire.')}
"""

    return rec_md, ext_md, val_md, recon_md


def chat_with_gemini(message: str, history: List[Tuple[str, str]]) -> str:
    """Conversational assistant querying Gemini with full accounting context."""
    system_prompt = """Tu es SmartCompta AI Assistant, l'assistant IA comptable expert pour l'entreprise Almadar Commerce.
Tu as accès aux 24 factures fournisseurs d'évaluation et aux 4 relevés bancaires (janvier à avril 2026).
Réponds avec précision, clarté et professionnalisme comptable en français.
Cite toujours les montants en MAD, les numéros de facture ou les références de transaction quand applicable.
Si une facture est en revue manuelle, explique pourquoi (ex: virement groupé, description ambiguë, absence de transaction).
Si un document présente une incohérence arithmétique, détaille l'écart HT + TVA != TTC."""

    context_summary = f"""Contexte comptable actuel :
- 24 cas d'évaluation (18 factures valides, 2 devis/BL non comptables, 2 factures avec erreurs arithmétiques, 2 scans illisibles).
- 4 relevés bancaires mensuels avec 34 transactions réelles en dirhams (MAD).
- Question posée par le jury ou l'utilisateur : {message}"""

    try:
        response = gemini_client.generate_content(
            prompt=f"{context_summary}\n\nRéponds à la question : {message}",
            system_instruction=system_prompt,
            temperature=0.2
        )
        return response
    except Exception as e:
        return f"Erreur lors de la communication avec l'assistant Gemini : {e}"


def get_benchmark_table():
    results_path = PROJECT_ROOT / "results" / "benchmark_results.json"
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            res = json.load(f)
    else:
        cb = ComparativeBenchmark(strict_mode=False)
        res = cb.run_all()

    confs = res.get("configurations", {})
    full = confs.get("full_pipeline", {})
    base = confs.get("gemini_baseline", {})
    abla = confs.get("ablation_pipeline", {})

    table_md = f"""| Configuration | Cas Traités (/24) | Refus Invalides (/6) | Précision Rapprochement (/18) |
| :--- | :---: | :---: | :---: |
| **SmartCompta AI (Pipeline Complet)** | **{full.get('e2e_correct_cases', 0)}/24 ({full.get('e2e_accuracy', 0.0):.1%})** | **{full.get('invalid_correctly_refused', 0)}/6 ({full.get('invalid_refusal_rate', 0.0):.1%})** | **{full.get('reconciliation_accuracy', 0.0):.1%}** |
| **Ablation (Sans validation)** | {abla.get('e2e_correct_cases', 0)}/24 ({abla.get('e2e_accuracy', 0.0):.1%}) | {abla.get('invalid_correctly_refused', 0)}/6 ({abla.get('invalid_refusal_rate', 0.0):.1%}) | {abla.get('reconciliation_accuracy', 0.0):.1%} |
| **Gemini-Alone Baseline** | {base.get('e2e_correct_cases', 0)}/24 ({base.get('e2e_accuracy', 0.0):.1%}) | {base.get('invalid_correctly_refused', 0)}/6 ({base.get('invalid_refusal_rate', 0.0):.1%}) | {base.get('reconciliation_accuracy', 0.0):.1%} |

### 🎯 Comparaison aux Objectifs de l'Annexe A (Item 7) :
- **Cible Cas traités de bout en bout (>= 20/24) :** {full.get('e2e_correct_cases', 0)}/24
- **Cible Refus des documents invalides (>= 5/6) :** {full.get('invalid_correctly_refused', 0)}/6
- **Surpassement de la Baseline Gemini :** {'OUI' if full.get('e2e_accuracy', 0) > base.get('e2e_accuracy', 0) else 'NON'}
"""
    return table_md


def create_ui():
    with gr.Blocks(title="SmartCompta AI — Démonstration") as demo:
        gr.Markdown("""# 📊 SmartCompta AI — Assistant Comptable & Rapprochement Bancaire
**Université Internationale de Rabat (UIR) — 4ème Année Intelligence Artificielle**  
**Auteurs :** Bartal Mohamed Amine · Guelzim Ali | **Projet :** SmartCompta AI (Annexe A)
""")

        with gr.Tabs():
            # Onglet 1: Démonstration des 5 Capacités
            with gr.TabItem("🚀 Démonstration 10-Minutes (Les 5 Capacités)"):
                gr.Markdown("Sélectionnez un document d'évaluation ou téléversez un PDF pour observer le traitement en direct.")
                with gr.Row():
                    with gr.Column(scale=1):
                        case_dropdown = gr.Dropdown(
                            choices=CASE_CHOICES,
                            value=CASE_CHOICES[0] if CASE_CHOICES else None,
                            label="1. Choisir un cas d'évaluation (24 cas préparés)"
                        )
                        pdf_upload = gr.File(label="Ou téléverser une facture PDF", file_types=[".pdf"])
                        btn_run = gr.Button("⚡ Lancer le Pipeline Complet", variant="primary")

                    with gr.Column(scale=2):
                        with gr.Row():
                            out_rec = gr.Markdown("### 🏷️ 1. Reconnaissance")
                            out_val = gr.Markdown("### ⚖️ 3. Validation Arithmétique")
                        with gr.Row():
                            out_ext = gr.Markdown("### 📄 2. Extraction Structurée")
                            out_recon = gr.Markdown("### 🏦 4. Rapprochement Bancaire")

                btn_run.click(
                    fn=run_pipeline_demo,
                    inputs=[case_dropdown, pdf_upload],
                    outputs=[out_rec, out_ext, out_val, out_recon]
                )

            # Onglet 2: Parler directement avec Gemini
            with gr.TabItem("💬 Parler Directement à Gemini (Assistant Vocal / Chat)"):
                gr.Markdown("""### 🤖 Assistant Comptable IA Conversationnel
Posez directement vos questions à Google Gemini sur les factures, les anomalies ou les relevés bancaires.""")
                gr.ChatInterface(
                    fn=chat_with_gemini,
                    examples=[
                        "Peux-tu m'expliquer pourquoi la facture EVAL-INV-TECHMA-TEC-202601-1409 est rapprochée en EXACT_MATCH ?",
                        "Pourquoi la facture EVAL-INV-FOURN9-FOU-202601-4752 est-elle en revue manuelle ?",
                        "Quelle est l'incohérence arithmétique sur la facture EVAL-INCONS-001 ?",
                        "Quels sont les paiements par virement dans le relevé de janvier 2026 ?",
                        "Quel est le reste à payer sur la facture partielle PROFORMA ?"
                    ]
                )

            # Onglet 3: Benchmark et Métriques
            with gr.TabItem("📈 Benchmark Comparatif & Annexe A"):
                gr.Markdown("### Résultats de l'Évaluation Expérimentale (Protocole Annexe A, Items 7 & 8)")
                bench_md = gr.Markdown(value=get_benchmark_table)
                btn_refresh = gr.Button("🔄 Réactualiser les Mesures")
                btn_refresh.click(fn=get_benchmark_table, outputs=[bench_md])

    return demo


def launch_app(share: bool = False, server_port: int = 7860):
    demo = create_ui()
    demo.launch(share=share, server_port=server_port)


if __name__ == "__main__":
    launch_app(share=False)
