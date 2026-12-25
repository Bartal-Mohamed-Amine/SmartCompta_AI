"""Process a mixed pile of documents: sort them, read the statements, then handle every invoice of the period."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.pipeline.smartcompta_pipeline import SmartComptaPipeline
from src.reporting import build_workbook

SUPPORTED = {".pdf"} | SmartComptaPipeline.IMAGE_EXTENSIONS


@dataclass
class FolderResult:
    cases: List[Dict[str, Any]]
    statements: List[Dict[str, Any]]
    statement_checks: Dict[str, Any]

    def save_workbook(self, path: Path) -> Path:
        return build_workbook(self.cases, path, self.statements, self.statement_checks)


def _first_date(statement: Dict[str, Any]) -> str:
    dates = [t.get("transaction_date") or "" for t in statement.get("transactions", [])]
    return min(dates, default="")


def process_documents(pipeline: SmartComptaPipeline, files: Iterable[Path]) -> FolderResult:
    """The classifier decides which files are bank statements; everything else goes through the invoice path."""
    statements, cases, used = [], [], set()
    for path in map(Path, files):
        recognized = pipeline.recognize(path)
        if recognized["status"] == "OK" and recognized["document_type"] == "BANK_STATEMENT":
            statements.append(pipeline.extract_bank_statement_full(path))
            continue
        # Two uploads can share a name (scan.pdf, scan.jpg): keep both.
        case_id = path.stem if path.stem not in used else path.name
        while case_id in used:
            case_id += "_"
        used.add(case_id)
        cases.append({"case_id": case_id, "pdf_path": path, "recognized": recognized})

    statements.sort(key=_first_date)
    transactions = [t for s in statements for t in s.get("transactions", [])]
    results = pipeline.process_batch(cases, transactions)
    return FolderResult(list(results.values()), statements, pipeline.validate_bank_statements(statements))


def list_documents(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUPPORTED)
