"""
Extract the final EVAL run from the executed Colab notebook into results/run_final/.

The run took place in Colab on the `eval-freeze` tag. Colab saved the notebook with its outputs, but
/content/results/run_final was never committed. This script copies what the notebook recorded, unchanged:
the benchmark log, the provenance block, the summary table and the three figures.
"""

import base64
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "SmartCompta_AI_Colab.ipynb"
OUT = ROOT / "results" / "run_final"


def _stream(cell) -> str:
    return "".join("".join(o.get("text", [])) for o in cell.get("outputs", []))


def main() -> int:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    bench = next(c for c in cells if "Running FINAL EVAL benchmark" in _stream(c))
    table = next(c for c in cells if "PROVENANCE:" in _stream(c))
    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "run_log.txt").write_text(_stream(bench), encoding="utf-8")

    text = _stream(table)
    provenance, _ = json.JSONDecoder().raw_decode(text[text.index("PROVENANCE:") + len("PROVENANCE:"):].lstrip())
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    html = next("".join(o["data"]["text/html"]) for o in table["outputs"] if "text/html" in o.get("data", {}))
    header = [h for h in re.findall(r"<th(?:\s[^>]*)?>(.*?)</th>", html.split("</thead>")[0], re.S) if h.strip()]
    body = html[html.index("<tbody>"):html.index("</tbody>")]
    rows = [re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S) for tr in body.split("</tr>") if "<td" in tr]
    with open(OUT / "summary_table.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])

    images = [o["data"]["image/png"] for o in table["outputs"] if "image/png" in o.get("data", {})]
    names = ["e2e_accuracy.png", "accuracy_by_case_type.png", "failure_breakdown.png"]
    for name, data in zip(names, images, strict=True):
        (OUT / name).write_bytes(base64.b64decode("".join(data)))

    for row in rows:
        print(" | ".join(row[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
