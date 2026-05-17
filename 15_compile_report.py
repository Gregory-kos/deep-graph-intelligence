"""
Auto-fill the LaTeX report's results table from processed/benchmark_results.json.

Reads report/report.tex, replaces the table body between the
% AUTOTABLE-BEGIN and % AUTOTABLE-END markers, and writes back. Idempotent.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

REPORT = Path("report/report.tex")
BENCH = Path("processed/benchmark_results.json")
BEGIN = "% AUTOTABLE-BEGIN"
END = "% AUTOTABLE-END"


def render_rows(bench: dict) -> str:
    datasets = list(bench.keys())
    models = list(bench[datasets[0]].keys())
    lines = []
    for m in models:
        cells = [m]
        for ds in datasets:
            r = bench[ds][m]
            cells.append(f"{r['acc_mean']*100:.2f} $\\pm$ {r['acc_std']*100:.2f}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def main():
    if not BENCH.exists():
        raise SystemExit(f"Missing {BENCH}. Run 12_sota_benchmark.py first.")
    bench = json.loads(BENCH.read_text())
    datasets = list(bench.keys())

    new_table = (
        r"\begin{table}[h]" "\n"
        r"\centering" "\n"
        r"\caption{Test accuracy (\%) on " + " and ".join(datasets) +
        r", $\mu \pm \sigma$ over 10 seeds.}" "\n"
        r"\label{tab:results}" "\n"
        r"\begin{tabular}{l" + "c" * len(datasets) + "}\n"
        r"\toprule" "\n"
        + "Model & " + " & ".join(datasets) + r" \\" "\n"
        + r"\midrule" "\n"
        + render_rows(bench) + "\n"
        + r"\bottomrule" "\n"
        + r"\end{tabular}" "\n"
        + r"\end{table}"
    )

    text = REPORT.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    block = f"{BEGIN}\n{new_table}\n{END}"
    if pattern.search(text):
        text = pattern.sub(lambda _m: block, text)
    else:
        # First insertion: replace any existing table block whose label is tab:results.
        existing = re.compile(
            r"\\begin\{table\}.*?\\label\{tab:results\}.*?\\end\{table\}", re.DOTALL
        )
        if existing.search(text):
            text = existing.sub(lambda _m: block, text)
        else:
            raise SystemExit("Could not find an insertion point in report.tex")

    REPORT.write_text(text, encoding="utf-8")
    print(f"Wrote refreshed results table into {REPORT}")


if __name__ == "__main__":
    main()
