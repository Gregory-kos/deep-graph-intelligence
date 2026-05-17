"""
One-command research pipeline. Reproduces every artefact under processed/
and report/ from a clean checkout.

Usage:
    python run_research_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STEPS = [
    ("SOTA benchmark (6 models x 2 datasets x 10 seeds)", "12_sota_benchmark.py"),
    ("Robustness study (edge dropping + feature noise)", "13_robustness_study.py"),
    ("Publication figures",                              "14_visualize_benchmark.py"),
    ("Auto-fill LaTeX results table",                    "15_compile_report.py"),
]


def run(label: str, script: str) -> None:
    print(f"\n>>> {label}\n>>> python {script}\n")
    r = subprocess.run([sys.executable, script], cwd=Path(__file__).parent)
    if r.returncode != 0:
        sys.exit(f"Step failed: {script}")


def main():
    for label, script in STEPS:
        run(label, script)
    print("\nAll steps complete.")
    print("Artefacts:")
    print("  processed/benchmark_results.json")
    print("  processed/benchmark_table.md")
    print("  processed/robustness_results.json")
    print("  processed/robustness_table.md")
    print("  processed/fig_benchmark.png")
    print("  processed/fig_calibration.png")
    print("  processed/fig_robustness_edge.png")
    print("  processed/fig_robustness_noise.png")
    print("  report/report.tex (results table refreshed)")


if __name__ == "__main__":
    main()
