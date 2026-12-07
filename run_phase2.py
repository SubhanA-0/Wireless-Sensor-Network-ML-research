"""Run every Phase 2 experiment in order and build the paper's tables.

Usage:
    python run_phase2.py           # full run (nested CV with Grid Search takes ~1 h on a 12-thread laptop)
    python run_phase2.py --quick   # skip RF-GS inside nested CV (~15 min)

Results are cached in results/phase2/cache/; delete that folder (or pass --force to a script) to recompute.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "09_leakage_and_split_variance.py",
    "05_nested_cv.py",
    "06_unseen_configurations.py",
    "07_conformal_intervals.py",
    "08_explainability.py",
    "10_make_paper_tables.py",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip RF-GS in the nested CV")
    args = ap.parse_args()
    if not (ROOT / "data" / "raw" / "ale_wsn.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "00_download_data.py")], check=True)
    for s in STEPS:
        print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}", flush=True)
        extra = ["--quick"] if (args.quick and s == "05_nested_cv.py") else []
        subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / s), *extra], check=True)
    print("\nDone. Outputs are in results/phase2/ and paper/tables/.")


if __name__ == "__main__":
    main()
