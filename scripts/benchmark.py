#!/usr/bin/env python
"""Run the open Raman pathogen benchmark and append to leaderboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark import append_to_leaderboard, load_leaderboard, run_full_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-samples", type=int, default=3000)
    parser.add_argument("--classifier", default="random_forest")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--engine-name", default="spectral-fingerprint-engine")
    parser.add_argument("--leaderboard", type=Path, default=None)
    args = parser.parse_args()

    report = run_full_benchmark(
        train_max_samples=args.train_samples,
        classifier=args.classifier,
        n_estimators=args.n_estimators,
        cv_folds=args.cv_folds,
        engine_name=args.engine_name,
    )
    print(report.summary_dataframe.to_string(index=False))
    path = append_to_leaderboard(report.scores, path=args.leaderboard or None)
    print(f"\nLeaderboard updated: {path}")
    print("\nTop entries:")
    print(load_leaderboard(path).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
