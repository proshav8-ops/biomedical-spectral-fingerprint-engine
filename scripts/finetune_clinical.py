#!/usr/bin/env python
"""Fine-tune on clinical2018 and evaluate on clinical2019."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.clinical_finetune import finetune_clinical_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-max", type=int, default=2000)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()

    result = finetune_clinical_model(
        train_max_samples=args.train_max,
        n_estimators=args.n_estimators,
    )
    print(f"Fine-tuned on {result.train_split} ({result.train_samples} spectra)")
    print(f"Tested on {result.test_split} ({result.test_samples} spectra)")
    print(f"Accuracy: {result.accuracy:.1%} | Macro F1: {result.f1_macro:.3f}")
    print(result.report)


if __name__ == "__main__":
    main()
