#!/usr/bin/env python
"""Train water-quality classifier on public Zenodo mineral water Raman data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.water_loader import load_mineral_water_hardness, summarize_water_dataset  # noqa: E402
from src.water_model import evaluate_water_model, train_water_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["brand", "hardness_titration"], default="brand")
    args = parser.parse_args()

    train, test = load_mineral_water_hardness(task=args.task)
    print(summarize_water_dataset(train))
    print(summarize_water_dataset(test))

    pipeline = train_water_model(train)
    result = evaluate_water_model(pipeline, test)
    print(f"\nTest accuracy: {result.accuracy:.1%} | Macro F1: {result.f1_macro:.3f}")
    print(result.report)


if __name__ == "__main__":
    main()
