#!/usr/bin/env python
"""Run Raman mathematical simulations (synthetic spectra, Monte Carlo, SG sweep)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.simulation import (  # noqa: E402
    generate_synthetic_spectrum,
    savgol_parameter_sweep,
    simulate_preprocessing_recovery,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "simulations")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wavenumbers = np.linspace(400, 1800, 500)
    synthetic = generate_synthetic_spectrum(wavenumbers)
    traces = simulate_preprocessing_recovery(synthetic)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(wavenumbers, synthetic.observed, label="Observed (synthetic)", alpha=0.8)
    axes[0].plot(wavenumbers, synthetic.clean, "--", label="True peaks", alpha=0.7)
    axes[0].set_ylabel("Intensity")
    axes[0].legend()
    axes[0].set_title("Synthetic Raman Observation")

    axes[1].plot(wavenumbers, traces["normalized"], label="Recovered fingerprint", color="green")
    axes[1].set_xlabel("Raman shift (cm⁻¹)")
    axes[1].set_ylabel("Normalized")
    axes[1].legend()
    axes[1].set_title("After Preprocessing Pipeline")
    fig.tight_layout()
    fig.savefig(args.output_dir / "synthetic_recovery.png", dpi=150)
    plt.close()

    sweep = savgol_parameter_sweep(synthetic.observed, wavenumbers)
    sweep.to_csv(args.output_dir / "savgol_sweep.csv", index=False)
    print(f"Saved simulation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
