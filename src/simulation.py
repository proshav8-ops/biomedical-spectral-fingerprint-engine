"""
Mathematical simulations for Raman spectroscopy education and robustness testing.

Generates synthetic spectra, injects physically motivated noise sources, and
runs Monte Carlo studies to probe how preprocessing and classification respond
to instrument and sample variability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.processing import (
    ProcessingConfig,
    modified_polynomial_baseline,
    normalize_spectrum,
    process_spectrum,
)


@dataclass
class SyntheticSpectrum:
    """Output of a forward Raman simulation."""

    wavenumbers: np.ndarray
    true_peaks: np.ndarray
    clean: np.ndarray
    with_fluorescence: np.ndarray
    with_noise: np.ndarray
    observed: np.ndarray


@dataclass
class MonteCarloResult:
    """Monte Carlo study statistics."""

    n_trials: int
    snr_levels: np.ndarray
    accuracy_mean: np.ndarray
    accuracy_std: np.ndarray
    dataframe: pd.DataFrame


def lorentzian_peak(
    wavenumbers: np.ndarray,
    center: float,
    width: float,
    height: float,
) -> np.ndarray:
    """Lorentzian Raman band: L(x) = h / (1 + ((x - c) / (w/2))²)."""
    gamma = width / 2.0
    return height / (1.0 + ((wavenumbers - center) / gamma) ** 2)


def gaussian_peak(
    wavenumbers: np.ndarray,
    center: float,
    width: float,
    height: float,
) -> np.ndarray:
    """Gaussian Raman band approximation."""
    sigma = width / (2 * np.sqrt(2 * np.log(2)))
    return height * np.exp(-0.5 * ((wavenumbers - center) / sigma) ** 2)


def fluorescence_background(
    wavenumbers: np.ndarray,
    amplitude: float = 1.0,
    decay_rate: float = 0.004,
) -> np.ndarray:
    """
    Exponential fluorescence envelope (red-shifted decay).

    Models broad cellular autofluorescence that obscures fingerprint peaks.
    """
    shifted = wavenumbers - wavenumbers.min()
    return amplitude * np.exp(-decay_rate * shifted)


def poisson_shot_noise(spectrum: np.ndarray, scale: float = 500.0) -> np.ndarray:
    """
    Apply Poisson (shot) noise after scaling to positive count domain.

    Parameters
    ----------
    spectrum : array
        Intensity trace (non-negative after shift).
    scale : float
        Photon-count scaling; lower → noisier.
    """
    shifted = spectrum - spectrum.min() + 1e-6
    counts = np.maximum(shifted * scale, 0)
    noisy_counts = np.random.poisson(counts)
    return noisy_counts / scale + spectrum.min()


def gaussian_read_noise(spectrum: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    """Additive Gaussian CCD read noise."""
    return spectrum + np.random.normal(0, sigma, size=spectrum.shape)


def cosmic_ray_spikes(
    spectrum: np.ndarray,
    n_spikes: int = 3,
    spike_height: float = 0.5,
) -> np.ndarray:
    """Inject sharp cosmic-ray artefacts at random channels."""
    corrupted = spectrum.copy()
    if n_spikes <= 0:
        return corrupted
    indices = np.random.choice(len(spectrum), size=min(n_spikes, len(spectrum)), replace=False)
    corrupted[indices] += spike_height * (corrupted.max() - corrupted.min() + 1e-6)
    return corrupted


def generate_synthetic_spectrum(
    wavenumbers: np.ndarray | None = None,
    peak_centers: tuple[float, ...] = (782, 1003, 1450, 1550, 1655),
    peak_heights: tuple[float, ...] = (0.6, 1.0, 0.5, 0.7, 0.9),
    peak_widths: tuple[float, ...] = (20, 15, 25, 25, 30),
    fluorescence_amplitude: float = 1.2,
    noise_sigma: float = 0.03,
    n_cosmic_spikes: int = 2,
    peak_shape: str = "lorentzian",
) -> SyntheticSpectrum:
    """
    Forward-model a realistic single-cell Raman spectrum.

    Combines Lorentzian/Gaussian molecular peaks, exponential fluorescence,
    Poisson shot noise, Gaussian read noise, and cosmic-ray spikes.
    """
    if wavenumbers is None:
        wavenumbers = np.linspace(400, 1800, 500)

    peak_fn = lorentzian_peak if peak_shape == "lorentzian" else gaussian_peak
    clean = np.zeros_like(wavenumbers, dtype=np.float64)
    for center, height, width in zip(peak_centers, peak_heights, peak_widths):
        clean += peak_fn(wavenumbers, center, width, height)

    baseline = fluorescence_background(wavenumbers, amplitude=fluorescence_amplitude)
    with_fluorescence = clean + baseline
    with_noise = gaussian_read_noise(
        poisson_shot_noise(with_fluorescence, scale=300.0),
        sigma=noise_sigma,
    )
    observed = cosmic_ray_spikes(with_noise, n_spikes=n_cosmic_spikes)

    return SyntheticSpectrum(
        wavenumbers=wavenumbers,
        true_peaks=np.array(peak_centers),
        clean=clean,
        with_fluorescence=with_fluorescence,
        with_noise=with_noise,
        observed=observed,
    )


def simulate_preprocessing_recovery(
    synthetic: SyntheticSpectrum,
    config: ProcessingConfig | None = None,
) -> dict[str, np.ndarray]:
    """
    Show how the biophotonics pipeline recovers peaks from a synthetic observation.

    Returns raw, smoothed, baseline-corrected, and normalized traces.
    """
    cfg = config or ProcessingConfig()
    processed = process_spectrum(synthetic.observed, synthetic.wavenumbers, cfg)
    return {
        "raw": processed.raw,
        "smoothed": processed.smoothed,
        "baseline_corrected": processed.baseline_corrected,
        "normalized": processed.normalized,
        "baseline": processed.baseline,
    }


def monte_carlo_noise_study(
    wavenumbers: np.ndarray,
    true_label: int,
    pipeline,
    n_trials: int = 50,
    snr_db_range: tuple[float, float] = (10, 40),
    n_snr_levels: int = 6,
    random_state: int = 42,
) -> MonteCarloResult:
    """
    Monte Carlo classification stability vs. signal-to-noise ratio.

    Generates noisy variants of a clean synthetic spectrum and measures
    how often the classifier recovers the correct label.
    """
    rng = np.random.default_rng(random_state)
    synthetic = generate_synthetic_spectrum(wavenumbers)
    clean = synthetic.clean + fluorescence_background(wavenumbers, amplitude=0.3)

    snr_levels = np.linspace(snr_db_range[0], snr_db_range[1], n_snr_levels)
    accuracy_mean = np.zeros(n_snr_levels)
    accuracy_std = np.zeros(n_snr_levels)
    rows = []

    for index, snr_db in enumerate(snr_levels):
        signal_power = np.var(clean)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise_sigma = float(np.sqrt(noise_power))
        correct = 0
        for _ in range(n_trials):
            noisy = clean + rng.normal(0, noise_sigma, size=clean.shape)
            cfg = ProcessingConfig()
            processed = process_spectrum(noisy, wavenumbers, cfg)
            pred = int(pipeline.predict(processed.normalized.reshape(1, -1))[0])
            if pred == true_label:
                correct += 1
        acc = correct / n_trials
        accuracy_mean[index] = acc
        accuracy_std[index] = np.sqrt(acc * (1 - acc) / n_trials)
        rows.append({"snr_db": snr_db, "accuracy": acc, "accuracy_std": accuracy_std[index]})

    return MonteCarloResult(
        n_trials=n_trials,
        snr_levels=snr_levels,
        accuracy_mean=accuracy_mean,
        accuracy_std=accuracy_std,
        dataframe=pd.DataFrame(rows),
    )


def savgol_parameter_sweep(
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    window_lengths: tuple[int, ...] = (5, 9, 11, 15, 21),
    polyorders: tuple[int, ...] = (2, 3, 4),
) -> pd.DataFrame:
    """
    Sweep Savitzky–Golay parameters and report residual noise vs. peak preservation.

    Residual is measured as RMS high-frequency content after smoothing.
    """
    rows = []
    high_freq = spectrum - savgol_filter(spectrum, min(11, len(spectrum) // 2 * 2 - 1), 3)
    baseline_rms = float(np.std(high_freq))

    for window in window_lengths:
        if window >= len(spectrum) or window % 2 == 0:
            continue
        for poly in polyorders:
            if poly >= window:
                continue
            smoothed = savgol_filter(spectrum, window, poly)
            residual = float(np.std(spectrum - smoothed))
            peak_retention = float(np.corrcoef(spectrum, smoothed)[0, 1])
            rows.append(
                {
                    "window_length": window,
                    "polyorder": poly,
                    "residual_rms": residual,
                    "peak_correlation": peak_retention,
                    "noise_reduction": baseline_rms - residual,
                }
            )
    return pd.DataFrame(rows)
