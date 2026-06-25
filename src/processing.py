"""
Biophotonics preprocessing for single-cell Raman spectra.

Single-cell Raman scatter is dominated by broad fluorescent backgrounds
(autofluorescence from cellular matrix), Poisson/shot noise, and
focus-dependent intensity scaling. The pipeline below isolates vibrational
fingerprints (Amide I/II, nucleic acids, lipids) using established
spectroscopic operations:

1. **Savitzky–Golay smoothing** — Preserves peak curvature while suppressing
   high-frequency CCD read noise without the peak-broadening of moving averages.
2. **Modified polynomial baseline** — Iteratively fits and subtracts the slow
   fluorescence envelope that obscures molecular bands.
3. **Vector / Min–Max normalization** — Compensates laser-focus and power
   fluctuations across single-cell acquisitions.
4. **Peak detection** — Locates diagnostic Raman bands via ``find_peaks`` for
   interpretability and optional feature engineering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.signal import find_peaks, savgol_filter

NormalizationMethod = Literal["minmax", "vector"]


# Canonical biomarker windows in the fingerprint region (cm⁻¹).
# Used for dashboard annotation of physiologically meaningful bands.
BIOMARKER_REGIONS: dict[str, tuple[float, float]] = {
    "Phenylalanine (~1003 cm⁻¹)": (990.0, 1015.0),
    "Lipids / CH₂ (~1450 cm⁻¹)": (1430.0, 1470.0),
    "Amide II / proteins (~1550 cm⁻¹)": (1530.0, 1580.0),
    "Amide I / proteins (~1655 cm⁻¹)": (1635.0, 1685.0),
    "Nucleic acids (~782 cm⁻¹)": (760.0, 800.0),
    "Nucleic acids / PO₂⁻ (~1095 cm⁻¹)": (1075.0, 1115.0),
}


@dataclass
class ProcessingConfig:
    """
    Tunable hyper-parameters for the Raman preprocessing chain.

    Attributes
    ----------
    savgol_window : int
        Odd window length for Savitzky–Golay filtering (must be < spectral length).
    savgol_polyorder : int
        Polynomial order for local least-squares fits inside the SG window.
    baseline_poly_order : int
        Degree of the polynomial modelling the fluorescence envelope.
    baseline_iterations : int
        Modified-polynomial iterations (each pass clips peaks below the estimate).
    normalization : {'minmax', 'vector'}
        Intensity scaling applied after baseline correction.
    peak_prominence : float
        Minimum prominence for ``find_peaks`` (relative to normalized spectrum std).
    peak_distance : int
        Minimum index separation between detected peaks.
    peak_height_sigma : float
        Peaks must exceed ``mean + peak_height_sigma * std`` of the normalized trace.
    """

    savgol_window: int = 11
    savgol_polyorder: int = 3
    baseline_poly_order: int = 5
    baseline_iterations: int = 15
    normalization: NormalizationMethod = "minmax"
    peak_prominence: float = 0.08
    peak_distance: int = 8
    peak_height_sigma: float = 0.5


@dataclass
class ProcessedSpectrum:
    """Outputs of the full single-spectrum preprocessing pipeline."""

    raw: np.ndarray
    smoothed: np.ndarray
    baseline: np.ndarray
    baseline_corrected: np.ndarray
    normalized: np.ndarray
    peak_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    peak_wavenumbers: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    peak_heights: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))


def savitzky_golay_smooth(
    spectra: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
) -> np.ndarray:
    """
    Apply Savitzky–Golay smoothing along the spectral axis.

    SG convolution fits low-order polynomials locally, preserving narrow
    Raman bands while attenuating detector noise — critical before baseline
    fitting so noise spikes are not mistaken for molecular peaks.

    Parameters
    ----------
    spectra : array, shape (B,) or (N, B)
        Raw intensity trace(s).
    window_length : int
        Odd filter width in spectral points.
    polyorder : int
        Local polynomial degree (must be < window_length).

    Returns
    -------
    np.ndarray
        Smoothed spectra with identical shape to input.
    """
    if window_length % 2 == 0:
        window_length += 1
    if window_length <= polyorder:
        raise ValueError("Savitzky–Golay window_length must exceed polyorder.")

    single = spectra.ndim == 1
    data = np.atleast_2d(spectra)
    smoothed = savgol_filter(data, window_length=window_length, polyorder=polyorder, axis=-1)
    return smoothed[0] if single else smoothed


def modified_polynomial_baseline(
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    poly_order: int = 5,
    n_iterations: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate and subtract a modified polynomial fluorescence baseline.

    Broad cellular autofluorescence manifests as a slowly varying envelope.
    The modified polynomial algorithm iteratively clips points above the
    current baseline estimate before re-fitting, preventing sharp Raman peaks
    from biasing the background model.

    Parameters
    ----------
    spectrum : array, shape (B,)
        Smoothed intensity values.
    wavenumbers : array, shape (B,)
        Raman shift axis (cm⁻¹).
    poly_order : int
        Polynomial degree for envelope modelling.
    n_iterations : int
        Number of clipping/refinement iterations.

    Returns
    -------
    corrected, baseline : tuple of np.ndarray
        Baseline-subtracted spectrum and the estimated baseline envelope.
    """
    working = spectrum.copy()
    for _ in range(n_iterations):
        coefficients = np.polyfit(wavenumbers, working, poly_order)
        baseline_estimate = np.polyval(coefficients, wavenumbers)
        working = np.minimum(working, baseline_estimate)

    final_coefficients = np.polyfit(wavenumbers, working, poly_order)
    baseline = np.polyval(final_coefficients, wavenumbers)
    corrected = spectrum - baseline
    return corrected, baseline


def normalize_spectrum(
    spectrum: np.ndarray,
    method: NormalizationMethod = "minmax",
) -> np.ndarray:
    """
    Normalize spectral intensity to mitigate focus and laser-power drift.

    Parameters
    ----------
    spectrum : array, shape (B,)
        Baseline-corrected intensities.
    method : {'minmax', 'vector'}
        ``minmax`` scales to [0, 1]; ``vector`` divides by the L2 norm.

    Returns
    -------
    np.ndarray
        Normalized spectrum.
    """
    if method == "minmax":
        minimum = spectrum.min()
        maximum = spectrum.max()
        span = maximum - minimum
        if span <= 0:
            return np.zeros_like(spectrum)
        return (spectrum - minimum) / span

    if method == "vector":
        norm = np.linalg.norm(spectrum)
        if norm <= 0:
            return np.zeros_like(spectrum)
        return spectrum / norm

    raise ValueError(f"Unknown normalization method: {method}")


def normalize_batch(
    spectra: np.ndarray,
    method: NormalizationMethod = "minmax",
) -> np.ndarray:
    """Row-wise normalization for a batch of spectra, shape (N, B)."""
    return np.stack([normalize_spectrum(row, method=method) for row in spectra], axis=0)


def detect_raman_peaks(
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    config: ProcessingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Identify diagnostic Raman peaks on a normalized spectrum.

    Uses prominence and height thresholds scaled to local noise statistics,
    mimicking standard spectroscopic peak-picking heuristics.

    Returns
    -------
    peak_indices, peak_wavenumbers, peak_heights
    """
    cfg = config or ProcessingConfig()
    sigma = float(np.std(spectrum))
    mean = float(np.mean(spectrum))
    height_threshold = mean + cfg.peak_height_sigma * sigma
    prominence_threshold = max(cfg.peak_prominence, cfg.peak_prominence * sigma)

    indices, properties = find_peaks(
        spectrum,
        height=height_threshold,
        prominence=prominence_threshold,
        distance=cfg.peak_distance,
    )
    heights = properties.get("peak_heights", spectrum[indices])
    return indices, wavenumbers[indices], heights


def process_spectrum(
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    config: ProcessingConfig | None = None,
) -> ProcessedSpectrum:
    """
    Execute the full single-spectrum biophotonics pipeline.

    Parameters
    ----------
    spectrum : array, shape (B,)
        Raw single-cell Raman intensity.
    wavenumbers : array, shape (B,)
        Raman shift axis in cm⁻¹.
    config : ProcessingConfig, optional
        Pipeline hyper-parameters.

    Returns
    -------
    ProcessedSpectrum
        Intermediate and final traces plus detected peak locations.
    """
    cfg = config or ProcessingConfig()
    raw = np.asarray(spectrum, dtype=np.float64)
    smoothed = savitzky_golay_smooth(raw, cfg.savgol_window, cfg.savgol_polyorder)
    corrected, baseline = modified_polynomial_baseline(
        smoothed,
        wavenumbers,
        poly_order=cfg.baseline_poly_order,
        n_iterations=cfg.baseline_iterations,
    )
    normalized = normalize_spectrum(corrected, method=cfg.normalization)
    peak_idx, peak_wn, peak_h = detect_raman_peaks(normalized, wavenumbers, cfg)

    return ProcessedSpectrum(
        raw=raw,
        smoothed=smoothed,
        baseline=baseline,
        baseline_corrected=corrected,
        normalized=normalized,
        peak_indices=peak_idx,
        peak_wavenumbers=peak_wn,
        peak_heights=peak_h,
    )


def process_batch(
    spectra: np.ndarray,
    wavenumbers: np.ndarray,
    config: ProcessingConfig | None = None,
) -> np.ndarray:
    """
    Vectorized batch preprocessing returning normalized fingerprint matrices.

    This is the primary feature matrix fed to the classifier: each row is a
    baseline-corrected, normalized spectrum ready for multivariate modelling.

    Parameters
    ----------
    spectra : array, shape (N, B)
        Raw intensity matrix.
    wavenumbers : array, shape (B,)
        Raman shift axis.

    Returns
    -------
    np.ndarray, shape (N, B)
        Processed and normalized spectra.
    """
    cfg = config or ProcessingConfig()
    smoothed = savitzky_golay_smooth(spectra, cfg.savgol_window, cfg.savgol_polyorder)

    corrected = np.empty_like(smoothed)
    for index, row in enumerate(smoothed):
        corrected[index], _ = modified_polynomial_baseline(
            row,
            wavenumbers,
            poly_order=cfg.baseline_poly_order,
            n_iterations=cfg.baseline_iterations,
        )

    return normalize_batch(corrected, method=cfg.normalization)


def biomarker_overlays(wavenumbers: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Return wavenumber/mask pairs for shading canonical biomarker regions.

    Useful for Streamlit/Matplotlib annotation of physiologically interpretable bands.
    """
    overlays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (low, high) in BIOMARKER_REGIONS.items():
        mask = (wavenumbers >= low) & (wavenumbers <= high)
        overlays[name] = (wavenumbers[mask], mask)
    return overlays
