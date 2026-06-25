"""
Explainable AI layer — molecular reasoning for Raman classifications.

Combines peak-to-biomarker assignment with band-level permutation importance
to produce clinician-readable diagnostic narratives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.biomarkers import match_peaks_to_biomarkers
from src.data_loader import BacteriaMetadata
from src.processing import ProcessedSpectrum, process_spectrum


@dataclass
class ExplanationReport:
    """Full interpretability output for one spectrum."""

    species_prediction: str
    confidence: float
    peak_matches: pd.DataFrame
    top_wavenumber_drivers: pd.DataFrame
    narrative: str


def explain_spectrum(
    pipeline: Pipeline,
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    metadata: BacteriaMetadata,
    predicted_label: int,
    confidence: float,
    processing_config=None,
    n_band_permutations: int = 5,
) -> ExplanationReport:
    """
    Build a peak + band-importance explanation for a single classification.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted species classifier.
    spectrum : array
        Raw Raman intensities.
    wavenumbers : array
        Raman shift axis.
    metadata : BacteriaMetadata
        Species name lookup.
    predicted_label : int
        Model-predicted class index.
    confidence : float
        Predicted class probability.
    processing_config : ProcessingConfig, optional
        Preprocessing settings.
    n_band_permutations : int
        Number of wavenumber bands to rank via local permutation (fast mode).

    Returns
    -------
    ExplanationReport
    """
    from src.processing import ProcessingConfig

    cfg = processing_config or ProcessingConfig()
    processed: ProcessedSpectrum = process_spectrum(spectrum, wavenumbers, cfg)

    peak_matches = pd.DataFrame(
        match_peaks_to_biomarkers(processed.peak_wavenumbers.tolist())
    )

    drivers = _local_band_importance(
        pipeline,
        processed.normalized,
        wavenumbers,
        predicted_label,
        n_bands=n_band_permutations,
    )

    species = metadata.species_names[predicted_label]
    narrative = _build_narrative(species, confidence, peak_matches, drivers)
    return ExplanationReport(
        species_prediction=species,
        confidence=confidence,
        peak_matches=peak_matches,
        top_wavenumber_drivers=drivers,
        narrative=narrative,
    )


def batch_permutation_importance(
    pipeline: Pipeline,
    features: np.ndarray,
    labels: np.ndarray,
    wavenumbers: np.ndarray,
    n_repeats: int = 3,
    max_samples: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Global band importance via sklearn permutation on a feature subsample.

    Useful for understanding which wavenumber regions drive the model across
    the cohort (complements single-spectrum local explanations).
    """
    rng = np.random.default_rng(random_state)
    if features.shape[0] > max_samples:
        indices = rng.choice(features.shape[0], size=max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]

    result = permutation_importance(
        pipeline,
        features,
        labels,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    top_indices = np.argsort(result.importances_mean)[::-1][:20]
    return pd.DataFrame(
        {
            "wavenumber_cm": wavenumbers[top_indices],
            "importance_mean": result.importances_mean[top_indices],
            "importance_std": result.importances_std[top_indices],
        }
    )


def _local_band_importance(
    pipeline: Pipeline,
    normalized_spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    target_label: int,
    n_bands: int = 5,
    band_width: int = 15,
) -> pd.DataFrame:
    """Rank wavenumber regions by impact on target-class probability."""
    baseline = pipeline.predict_proba(normalized_spectrum.reshape(1, -1))[0][target_label]
    scores: list[tuple[float, float, float]] = []

    step = max(1, len(wavenumbers) // n_bands)
    for center in range(0, len(wavenumbers), step):
        low = max(0, center - band_width // 2)
        high = min(len(wavenumbers), center + band_width // 2)
        perturbed = normalized_spectrum.copy()
        perturbed[low:high] = 0.0
        prob = pipeline.predict_proba(perturbed.reshape(1, -1))[0][target_label]
        drop = baseline - prob
        scores.append((float(wavenumbers[center]), drop, float(baseline - prob)))

    scores.sort(key=lambda row: row[1], reverse=True)
    top = scores[:n_bands]
    return pd.DataFrame(
        {
            "wavenumber_cm": [row[0] for row in top],
            "probability_drop": [row[1] for row in top],
            "relative_impact": [row[2] for row in top],
        }
    )


def _build_narrative(
    species: str,
    confidence: float,
    peak_matches: pd.DataFrame,
    drivers: pd.DataFrame,
) -> str:
    lines = [
        f"Predicted pathogen: {species} ({confidence:.1%} confidence).",
        "",
        "Molecular peak evidence:",
    ]
    for _, row in peak_matches.head(6).iterrows():
        if row["biomarker"] != "Unassigned":
            lines.append(
                f"  • {row['detected_cm']:.0f} cm⁻¹ → {row['biomarker']} "
                f"({row['molecule_class']}): {row['biological_role']}"
            )
    if drivers.shape[0]:
        lines.extend(["", "Most influential spectral regions for this call:"])
        for _, row in drivers.iterrows():
            lines.append(
                f"  • {row['wavenumber_cm']:.0f} cm⁻¹ (ΔP = {row['probability_drop']:.3f})"
            )
    return "\n".join(lines)
