"""
Unified diagnostic hub — combines species ID, antibiotics, uncertainty, and explanation.

Single entry point for the full clinical decision workflow:
  spectrum → preprocess → classify → explain → antibiotic → gate → action
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.antibiotics import AntibioticPrediction, predict_antibiotic
from src.data_loader import BacteriaMetadata
from src.explainability import ExplanationReport, explain_spectrum
from src.uncertainty import DiagnosticDecision, make_diagnostic_decision
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


@dataclass
class FullDiagnosticReport:
    """Complete clinical decision package for one spectrum."""

    species: str
    species_confidence: float
    antibiotic: str
    antibiotic_confidence: float
    antibiotic_from_lookup: str | None
    decision: DiagnosticDecision
    explanation: ExplanationReport
    predicted_label: int


def run_full_diagnostic(
    species_pipeline: Pipeline,
    antibiotic_pipeline: Pipeline,
    antibiotic_encoder: LabelEncoder,
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    metadata: BacteriaMetadata,
    processing_config=None,
    *,
    confidence_threshold: float = 0.55,
) -> FullDiagnosticReport:
    """
    Execute the complete diagnostic workflow on one raw Raman spectrum.

    Parameters
    ----------
    species_pipeline : Pipeline
        Fitted 30-class pathogen classifier.
    antibiotic_pipeline : Pipeline
        Fitted antibiotic classifier.
    antibiotic_encoder : LabelEncoder
        Antibiotic label encoder.
    spectrum : array
        Raw intensities.
    wavenumbers : array
        Raman shift axis.
    metadata : BacteriaMetadata
        Species and antibiotic metadata.
    processing_config : ProcessingConfig, optional
        Shared preprocessing settings.
    confidence_threshold : float
        Gating threshold for auto-report vs. culture escalation.

    Returns
    -------
    FullDiagnosticReport
    """
    from src.processing import ProcessingConfig, process_spectrum

    cfg = processing_config or ProcessingConfig()
    processed = process_spectrum(spectrum, wavenumbers, cfg)
    features = processed.normalized.reshape(1, -1)

    probabilities = species_pipeline.predict_proba(features)[0]
    predicted_label = int(np.argmax(probabilities))
    species = metadata.species_names[predicted_label]
    confidence = float(np.max(probabilities))

    decision = make_diagnostic_decision(
        metadata.species_names,
        probabilities,
        confidence_threshold=confidence_threshold,
    )

    explanation = explain_spectrum(
        species_pipeline,
        spectrum,
        wavenumbers,
        metadata,
        predicted_label,
        confidence,
        processing_config=cfg,
    )

    antibiotic = predict_antibiotic(
        antibiotic_pipeline,
        antibiotic_encoder,
        spectrum,
        wavenumbers,
        metadata,
        predicted_species=species,
        processing_config=cfg,
    )

    return FullDiagnosticReport(
        species=species,
        species_confidence=confidence,
        antibiotic=antibiotic.predicted_antibiotic,
        antibiotic_confidence=antibiotic.confidence,
        antibiotic_from_lookup=antibiotic.from_species_lookup,
        decision=decision,
        explanation=explanation,
        predicted_label=predicted_label,
    )
