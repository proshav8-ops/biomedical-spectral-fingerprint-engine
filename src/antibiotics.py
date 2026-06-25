"""
Antibiotic class prediction from Raman spectral fingerprints.

Ho et al. pair each reference isolate with a susceptibility-relevant antibiotic.
This module trains a direct spectrum → antibiotic classifier and provides
lookup tables for species-derived antibiotic recommendations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.data_loader import BacteriaDataset, BacteriaMetadata
from src.model import ModelConfig, prepare_features
from src.processing import ProcessingConfig

logger = logging.getLogger(__name__)


@dataclass
class AntibioticPrediction:
    """Antibiotic recommendation for a single spectrum."""

    predicted_antibiotic: str
    confidence: float
    all_probabilities: dict[str, float]
    from_species_lookup: str | None = None


@dataclass
class AntibioticEvaluation:
    """Held-out metrics for antibiotic classification."""

    accuracy: float
    report: str
    report_dataframe: pd.DataFrame


def species_to_antibiotic_map(metadata: BacteriaMetadata) -> dict[str, str]:
    """Map each reference species name to its paired antibiotic."""
    return {
        species: antibiotic
        for species, antibiotic in zip(metadata.species_names, metadata.antibiotic_names)
    }


def build_antibiotic_targets(labels: np.ndarray, metadata: BacteriaMetadata) -> np.ndarray:
    """Convert species label indices to antibiotic name strings."""
    antibiotics = np.array(metadata.antibiotic_names, dtype=object)
    return antibiotics[labels]


def train_antibiotic_classifier(
    train_dataset: BacteriaDataset,
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
    model_config: ModelConfig | None = None,
) -> tuple[Pipeline, LabelEncoder]:
    """
    Train a spectrum → antibiotic classifier on the reference training corpus.

    Returns
    -------
    pipeline, label_encoder
        Fitted classifier and antibiotic label encoder.
    """
    cfg = processing_config or ProcessingConfig()
    model_cfg = model_config or ModelConfig()
    features = prepare_features(train_dataset, cfg)
    antibiotic_labels = build_antibiotic_targets(train_dataset.labels, metadata)

    encoder = LabelEncoder()
    y = encoder.fit_transform(antibiotic_labels)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=model_cfg.n_estimators,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=model_cfg.random_state,
                ),
            ),
        ]
    )
    logger.info("Training antibiotic classifier on %d spectra...", train_dataset.n_samples)
    pipeline.fit(features, y)
    return pipeline, encoder


def evaluate_antibiotic_classifier(
    pipeline: Pipeline,
    encoder: LabelEncoder,
    test_dataset: BacteriaDataset,
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
) -> AntibioticEvaluation:
    """Score antibiotic classifier on a held-out split."""
    cfg = processing_config or ProcessingConfig()
    features = prepare_features(test_dataset, cfg)
    y_true_str = build_antibiotic_targets(test_dataset.labels, metadata)
    y_true = encoder.transform(y_true_str)
    y_pred = pipeline.predict(features)

    target_names = list(encoder.classes_)
    report = classification_report(
        y_true, y_pred, target_names=target_names, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    rows = []
    for name in target_names:
        if name not in report_dict:
            continue
        stats = report_dict[name]
        rows.append(
            {
                "antibiotic": name,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1-score"],
                "support": stats["support"],
            }
        )
    return AntibioticEvaluation(
        accuracy=accuracy_score(y_true, y_pred),
        report=report,
        report_dataframe=pd.DataFrame(rows),
    )


def predict_antibiotic(
    pipeline: Pipeline,
    encoder: LabelEncoder,
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    metadata: BacteriaMetadata,
    predicted_species: str | None = None,
    processing_config: ProcessingConfig | None = None,
) -> AntibioticPrediction:
    """Predict antibiotic class from a single raw spectrum."""
    from src.processing import process_spectrum

    cfg = processing_config or ProcessingConfig()
    processed = process_spectrum(spectrum, wavenumbers, cfg)
    features = processed.normalized.reshape(1, -1)
    probabilities = pipeline.predict_proba(features)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_antibiotic = encoder.inverse_transform([predicted_index])[0]

    lookup = species_to_antibiotic_map(metadata)
    from_species = lookup.get(predicted_species) if predicted_species else None

    return AntibioticPrediction(
        predicted_antibiotic=predicted_antibiotic,
        confidence=float(np.max(probabilities)),
        all_probabilities={
            name: float(prob)
            for name, prob in zip(encoder.classes_, probabilities)
        },
        from_species_lookup=from_species,
    )
