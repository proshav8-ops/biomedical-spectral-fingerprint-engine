"""
Water-quality classification engine (reuses biophotonics preprocessing stack).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from src.model import ModelConfig, build_classifier, prepare_features
from src.processing import ProcessingConfig
from src.water_loader import WaterQualityDataset

logger = logging.getLogger(__name__)


@dataclass
class WaterEvaluationResult:
    accuracy: float
    f1_macro: float
    report: str
    report_dataframe: pd.DataFrame
    y_true: np.ndarray
    y_pred: np.ndarray


def _dataset_adapter(dataset: WaterQualityDataset):
    """Adapt water dataset to processing.prepare_features interface."""

    class _Adapter:
        spectral_data = dataset.spectral_data
        wavenumbers = dataset.wavenumbers
        labels = dataset.labels
        n_samples = dataset.n_samples

    return _Adapter()


def train_water_model(
    train: WaterQualityDataset,
    model_config: ModelConfig | None = None,
    processing_config: ProcessingConfig | None = None,
) -> Pipeline:
    cfg = processing_config or ProcessingConfig()
    mcfg = model_config or ModelConfig(n_estimators=200)
    features = prepare_features(_dataset_adapter(train), cfg)
    pipeline = build_classifier(mcfg)
    logger.info("Training water-quality classifier on %d spectra...", train.n_samples)
    pipeline.fit(features, train.labels)
    return pipeline


def evaluate_water_model(
    pipeline: Pipeline,
    test: WaterQualityDataset,
    processing_config: ProcessingConfig | None = None,
) -> WaterEvaluationResult:
    cfg = processing_config or ProcessingConfig()
    features = prepare_features(_dataset_adapter(test), cfg)
    y_true = test.labels
    y_pred = pipeline.predict(features)
    target_names = test.class_names

    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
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
                "class": name,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1-score"],
                "support": stats["support"],
            }
        )
    from sklearn.metrics import f1_score

    return WaterEvaluationResult(
        accuracy=accuracy_score(y_true, y_pred),
        f1_macro=f1_score(y_true, y_pred, average="macro", zero_division=0),
        report=report,
        report_dataframe=pd.DataFrame(rows),
        y_true=y_true,
        y_pred=y_pred,
    )


def predict_water_sample(
    pipeline: Pipeline,
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    class_names: list[str],
    processing_config: ProcessingConfig | None = None,
) -> tuple[str, float, dict[str, float]]:
    from src.processing import process_spectrum

    cfg = processing_config or ProcessingConfig()
    processed = process_spectrum(spectrum, wavenumbers, cfg)
    features = processed.normalized.reshape(1, -1)
    probabilities = pipeline.predict_proba(features)[0]
    predicted_index = int(np.argmax(probabilities))
    return (
        class_names[predicted_index],
        float(np.max(probabilities)),
        {name: float(prob) for name, prob in zip(class_names, probabilities)},
    )
