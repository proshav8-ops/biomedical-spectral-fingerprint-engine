"""
Clinical domain adaptation — fine-tune on patient isolates.

Reference-strain models fail on clinical spectra due to domain shift. This
module implements the Ho et al. fine-tuning workflow: train on clinical2018
patient isolates (5 species) and evaluate on clinical2019.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    BacteriaDataset,
    BacteriaMetadata,
    CLINICAL_SPECIES_LABELS,
    load_bacteria_split,
    load_clinical_datasets,
    species_name_for_label,
)
from src.model import _build_evaluation_result
from src.processing import ProcessingConfig, process_batch

logger = logging.getLogger(__name__)


@dataclass
class ClinicalFinetuneResult:
    """Outcome of clinical fine-tuning and held-out evaluation."""

    pipeline: Pipeline
    train_split: str
    test_split: str
    train_samples: int
    test_samples: int
    accuracy: float
    f1_macro: float
    report: str
    report_dataframe: pd.DataFrame
    species_labels: list[int]


def finetune_clinical_model(
    train_split: str = "clinical2018",
    test_split: str = "clinical2019",
    processing_config: ProcessingConfig | None = None,
    n_estimators: int = 300,
    random_state: int = 42,
    train_max_samples: int | None = 2000,
) -> ClinicalFinetuneResult:
    """
    Fine-tune a 5-species classifier on clinical patient isolates.

    Ho et al. demonstrate that models trained on reference strains underperform
    on patient samples. Fine-tuning on ``clinical2018`` and testing on
    ``clinical2019`` mirrors their clinical validation protocol.

    Parameters
    ----------
    train_split : str
        Clinical partition for fine-tuning (default ``clinical2018``).
    test_split : str
        Held-out clinical partition (default ``clinical2019``).
    processing_config : ProcessingConfig, optional
        Biophotonics preprocessing settings.
    n_estimators : int
        Random Forest tree count.
    random_state : int
        RNG seed.
    train_max_samples : int, optional
        Subsample clinical training data for faster interactive sessions.

    Returns
    -------
    ClinicalFinetuneResult
    """
    from src.data_loader import load_bacteria_labels

    cfg = processing_config or ProcessingConfig()
    metadata = load_bacteria_labels()

    train_data = load_bacteria_split(
        train_split, auto_download=False, max_samples=train_max_samples
    )
    test_data = load_bacteria_split(test_split, auto_download=False)

    train_features = process_batch(train_data.spectral_data, train_data.wavenumbers, cfg)
    test_features = process_batch(test_data.spectral_data, test_data.wavenumbers, cfg)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )

    logger.info(
        "Fine-tuning on %s (%d spectra), evaluating on %s (%d spectra)...",
        train_split,
        train_data.n_samples,
        test_split,
        test_data.n_samples,
    )
    pipeline.fit(train_features, train_data.labels)

    y_pred = pipeline.predict(test_features)
    labels_present = np.sort(np.unique(test_data.labels))
    evaluation = _build_evaluation_result(
        test_data.labels,
        y_pred,
        metadata,
        split_name=test_split,
        labels_subset=labels_present,
    )

    return ClinicalFinetuneResult(
        pipeline=pipeline,
        train_split=train_split,
        test_split=test_split,
        train_samples=train_data.n_samples,
        test_samples=test_data.n_samples,
        accuracy=evaluation.accuracy,
        f1_macro=evaluation.f1_macro,
        report=evaluation.report,
        report_dataframe=evaluation.report_dataframe,
        species_labels=list(CLINICAL_SPECIES_LABELS),
    )


def compare_reference_vs_finetuned(
    reference_pipeline: Pipeline,
    finetuned_pipeline: Pipeline,
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
) -> pd.DataFrame:
    """
    Side-by-side accuracy of reference 30-class vs. clinical fine-tuned model.

    Evaluates both pipelines on ``clinical2019`` patient isolates.
    """
    cfg = processing_config or ProcessingConfig()
    test_data = load_bacteria_split("clinical2019", auto_download=False)
    features = process_batch(test_data.spectral_data, test_data.wavenumbers, cfg)
    y_true = test_data.labels

    ref_pred = reference_pipeline.predict(features)
    ref_acc = accuracy_score(y_true, ref_pred)

    clinic_pred = finetuned_pipeline.predict(features)
    clinic_acc = accuracy_score(y_true, clinic_pred)

    rows = [
        {
            "model": "Reference (30-class)",
            "split": "clinical2019",
            "accuracy": ref_acc,
            "samples": test_data.n_samples,
        },
        {
            "model": "Clinical fine-tuned (5-species)",
            "split": "clinical2019",
            "accuracy": clinic_acc,
            "samples": test_data.n_samples,
        },
    ]
    for label in np.unique(y_true):
        mask = y_true == label
        species = species_name_for_label(int(label), metadata)
        rows.append(
            {
                "model": f"Fine-tuned — {species}",
                "split": "per-species recall",
                "accuracy": float((clinic_pred[mask] == y_true[mask]).mean()),
                "samples": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)
