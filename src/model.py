"""
Machine-learning engine for bacterial Raman spectral fingerprint classification.

A scikit-learn pipeline standardizes processed spectra and applies a non-linear
classifier (Random Forest by default; RBF-SVM optional) to discriminate among
30 Ho et al. reference isolates. Evaluation reports per-strain precision,
recall, and F1 suitable for clinical diagnostic benchmarking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data_loader import (
    BacteriaDataset,
    BacteriaMetadata,
    species_name_for_label,
)
from src.processing import ProcessingConfig, process_batch

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "spectral_fingerprint_engine.joblib"

ClassifierType = Literal["random_forest", "svm_rbf"]


@dataclass
class ModelConfig:
    """Hyper-parameters for the spectral fingerprint classifier."""

    classifier: ClassifierType = "random_forest"
    random_state: int = 42
    n_estimators: int = 300
    max_depth: int | None = None
    svm_c: float = 10.0
    svm_gamma: str | float = "scale"
    processing: ProcessingConfig | None = None


@dataclass
class EvaluationResult:
    """Container for held-out test metrics."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    report: str
    report_dataframe: pd.DataFrame
    confusion: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    split_name: str = "test"


@dataclass
class CrossValidationResult:
    """Stratified k-fold cross-validation scores on processed training features."""

    n_folds: int
    accuracy_mean: float
    accuracy_std: float
    precision_macro_mean: float
    precision_macro_std: float
    recall_macro_mean: float
    recall_macro_std: float
    f1_macro_mean: float
    f1_macro_std: float
    fold_dataframe: pd.DataFrame
    summary: str


@dataclass
class ClinicalEvaluationBundle:
    """Evaluation results across Ho et al. clinical acquisition splits."""

    results: dict[str, EvaluationResult]
    combined_accuracy: float
    combined_f1_macro: float
    summary_dataframe: pd.DataFrame


@dataclass
class PredictionResult:
    """Single-spectrum inference output."""

    predicted_label: int
    predicted_species: str
    confidence: float
    class_probabilities: dict[str, float]


def build_classifier(config: ModelConfig) -> Pipeline:
    """
    Construct a scikit-learn pipeline: StandardScaler → classifier.

    StandardScaler zero-centres each wavenumber channel so that classifiers
    are not biased by absolute intensity offsets remaining after normalization.

    Parameters
    ----------
    config : ModelConfig
        Classifier choice and hyper-parameters.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    if config.classifier == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.random_state,
        )
    elif config.classifier == "svm_rbf":
        estimator = SVC(
            kernel="rbf",
            C=config.svm_c,
            gamma=config.svm_gamma,
            probability=True,
            class_weight="balanced",
            random_state=config.random_state,
        )
    else:
        raise ValueError(f"Unsupported classifier: {config.classifier}")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def prepare_features(
    dataset: BacteriaDataset,
    config: ProcessingConfig | None = None,
) -> np.ndarray:
    """
    Apply the biophotonics pipeline to raw spectra, returning feature matrix X.

    Parameters
    ----------
    dataset : BacteriaDataset
        Raw Raman tensors from :mod:`src.data_loader`.
    config : ProcessingConfig, optional
        Preprocessing hyper-parameters.

    Returns
    -------
    np.ndarray, shape (N, B)
        Normalized fingerprint matrix.
    """
    return process_batch(dataset.spectral_data, dataset.wavenumbers, config=config)


def _build_evaluation_result(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metadata: BacteriaMetadata,
    *,
    split_name: str = "test",
    labels_subset: np.ndarray | None = None,
) -> EvaluationResult:
    """Construct an :class:`EvaluationResult` from ground-truth and predictions."""
    if labels_subset is None:
        labels_subset = np.arange(len(metadata.species_names))

    target_names = [metadata.species_names[int(label)] for label in labels_subset]

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_subset,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_subset,
        target_names=target_names,
        zero_division=0,
    )

    per_class_rows = []
    for label_index, name in zip(labels_subset, target_names):
        stats = report_dict.get(name, report_dict.get(str(label_index), {}))
        if not stats:
            continue
        per_class_rows.append(
            {
                "species": name,
                "label_index": int(label_index),
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1-score"],
                "support": stats["support"],
            }
        )

    return EvaluationResult(
        accuracy=accuracy_score(y_true, y_pred),
        precision_macro=precision_score(
            y_true, y_pred, labels=labels_subset, average="macro", zero_division=0
        ),
        recall_macro=recall_score(
            y_true, y_pred, labels=labels_subset, average="macro", zero_division=0
        ),
        f1_macro=f1_score(y_true, y_pred, labels=labels_subset, average="macro", zero_division=0),
        precision_weighted=precision_score(y_true, y_pred, average="weighted", zero_division=0),
        recall_weighted=recall_score(y_true, y_pred, average="weighted", zero_division=0),
        f1_weighted=f1_score(y_true, y_pred, average="weighted", zero_division=0),
        report=report_text,
        report_dataframe=pd.DataFrame(per_class_rows),
        confusion=confusion_matrix(y_true, y_pred, labels=labels_subset),
        y_true=y_true,
        y_pred=y_pred,
        split_name=split_name,
    )


def train_model(
    train_dataset: BacteriaDataset,
    model_config: ModelConfig | None = None,
) -> Pipeline:
    """
    Fit the spectral fingerprint engine on processed training spectra.

    Parameters
    ----------
    train_dataset : BacteriaDataset
        Ho et al. training partition (optionally subsampled).
    model_config : ModelConfig, optional
        Pipeline and classifier settings.

    Returns
    -------
    Pipeline
        Fitted scikit-learn pipeline.
    """
    cfg = model_config or ModelConfig()
    processing_cfg = cfg.processing or ProcessingConfig()

    logger.info("Preprocessing %d training spectra...", train_dataset.n_samples)
    features = prepare_features(train_dataset, processing_cfg)

    pipeline = build_classifier(cfg)
    logger.info("Training %s classifier...", cfg.classifier)
    pipeline.fit(features, train_dataset.labels)
    logger.info("Training complete.")
    return pipeline


def evaluate_model(
    pipeline: Pipeline,
    test_dataset: BacteriaDataset,
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
) -> EvaluationResult:
    """
    Score a fitted pipeline on held-out spectra with full classification report.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted model from :func:`train_model`.
    test_dataset : BacteriaDataset
        Held-out Ho et al. test split.
    metadata : BacteriaMetadata
        Species names for readable reports.
    processing_config : ProcessingConfig, optional
        Must match training preprocessing.

    Returns
    -------
    EvaluationResult
        Accuracy, macro/weighted metrics, and per-class report.
    """
    features = prepare_features(test_dataset, processing_config)
    y_true = test_dataset.labels
    y_pred = pipeline.predict(features)

    return _build_evaluation_result(
        y_true,
        y_pred,
        metadata,
        split_name=test_dataset.split,
    )


def cross_validate_model(
    train_dataset: BacteriaDataset,
    model_config: ModelConfig | None = None,
    n_folds: int = 5,
    max_samples: int | None = None,
) -> CrossValidationResult:
    """
    Run stratified k-fold cross-validation on processed training spectra.

    Cross-validation estimates generalisation variance when hold-out test
    labels are unavailable or when hyper-parameter stability must be assessed.
    Preprocessing is applied once per spectrum (independent of fold assignment).

    Parameters
    ----------
    train_dataset : BacteriaDataset
        Reference training corpus.
    model_config : ModelConfig, optional
        Classifier configuration replicated in each fold.
    n_folds : int, default=5
        Number of stratified folds.
    max_samples : int, optional
        Optional stratified subsample to accelerate CV in interactive sessions.

    Returns
    -------
    CrossValidationResult
        Per-fold and mean/std metrics.
    """
    cfg = model_config or ModelConfig()
    processing_cfg = cfg.processing or ProcessingConfig()

    dataset = train_dataset
    if max_samples is not None and max_samples < train_dataset.n_samples:
        from src.data_loader import _stratified_subsample

        spectral_data, labels = _stratified_subsample(
            train_dataset.spectral_data,
            train_dataset.labels,
            max_samples,
            cfg.random_state,
        )
        dataset = BacteriaDataset(
            spectral_data=spectral_data,
            labels=labels,
            wavenumbers=train_dataset.wavenumbers,
            split=train_dataset.split,
        )

    logger.info(
        "Cross-validating on %d spectra with %d-fold stratified CV...",
        dataset.n_samples,
        n_folds,
    )
    features = prepare_features(dataset, processing_cfg)
    pipeline = build_classifier(cfg)

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.random_state)
    cv_output = cross_validate(
        pipeline,
        features,
        dataset.labels,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    fold_rows = []
    for fold_index in range(n_folds):
        fold_rows.append(
            {
                "fold": fold_index + 1,
                "accuracy": cv_output["test_accuracy"][fold_index],
                "precision_macro": cv_output["test_precision_macro"][fold_index],
                "recall_macro": cv_output["test_recall_macro"][fold_index],
                "f1_macro": cv_output["test_f1_macro"][fold_index],
            }
        )
    fold_df = pd.DataFrame(fold_rows)

    summary = (
        f"{n_folds}-fold CV on {dataset.n_samples} spectra\n"
        f"Accuracy: {fold_df['accuracy'].mean():.1%} ± {fold_df['accuracy'].std():.1%}\n"
        f"Macro F1: {fold_df['f1_macro'].mean():.3f} ± {fold_df['f1_macro'].std():.3f}"
    )

    return CrossValidationResult(
        n_folds=n_folds,
        accuracy_mean=float(fold_df["accuracy"].mean()),
        accuracy_std=float(fold_df["accuracy"].std()),
        precision_macro_mean=float(fold_df["precision_macro"].mean()),
        precision_macro_std=float(fold_df["precision_macro"].std()),
        recall_macro_mean=float(fold_df["recall_macro"].mean()),
        recall_macro_std=float(fold_df["recall_macro"].std()),
        f1_macro_mean=float(fold_df["f1_macro"].mean()),
        f1_macro_std=float(fold_df["f1_macro"].std()),
        fold_dataframe=fold_df,
        summary=summary,
    )


def evaluate_clinical_splits(
    pipeline: Pipeline,
    clinical_datasets: dict[str, BacteriaDataset],
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
) -> ClinicalEvaluationBundle:
    """
    Evaluate a reference-trained model on Ho et al. clinical patient isolates.

    Clinical partitions (2018/2019) contain spectra from five species mapped to
    reference label indices {0, 2, 3, 5, 6}. Metrics are computed on the
    species present in each split to reflect real-world diagnostic cohorts.

    Parameters
    ----------
    pipeline : Pipeline
        Classifier trained on reference isolates.
    clinical_datasets : dict
        Output of :func:`src.data_loader.load_clinical_datasets`.
    metadata : BacteriaMetadata
        Reference taxonomy for label decoding.
    processing_config : ProcessingConfig, optional
        Preprocessing settings used during reference training.

    Returns
    -------
    ClinicalEvaluationBundle
        Per-split and pooled clinical metrics.
    """
    results: dict[str, EvaluationResult] = {}
    summary_rows = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for split_name, dataset in clinical_datasets.items():
        logger.info("Evaluating clinical split '%s' (%d spectra)...", split_name, dataset.n_samples)
        features = prepare_features(dataset, processing_config)
        y_true = dataset.labels
        y_pred = pipeline.predict(features)
        labels_present = np.sort(np.unique(y_true))

        evaluation = _build_evaluation_result(
            y_true,
            y_pred,
            metadata,
            split_name=split_name,
            labels_subset=labels_present,
        )
        results[split_name] = evaluation
        all_true.append(y_true)
        all_pred.append(y_pred)

        summary_rows.append(
            {
                "split": split_name,
                "samples": dataset.n_samples,
                "species_count": len(labels_present),
                "accuracy": evaluation.accuracy,
                "precision_macro": evaluation.precision_macro,
                "recall_macro": evaluation.recall_macro,
                "f1_macro": evaluation.f1_macro,
            }
        )

    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)
    labels_all = np.sort(np.unique(y_true_all))
    pooled = _build_evaluation_result(
        y_true_all,
        y_pred_all,
        metadata,
        split_name="clinical_pooled",
        labels_subset=labels_all,
    )
    results["clinical_pooled"] = pooled

    summary_rows.append(
        {
            "split": "clinical_pooled",
            "samples": int(y_true_all.size),
            "species_count": len(labels_all),
            "accuracy": pooled.accuracy,
            "precision_macro": pooled.precision_macro,
            "recall_macro": pooled.recall_macro,
            "f1_macro": pooled.f1_macro,
        }
    )

    return ClinicalEvaluationBundle(
        results=results,
        combined_accuracy=pooled.accuracy,
        combined_f1_macro=pooled.f1_macro,
        summary_dataframe=pd.DataFrame(summary_rows),
    )


def predict_spectrum(
    pipeline: Pipeline,
    spectrum: np.ndarray,
    wavenumbers: np.ndarray,
    metadata: BacteriaMetadata,
    processing_config: ProcessingConfig | None = None,
) -> PredictionResult:
    """
    Classify a single raw spectrum and return species name with confidence.

    Confidence is the maximum predicted class probability (Random Forest
    ``predict_proba`` or RBF-SVM Platt-scaled probabilities).

    Parameters
    ----------
    pipeline : Pipeline
        Fitted classifier.
    spectrum : array, shape (B,)
        Raw Raman intensities.
    wavenumbers : array, shape (B,)
        Raman shift axis.
    metadata : BacteriaMetadata
        Species label mapping.
    processing_config : ProcessingConfig, optional
        Preprocessing settings used during training.

    Returns
    -------
    PredictionResult
    """
    from src.processing import process_spectrum

    cfg = processing_config or ProcessingConfig()
    processed = process_spectrum(spectrum, wavenumbers, cfg)
    feature_vector = processed.normalized.reshape(1, -1)

    predicted_label = int(pipeline.predict(feature_vector)[0])
    probabilities = pipeline.predict_proba(feature_vector)[0]
    confidence = float(np.max(probabilities))

    class_probabilities = {
        metadata.species_names[index]: float(prob)
        for index, prob in enumerate(probabilities)
    }

    return PredictionResult(
        predicted_label=predicted_label,
        predicted_species=species_name_for_label(predicted_label, metadata),
        confidence=confidence,
        class_probabilities=class_probabilities,
    )


def save_model(
    pipeline: Pipeline,
    path: Path | str = DEFAULT_MODEL_PATH,
    *,
    processing_config: ProcessingConfig | None = None,
    model_config: ModelConfig | None = None,
    antibiotic_pipeline: Pipeline | None = None,
    antibiotic_encoder=None,
    clinical_pipeline: Pipeline | None = None,
) -> Path:
    """Persist fitted pipelines and configuration metadata to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "processing_config": processing_config or ProcessingConfig(),
        "model_config": model_config or ModelConfig(),
        "antibiotic_pipeline": antibiotic_pipeline,
        "antibiotic_encoder": antibiotic_encoder,
        "clinical_pipeline": clinical_pipeline,
    }
    joblib.dump(payload, destination)
    logger.info("Model saved to %s", destination)
    return destination


def load_model(
    path: Path | str = DEFAULT_MODEL_PATH,
) -> dict:
    """Load a persisted engine bundle (species, antibiotic, optional clinical)."""
    return joblib.load(path)
