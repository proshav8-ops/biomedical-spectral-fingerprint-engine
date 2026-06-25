"""
Open benchmark harness for Raman pathogen fingerprint engines.

Provides a reproducible, standardised evaluation protocol that external
researchers can run and submit scores against — positioning this project
as a community benchmark platform.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.antibiotics import evaluate_antibiotic_classifier, train_antibiotic_classifier
from src.clinical_finetune import finetune_clinical_model
from src.data_loader import load_bacteria_labels, load_train_test_datasets
from src.model import (
    ModelConfig,
    cross_validate_model,
    evaluate_clinical_splits,
    evaluate_model,
    train_model,
)
from src.processing import ProcessingConfig

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEADERBOARD = PROJECT_ROOT / "benchmarks" / "leaderboard.jsonl"


@dataclass
class BenchmarkScores:
    """Standardised metric bundle for leaderboard submission."""

    engine_name: str
    timestamp: str
    train_samples: int
    classifier: str
    reference_test_accuracy: float
    reference_test_f1_macro: float
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_f1_macro_mean: float
    clinical_pooled_accuracy: float
    clinical_pooled_f1_macro: float
    clinical_finetune_accuracy: float
    clinical_finetune_f1_macro: float
    antibiotic_test_accuracy: float
    notes: str = ""


@dataclass
class BenchmarkReport:
    """Full benchmark run output."""

    scores: BenchmarkScores
    reference_evaluation: object
    cv_result: object
    clinical_bundle: object
    clinical_finetune: object
    antibiotic_evaluation: object
    summary_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)


def run_full_benchmark(
    train_max_samples: int = 6000,
    classifier: str = "random_forest",
    n_estimators: int = 300,
    cv_folds: int = 5,
    engine_name: str = "spectral-fingerprint-engine",
) -> BenchmarkReport:
    """
    Execute the complete open benchmark protocol.

    Steps
    -----
    1. Train reference 30-class model → evaluate on ``test``.
    2. Stratified k-fold CV on training corpus.
    3. Evaluate reference model on clinical 2018/2019 splits.
    4. Fine-tune on clinical2018 → evaluate on clinical2019.
    5. Train and evaluate antibiotic classifier.

    Returns
    -------
    BenchmarkReport
    """
    from src.data_loader import load_clinical_datasets

    metadata = load_bacteria_labels()
    train, test, _ = load_train_test_datasets(train_max_samples=train_max_samples)
    processing_config = ProcessingConfig()
    model_config = ModelConfig(
        classifier=classifier,
        n_estimators=n_estimators,
        processing=processing_config,
    )

    cv_result = cross_validate_model(
        train, model_config, n_folds=cv_folds, max_samples=train_max_samples
    )
    pipeline = train_model(train, model_config)
    ref_eval = evaluate_model(pipeline, test, metadata, processing_config)

    clinical_data = load_clinical_datasets(auto_download=False)
    clinical_bundle = evaluate_clinical_splits(
        pipeline, clinical_data, metadata, processing_config
    )

    finetune = finetune_clinical_model(
        processing_config=processing_config,
        n_estimators=n_estimators,
        train_max_samples=min(2000, train_max_samples),
    )

    ab_pipeline, ab_encoder = train_antibiotic_classifier(
        train, metadata, processing_config, model_config
    )
    ab_eval = evaluate_antibiotic_classifier(
        ab_pipeline, ab_encoder, test, metadata, processing_config
    )

    pooled = clinical_bundle.results["clinical_pooled"]
    scores = BenchmarkScores(
        engine_name=engine_name,
        timestamp=datetime.now(timezone.utc).isoformat(),
        train_samples=train.n_samples,
        classifier=classifier,
        reference_test_accuracy=ref_eval.accuracy,
        reference_test_f1_macro=ref_eval.f1_macro,
        cv_accuracy_mean=cv_result.accuracy_mean,
        cv_accuracy_std=cv_result.accuracy_std,
        cv_f1_macro_mean=cv_result.f1_macro_mean,
        clinical_pooled_accuracy=pooled.accuracy,
        clinical_pooled_f1_macro=pooled.f1_macro,
        clinical_finetune_accuracy=finetune.accuracy,
        clinical_finetune_f1_macro=finetune.f1_macro,
        antibiotic_test_accuracy=ab_eval.accuracy,
    )

    summary = pd.DataFrame(
        [
            {"metric": "Reference test accuracy", "value": f"{scores.reference_test_accuracy:.1%}"},
            {"metric": "Reference test F1 (macro)", "value": f"{scores.reference_test_f1_macro:.3f}"},
            {"metric": "CV accuracy", "value": f"{scores.cv_accuracy_mean:.1%} ± {scores.cv_accuracy_std:.1%}"},
            {"metric": "Clinical pooled accuracy (reference model)", "value": f"{scores.clinical_pooled_accuracy:.1%}"},
            {"metric": "Clinical fine-tune accuracy (2019)", "value": f"{scores.clinical_finetune_accuracy:.1%}"},
            {"metric": "Antibiotic test accuracy", "value": f"{scores.antibiotic_test_accuracy:.1%}"},
        ]
    )

    return BenchmarkReport(
        scores=scores,
        reference_evaluation=ref_eval,
        cv_result=cv_result,
        clinical_bundle=clinical_bundle,
        clinical_finetune=finetune,
        antibiotic_evaluation=ab_eval,
        summary_dataframe=summary,
    )


def append_to_leaderboard(
    scores: BenchmarkScores,
    path: Path | str = DEFAULT_LEADERBOARD,
) -> Path:
    """Append a benchmark score entry to the JSONL leaderboard file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(scores)) + "\n")
    logger.info("Benchmark entry appended to %s", destination)
    return destination


def load_leaderboard(path: Path | str = DEFAULT_LEADERBOARD) -> pd.DataFrame:
    """Load all leaderboard entries as a sorted DataFrame."""
    destination = Path(path)
    if not destination.exists():
        return pd.DataFrame()
    rows = []
    for line in destination.read_text(encoding="utf-8").strip().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values("reference_test_accuracy", ascending=False)
