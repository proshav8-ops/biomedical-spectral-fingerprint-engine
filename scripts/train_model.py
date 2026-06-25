#!/usr/bin/env python
"""
Train and persist the Biomedical Spectral Fingerprint Engine from the CLI.

Example
-------
    python scripts/train_model.py --train-samples 6000 --classifier random_forest
    python scripts/train_model.py --cross-validate --cv-folds 5
    python scripts/train_model.py --evaluate-clinical
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (  # noqa: E402
    load_clinical_datasets,
    load_train_test_datasets,
    summarize_dataset,
)
from src.model import (  # noqa: E402
    ModelConfig,
    cross_validate_model,
    evaluate_clinical_splits,
    evaluate_model,
    prepare_features,
    save_model,
    train_model,
)
from src.processing import ProcessingConfig  # noqa: E402
from src.visualization import compute_pca_embedding  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-samples",
        type=int,
        default=6000,
        help="Stratified subsample of the 60k training corpus (default: 6000).",
    )
    parser.add_argument(
        "--classifier",
        choices=["random_forest", "svm_rbf"],
        default="random_forest",
    )
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "spectral_fingerprint_engine.joblib",
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Run stratified k-fold CV on the training corpus.",
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--cv-samples",
        type=int,
        default=None,
        help="Optional subsample size for faster cross-validation.",
    )
    parser.add_argument(
        "--evaluate-clinical",
        action="store_true",
        help="Score the model on clinical2018 and clinical2019 patient isolates.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=3,
        help="Number of PCA components to report after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train, test, metadata = load_train_test_datasets(train_max_samples=args.train_samples)

    logger.info("Training set:\n%s", summarize_dataset(train, metadata))
    logger.info("Test set:\n%s", summarize_dataset(test, metadata))

    processing_config = ProcessingConfig()
    model_config = ModelConfig(
        classifier=args.classifier,
        n_estimators=args.n_estimators,
        processing=processing_config,
    )

    if args.cross_validate:
        cv_result = cross_validate_model(
            train,
            model_config,
            n_folds=args.cv_folds,
            max_samples=args.cv_samples or args.train_samples,
        )
        logger.info("\n%s", cv_result.summary)
        logger.info("\nPer-fold scores:\n%s", cv_result.fold_dataframe.to_string(index=False))

    pipeline = train_model(train, model_config)
    evaluation = evaluate_model(pipeline, test, metadata, processing_config)

    logger.info("Reference test accuracy: %.2f%%", evaluation.accuracy * 100)
    logger.info("Macro F1: %.3f", evaluation.f1_macro)
    logger.info("\n%s", evaluation.report)

    if args.evaluate_clinical:
        clinical = load_clinical_datasets(auto_download=False)
        clinical_eval = evaluate_clinical_splits(pipeline, clinical, metadata, processing_config)
        logger.info("\nClinical evaluation summary:\n%s", clinical_eval.summary_dataframe.to_string(index=False))
        for split_name, result in clinical_eval.results.items():
            if split_name == "clinical_pooled":
                continue
            logger.info("\n--- %s ---\n%s", split_name, result.report)

    train_features = prepare_features(train, processing_config)
    pca_result = compute_pca_embedding(
        train,
        metadata,
        features=train_features,
        n_components=args.pca_components,
        max_points=min(3000, train.n_samples),
    )
    logger.info(
        "PCA explained variance (first %d components): %s",
        args.pca_components,
        ", ".join(f"{value:.1%}" for value in pca_result.explained_variance_ratio),
    )

    save_model(
        pipeline,
        args.output,
        processing_config=processing_config,
        model_config=model_config,
    )


if __name__ == "__main__":
    main()
