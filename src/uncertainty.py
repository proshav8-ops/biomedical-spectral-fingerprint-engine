"""
Uncertainty quantification and clinical decision gating.

Implements entropy-based ambiguity scoring and confidence thresholds so the
engine can recommend *report* vs. *escalate to culture* — critical for
regulatory-grade diagnostic workflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np

Action = Literal["report", "escalate_to_culture"]


class DiagnosticAction(str, Enum):
    REPORT = "report"
    ESCALATE = "escalate_to_culture"


@dataclass
class UncertaintyMetrics:
    """Probabilistic uncertainty measures for a single prediction."""

    confidence: float
    entropy: float
    margin: float
    is_ambiguous: bool


@dataclass
class DiagnosticDecision:
    """Full clinical decision output with recommended action."""

    predicted_species: str
    confidence: float
    entropy: float
    margin: float
    action: Action
    action_label: str
    reason: str
    probabilities: dict[str, float]


def compute_uncertainty(probabilities: np.ndarray) -> UncertaintyMetrics:
    """
    Compute confidence, Shannon entropy, and top-1 vs top-2 margin.

    Parameters
    ----------
    probabilities : array, shape (C,)
        Non-negative class probabilities summing to ~1.

    Returns
    -------
    UncertaintyMetrics
    """
    probs = np.clip(probabilities, 1e-12, 1.0)
    probs = probs / probs.sum()
    confidence = float(np.max(probs))
    entropy = float(-np.sum(probs * np.log(probs)))
    sorted_probs = np.sort(probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else confidence
    max_entropy = float(np.log(len(probs)))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    is_ambiguous = normalized_entropy > 0.65 or margin < 0.15
    return UncertaintyMetrics(
        confidence=confidence,
        entropy=entropy,
        margin=margin,
        is_ambiguous=is_ambiguous,
    )


def make_diagnostic_decision(
    class_names: list[str],
    probabilities: np.ndarray,
    *,
    confidence_threshold: float = 0.55,
    margin_threshold: float = 0.12,
    entropy_threshold: float = 0.70,
) -> DiagnosticDecision:
    """
    Apply clinical gating rules to a probability vector.

    Rules (any triggers escalation):
    1. Top-class confidence below ``confidence_threshold``.
    2. Margin between top-2 classes below ``margin_threshold``.
    3. Normalised entropy above ``entropy_threshold``.

    Parameters
    ----------
    class_names : list of str
        Human-readable class labels aligned with ``probabilities``.
    probabilities : array
        Class probability vector.
    confidence_threshold : float
        Minimum confidence to auto-report.
    margin_threshold : float
        Minimum gap between top two classes.
    entropy_threshold : float
        Maximum normalised entropy (0–1) for auto-report.

    Returns
    -------
    DiagnosticDecision
    """
    metrics = compute_uncertainty(probabilities)
    predicted_index = int(np.argmax(probabilities))
    predicted_species = class_names[predicted_index]
    max_entropy = float(np.log(len(probabilities)))
    norm_entropy = metrics.entropy / max_entropy if max_entropy > 0 else 0.0

    reasons: list[str] = []
    if metrics.confidence < confidence_threshold:
        reasons.append(f"low confidence ({metrics.confidence:.1%} < {confidence_threshold:.0%})")
    if metrics.margin < margin_threshold:
        reasons.append(f"ambiguous top-2 margin ({metrics.margin:.2f} < {margin_threshold:.2f})")
    if norm_entropy > entropy_threshold:
        reasons.append(f"high entropy ({norm_entropy:.2f} > {entropy_threshold:.2f})")

    if reasons:
        action: Action = "escalate_to_culture"
        action_label = "Escalate to culture"
        reason = "Model uncertain — " + "; ".join(reasons) + ". Recommend gold-standard culture."
    else:
        action = "report"
        action_label = "Report result"
        reason = (
            f"Sufficient confidence ({metrics.confidence:.1%}) and clear class separation "
            f"(margin {metrics.margin:.2f})."
        )

    prob_dict = {name: float(prob) for name, prob in zip(class_names, probabilities)}
    return DiagnosticDecision(
        predicted_species=predicted_species,
        confidence=metrics.confidence,
        entropy=metrics.entropy,
        margin=metrics.margin,
        action=action,
        action_label=action_label,
        reason=reason,
        probabilities=prob_dict,
    )
