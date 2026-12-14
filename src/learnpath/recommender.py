"""Prerequisite-aware concept practice recommendations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from learnpath.graph import topological_order


@dataclass(frozen=True)
class ConceptRecommendation:
    """One concept that is ready for practice, with its reason and priority."""

    concept_id: str
    estimated_mastery: float
    priority_score: float
    reason: str


def recommend_concepts(
    mastery: Mapping[str, float],
    prerequisites: Mapping[str, Sequence[str]],
    *,
    mastery_threshold: float = 0.8,
    limit: int = 3,
) -> list[ConceptRecommendation]:
    """Recommend the least-mastered concepts whose prerequisites are ready.

    A missing mastery estimate is treated as 0.0 (not yet demonstrated).
    Concepts at or above ``mastery_threshold`` are considered mastered. Ties
    are resolved in prerequisite-first graph order for reproducible results.
    """
    if not math.isfinite(mastery_threshold) or not 0.0 < mastery_threshold <= 1.0:
        raise ValueError("mastery_threshold must be a finite number in (0, 1]")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    for concept, value in mastery.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Mastery for {concept!r} must be a probability in [0, 1]")

    order = topological_order(prerequisites)
    order_index = {concept: index for index, concept in enumerate(order)}
    candidates: list[ConceptRecommendation] = []
    for concept in order:
        estimated = float(mastery.get(concept, 0.0))
        if estimated >= mastery_threshold:
            continue
        required = prerequisites[concept]
        if any(mastery.get(item, 0.0) < mastery_threshold for item in required):
            continue

        if required:
            ready = ", ".join(required)
            reason = (
                f"Prerequisites are ready ({ready}); this concept needs more practice."
            )
        else:
            reason = "This concept is ready to practise and needs more practice."
        candidates.append(
            ConceptRecommendation(
                concept_id=concept,
                estimated_mastery=estimated,
                priority_score=1.0 - estimated,
                reason=reason,
            )
        )

    candidates.sort(
        key=lambda item: (-item.priority_score, order_index[item.concept_id])
    )
    return candidates[:limit]
