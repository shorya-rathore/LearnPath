import numpy as np
import pandas as pd
import pytest

from learnpath.at_risk import build_at_risk_examples, score_at_risk


def test_at_risk_uses_only_first_n_features_and_future_target() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 1, 1],
            "order_id": [4, 2, 1, 3, 1, 2],
            "skill_id": ["B", "A", "A", "A", "B", "B"],
            "correct": [1, 0, 1, 0, 1, 0],
        }
    )

    example = build_at_risk_examples(
        interactions,
        early_attempts=2,
        future_attempts=2,
        risk_accuracy_threshold=0.6,
    ).iloc[0]

    # Duplicate skill rows for order IDs 1 and 2 count once each.
    assert example["early_accuracy"] == 0.5
    assert example["accuracy_change"] == -1.0
    assert example["future_accuracy"] == 0.5
    assert example["at_risk"] == 1


def test_students_without_a_full_future_window_are_excluded() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "order_id": [1, 2, 3],
            "correct": [1, 0, 1],
        }
    )
    examples = build_at_risk_examples(interactions, early_attempts=2, future_attempts=2)
    assert examples.empty


def test_at_risk_labels_use_strictly_less_than_accuracy_threshold() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1] * 4,
            "order_id": [1, 2, 3, 4],
            "correct": [0, 1, 0, 1],
        }
    )
    example = build_at_risk_examples(
        interactions,
        early_attempts=2,
        future_attempts=2,
        risk_accuracy_threshold=0.5,
    ).iloc[0]
    assert example["at_risk"] == 0


def test_score_at_risk_includes_prevalence_and_ranking_metrics() -> None:
    scores = score_at_risk(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert scores["risk_prevalence"] == 0.5
    assert scores["auc"] == 1.0
    assert scores["average_precision"] == 1.0
    assert scores["recall_at_0_5"] == 1.0


def test_at_risk_rejects_invalid_attempt_windows_and_data() -> None:
    rows = pd.DataFrame({"user_id": [1], "order_id": [1], "correct": [2]})
    with pytest.raises(ValueError, match="at least 1"):
        build_at_risk_examples(rows, early_attempts=0)
    with pytest.raises(ValueError, match="0 or 1"):
        build_at_risk_examples(rows, early_attempts=1)
