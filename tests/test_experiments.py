import numpy as np
import pandas as pd
import pytest

from learnpath.bkt import BKTFitResult, BKTParameters
from learnpath.evaluate import predict_bkt_sequentially, score_predictions
from learnpath.features import add_history_features


def test_history_features_exclude_current_multiskill_event() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "order_id": [10, 10, 20, 30],
            "skill_id": ["A", "B", "A", "B"],
            "correct": [1, 1, 0, 0],
        }
    )

    featured = add_history_features(interactions)

    assert featured.loc[0, "prior_student_attempts"] == 0
    assert featured.loc[1, "prior_student_attempts"] == 0
    assert featured.loc[2, "prior_student_attempts"] == 2
    assert featured.loc[2, "prior_skill_successes"] == 1
    assert featured.loc[3, "prior_skill_attempts"] == 1
    assert featured.loc[3, "prior_skill_successes"] == 1
    assert featured.loc[3, "prior_student_accuracy"] == pytest.approx(2 / 3)


def test_history_features_are_independent_between_students() -> None:
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "order_id": [1, 2, 3],
            "skill_id": ["A", "A", "A"],
            "correct": [1, 0, 0],
        }
    )
    featured = add_history_features(interactions)
    assert featured.loc[2, "prior_student_attempts"] == 0
    assert featured.loc[2, "prior_skill_attempts"] == 0
    assert featured.loc[2, "prior_student_accuracy"] == 0.5


def test_score_predictions_reports_valid_probability_metrics() -> None:
    metrics = score_predictions(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert metrics["auc"] == 1.0
    assert metrics["log_loss"] < 0.25
    assert metrics["brier"] < 0.05


def test_score_predictions_rejects_mismatched_arrays() -> None:
    with pytest.raises(ValueError, match="matching"):
        score_predictions(np.array([0, 1]), np.array([0.5]))


def test_bkt_predictions_use_current_answer_only_after_prediction() -> None:
    params = BKTParameters(initial_mastery=0.2, learning=0.1, guess=0.2, slip=0.1)
    fitted = {"A": BKTFitResult(params, (-1.0,))}
    first = pd.DataFrame(
        {
            "user_id": [1, 1],
            "skill_id": ["A", "A"],
            "order_id": [1, 2],
            "correct": [1, 0],
        }
    )
    changed = first.copy()
    changed.loc[0, "correct"] = 0

    first_predictions = predict_bkt_sequentially(first, fitted, {})
    changed_predictions = predict_bkt_sequentially(changed, fitted, {})

    assert first_predictions[0] == changed_predictions[0]
    assert first_predictions[1] != changed_predictions[1]
