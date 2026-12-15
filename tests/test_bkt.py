"""Tests for manual Bayesian Knowledge Tracing and its EM fitter."""

import pandas as pd
import pytest

from learnpath.bkt import (
    BKTParameters,
    fit_bkt,
    fit_bkt_by_skill,
    predict_correct,
    update_mastery,
)
from simulator.simulate import BKTParameters as SimulatorParameters
from simulator.simulate import simulate_students


def test_correct_answer_update_matches_bayes_and_learning_formula() -> None:
    parameters = BKTParameters(initial_mastery=0.5, learning=0.2, guess=0.2, slip=0.1)

    # Posterior = .5*.9 / (.5*.9 + .5*.2); then apply learning probability.
    posterior = 0.45 / 0.55
    expected = posterior + (1.0 - posterior) * 0.2
    assert update_mastery(0.5, True, parameters) == pytest.approx(expected)


def test_incorrect_answer_update_matches_bayes_and_learning_formula() -> None:
    parameters = BKTParameters(initial_mastery=0.5, learning=0.2, guess=0.2, slip=0.1)

    posterior = 0.05 / 0.45
    expected = posterior + (1.0 - posterior) * 0.2
    assert update_mastery(0.5, False, parameters) == pytest.approx(expected)


def test_prediction_matches_mastery_weighted_guess_and_slip() -> None:
    parameters = BKTParameters(guess=0.2, slip=0.1)

    assert predict_correct(0.5, parameters) == pytest.approx(0.55)


def test_update_and_prediction_keep_probabilities_valid() -> None:
    parameters = BKTParameters()

    for answer in (False, True):
        updated = update_mastery(0.0, answer, parameters)
        assert 0.0 <= updated <= 1.0
        assert 0.0 <= predict_correct(updated, parameters) <= 1.0

    with pytest.raises(ValueError, match="prior_mastery"):
        update_mastery(1.1, True, parameters)
    with pytest.raises(ValueError, match="mastery"):
        predict_correct(-0.1, parameters)


def test_correct_answer_does_not_lower_mastery_with_sensible_parameters() -> None:
    parameters = BKTParameters(learning=0.2, guess=0.2, slip=0.1)

    for mastery in (0.0, 0.1, 0.25, 0.5, 0.9, 1.0):
        updated = update_mastery(mastery, True, parameters)
        if mastery == 1.0:
            assert updated == 1.0
        else:
            assert updated >= mastery


def test_incorrect_answers_can_update_a_numerically_saturated_mastery() -> None:
    parameters = BKTParameters()
    for mastery in (0.9, 0.99, 0.999999, 1.0):
        assert update_mastery(mastery, False, parameters) < mastery
    assert update_mastery(1.0, False, parameters) == pytest.approx(1.0 - 1e-6)

    mastery = 0.25
    for _ in range(500):
        mastery = update_mastery(mastery, True, parameters)

    assert mastery < 1.0
    after_correct_answers = mastery
    for _ in range(4):
        mastery = update_mastery(mastery, False, parameters)
    assert mastery < after_correct_answers


def test_incorrect_answer_can_raise_mastery_below_default_bkt_floor() -> None:
    parameters = BKTParameters()

    assert update_mastery(0.2, False, parameters) > 0.2


def test_repeated_incorrect_answers_converge_to_bkt_no_forgetting_floor() -> None:
    parameters = BKTParameters()
    mastery = parameters.initial_mastery
    for _ in range(100):
        mastery = update_mastery(mastery, False, parameters)

    assert mastery == pytest.approx(0.2285714285714286)


def test_em_likelihood_does_not_decrease() -> None:
    sequences = [
        [0, 0, 1, 0, 1, 1, 1, 1],
        [1, 1, 0, 1, 1, 1],
        [0, 1, 0, 0, 1, 1, 1],
    ]
    result = fit_bkt(sequences, random_starts=3, max_iter=50, random_state=11)

    assert all(
        later >= earlier - 1e-10
        for earlier, later in zip(
            result.log_likelihood_history, result.log_likelihood_history[1:]
        )
    )


def test_em_recovers_simulator_parameters_approximately() -> None:
    truth = SimulatorParameters(
        initial_mastery=0.2,
        learning=0.12,
        guess=0.18,
        slip=0.07,
    )
    logs, _ = simulate_students(
        num_students=1_200,
        attempts_per_student=25,
        seed=73,
        parameters=truth,
        prerequisites={"one_concept": []},
    )
    sequences = [
        rows["correct"].tolist()
        for _, rows in logs.groupby("user_id", sort=True)
    ]
    result = fit_bkt(
        sequences,
        random_starts=4,
        max_iter=80,
        random_state=17,
    )

    assert result.parameters.initial_mastery == pytest.approx(
        truth.initial_mastery, abs=0.08
    )
    assert result.parameters.learning == pytest.approx(truth.learning, abs=0.04)
    assert result.parameters.guess == pytest.approx(truth.guess, abs=0.05)
    assert result.parameters.slip == pytest.approx(truth.slip, abs=0.03)


def test_fit_by_skill_builds_student_sequences_in_order() -> None:
    interactions = pd.DataFrame(
        [
            {"user_id": 1, "skill_id": "vectors", "order_id": 2, "correct": 1},
            {"user_id": 1, "skill_id": "vectors", "order_id": 1, "correct": 0},
            {"user_id": 2, "skill_id": "vectors", "order_id": 1, "correct": 1},
        ]
    )

    result = fit_bkt_by_skill(
        interactions, random_starts=1, max_iter=2, random_state=4
    )
    assert set(result) == {"vectors"}
    assert result["vectors"].log_likelihood_history


def test_invalid_observation_sequences_are_rejected() -> None:
    with pytest.raises(ValueError, match="0/1"):
        fit_bkt([[0, 1, 2]])
    with pytest.raises(ValueError, match="non-empty"):
        fit_bkt([[]])
