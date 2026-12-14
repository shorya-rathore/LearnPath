"""Tests for the known-parameter synthetic physics simulator."""

import pandas as pd
import pytest

from learnpath.graph import topological_order
from simulator.simulate import (
    BKTParameters,
    load_concept_graph,
    simulate_students,
)


def test_physics_graph_is_acyclic_and_respects_prerequisites() -> None:
    concepts, prerequisites = load_concept_graph()
    order = topological_order(prerequisites)
    position = {concept: index for index, concept in enumerate(order)}

    assert set(order) == set(concepts)
    for concept, required_concepts in prerequisites.items():
        for required in required_concepts:
            assert position[required] < position[concept]


def test_cycle_in_prerequisites_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="contains a cycle"):
        topological_order({"vectors": ["kinematics"], "kinematics": ["vectors"]})


def test_unknown_prerequisite_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="Unknown prerequisite"):
        topological_order({"kinematics": ["missing_concept"]})


def test_simulation_is_reproducible_for_a_fixed_seed() -> None:
    first_logs, first_states = simulate_students(
        num_students=8, attempts_per_student=12, seed=7
    )
    second_logs, second_states = simulate_students(
        num_students=8, attempts_per_student=12, seed=7
    )

    pd.testing.assert_frame_equal(first_logs, second_logs)
    pd.testing.assert_frame_equal(first_states, second_states)


def test_simulator_recovers_known_bkt_rates_by_counting() -> None:
    parameters = BKTParameters()
    logs, states = simulate_students(
        num_students=2_000,
        attempts_per_student=80,
        seed=42,
        parameters=parameters,
    )

    unknown = ~states["known_before"]
    known = states["known_before"]
    estimated_guess = logs.loc[unknown, "correct"].mean()
    estimated_slip = 1.0 - logs.loc[known, "correct"].mean()
    estimated_learning = states.loc[
        unknown & states["prerequisites_met"], "learned_this_attempt"
    ].mean()

    known_rate = states["known_before"].mean()
    expected_correct_rate = (
        known_rate * (1.0 - parameters.slip)
        + (1.0 - known_rate) * parameters.guess
    )

    assert abs(estimated_guess - parameters.guess) < 0.02
    assert abs(estimated_slip - parameters.slip) < 0.015
    assert abs(estimated_learning - parameters.learning) < 0.02
    assert abs(logs["correct"].mean() - expected_correct_rate) < 0.01
    assert states["prerequisites_met"].all()
