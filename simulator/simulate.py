"""Generate synthetic physics practice data with known hidden mastery states."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from learnpath.graph import topological_order

DEFAULT_GRAPH_PATH = Path(__file__).with_name("physics_graph.json")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BKTParameters:
    """Known probabilities used to generate the simulator's student responses."""

    initial_mastery: float = 0.25
    learning: float = 0.20
    guess: float = 0.20
    slip: float = 0.10

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


def load_concept_graph(
    path: Path = DEFAULT_GRAPH_PATH,
) -> tuple[list[str], dict[str, list[str]]]:
    """Load a graph JSON file and reject missing nodes, unknown edges, or cycles."""
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    concepts = payload.get("concepts")
    prerequisites = payload.get("prerequisites")
    if not isinstance(concepts, list) or not concepts:
        raise ValueError("Graph must contain a non-empty 'concepts' list")
    if not isinstance(prerequisites, dict):
        raise TypeError("Graph 'prerequisites' must be an object")

    concept_ids = [str(concept) for concept in concepts]
    if len(concept_ids) != len(set(concept_ids)):
        raise ValueError("Concept IDs must be unique")

    normalized = {
        str(concept): [str(required) for required in required_concepts]
        for concept, required_concepts in prerequisites.items()
    }
    if set(normalized) != set(concept_ids):
        raise ValueError("Every concept must have exactly one prerequisite list")
    topological_order(normalized)
    return concept_ids, normalized


def simulate_students(
    *,
    num_students: int = 2_000,
    attempts_per_student: int = 60,
    seed: int = 42,
    parameters: BKTParameters = BKTParameters(),
    prerequisites: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return observed interactions and a separate table of their true states.

    Students only receive practice on concepts whose prerequisites they know.
    This makes learning of a downstream concept impossible before its
    prerequisites are mastered. When a concept is selected, correctness follows
    the BKT guess/slip model and unmastered concepts can be learned with T.
    """
    if num_students < 1:
        raise ValueError("num_students must be at least 1")
    if attempts_per_student < 1:
        raise ValueError("attempts_per_student must be at least 1")

    if prerequisites is None:
        concepts, prerequisites = load_concept_graph()
    else:
        concepts = list(prerequisites)
        topological_order(prerequisites)
    concept_index = {concept: index for index, concept in enumerate(concepts)}
    rng = np.random.default_rng(seed)
    interactions: list[dict[str, int | str]] = []
    hidden_states: list[dict[str, int | str | bool]] = []

    for student_id in range(1, num_students + 1):
        known = {
            concept: bool(rng.random() < parameters.initial_mastery)
            for concept in concepts
        }

        for order_id in range(1, attempts_per_student + 1):
            available = [
                concept
                for concept in concepts
                if all(known[required] for required in prerequisites[concept])
            ]
            if not available:
                raise ValueError("The prerequisite graph has no available root concept")

            concept = str(rng.choice(available))
            known_before = known[concept]
            prerequisites_met = all(
                known[required] for required in prerequisites[concept]
            )
            probability_correct = (
                1.0 - parameters.slip if known_before else parameters.guess
            )
            correct = int(rng.random() < probability_correct)

            learned_this_attempt = False
            if (
                not known_before
                and prerequisites_met
                and rng.random() < parameters.learning
            ):
                known[concept] = True
                learned_this_attempt = True

            interactions.append(
                {
                    "user_id": student_id,
                    "order_id": order_id,
                    "problem_id": concept_index[concept] * 100
                    + int(rng.integers(1, 21)),
                    "skill_id": concept,
                    "correct": correct,
                }
            )
            hidden_states.append(
                {
                    "user_id": student_id,
                    "order_id": order_id,
                    "skill_id": concept,
                    "known_before": known_before,
                    "known_after": known[concept],
                    "prerequisites_met": prerequisites_met,
                    "learned_this_attempt": learned_this_attempt,
                }
            )

    return pd.DataFrame(interactions), pd.DataFrame(hidden_states)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=2_000)
    parser.add_argument("--attempts", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "synthetic",
    )
    args = parser.parse_args()

    interactions, true_states = simulate_students(
        num_students=args.students,
        attempts_per_student=args.attempts,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    interactions_path = args.output_dir / "physics_interactions.csv"
    states_path = args.output_dir / "physics_true_states.csv"
    interactions.to_csv(interactions_path, index=False)
    true_states.to_csv(states_path, index=False)

    print(f"Generated {len(interactions):,} interactions for {args.students:,} students")
    print(f"Observed logs: {interactions_path}")
    print(f"Hidden true states: {states_path}")
    print(f"Correct-answer rate: {interactions['correct'].mean():.3f}")


if __name__ == "__main__":
    main()
