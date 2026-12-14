"""Utilities for validating and ordering concept prerequisite graphs."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence


def topological_order(prerequisites: Mapping[str, Sequence[str]]) -> list[str]:
    """Return concepts in prerequisite-first order, raising on unknown nodes/cycles."""
    concepts = set(prerequisites)
    unknown = {
        required
        for required_concepts in prerequisites.values()
        for required in required_concepts
        if required not in concepts
    }
    if unknown:
        raise ValueError(f"Unknown prerequisite concepts: {', '.join(sorted(unknown))}")

    children = {concept: [] for concept in concepts}
    remaining = {concept: len(set(prerequisites[concept])) for concept in concepts}
    for concept, required_concepts in prerequisites.items():
        for required in set(required_concepts):
            children[required].append(concept)

    ready = deque(sorted(concept for concept, count in remaining.items() if count == 0))
    order: list[str] = []
    while ready:
        concept = ready.popleft()
        order.append(concept)
        for child in sorted(children[concept]):
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)

    if len(order) != len(concepts):
        raise ValueError("Concept prerequisite graph contains a cycle")
    return order

