import pytest

from learnpath.recommender import recommend_concepts

GRAPH = {
    "vectors": [],
    "kinematics": ["vectors"],
    "newton_laws": ["vectors", "kinematics"],
}


def test_recommends_only_concepts_with_ready_prerequisites() -> None:
    recommendations = recommend_concepts(
        {"vectors": 0.9, "kinematics": 0.4, "newton_laws": 0.1}, GRAPH
    )

    assert [item.concept_id for item in recommendations] == ["kinematics"]
    assert recommendations[0].estimated_mastery == 0.4
    assert "Prerequisites are ready" in recommendations[0].reason


def test_missing_mastery_is_treated_as_not_yet_demonstrated() -> None:
    recommendations = recommend_concepts({}, GRAPH)

    assert [item.concept_id for item in recommendations] == ["vectors"]
    assert recommendations[0].estimated_mastery == 0.0


def test_recommendations_rank_weaker_ready_concepts_first_and_respect_limit() -> None:
    graph = {"a": [], "b": [], "c": []}
    recommendations = recommend_concepts({"a": 0.4, "b": 0.2, "c": 0.6}, graph, limit=2)

    assert [item.concept_id for item in recommendations] == ["b", "a"]
    assert recommendations[0].priority_score > recommendations[1].priority_score


def test_returns_empty_when_every_concept_is_mastered() -> None:
    recommendations = recommend_concepts(
        {"vectors": 0.9, "kinematics": 0.8, "newton_laws": 1.0}, GRAPH
    )
    assert recommendations == []


@pytest.mark.parametrize("threshold", [0, 1.1, float("nan")])
def test_rejects_invalid_mastery_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="mastery_threshold"):
        recommend_concepts({}, GRAPH, mastery_threshold=threshold)


def test_rejects_invalid_mastery_estimate() -> None:
    with pytest.raises(ValueError, match="probability"):
        recommend_concepts({"vectors": 1.5}, GRAPH)


def test_rejects_cycles_in_prerequisite_graph() -> None:
    with pytest.raises(ValueError, match="contains a cycle"):
        recommend_concepts({}, {"a": ["b"], "b": ["a"]})
