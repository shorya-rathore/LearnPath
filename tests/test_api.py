import json

import pytest
from fastapi import HTTPException

from learnpath.api import AttemptRequest, create_app
from learnpath.store import StudentStateStore


def _endpoint(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(
            route, "methods", set()
        ):
            return route.endpoint
    raise AssertionError(f"No {method} route registered at {path}")


def test_attempt_updates_mastery_and_persists_snapshot(tmp_path) -> None:
    snapshot = tmp_path / "state" / "students.json"
    store = StudentStateStore(snapshot)
    app = create_app(store=store)

    body = _endpoint(app, "/attempt", "POST")(
        AttemptRequest(user_id="learner-1", skill_id="vectors", correct=True)
    )

    assert body["predicted_correct"] == 0.375
    assert body["mastery"] > 0.25
    assert body["attempt_count"] == 1
    assert snapshot.exists()

    restored = StudentStateStore(snapshot)
    progress = restored.get_student("learner-1")
    assert progress["attempt_count"] == 1
    assert progress["skill_attempts"]["vectors"] == 1


def test_mastery_recommendation_and_concept_routes() -> None:
    app = create_app(store=StudentStateStore("students-test.json"))
    mastery = _endpoint(app, "/mastery/{user_id:path}", "GET")("new-student")
    recommendations = _endpoint(app, "/recommend/{user_id:path}", "GET")(
        "new-student", 3
    )
    concepts = _endpoint(app, "/concepts", "GET")()

    assert mastery == {"user_id": "new-student", "attempt_count": 0, "skills": []}
    assert {item["skill_id"] for item in recommendations["recommendations"]} == {
        "vectors",
        "electric_charge",
    }
    assert len(concepts["concepts"]) == 13


def test_unknown_concept_is_rejected() -> None:
    app = create_app(store=StudentStateStore("students-test.json"))
    handler = _endpoint(app, "/attempt", "POST")
    with pytest.raises(HTTPException, match="Unknown concept") as error:
        handler(
            AttemptRequest(user_id="learner-1", skill_id="not-in-graph", correct=False)
        )
    assert error.value.status_code == 422


def test_dashboard_is_served_at_root() -> None:
    app = create_app(store=StudentStateStore("students-test.json"))
    dashboard = _endpoint(app, "/", "GET")()
    assert "LearnPath Practice Demo" in dashboard


def test_snapshot_is_valid_json(tmp_path) -> None:
    snapshot = tmp_path / "students.json"
    store = StudentStateStore(snapshot)
    store.record_attempt("learner", "vectors", False)
    data = json.loads(snapshot.read_text(encoding="utf-8"))
    assert data["students"]["learner"]["attempt_count"] == 1


def test_openapi_exposes_the_planned_api_routes() -> None:
    app = create_app(store=StudentStateStore("students-test.json"))
    schema = app.openapi()
    assert set(schema["paths"]) >= {
        "/attempt",
        "/mastery/{user_id}",
        "/recommend/{user_id}",
        "/concepts",
    }


def test_slash_learner_id_routes_are_registered_and_accept_id(tmp_path) -> None:
    snapshot = tmp_path / "students.json"
    app = create_app(snapshot_path=snapshot)
    store = app.state.student_store
    submit = _endpoint(app, "/attempt", "POST")
    body = submit(
        AttemptRequest(user_id="class/7", skill_id="vectors", correct=True)
    )
    progress = _endpoint(app, "/mastery/{user_id:path}", "GET")("class/7")

    assert body["user_id"] == "class/7"
    assert progress["user_id"] == "class/7"
    assert snapshot.exists()
    assert store.get_student("class/7")["attempt_count"] == 1


def test_switching_learners_keeps_each_progress_record(tmp_path) -> None:
    snapshot = tmp_path / "students.json"
    app = create_app(snapshot_path=snapshot)
    submit = _endpoint(app, "/attempt", "POST")
    get_mastery = _endpoint(app, "/mastery/{user_id:path}", "GET")

    submit(AttemptRequest(user_id="student-1", skill_id="vectors", correct=True))
    submit(
        AttemptRequest(
            user_id="student-2", skill_id="electric_charge", correct=False
        )
    )

    student_one = get_mastery("student-1")
    student_two = get_mastery("student-2")
    restored_app = create_app(snapshot_path=snapshot)
    restored_get_mastery = _endpoint(
        restored_app, "/mastery/{user_id:path}", "GET"
    )

    assert student_one["attempt_count"] == 1
    assert [skill["skill_id"] for skill in student_one["skills"]] == ["vectors"]
    assert [skill["attempts"] for skill in student_one["skills"]] == [1]
    assert student_two["attempt_count"] == 1
    assert student_two["skills"][0]["skill_id"] == "electric_charge"
    assert restored_get_mastery("student-1") == student_one
    assert restored_get_mastery("student-2") == student_two
