"""FastAPI endpoints for practice attempts, mastery, and recommendations."""

from __future__ import annotations

import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from learnpath.bkt import BKTParameters
from learnpath.recommender import recommend_concepts
from learnpath.store import StudentStateStore

PACKAGE_RESOURCES = files("learnpath").joinpath("resources")
DEFAULT_GRAPH_PATH = Path(str(PACKAGE_RESOURCES.joinpath("physics_graph.json")))
DEFAULT_STATE_DIR = Path(__file__).resolve().parents[2] / "data" / "state"
DASHBOARD_PATH = Path(str(PACKAGE_RESOURCES.joinpath("index.html")))


class AttemptRequest(BaseModel):
    """One completed practice answer."""

    user_id: str = Field(min_length=1, max_length=128)
    skill_id: str = Field(min_length=1, max_length=128)
    correct: bool


def _recommendations_payload(
    mastery: dict[str, float],
    prerequisites: dict[str, list[str]],
    limit: int,
) -> list[dict[str, Any]]:
    return [
        {
            "skill_id": item.concept_id,
            "estimated_mastery": item.estimated_mastery,
            "priority_score": item.priority_score,
            "reason": item.reason,
        }
        for item in recommend_concepts(mastery, prerequisites, limit=limit)
    ]


def create_app(
    store: StudentStateStore | None = None,
    graph_path: Path = DEFAULT_GRAPH_PATH,
    snapshot_path: Path | None = None,
) -> FastAPI:
    """Create an app instance; tests can inject an isolated store and graph."""
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    concepts = [str(concept) for concept in graph["concepts"]]
    prerequisites = {
        str(concept): [str(item) for item in items]
        for concept, items in graph["prerequisites"].items()
    }
    if store is None:
        state_dir = Path(os.environ.get("LEARNPATH_STATE_DIR", DEFAULT_STATE_DIR))
        student_store = StudentStateStore(snapshot_path or state_dir / "students.json")
    else:
        student_store = store
    bkt_parameters = BKTParameters()
    app = FastAPI(
        title="LearnPath API",
        description="A small practice API with BKT mastery and concept recommendations.",
        version="0.1.0",
    )
    app.state.student_store = student_store
    app.state.concepts = concepts
    app.state.prerequisites = prerequisites

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return DASHBOARD_PATH.read_text(encoding="utf-8")

    @app.get("/concepts")
    def list_concepts() -> dict[str, list[str]]:
        return {"concepts": concepts}

    @app.post("/attempt")
    def submit_attempt(request: AttemptRequest) -> dict[str, Any]:
        if request.skill_id not in prerequisites:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown concept: {request.skill_id}",
            )
        updated = student_store.record_attempt(
            request.user_id,
            request.skill_id,
            request.correct,
            bkt_parameters,
        )
        state = student_store.get_student(request.user_id)
        return {
            "user_id": request.user_id,
            "skill_id": request.skill_id,
            "correct": request.correct,
            **updated,
            "recommendations": _recommendations_payload(
                state["mastery"], prerequisites, limit=3
            ),
        }

    @app.get("/mastery/{user_id:path}")
    def get_mastery(user_id: str) -> dict[str, Any]:
        state = student_store.get_student(user_id)
        return {
            "user_id": user_id,
            "attempt_count": state["attempt_count"],
            "skills": [
                {
                    "skill_id": skill_id,
                    "mastery": mastery,
                    "attempts": state["skill_attempts"][skill_id],
                }
                for skill_id, mastery in sorted(state["mastery"].items())
            ],
        }

    @app.get("/recommend/{user_id:path}")
    def get_recommendations(
        user_id: str,
        limit: int = Query(default=3, ge=1, le=13),
    ) -> dict[str, Any]:
        state = student_store.get_student(user_id)
        return {
            "user_id": user_id,
            "recommendations": _recommendations_payload(
                state["mastery"], prerequisites, limit
            ),
        }

    return app


app = create_app()
