"""Thread-safe in-memory student state with an atomic JSON snapshot."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from learnpath.bkt import BKTParameters, predict_correct, update_mastery


class StudentStateStore:
    """Keep each learner's mastery in memory and save a local JSON snapshot."""

    def __init__(self, snapshot_path: Path) -> None:
        self.snapshot_path = Path(snapshot_path)
        self._lock = threading.RLock()
        self._students: dict[str, dict[str, Any]] = {}
        self._load_snapshot()

    def _load_snapshot(self) -> None:
        if not self.snapshot_path.exists():
            return
        payload = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        students = payload.get("students", {})
        if not isinstance(students, dict):
            raise TypeError("Snapshot must contain a 'students' object")
        self._students = students

    def _save_snapshot(self) -> None:
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.snapshot_path.with_suffix(
            self.snapshot_path.suffix + ".tmp"
        )
        temporary_path.write_text(
            json.dumps({"students": self._students}, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary_path.replace(self.snapshot_path)

    def get_student(self, user_id: str) -> dict[str, Any]:
        """Return a copy so callers cannot mutate the store accidentally."""
        with self._lock:
            state = self._students.get(
                user_id, {"attempt_count": 0, "mastery": {}, "skill_attempts": {}}
            )
            return json.loads(json.dumps(state))

    def record_attempt(
        self,
        user_id: str,
        skill_id: str,
        correct: bool,
        parameters: BKTParameters | None = None,
    ) -> dict[str, float | int]:
        """Predict, update mastery from the answer, then persist the new state."""
        parameters = parameters or BKTParameters()
        with self._lock:
            state = self._students.setdefault(
                user_id, {"attempt_count": 0, "mastery": {}, "skill_attempts": {}}
            )
            prior = float(state["mastery"].get(skill_id, parameters.initial_mastery))
            predicted_correct = predict_correct(prior, parameters)
            posterior = update_mastery(prior, correct, parameters)
            state["mastery"][skill_id] = posterior
            state["skill_attempts"][skill_id] = (
                int(state["skill_attempts"].get(skill_id, 0)) + 1
            )
            state["attempt_count"] = int(state["attempt_count"]) + 1
            self._save_snapshot()
            return {
                "predicted_correct": predicted_correct,
                "mastery": posterior,
                "skill_attempts": state["skill_attempts"][skill_id],
                "attempt_count": state["attempt_count"],
            }
