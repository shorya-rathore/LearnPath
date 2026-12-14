"""Causal history features for next-answer prediction."""

from __future__ import annotations

import pandas as pd


def add_history_features(interactions: pd.DataFrame) -> pd.DataFrame:
    """Add features from earlier student events, excluding the current event.

    Rows sharing a student's ``order_id`` are treated as one event. This is
    important for problems tagged with multiple skills: none of those rows can
    see the answer from another skill row at that same moment.
    """
    required = {"user_id", "skill_id", "order_id", "correct"}
    missing = sorted(required - set(interactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    result = interactions.reset_index(drop=True).copy()
    result["skill_id"] = result["skill_id"].astype(str)
    result["order_id"] = pd.to_numeric(result["order_id"], errors="raise")
    result["correct"] = pd.to_numeric(result["correct"], errors="raise").astype(int)
    skill_attempt_values = [0] * len(result)
    skill_success_values = [0] * len(result)
    skill_failure_values = [0] * len(result)
    student_attempt_values = [0] * len(result)
    student_accuracy_values = [0.5] * len(result)

    for _, student in result.groupby("user_id", sort=False):
        skill_attempts: dict[str, int] = {}
        skill_successes: dict[str, int] = {}
        total_attempts = 0
        total_correct = 0
        for _, event in student.groupby("order_id", sort=True):
            indices = event.index
            skills = event["skill_id"].tolist()
            for index, skill in zip(indices, skills):
                skill_attempt_values[index] = skill_attempts.get(skill, 0)
                skill_success_values[index] = skill_successes.get(skill, 0)
                skill_failure_values[index] = skill_attempts.get(
                    skill, 0
                ) - skill_successes.get(skill, 0)
                student_attempt_values[index] = total_attempts
                student_accuracy_values[index] = (
                    total_correct / total_attempts if total_attempts else 0.5
                )

            # Update counts only after every skill row in this event got its features.
            for skill, correct in zip(skills, event["correct"].tolist()):
                skill_attempts[skill] = skill_attempts.get(skill, 0) + 1
                skill_successes[skill] = skill_successes.get(skill, 0) + int(correct)
            total_attempts += len(event)
            total_correct += int(event["correct"].sum())

    result["prior_skill_attempts"] = skill_attempt_values
    result["prior_skill_successes"] = skill_success_values
    result["prior_skill_failures"] = skill_failure_values
    result["prior_student_attempts"] = student_attempt_values
    result["prior_student_accuracy"] = student_accuracy_values

    return result
