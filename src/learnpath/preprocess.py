"""Clean ASSISTments interactions and create student-held-out data splits."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = ("user_id", "order_id", "problem_id", "skill_id", "correct")
OUTPUT_COLUMNS = ("user_id", "order_id", "problem_id", "skill_id", "correct")


def clean_interactions(
    interactions: pd.DataFrame,
    *,
    min_students_per_skill: int = 50,
) -> pd.DataFrame:
    """Return one valid row per student, problem, and individual skill.

    A problem tagged with multiple skills is expanded into one row per skill.
    The same answer is therefore used as evidence for every skill tagged on
    that problem. This is an explicit modelling assumption.
    """
    if min_students_per_skill < 1:
        raise ValueError("min_students_per_skill must be at least 1")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(interactions.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    data = interactions.drop_duplicates().loc[:, OUTPUT_COLUMNS].copy()
    data["order_id"] = pd.to_numeric(data["order_id"], errors="coerce")
    data["correct"] = pd.to_numeric(data["correct"], errors="coerce")
    data = data.dropna(subset=["user_id", "order_id", "skill_id", "correct"])
    data = data.loc[data["correct"].isin((0, 1))].copy()
    data["order_id"] = data["order_id"].astype("int64")
    data["correct"] = data["correct"].astype("int8")

    data["skill_id"] = data["skill_id"].astype(str).str.split("_")
    data = data.explode("skill_id")
    data["skill_id"] = data["skill_id"].astype(str).str.strip()
    data = data.loc[data["skill_id"].ne("")].copy()

    students_per_skill = data.groupby("skill_id")["user_id"].nunique()
    common_skills = students_per_skill.index[
        students_per_skill >= min_students_per_skill
    ]
    data = data.loc[data["skill_id"].isin(common_skills)].copy()

    return data.sort_values(
        ["user_id", "order_id", "skill_id"], kind="mergesort"
    ).reset_index(drop=True)


def split_by_student(
    interactions: pd.DataFrame,
    *,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split interactions into 70/10/20 train/validation/test student groups."""
    if interactions.empty:
        raise ValueError("Cannot split an empty interaction table")

    student_ids = interactions["user_id"].drop_duplicates().tolist()
    if len(student_ids) < 5:
        raise ValueError("At least 5 students are needed for 70/10/20 splits")

    student_ids.sort(key=lambda value: (type(value).__name__, str(value)))
    train_validation_ids, test_ids = train_test_split(
        student_ids, test_size=0.2, random_state=random_state
    )
    train_ids, validation_ids = train_test_split(
        train_validation_ids, test_size=0.125, random_state=random_state
    )

    id_groups: Mapping[str, list[object]] = {
        "train": train_ids,
        "validation": validation_ids,
        "test": test_ids,
    }
    return {
        name: interactions.loc[interactions["user_id"].isin(ids)]
        .sort_values(["user_id", "order_id", "skill_id"], kind="mergesort")
        .reset_index(drop=True)
        for name, ids in id_groups.items()
    }


def prepare_splits(
    interactions: pd.DataFrame,
    *,
    min_students_per_skill: int = 50,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Clean interactions, then make deterministic student-held-out splits."""
    cleaned = clean_interactions(
        interactions, min_students_per_skill=min_students_per_skill
    )
    return split_by_student(cleaned, random_state=random_state)
