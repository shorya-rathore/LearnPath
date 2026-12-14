"""Tests for deterministic cleaning and student-held-out data splits."""

import pandas as pd
from pandas.testing import assert_frame_equal

from learnpath.preprocess import clean_interactions, prepare_splits


def sample_interactions() -> pd.DataFrame:
    rows = []
    for student_id in range(1, 11):
        skill_id = "1_2" if student_id <= 5 else "3"
        rows.append(
            {
                "user_id": student_id,
                "order_id": 2,
                "problem_id": 200 + student_id,
                "skill_id": skill_id,
                "correct": 1,
            }
        )
        rows.append(
            {
                "user_id": student_id,
                "order_id": 1,
                "problem_id": 100 + student_id,
                "skill_id": "1",
                "correct": 0,
            }
        )

    rows.extend(
        [
            {"user_id": 1, "order_id": 3, "problem_id": 301, "skill_id": None, "correct": 1},
            {"user_id": None, "order_id": 3, "problem_id": 302, "skill_id": "1", "correct": 1},
            {"user_id": 99, "order_id": 1, "problem_id": 999, "skill_id": "rare", "correct": 1},
            {"user_id": 99, "order_id": 2, "problem_id": 998, "skill_id": "1", "correct": 2},
        ]
    )
    rows.append(rows[0].copy())
    return pd.DataFrame(rows)


def test_cleaning_expands_skills_and_removes_invalid_or_rare_rows() -> None:
    cleaned = clean_interactions(sample_interactions(), min_students_per_skill=2)

    assert set(cleaned["skill_id"]) == {"1", "2", "3"}
    assert "_" not in "".join(cleaned["skill_id"].unique())
    assert cleaned["correct"].isin([0, 1]).all()
    assert cleaned["user_id"].notna().all()
    assert cleaned["skill_id"].notna().all()
    assert len(cleaned) == 25


def test_records_are_sorted_by_student_and_order_id() -> None:
    cleaned = clean_interactions(sample_interactions(), min_students_per_skill=2)

    for _, student_rows in cleaned.groupby("user_id"):
        assert student_rows["order_id"].tolist() == sorted(student_rows["order_id"])


def test_students_do_not_overlap_between_splits() -> None:
    splits = prepare_splits(sample_interactions(), min_students_per_skill=2)
    student_sets = {
        name: set(split_data["user_id"].unique())
        for name, split_data in splits.items()
    }

    assert student_sets["train"].isdisjoint(student_sets["validation"])
    assert student_sets["train"].isdisjoint(student_sets["test"])
    assert student_sets["validation"].isdisjoint(student_sets["test"])
    assert {len(ids) for ids in student_sets.values()} == {1, 2, 7}


def test_running_pipeline_twice_gives_identical_splits() -> None:
    first = prepare_splits(sample_interactions(), min_students_per_skill=2)
    second = prepare_splits(sample_interactions(), min_students_per_skill=2)

    for split_name in first:
        assert_frame_equal(first[split_name], second[split_name])
