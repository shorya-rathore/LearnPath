"""Early warning for students likely to struggle on their next practice block."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "early_accuracy",
    "accuracy_change",
    "last_five_accuracy",
    "longest_wrong_streak_fraction",
)


def build_at_risk_examples(
    interactions: pd.DataFrame,
    *,
    early_attempts: int,
    future_attempts: int = 20,
    risk_accuracy_threshold: float = 0.5,
) -> pd.DataFrame:
    """Make one prediction example per eligible student.

    The features use only the first ``early_attempts`` unique interaction events.
    The target is 1 when the next ``future_attempts`` answers have accuracy below
    ``risk_accuracy_threshold``. Rows expanded from one multi-skill problem are
    collapsed by user and order ID, so one answer counts as one attempt.
    """
    required = {"user_id", "order_id", "correct"}
    missing = sorted(required - set(interactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if early_attempts < 1 or future_attempts < 1:
        raise ValueError("early_attempts and future_attempts must be at least 1")
    if (
        not math.isfinite(risk_accuracy_threshold)
        or not 0.0 <= risk_accuracy_threshold <= 1.0
    ):
        raise ValueError("risk_accuracy_threshold must be a probability in [0, 1]")

    data = interactions.loc[:, ["user_id", "order_id", "correct"]].copy()
    data["order_id"] = pd.to_numeric(data["order_id"], errors="coerce")
    data["correct"] = pd.to_numeric(data["correct"], errors="coerce")
    if data[["user_id", "order_id", "correct"]].isna().any().any():
        raise ValueError("user_id, order_id, and correct cannot be missing")
    if not data["correct"].isin((0, 1)).all():
        raise ValueError("correct values must be 0 or 1")

    # Each source interaction has one order ID; its multi-skill-expanded copies
    # share the same answer and count as only one student attempt here.
    data = data.drop_duplicates(["user_id", "order_id"]).sort_values(
        ["user_id", "order_id"], kind="mergesort"
    )
    rows = []
    needed = early_attempts + future_attempts
    for user_id, student in data.groupby("user_id", sort=False):
        answers = student["correct"].to_numpy(dtype=np.int8)
        if len(answers) < needed:
            continue

        early = answers[:early_attempts]
        future = answers[early_attempts:needed]
        if early_attempts == 1:
            accuracy_change = 0.0
        else:
            split_point = early_attempts // 2
            accuracy_change = float(
                early[split_point:].mean() - early[:split_point].mean()
            )

        longest_wrong_streak = current_wrong_streak = 0
        for answer in early:
            if answer == 0:
                current_wrong_streak += 1
                longest_wrong_streak = max(longest_wrong_streak, current_wrong_streak)
            else:
                current_wrong_streak = 0

        future_accuracy = float(future.mean())
        rows.append(
            {
                "user_id": user_id,
                "early_attempts": early_attempts,
                "early_accuracy": float(early.mean()),
                "accuracy_change": accuracy_change,
                "last_five_accuracy": float(early[-min(5, early_attempts) :].mean()),
                "longest_wrong_streak_fraction": longest_wrong_streak / early_attempts,
                "future_accuracy": future_accuracy,
                "at_risk": int(future_accuracy < risk_accuracy_threshold),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "early_attempts",
            *FEATURE_COLUMNS,
            "future_accuracy",
            "at_risk",
        ],
    )


def score_at_risk(
    actual: pd.Series | np.ndarray, probability: pd.Series | np.ndarray
) -> dict[str, float]:
    """Summarize early-warning ranking, prevalence, and 0.5-threshold decisions."""
    from sklearn.metrics import (
        average_precision_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(actual, dtype=int)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or y.size == 0:
        raise ValueError("actual and probability must be non-empty, matching 1D arrays")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all():
        raise ValueError("actual must be binary and probability must be finite")
    predicted_risk = p >= 0.5
    auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else float("nan")
    ap = (
        float(average_precision_score(y, p)) if np.unique(y).size == 2 else float("nan")
    )
    return {
        "risk_prevalence": float(y.mean()),
        "auc": auc,
        "average_precision": ap,
        "precision_at_0_5": float(precision_score(y, predicted_risk, zero_division=0)),
        "recall_at_0_5": float(recall_score(y, predicted_risk, zero_division=0)),
    }
