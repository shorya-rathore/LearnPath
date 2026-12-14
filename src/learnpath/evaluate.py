"""Prediction metrics and sequential BKT evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from learnpath.bkt import BKTFitResult, predict_correct, update_mastery


def score_predictions(
    actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray
) -> dict[str, float]:
    """Return threshold-free ranking and probability-quality metrics."""
    y = np.asarray(actual, dtype=int)
    probability = np.clip(np.asarray(predicted, dtype=float), 1e-7, 1 - 1e-7)
    if y.ndim != 1 or probability.shape != y.shape or y.size == 0:
        raise ValueError("actual and predicted must be non-empty, matching 1D arrays")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(probability).all():
        raise ValueError("actual must be binary and predicted must be finite")
    auc = (
        float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else float("nan")
    )
    return {
        "auc": auc,
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probability)),
    }


def predict_bkt_sequentially(
    interactions: pd.DataFrame,
    fitted: dict[str, BKTFitResult],
    fallback: dict[str, float],
) -> np.ndarray:
    """Predict each answer from earlier answers only, maintaining per-skill state."""
    required = {"user_id", "skill_id", "order_id", "correct"}
    missing = sorted(required - set(interactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    ordered = interactions.reset_index(drop=True).copy()
    ordered["skill_id"] = ordered["skill_id"].astype(str)
    predictions = np.empty(len(ordered), dtype=float)
    for _, student in ordered.groupby("user_id", sort=False):
        mastery: dict[str, float] = {}
        for position in student.sort_values(
            ["order_id", "skill_id"], kind="mergesort"
        ).index:
            row = ordered.loc[position]
            skill = row["skill_id"]
            if skill not in fitted:
                predictions[position] = fallback.get(skill, 0.5)
                continue
            parameters = fitted[skill].parameters
            prior = mastery.get(skill, parameters.initial_mastery)
            predictions[position] = predict_correct(prior, parameters)
            mastery[skill] = update_mastery(prior, int(row["correct"]), parameters)
    return predictions
