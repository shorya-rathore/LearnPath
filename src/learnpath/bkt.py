"""Bayesian Knowledge Tracing updates, predictions, and Baum-Welch fitting."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

_MIN_PROBABILITY = 1e-6
_MASTERY_CEILING = 1.0 - _MIN_PROBABILITY
_MAX_GUESS = 0.299
_MAX_SLIP = 0.099


@dataclass(frozen=True)
class BKTParameters:
    """The four probabilities in a two-state BKT model."""

    initial_mastery: float = 0.25
    learning: float = 0.20
    guess: float = 0.20
    slip: float = 0.10

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite probability in [0, 1]")


@dataclass(frozen=True)
class BKTFitResult:
    """Best parameters found and the non-decreasing EM likelihood history."""

    parameters: BKTParameters
    log_likelihood_history: tuple[float, ...]


def _validate_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1]")


def update_mastery(
    prior_mastery: float,
    correct: bool | int,
    parameters: BKTParameters,
) -> float:
    """Update mastery after one answer, then apply the learning transition.

    First Bayes' rule estimates mastery after seeing the answer. Then an
    unmastered student learns with probability T:
    ``P(L)_next = P(L)_posterior + (1 - P(L)_posterior) * T``.

    This version of BKT does not model forgetting, so repeated incorrect
    answers can converge to a non-zero mastery floor. Keep the result just
    below 1.0 because floating-point rounding can otherwise turn finite
    evidence into absolute certainty and make later incorrect answers inert.
    """
    _validate_probability(prior_mastery, "prior_mastery")
    if correct not in (False, True, 0, 1):
        raise ValueError("correct must be a boolean or 0/1")

    is_correct = bool(correct)
    if is_correct:
        known_likelihood = 1.0 - parameters.slip
        unknown_likelihood = parameters.guess
    else:
        known_likelihood = parameters.slip
        unknown_likelihood = 1.0 - parameters.guess

    known_weight = prior_mastery * known_likelihood
    unknown_weight = (1.0 - prior_mastery) * unknown_likelihood
    evidence = known_weight + unknown_weight
    if evidence == 0.0:
        raise ValueError("The observed answer has zero probability under these parameters")

    posterior_mastery = known_weight / evidence
    updated_mastery = posterior_mastery + (
        1.0 - posterior_mastery
    ) * parameters.learning
    if prior_mastery == 1.0 and is_correct:
        return 1.0
    return min(updated_mastery, _MASTERY_CEILING)


def predict_correct(mastery: float, parameters: BKTParameters) -> float:
    """Return the probability of a correct answer at the given mastery."""
    _validate_probability(mastery, "mastery")
    return mastery * (1.0 - parameters.slip) + (1.0 - mastery) * parameters.guess


def _normalize_sequences(
    sequences: Iterable[Sequence[bool | int]],
) -> list[np.ndarray]:
    normalized: list[np.ndarray] = []
    for sequence in sequences:
        values = np.asarray(sequence)
        if values.ndim != 1:
            raise ValueError("Each student sequence must be one-dimensional")
        if values.size == 0:
            continue
        try:
            numeric = values.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("Sequences may contain only boolean or 0/1 answers") from error
        if not np.isfinite(numeric).all() or not np.isin(numeric, [0.0, 1.0]).all():
            raise ValueError("Sequences may contain only boolean or 0/1 answers")
        normalized.append(numeric.astype(np.int8))
    if not normalized:
        raise ValueError("At least one non-empty response sequence is required")
    return normalized


def _log_transitions(parameters: BKTParameters) -> np.ndarray:
    # State 0 is not-known; state 1 is known. Knowledge is absorbing.
    probabilities = np.array(
        [[1.0 - parameters.learning, parameters.learning], [0.0, 1.0]]
    )
    with np.errstate(divide="ignore"):
        return np.log(probabilities)


def _forward_backward_batch(
    observations: np.ndarray,
    parameters: BKTParameters,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run forward-backward on equal-length sequences as one vectorized batch."""
    unknown_correct = np.where(
        observations == 1, parameters.guess, 1.0 - parameters.guess
    )
    known_correct = np.where(
        observations == 1, 1.0 - parameters.slip, parameters.slip
    )
    emissions = np.log(np.stack((unknown_correct, known_correct), axis=-1))
    transitions = _log_transitions(parameters)
    log_initial = np.log(
        np.array([1.0 - parameters.initial_mastery, parameters.initial_mastery])
    )
    batch_size, length = observations.shape

    forward = np.empty((batch_size, length, 2), dtype=float)
    forward[:, 0, :] = log_initial + emissions[:, 0, :]
    for step in range(1, length):
        forward[:, step, :] = emissions[:, step, :] + logsumexp(
            forward[:, step - 1, :, None] + transitions[None, :, :], axis=1
        )

    log_likelihoods = logsumexp(forward[:, -1, :], axis=1)
    backward = np.zeros((batch_size, length, 2), dtype=float)
    for step in range(length - 2, -1, -1):
        backward[:, step, :] = logsumexp(
            transitions[None, :, :]
            + emissions[:, step + 1, None, :]
            + backward[:, step + 1, None, :],
            axis=2,
        )

    state_probabilities = np.exp(
        forward + backward - log_likelihoods[:, None, None]
    )
    learned = 0.0
    learn_opportunities = 0.0
    for step in range(length - 1):
        log_xi = (
            forward[:, step, :, None]
            + transitions[None, :, :]
            + emissions[:, step + 1, None, :]
            + backward[:, step + 1, None, :]
            - log_likelihoods[:, None, None]
        )
        transition_probabilities = np.exp(log_xi)
        learned += transition_probabilities[:, 0, 1].sum()
        learn_opportunities += state_probabilities[:, step, 0].sum()

    correct = observations.astype(bool)
    totals = {
        "initial_known": float(state_probabilities[:, 0, 1].sum()),
        "initial_sequences": float(batch_size),
        "unknown_correct": float(
            (state_probabilities[:, :, 0] * correct).sum()
        ),
        "unknown_total": float(state_probabilities[:, :, 0].sum()),
        "known_incorrect": float(
            (state_probabilities[:, :, 1] * ~correct).sum()
        ),
        "known_total": float(state_probabilities[:, :, 1].sum()),
        "learned": float(learned),
        "learn_opportunities": float(learn_opportunities),
    }
    return log_likelihoods, totals


def _total_log_likelihood(
    sequences: list[np.ndarray],
    parameters: BKTParameters,
) -> float:
    groups: dict[int, list[np.ndarray]] = {}
    for sequence in sequences:
        groups.setdefault(len(sequence), []).append(sequence)
    total = 0.0
    for group in groups.values():
        likelihoods, _ = _forward_backward_batch(np.stack(group), parameters)
        total += float(likelihoods.sum())
    return total


def _expectation(
    sequences: list[np.ndarray],
    parameters: BKTParameters,
) -> tuple[float, dict[str, float]]:
    totals = {
        "initial_known": 0.0,
        "initial_sequences": 0.0,
        "unknown_correct": 0.0,
        "unknown_total": 0.0,
        "known_incorrect": 0.0,
        "known_total": 0.0,
        "learned": 0.0,
        "learn_opportunities": 0.0,
    }
    groups: dict[int, list[np.ndarray]] = {}
    for sequence in sequences:
        groups.setdefault(len(sequence), []).append(sequence)
    total_log_likelihood = 0.0
    for group in groups.values():
        likelihoods, batch_totals = _forward_backward_batch(
            np.stack(group), parameters
        )
        total_log_likelihood += float(likelihoods.sum())
        for name, value in batch_totals.items():
            totals[name] += value
    return total_log_likelihood, totals


def _bounded(value: float, lower: float, upper: float) -> float:
    return float(np.clip(value, lower, upper))


def _maximize(
    totals: dict[str, float],
    previous: BKTParameters,
) -> BKTParameters:
    initial = (
        totals["initial_known"] / totals["initial_sequences"]
        if totals["initial_sequences"]
        else previous.initial_mastery
    )
    guess = (
        totals["unknown_correct"] / totals["unknown_total"]
        if totals["unknown_total"] > 0.0
        else previous.guess
    )
    slip = (
        totals["known_incorrect"] / totals["known_total"]
        if totals["known_total"] > 0.0
        else previous.slip
    )
    learning = (
        totals["learned"] / totals["learn_opportunities"]
        if totals["learn_opportunities"] > 0.0
        else previous.learning
    )

    return BKTParameters(
        initial_mastery=_bounded(initial, _MIN_PROBABILITY, 1.0 - _MIN_PROBABILITY),
        learning=_bounded(learning, _MIN_PROBABILITY, 1.0 - _MIN_PROBABILITY),
        guess=_bounded(guess, _MIN_PROBABILITY, _MAX_GUESS),
        slip=_bounded(slip, _MIN_PROBABILITY, _MAX_SLIP),
    )


def _fit_one_start(
    sequences: list[np.ndarray],
    initial: BKTParameters,
    *,
    max_iter: int,
    tolerance: float,
) -> BKTFitResult:
    parameters = initial
    current_likelihood = _total_log_likelihood(sequences, parameters)
    history = [current_likelihood]

    for _ in range(max_iter):
        _, totals = _expectation(sequences, parameters)
        candidate = _maximize(totals, parameters)
        candidate_likelihood = _total_log_likelihood(sequences, candidate)

        # Reject numerical or constrained updates that would violate EM's
        # non-decreasing likelihood guarantee.
        if candidate_likelihood < current_likelihood:
            break

        parameters = candidate
        history.append(candidate_likelihood)
        improvement = candidate_likelihood - current_likelihood
        current_likelihood = candidate_likelihood
        if improvement <= tolerance:
            break

    return BKTFitResult(parameters, tuple(history))


def fit_bkt(
    sequences: Iterable[Sequence[bool | int]],
    *,
    random_starts: int = 5,
    max_iter: int = 100,
    tolerance: float = 1e-5,
    random_state: int = 42,
) -> BKTFitResult:
    """Fit BKT parameters with log-space forward-backward EM.

    Guess and slip are bounded below 0.3 and 0.1 respectively to reduce the
    BKT label-switching problem. Multiple random starts help avoid poor local
    optima; the result with the largest observed-data likelihood is returned.
    """
    if random_starts < 1 or max_iter < 1:
        raise ValueError("random_starts and max_iter must be at least 1")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite non-negative number")
    observations = _normalize_sequences(sequences)
    rng = np.random.default_rng(random_state)
    starts = [
        BKTParameters(
            initial_mastery=float(rng.uniform(0.05, 0.75)),
            learning=float(rng.uniform(0.03, 0.60)),
            guess=float(rng.uniform(0.02, _MAX_GUESS)),
            slip=float(rng.uniform(0.01, _MAX_SLIP)),
        )
        for _ in range(random_starts)
    ]
    results = [
        _fit_one_start(
            observations,
            start,
            max_iter=max_iter,
            tolerance=tolerance,
        )
        for start in starts
    ]
    return max(results, key=lambda result: result.log_likelihood_history[-1])


def fit_bkt_by_skill(
    interactions: pd.DataFrame,
    *,
    random_starts: int = 5,
    max_iter: int = 100,
    tolerance: float = 1e-5,
    random_state: int = 42,
) -> dict[str, BKTFitResult]:
    """Fit one BKT model per skill using each student's ordered response sequence."""
    required = {"user_id", "skill_id", "order_id", "correct"}
    missing = sorted(required - set(interactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    results: dict[str, BKTFitResult] = {}
    for skill_id, skill_rows in interactions.groupby("skill_id", sort=True):
        sequences = [
            student_rows.sort_values("order_id")["correct"].tolist()
            for _, student_rows in skill_rows.groupby("user_id", sort=True)
        ]
        results[str(skill_id)] = fit_bkt(
            sequences,
            random_starts=random_starts,
            max_iter=max_iter,
            tolerance=tolerance,
            random_state=random_state,
        )
    return results
