"""Compare skill-average, PFA-style logistic regression, and BKT models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from learnpath.bkt import fit_bkt
from learnpath.evaluate import predict_bkt_sequentially, score_predictions
from learnpath.features import add_history_features
from learnpath.preprocess import split_by_student

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
REPORT_DIR = PROJECT_ROOT / "reports"
NUMERIC_FEATURES = [
    "prior_skill_successes",
    "prior_skill_failures",
    "prior_student_attempts",
    "prior_student_accuracy",
]


def _with_features(split: pd.DataFrame) -> pd.DataFrame:
    return add_history_features(split)


def _fit_bkt(train: pd.DataFrame) -> dict:
    fitted = {}
    skill_groups = train.groupby("skill_id", sort=True)
    print(f"Fitting BKT for {len(skill_groups)} skills on training students...")
    for number, (skill, skill_rows) in enumerate(skill_groups, start=1):
        sequences = [
            rows.sort_values("order_id")["correct"].tolist()
            for _, rows in skill_rows.groupby("user_id", sort=True)
        ]
        fitted[str(skill)] = fit_bkt(
            sequences, random_starts=2, max_iter=40, random_state=42
        )
        if number % 10 == 0 or number == len(skill_groups):
            print(f"  fitted {number}/{len(skill_groups)} skills")
    return fitted


def _calibration_plot(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    *,
    dataset_name: str,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, values in predictions.items():
        observed, predicted = calibration_curve(
            actual, values, n_bins=10, strategy="quantile"
        )
        axis.plot(predicted, observed, marker="o", label=name)
    axis.set(
        xlabel="Predicted chance of correct answer", ylabel="Observed correct rate"
    )
    axis.set_title(f"Step 5: calibration on {dataset_name} test students")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / f"step5_calibration_{dataset_name}.png", dpi=160)
    plt.close(figure)


def _evaluate_dataset(
    dataset_name: str,
    train_raw: pd.DataFrame,
    validation_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
) -> list[dict[str, object]]:
    train, validation, test = map(_with_features, (train_raw, validation_raw, test_raw))

    skill_rates = train.groupby("skill_id")["correct"].mean().to_dict()
    predictions: dict[str, dict[str, pd.Series]] = {"validation": {}, "test": {}}
    for split_name, split in (("validation", validation), ("test", test)):
        predictions[split_name]["Skill average"] = (
            split["skill_id"].map(skill_rates).fillna(0.5)
        )

    # A PFA-style model learns how previous skill successes/failures and the
    # learner's overall history relate to their next answer.
    features = ColumnTransformer(
        [
            ("skill", OneHotEncoder(handle_unknown="ignore"), ["skill_id"]),
            ("history", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    logistic = make_pipeline(
        features,
        LogisticRegression(C=1.0, max_iter=300, solver="lbfgs"),
    )
    logistic.fit(train, train["correct"])
    for split_name, split in (("validation", validation), ("test", test)):
        predictions[split_name]["Logistic regression"] = pd.Series(
            logistic.predict_proba(split)[:, 1], index=split.index
        )

    fitted = _fit_bkt(train)
    for split_name, split in (("validation", validation), ("test", test)):
        values = predict_bkt_sequentially(split, fitted, skill_rates)
        predictions[split_name]["BKT"] = pd.Series(values, index=split.index)

    rows = []
    for split_name, split in (("validation", validation), ("test", test)):
        for model_name, values in predictions[split_name].items():
            rows.append(
                {
                    "dataset": dataset_name,
                    "split": split_name,
                    "model": model_name,
                    "rows": len(split),
                    **score_predictions(split["correct"], values),
                }
            )

    _calibration_plot(test["correct"], predictions["test"], dataset_name=dataset_name)
    return rows


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    print("Evaluating ASSISTments...")
    results.extend(
        _evaluate_dataset(
            "assistments",
            pd.read_csv(DATA_DIR / "train.csv"),
            pd.read_csv(DATA_DIR / "validation.csv"),
            pd.read_csv(DATA_DIR / "test.csv"),
        )
    )

    print("Evaluating synthetic physics data...")
    synthetic = pd.read_csv(SYNTHETIC_DIR / "physics_interactions.csv")
    synthetic_splits = split_by_student(synthetic, random_state=42)
    results.extend(
        _evaluate_dataset(
            "synthetic",
            synthetic_splits["train"],
            synthetic_splits["validation"],
            synthetic_splits["test"],
        )
    )

    result = pd.DataFrame(results)
    result.to_csv(REPORT_DIR / "step5_metrics.csv", index=False)
    print("\nModel results (higher AUC, lower log loss/Brier are better):")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved results and calibration plots in {REPORT_DIR}")


if __name__ == "__main__":
    main()
