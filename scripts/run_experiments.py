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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
NUMERIC_FEATURES = [
    "prior_skill_successes",
    "prior_skill_failures",
    "prior_student_attempts",
    "prior_student_accuracy",
]


def _read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def _calibration_plot(actual: pd.Series, predictions: dict[str, pd.Series]) -> None:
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
    axis.set_title("Step 5: calibration on held-out test students")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "step5_calibration.png", dpi=160)
    plt.close(figure)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train = add_history_features(_read_split("train"))
    validation = add_history_features(_read_split("validation"))
    test = add_history_features(_read_split("test"))

    # A skill's average is estimated from training students only.
    skill_rates = train.groupby("skill_id")["correct"].mean().to_dict()
    predictions: dict[str, dict[str, pd.Series]] = {"validation": {}, "test": {}}
    for split_name, split in (("validation", validation), ("test", test)):
        predictions[split_name]["Skill average"] = (
            split["skill_id"].map(skill_rates).fillna(0.5)
        )

    # PFA-style logistic model learns how prior success/failure and student history
    # relate to the next response. Skill ID gives the model a separate skill offset.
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

    # Fit skill-specific BKT on training sequences only; then replay each held-out
    # student's history in order, predicting before updating with each answer.
    print(
        f"Fitting BKT for {train['skill_id'].nunique()} skills on training students..."
    )
    fitted = {}
    skill_groups = train.groupby("skill_id", sort=True)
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

    for split_name, split in (("validation", validation), ("test", test)):
        values = predict_bkt_sequentially(split, fitted, skill_rates)
        predictions[split_name]["BKT"] = pd.Series(values, index=split.index)

    rows = []
    for split_name, split in (("validation", validation), ("test", test)):
        for model_name, values in predictions[split_name].items():
            rows.append(
                {
                    "split": split_name,
                    "model": model_name,
                    "rows": len(split),
                    **score_predictions(split["correct"], values),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(REPORT_DIR / "step5_metrics.csv", index=False)
    _calibration_plot(
        test["correct"],
        {name: values for name, values in predictions["test"].items()},
    )
    print("\nValidation and held-out test results:")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved summary and calibration plot in {REPORT_DIR}")


if __name__ == "__main__":
    main()
