"""Evaluate low-future-performance warnings from early student answers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learnpath.at_risk import FEATURE_COLUMNS, build_at_risk_examples, score_at_risk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
EARLY_WINDOWS = (5, 10, 20, 30)
FUTURE_ATTEMPTS = 20


def _read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {name: _read_split(name) for name in ("train", "validation", "test")}
    results = []

    for early_n in EARLY_WINDOWS:
        examples = {
            name: build_at_risk_examples(
                split, early_attempts=early_n, future_attempts=FUTURE_ATTEMPTS
            )
            for name, split in splits.items()
        }
        train = examples["train"]
        test = examples["test"]
        if train["at_risk"].nunique() < 2:
            raise ValueError(
                f"Training labels have only one class for first {early_n} attempts"
            )
        if test.empty:
            raise ValueError(
                f"No test students have {early_n + FUTURE_ATTEMPTS} attempts"
            )

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=400, random_state=42),
        )
        model.fit(train[list(FEATURE_COLUMNS)], train["at_risk"])
        predicted = model.predict_proba(test[list(FEATURE_COLUMNS)])[:, 1]

        for model_name, probability in (
            ("Logistic early warning", predicted),
            ("Early accuracy baseline", 1.0 - test["early_accuracy"].to_numpy()),
        ):
            results.append(
                {
                    "first_attempts": early_n,
                    "future_attempts": FUTURE_ATTEMPTS,
                    "model": model_name,
                    "train_students": len(train),
                    "test_students": len(test),
                    **score_at_risk(test["at_risk"], probability),
                }
            )

    result = pd.DataFrame(results)
    result.to_csv(REPORT_DIR / "step6_at_risk_metrics.csv", index=False)

    figure, axis = plt.subplots(figsize=(7, 5))
    for name, group in result.groupby("model", sort=False):
        axis.plot(group["first_attempts"], group["auc"], marker="o", label=name)
    axis.axhline(0.5, color="black", linestyle="--", label="Random ranking")
    axis.set(
        xlabel="Attempts seen before warning",
        ylabel="Test AUC (higher is better)",
        xticks=EARLY_WINDOWS,
        ylim=(0.4, 1.0),
    )
    axis.set_title("Early warning of low accuracy on the next 20 attempts")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "step6_at_risk_early_warning.png", dpi=160)
    plt.close(figure)

    print("At-risk means under 50% correct on the next 20 unique attempts.")
    print("Metrics use held-out students; higher AUC/AP/recall is better.")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved metrics and plot in {REPORT_DIR}")


if __name__ == "__main__":
    main()
