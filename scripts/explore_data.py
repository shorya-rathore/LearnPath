from pathlib import Path

import pandas as pd


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "skill_builder_data_corrected_collapsed.csv"
)


def main() -> None:
    data = pd.read_csv(DATA_PATH, encoding="cp1252", low_memory=False)

    print(f"Rows and columns: {data.shape}")
    print(f"Students: {data['user_id'].nunique()}")
    print(f"Exact duplicate rows: {data.duplicated().sum()}")
    print(f"Missing student IDs: {data['user_id'].isna().sum()}")
    print(f"Missing skill IDs: {data['skill_id'].isna().sum()}")
    print(f"Overall correct rate: {data['correct'].mean():.3f}")

    attempts = data.groupby("user_id").size()
    print(
        "Attempts per student "
        f"(min / median / average / max): "
        f"{attempts.min()} / {attempts.median():.0f} / "
        f"{attempts.mean():.1f} / {attempts.max()}"
    )

    skill_rows = data.loc[
        data["skill_id"].notna(), ["user_id", "skill_id", "correct"]
    ].copy()
    skill_rows["skill_id"] = skill_rows["skill_id"].astype(str).str.split("_")
    skill_rows = skill_rows.explode("skill_id")

    skill_summary = skill_rows.groupby("skill_id").agg(
        attempts=("correct", "size"),
        students=("user_id", "nunique"),
        correct_rate=("correct", "mean"),
    )

    print(f"Individual skills: {len(skill_summary)}")
    print(
        "Skills with fewer than 50 students: "
        f"{(skill_summary['students'] < 50).sum()}"
    )
    print("\nMost common skills:")
    print(
        skill_summary.sort_values("attempts", ascending=False)
        .head(10)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()