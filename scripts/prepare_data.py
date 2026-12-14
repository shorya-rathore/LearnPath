"""Create cleaned train, validation, and test CSV files from raw ASSISTments."""

from pathlib import Path

import pandas as pd

from learnpath.preprocess import prepare_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "skill_builder_data_corrected_collapsed.csv"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    raw = pd.read_csv(RAW_PATH, encoding="cp1252", low_memory=False)
    splits = prepare_splits(raw, min_students_per_skill=50, random_state=42)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, split_data in splits.items():
        output_path = PROCESSED_DIR / f"{split_name}.csv"
        split_data.to_csv(output_path, index=False)
        print(
            f"{split_name}: {len(split_data):,} rows, "
            f"{split_data['user_id'].nunique():,} students -> {output_path}"
        )


if __name__ == "__main__":
    main()
