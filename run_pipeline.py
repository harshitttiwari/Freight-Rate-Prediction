"""End-to-end modular freight-rate prediction pipeline runner."""

import os

from src.data_preprocessing import load_datasets
from src.model_training import cross_validate_model, train_final_model
from src.prediction import generate_submissions


def main() -> None:
    data_dir = "." if os.path.exists("train-test.csv") else ".."
    out_dir = "predictions" if os.path.isdir("predictions") else "."

    print(f"1. Loading & preprocessing datasets from '{data_dir}'...")
    train_df, val_df, dec_df = load_datasets(
        train_path=os.path.join(data_dir, "train-test.csv"),
        val_path=os.path.join(data_dir, "validation.csv"),
        dec_path=os.path.join(data_dir, "december-chart-inputs.csv"),
    )

    print("\n2. Running 4-fold chronological date-based CV...")
    cross_validate_model(train_df, n_splits=4)

    print("\n3. Training final Huber LightGBM pipeline on full clean data...")
    final_model = train_final_model(train_df)

    print(f"\n4. Generating predictions in '{out_dir}', post-processing & running score.py...")
    generate_submissions(final_model, train_df, val_df, dec_df, data_dir=data_dir, out_dir=out_dir)


if __name__ == "__main__":
    main()
