"""Stage 4: Prediction, post-processing, submission export, and scoring."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_preprocessing import prepare_december_inputs


def predict_and_postprocess(
    model: Pipeline, features_df: pd.DataFrame, min_rate: float = 50.0
) -> np.ndarray:
    """Predict rate_per_mile, convert to total USD, and clip non-physical low/negative rates."""
    rpm_pred = model.predict(features_df)
    rate_pred = rpm_pred * features_df["distance"].values
    return np.clip(rate_pred, min_rate, None).astype(float)


def generate_submissions(
    model: Pipeline,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    data_dir: str = ".",
    out_dir: str = ".",
) -> None:
    """Generate validation and December prediction CSVs and validate with score.py."""
    os.makedirs(out_dir, exist_ok=True)
    template_path = os.path.join(data_dir, "validation-predictions-template.csv")
    dec_inputs_path = os.path.join(data_dir, "december-chart-inputs.csv")
    score_path = os.path.join(data_dir, "score.py")
    val_out_path = os.path.join(out_dir, "validation_predictions.csv")
    dec_out_path = os.path.join(out_dir, "december_chart_predictions.csv")

    val_preds = predict_and_postprocess(model, val_df)
    tmpl = pd.read_csv(template_path)
    pred_map = dict(zip(val_df["load_id"], val_preds))
    val_out = pd.DataFrame({
        "load_id": tmpl["load_id"],
        "predicted_rate": tmpl["load_id"].map(pred_map).astype(float),
    })
    val_out.to_csv(val_out_path, index=False)
    print(f"Saved {val_out_path}: {val_out.shape} | mean=${val_out['predicted_rate'].mean():.2f}")

    dec_in = prepare_december_inputs(dec_df, train_df)
    dec_preds = predict_and_postprocess(model, dec_in)
    dec_raw = pd.read_csv(dec_inputs_path)
    dec_raw["predicted_rate"] = dec_preds
    dec_raw.to_csv(dec_out_path, index=False)
    print(
        f"Saved {dec_out_path}: {dec_raw.shape} | "
        f"min=${dec_preds.min():.2f}, mean=${dec_preds.mean():.2f}, max=${dec_preds.max():.2f}"
    )

    proc = subprocess.run(
        [
            sys.executable,
            score_path,
            "--predictions",
            val_out_path,
            "--december-predictions",
            dec_out_path,
        ],
        capture_output=True,
        text=True,
    )
    print(f"\n=== score.py output (exit code {proc.returncode}) ===")
    print(proc.stdout.strip())
    if proc.returncode != 0:
        raise RuntimeError(f"score.py failed:\n{proc.stderr}")
