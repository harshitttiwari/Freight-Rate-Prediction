"""Stage 2: Chronological expanding-window date-based splitting."""

import numpy as np
import pandas as pd


def make_date_splits(
    df: pd.DataFrame, n_splits: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split indices into expanding chronological folds on unique calendar dates."""
    dates = np.array(sorted(df["date"].unique()))
    chunks = np.array_split(dates, n_splits + 1)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, n_splits + 1):
        tr_dates = np.concatenate(chunks[:i])
        va_dates = chunks[i]
        tr_idx = np.where(df["date"].isin(tr_dates))[0]
        va_idx = np.where(df["date"].isin(va_dates))[0]
        splits.append((tr_idx, va_idx))
    return splits
