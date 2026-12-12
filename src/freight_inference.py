"""Reusable inference preparation and validation utilities for freight rate prediction."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from freight_model import FEATURE_COLS

REQUIRED_VAL_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
]

REQUIRED_DEC_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
]

GEO_FEATURE_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine_mi",
    "circuity",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "bearing_sin",
    "bearing_cos",
]


def load_freight_model(model_path: str | Path = "artifacts/final_freight_rate_model.joblib"):
    """Load and verify the persisted freight rate prediction pipeline."""
    path = Path(model_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Saved model artifact not found or empty: {path}")

    pipeline = joblib.load(path)
    prep = pipeline.named_steps["prep"]
    reg = pipeline.named_steps["regressor"]

    if list(prep.feature_names_out_) != list(FEATURE_COLS) or len(FEATURE_COLS) != 37:
        raise ValueError("Preprocessor feature schema does not match expected 37 FEATURE_COLS.")
    if int(reg.model_.n_features_in_) not in (37, 39):
        raise ValueError(f"Regressor expects {reg.model_.n_features_in_} features, expected 37 or 39.")

    required_attrs = ("global_w_", "eq_w_", "global_mi_", "hist_dates_", "hist_mi_vals_")
    for attr in required_attrs:
        if not hasattr(prep, attr):
            raise ValueError(f"Loaded preprocessor is missing fitted attribute: {attr}")
    return pipeline


def build_city_coordinate_lookup(train_df: pd.DataFrame) -> pd.DataFrame:
    """Build and audit a city-to-coordinate lookup from historical pickup and delivery endpoints."""
    pickups = train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    deliveries = train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickups, deliveries], ignore_index=True)

    lookup = (
        combined.groupby("city", as_index=True)
        .agg(
            lat_median=("lat", "median"),
            lon_median=("lon", "median"),
            obs_count=("lat", "count"),
            lat_std=("lat", "std"),
            lon_std=("lon", "std"),
        )
        .sort_index()
    )
    lookup["lat_std"] = lookup["lat_std"].fillna(0.0)
    lookup["lon_std"] = lookup["lon_std"].fillna(0.0)

    if lookup[["lat_median", "lon_median"]].isna().any().any():
        raise ValueError("City coordinate lookup contains missing median coordinates.")
    return lookup


def prepare_validation_inputs(val_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare the 12,000-row validation dataset without computing new stats."""
    missing_cols = [c for c in REQUIRED_VAL_COLUMNS if c not in val_df.columns]
    if missing_cols:
        raise ValueError(f"Validation dataset is missing required columns: {missing_cols}")

    df = val_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    for geo_col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        vals = pd.to_numeric(df[geo_col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Validation dataset has non-finite values in {geo_col}")

    if df["load_id"].isna().any() or df["load_id"].duplicated().any():
        raise ValueError("Validation dataset has missing or duplicate load_id values.")
    return df


def prepare_december_inputs(
    dec_df: pd.DataFrame,
    train_df: pd.DataFrame,
    fitted_pipeline,
    quote_signal_override: float | None = None,
) -> pd.DataFrame:
    """Prepare the 31-row December dataset using training-derived city coordinates and fallbacks."""
    missing_cols = [c for c in REQUIRED_DEC_COLUMNS if c not in dec_df.columns]
    if missing_cols:
        raise ValueError(f"December dataset is missing required columns: {missing_cols}")

    lookup = build_city_coordinate_lookup(train_df)
    df = dec_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")

    for city_col, lat_col, lon_col in (
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ):
        cities = df[city_col].unique()
        unmatched = [c for c in cities if c not in lookup.index]
        if unmatched:
            raise ValueError(f"Cannot recover historical coordinates for {city_col} cities: {unmatched}")
        df[lat_col] = df[city_col].map(lookup["lat_median"]).astype(float)
        df[lon_col] = df[city_col].map(lookup["lon_median"]).astype(float)
        if not (np.isfinite(df[lat_col]).all() and np.isfinite(df[lon_col]).all()):
            raise ValueError(f"Recovered coordinates for {city_col} contain non-finite values.")

    # Leave market_index as NaN so the already-fitted preprocessor applies its historical fallback
    df["market_index"] = np.nan

    # Use training-only quote_signal median (or explicit sensitivity override)
    train_quote_fallback = float(train_df["quote_signal"].median())
    df["quote_signal"] = (
        float(quote_signal_override) if quote_signal_override is not None else train_quote_fallback
    )

    # Ensure fitted pipeline has historical market fallback available for post-training dates
    prep = fitted_pipeline.named_steps["prep"]
    if len(prep.hist_dates_) == 0 or not np.isfinite(prep.hist_mi_vals_[-1]):
        raise ValueError("Fitted preprocessor lacks valid historical market_index fallback.")

    ordered_cols = [
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        "date",
        "market_index",
        "quote_signal",
    ]
    return df[ordered_cols]


def verify_inference_schema(raw_df: pd.DataFrame, fitted_pipeline, label: str = "dataset") -> pd.DataFrame:
    """Transform raw inference inputs via the fitted preprocessor and verify the 37-feature schema."""
    X_transformed = fitted_pipeline.named_steps["prep"].transform(raw_df)
    if list(X_transformed.columns) != list(FEATURE_COLS):
        raise ValueError(f"{label}: transformed columns do not match FEATURE_COLS.")
    if X_transformed.shape[1] != 37:
        raise ValueError(f"{label}: expected 37 features, got {X_transformed.shape[1]}.")
    if X_transformed.isna().any().any():
        raise ValueError(f"{label}: transformed features contain NaN values.")
    if not np.isfinite(X_transformed.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: transformed features contain infinite values.")
    for gcol in GEO_FEATURE_COLS:
        if not np.isfinite(X_transformed[gcol].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: geographical feature {gcol} contains non-finite values.")
    return X_transformed
