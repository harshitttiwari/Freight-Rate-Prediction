"""Reusable preprocessing and modeling components for freight rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import TimeSeriesSplit

FEATURE_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "log_distance",
    "inv_distance",
    "haversine_mi",
    "circuity",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "bearing_sin",
    "bearing_cos",
    "weight",
    "weight_per_mile",
    "weight_was_negative",
    "weight_missing",
    "market_index",
    "market_index_missing",
    "quote_signal",
    "dist_x_market",
    "dist_x_quote",
    "market_x_quote",
    "eq_dry_van",
    "eq_flatbed",
    "eq_reefer",
    "dow",
    "is_weekend",
    "month",
    "dom",
    "doy",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]


def haversine_miles(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in miles between lat/lon pairs."""
    earth_radius_mi = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_mi * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer spatial, calendar, equipment, and freight interaction features."""
    df = df.copy()
    df["haversine_mi"] = haversine_miles(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )
    df["circuity"] = df["distance"] / df["haversine_mi"].clip(lower=1.0)
    df["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    df["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    bearing = np.arctan2(df["delta_lon"], df["delta_lat"])
    df["bearing_sin"] = np.sin(bearing)
    df["bearing_cos"] = np.cos(bearing)
    df["abs_delta_lat"] = df["delta_lat"].abs()
    df["abs_delta_lon"] = df["delta_lon"].abs()

    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    df["dom"] = df["date"].dt.day
    df["doy"] = df["date"].dt.dayofyear
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * df["doy"] / 365.0)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["doy"] / 365.0)

    for eq in ("Dry Van", "Flatbed", "Reefer"):
        col_name = "eq_" + eq.lower().replace(" ", "_")
        df[col_name] = (df["equipment"] == eq).astype(int)

    df["log_distance"] = np.log1p(df["distance"])
    df["inv_distance"] = 1.0 / df["distance"].clip(lower=1.0)
    df["weight_per_mile"] = df["weight"] / df["distance"].clip(lower=1.0)
    df["dist_x_market"] = df["distance"] * df["market_index"]
    df["dist_x_quote"] = df["distance"] * df["quote_signal"]
    df["market_x_quote"] = df["market_index"] * df["quote_signal"]
    return df


def make_date_splits(df: pd.DataFrame, n_splits: int = 4):
    """Create expanding chronological splits over unique calendar dates."""
    dates_series = pd.to_datetime(df["date"]).reset_index(drop=True)
    unique_dates = np.sort(dates_series.unique())
    tss = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for tr_d_idx, va_d_idx in tss.split(unique_dates):
        tr_dates = unique_dates[tr_d_idx]
        va_dates = unique_dates[va_d_idx]
        assert len(set(tr_dates) & set(va_dates)) == 0, "Date overlap detected!"
        assert tr_dates.max() < va_dates.min(), "Validation period must follow training period!"
        tr_idx = np.where(dates_series.isin(tr_dates))[0]
        va_idx = np.where(dates_series.isin(va_dates))[0]
        splits.append((tr_idx, va_idx))
    return splits


class FreightFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local cleaner, imputer, and feature engineer for freight load data."""

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        df["date"] = pd.to_datetime(df["date"])
        w_abs = df["weight"].abs()
        self.global_w_ = float(w_abs.median())
        self.eq_w_ = w_abs.groupby(df["equipment"]).median().to_dict()
        self.global_mi_ = float(df["market_index"].median())
        daily_mi = df.groupby("date")["market_index"].median().dropna().sort_index()
        self.hist_dates_ = daily_mi.index.to_numpy(dtype="datetime64[ns]")
        self.hist_mi_vals_ = daily_mi.to_numpy(dtype=float)
        self.feature_names_out_ = list(FEATURE_COLS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["weight_was_negative"] = (df["weight"] < 0).astype(int)
        df["weight_missing"] = df["weight"].isna().astype(int)
        df["market_index_missing"] = df["market_index"].isna().astype(int)

        df["weight"] = df["weight"].abs()
        df["weight"] = df["weight"].fillna(df["equipment"].map(self.eq_w_)).fillna(self.global_w_)

        missing_mi_mask = df["market_index"].isna()
        if missing_mi_mask.any():
            obs_dates = df.loc[missing_mi_mask, "date"].to_numpy(dtype="datetime64[ns]")
            pos = np.searchsorted(self.hist_dates_, obs_dates, side="right") - 1
            imputed_mi = np.where(
                pos >= 0, self.hist_mi_vals_[np.maximum(pos, 0)], self.global_mi_
            )
            df.loc[missing_mi_mask, "market_index"] = imputed_mi

        return add_features(df)[FEATURE_COLS]


class KMeansZoneTransformer(BaseEstimator, TransformerMixin):
    """Add unsupervised K-Means geographic pickup/delivery zone IDs."""

    def __init__(self, n_clusters=12, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        coords = np.vstack([
            X[["pickup_lat", "pickup_lon"]].to_numpy(),
            X[["delivery_lat", "delivery_lon"]].to_numpy(),
        ])
        self.km_ = KMeans(
            n_clusters=self.n_clusters, random_state=self.random_state, n_init=10
        ).fit(coords)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["pickup_zone"] = self.km_.predict(out[["pickup_lat", "pickup_lon"]].to_numpy())
        out["delivery_zone"] = self.km_.predict(out[["delivery_lat", "delivery_lon"]].to_numpy())
        return out


class FreightRatePerMileRegressor(BaseEstimator, RegressorMixin):
    """Train LightGBM on rate_per_mile and reconstruct USD shipment prices."""

    def __init__(
        self,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        subsample=1.0,
        subsample_freq=0,
        objective="huber",
        alpha=0.25,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.objective = objective
        self.alpha = alpha
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X: pd.DataFrame, y):
        dist = np.asarray(X["distance"], dtype=float)
        target_rpm = np.asarray(y, dtype=float) / dist
        self.n_features_in_ = X.shape[1]
        self.model_ = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            objective=self.objective,
            alpha=self.alpha,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )
        self.model_.fit(X, target_rpm)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dist = np.asarray(X["distance"], dtype=float)
        pred_rpm = self.model_.predict(X)
        return pred_rpm * dist
