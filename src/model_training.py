"""Stage 3: Leak-free feature pipeline and Huber LightGBM model training."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from src.data_preprocessing import filter_extreme_rpm_outliers
from src.splitting import make_date_splits

TUNED_LGBM_PARAMS = dict(
    objective="huber",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
)


class UnifiedFreightPreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe preprocessor for cleaning, spatial zones, seasonality, and target encoding."""

    def __init__(self, n_clusters: int = 12, smooth_m: float = 20.0):
        self.n_clusters = n_clusters
        self.smooth_m = smooth_m

    def fit(self, X: pd.DataFrame, y=None):
        d = X.copy()
        d["date"] = pd.to_datetime(d["date"])
        d.loc[d["weight"] < 0, "weight"] = np.nan

        self.weight_med_ = float(d["weight"].median())
        self.market_by_date_ = d.groupby("date")["market_index"].median().to_dict()
        self.market_med_ = float(d["market_index"].median())
        self.quote_med_ = float(d["quote_signal"].median())
        self.pickup_freq_ = d["pickup"].value_counts().to_dict()
        self.delivery_freq_ = d["delivery"].value_counts().to_dict()
        self.equip_cats_ = sorted(d["equipment"].dropna().unique().tolist())

        coords = np.vstack([
            d[["pickup_lat", "pickup_lon"]].values,
            d[["delivery_lat", "delivery_lon"]].values,
        ])
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, random_state=42, n_init=10
        ).fit(coords)

        if y is not None:
            d["rpm"] = np.asarray(y, dtype=float)
            d["lane"] = d["pickup"].astype(str) + "->" + d["delivery"].astype(str)
            self.global_rpm_ = float(d["rpm"].mean())
            self.te_maps_ = {}
            for col in ("pickup", "delivery", "lane"):
                stats = d.groupby(col)["rpm"].agg(["count", "mean"])
                self.te_maps_[col] = (
                    (stats["count"] * stats["mean"] + self.smooth_m * self.global_rpm_)
                    / (stats["count"] + self.smooth_m)
                ).to_dict()
        else:
            self.global_rpm_ = 2.15
            self.te_maps_ = {"pickup": {}, "delivery": {}, "lane": {}}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.copy()
        d["date"] = pd.to_datetime(d["date"])
        d["weight_missing"] = (d["weight"].isna() | (d["weight"] < 0)).astype(int)
        d.loc[d["weight"] < 0, "weight"] = np.nan
        d["weight"] = d["weight"].fillna(self.weight_med_)

        d["market_index_missing"] = d["market_index"].isna().astype(int)
        d["market_index"] = (
            d["market_index"]
            .fillna(d["date"].map(self.market_by_date_))
            .fillna(self.market_med_)
        )
        d["quote_signal"] = d["quote_signal"].fillna(self.quote_med_)

        d["month"] = d["date"].dt.month
        d["day_of_week"] = d["date"].dt.dayofweek
        d["day_of_year"] = d["date"].dt.dayofyear
        d["doy_sin"] = np.sin(2 * np.pi * d["day_of_year"] / 365.25)
        d["doy_cos"] = np.cos(2 * np.pi * d["day_of_year"] / 365.25)

        d["log_distance"] = np.log1p(d["distance"])
        d["inv_distance"] = 1.0 / d["distance"]
        d["pickup_freq"] = d["pickup"].map(self.pickup_freq_).fillna(1)
        d["delivery_freq"] = d["delivery"].map(self.delivery_freq_).fillna(1)
        d["pickup_zone"] = self.kmeans_.predict(d[["pickup_lat", "pickup_lon"]].values)
        d["delivery_zone"] = self.kmeans_.predict(d[["delivery_lat", "delivery_lon"]].values)

        d["lane"] = d["pickup"].astype(str) + "->" + d["delivery"].astype(str)
        for col in ("pickup", "delivery", "lane"):
            d[f"{col}_rpm_te"] = d[col].map(self.te_maps_[col]).fillna(self.global_rpm_)

        for eq in self.equip_cats_:
            d[f"equip_{eq}"] = (d["equipment"] == eq).astype(int)

        out_cols = [
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "distance", "log_distance", "inv_distance",
            "weight", "weight_missing", "market_index", "market_index_missing", "quote_signal",
            "month", "day_of_week", "day_of_year", "doy_sin", "doy_cos",
            "pickup_freq", "delivery_freq", "pickup_zone", "delivery_zone",
            "pickup_rpm_te", "delivery_rpm_te", "lane_rpm_te",
        ] + [f"equip_{eq}" for eq in self.equip_cats_]
        return d[out_cols]


def build_pipeline() -> Pipeline:
    """Create the leak-free preprocessing + Huber LightGBM pipeline."""
    return Pipeline([
        ("prep", UnifiedFreightPreprocessor(n_clusters=12, smooth_m=20.0)),
        ("reg", LGBMRegressor(**TUNED_LGBM_PARAMS)),
    ])


def cross_validate_model(train_df: pd.DataFrame, n_splits: int = 4) -> list[float]:
    """Run expanding date-based CV and return per-fold USD MAE on unfiltered validation folds."""
    cv_maes: list[float] = []
    for fold, (tr_idx, va_idx) in enumerate(make_date_splits(train_df, n_splits), 1):
        tr_fold = filter_extreme_rpm_outliers(train_df.iloc[tr_idx])
        va_fold = train_df.iloc[va_idx]

        pipe = build_pipeline()
        pipe.fit(tr_fold, tr_fold["rate_per_mile"])
        va_pred = pipe.predict(va_fold) * va_fold["distance"].values
        mae = mean_absolute_error(va_fold["posted_rate"], va_pred)
        cv_maes.append(mae)
        print(f"Fold {fold}: train_clean={len(tr_fold):,} | val={len(va_fold):,} | USD MAE=${mae:.2f}")

    print(f"4-Fold Date CV Mean USD MAE: ${np.mean(cv_maes):.2f}")
    return cv_maes


def train_final_model(train_df: pd.DataFrame) -> Pipeline:
    """Fit the final pipeline on all filtered training rows."""
    clean_train = filter_extreme_rpm_outliers(train_df)
    pipe = build_pipeline()
    pipe.fit(clean_train, clean_train["rate_per_mile"])
    return pipe
