"""Stage 1: Data loading, cleaning, and outlier filtering."""

import numpy as np
import pandas as pd


def load_datasets(
    train_path: str = "train-test.csv",
    val_path: str = "validation.csv",
    dec_path: str = "december-chart-inputs.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and December chart CSVs sorted chronologically."""
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    dec = pd.read_csv(dec_path)

    for df in (train, val, dec):
        df["date"] = pd.to_datetime(df["date"])

    train = train.sort_values(["date", "load_id"]).reset_index(drop=True)
    train["rate_per_mile"] = train["posted_rate"] / train["distance"]
    return train, val, dec


def filter_extreme_rpm_outliers(
    df: pd.DataFrame, min_rpm: float = 1.0, max_rpm: float = 5.0
) -> pd.DataFrame:
    """Remove extreme rate_per_mile anomalies from training rows while keeping the moderate tail."""
    mask = (df["rate_per_mile"] >= min_rpm) & (df["rate_per_mile"] <= max_rpm)
    return df.loc[mask].copy()


def prepare_december_inputs(
    dec_df: pd.DataFrame, train_df: pd.DataFrame
) -> pd.DataFrame:
    """Enrich december-chart-inputs.csv with city coordinates and fallback market/quote columns."""
    pickups = train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    deliveries = train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    city_lookup = pd.concat([pickups, deliveries]).groupby("city")[["lat", "lon"]].median()

    dec_in = dec_df.copy()
    dec_in["pickup_lat"] = dec_in["pickup"].map(city_lookup["lat"])
    dec_in["pickup_lon"] = dec_in["pickup"].map(city_lookup["lon"])
    dec_in["delivery_lat"] = dec_in["delivery"].map(city_lookup["lat"])
    dec_in["delivery_lon"] = dec_in["delivery"].map(city_lookup["lon"])
    dec_in["market_index"] = np.nan
    dec_in["quote_signal"] = float(train_df["quote_signal"].median())
    return dec_in
