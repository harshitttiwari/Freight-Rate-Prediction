# Loom Walkthrough Script (2–3 Minutes)

**Target Duration:** ~2 minutes 45 seconds (camera on)  
**Goal:** Walk clearly through EDA, data quality issues, feature engineering, nested temporal validation, model selection, final deliverables, and honest limitations.

---

### [0:00–0:25] Problem & Objective
**Screen action:** Show `README.md` (Project Overview & Dataset table).

> "Hi! I'm walking through my solution for the Spotter Freight Rate Prediction assessment. The goal is to predict `posted_rate` in US dollars for trucking loads. We're given 48,000 labeled historical loads from January through October 2025, 12,000 unlabeled validation loads from November through December 2025, and a 31-day December chart input file for a fixed Lexington-to-Fort Wayne Dry Van lane."

---

### [0:25–0:55] Data Understanding & Quality Findings
**Screen action:** Scroll through `notebooks/main.ipynb` (Sections 1–3: missing values, negative weights, unseen cities, rate-per-mile quantiles, `market_index` time series).

> "During exploratory analysis, four key data issues stood out:
> 1. Missing values in `weight` and `market_index` across both train and validation.
> 2. About 0.6% of training weights and 1.2% of validation weights were negative—after checking their absolute values (`5,000` to `47,500` lb), they matched the normal weight distribution, so they were sign-flipped.
> 3. Eight cities appear in 12% of validation rows that never appear in training—so relying on city names alone would fail.
> 4. `market_index` shifts lower in September–December (`~0.90–0.94`) compared to spring/summer (`~1.20–1.30`), and about 1.5% of loads have extreme `0.3×` or `3.3×` rates that dominate squared error."

---

### [0:55–1:30] Feature Engineering & Model Choice
**Screen action:** Open `src/freight_model.py` and highlight `FreightFeaturePreprocessor` and `FreightRatePerMileRegressor`.

> "To handle unseen cities and seasonality, I engineered 37 features: spatial geometry from lat/lon—Haversine distance, road circuity, deltas, and bearing—plus cyclical calendar features, equipment indicators, and distance-market interactions.
>
> All imputation is fold-local inside `FreightFeaturePreprocessor`: negative weights are flagged and corrected with `abs()`, missing weights use training equipment medians, and missing `market_index` uses the latest historical training median on or before the load date.
>
> For modeling, `FreightRatePerMileRegressor` trains LightGBM with **Huber loss (`alpha=0.25`)** on `rate_per_mile = posted_rate / distance` across all training rows, then multiplies by distance to reconstruct USD prices. Predicting rate-per-mile normalizes haul-length scale, while Huber loss prevents the 1.5% extreme tail from distorting typical predictions."

---

### [1:30–2:00] Nested Temporal Validation & Experiments
**Screen action:** Show `notebooks/main_step2_usd_objective.ipynb` and `notebooks/main_step3_subsampling.ipynb` comparison tables.

> "Because validation is strictly future months, I built `make_date_splits()` to split on unique calendar dates—never rows—using 4 outer chronological folds and 3 inner folds. Hyperparameter tuning optimizes reconstructed USD MAE directly.
>
> Across the 4 outer folds, this gives a pooled out-of-fold **MAE of $141.05**, **RMSE of $622.47**, and **MAPE of 6.36%**—with **$91.02 MAE** on the 98.5% inlier loads. I also tested row subsampling (`subsample_freq=1`), a two-stage outlier detector (`ROC-AUC 0.51`), and L1 loss; none beat all-data Huber LightGBM without subsampling, so I kept that configuration."

---

### [2:00–2:30] Final Deliverables & Official Scoring
**Screen action:** Show `artifacts/final_model_metadata.json`, `predictions/validation_predictions.csv`, `predictions/december_chart_predictions.csv`, and `scorer_results/candidate_december.png`.

> "I refitted the pipeline on all 48,000 historical rows (`$136.47` 4-fold model-selection CV MAE) and saved it to `artifacts/final_freight_rate_model.joblib`. Using `src/freight_inference.py`, I generated all 12,000 positive finite predictions in `validation_predictions.csv` and all 31 December predictions in `december_chart_predictions.csv`, then ran `score.py`—which exited with code 0 and produced `candidate_december.png`."

---

### [2:30–2:50] Limitations & Conclusion
**Screen action:** Keep `candidate_december.png` on screen.

> "Two honest limitations to note: first, the 1.5% extreme-price tail accounts for ~93% of squared error and isn't predictable from the 13 input features alone without operational fields like accessorials or expedited service. Second, because `december-chart-inputs.csv` omits `market_index` and `quote_signal`, those use constant training fallbacks (`0.9888` and `2.0558`), so the `$808.45–$810.95` variation reflects calendar features rather than observed December market swings. Final test accuracy will be evaluated by Spotter after submission. Thanks for watching!"
