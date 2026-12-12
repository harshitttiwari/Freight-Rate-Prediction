# Loom Walkthrough Script (2–3 Minutes)

**Target Duration:** ~2 minutes 45 seconds (camera on)  
**Goal:** Walk clearly through `notebooks/main.ipynb` (Stages 1–6), data quality issues, feature engineering, model comparison, final deliverables, and limitations.

---

### [0:00–0:25] Problem & Objective
**Screen action:** Show `README.md` or the top of `notebooks/main.ipynb`.

> "Hi! I'm walking through my solution for the Spotter Freight Rate Prediction assessment. The goal is to predict `posted_rate` in US dollars for trucking loads. We're given 48,000 labeled historical loads from January through October 2025, 12,000 unlabeled validation loads from November through December 2025, and a 31-day December chart input file for a fixed Lexington-to-Fort Wayne Dry Van lane."

---

### [0:25–0:55] Data Understanding & Quality Findings (Stage 1)
**Screen action:** Scroll through Stage 1 in `notebooks/main.ipynb` (missing values, negative weights, unseen cities, correlation heatmap, and full-year trends).

> "In Stage 1 EDA, four key issues stood out:
> 1. Missing values in `weight` and `market_index` across both train and validation.
> 2. About 0.6% of training weights and 1.2% of validation weights were negative—after checking their absolute values, they matched the normal weight range, so they were sign-flipped.
> 3. Eight cities appear in 12% of validation rows that never appear in training—so raw city names alone won't generalize.
> 4. `market_index` shifts lower in September–December (`~0.90–0.94`) compared to summer (`~1.20–1.30`), and about 1.4% of loads are extreme outliers (`< $1.30/mi` or `> $4.00/mi`)."

---

### [0:55–1:30] Splits, Cleaning & Feature Engineering (Stages 2–4)
**Screen action:** Show `make_date_splits()` and `FreightFeaturePreprocessor` in `notebooks/main.ipynb`.

> "To prevent temporal leakage, `make_date_splits()` splits chronologically on unique calendar dates—never rows—across 4 expanding folds. Inside `FreightFeaturePreprocessor`, all imputation is fit strictly on each training fold: negative weights are flagged and fixed with `abs()`, missing weights use equipment medians, and missing `market_index` uses the latest historical training daily median.
>
> To generalize to unseen cities, I engineered 37 spatial, distance, calendar, and market-interaction features—plus 2 unsupervised K-Means geographic zone features (`k=12`) from pickup and delivery coordinates."

---

### [1:30–2:00] Model Comparison, Tuning & Selection (Stage 5 & 5B)
**Screen action:** Show Stage 5 comparison table and Stage 5B `RandomizedSearchCV` output in `notebooks/main.ipynb`.

> "In Stage 5, I compared SVM (`LinearSVR`: `$140.96` MAE), Bagging (`RandomForest`: `$124.16` MAE), Boosting (`LightGBM Huber`: `$113.16` MAE), and `LightGBM Huber + K-Means Zones` (`$112.93` MAE, `4.75%` MAPE) on the Sep–Oct holdout.
>
> LightGBM predicts `rate_per_mile` with Huber loss (`alpha=0.25`) so extreme outliers don't distort normal loads, then multiplies by `distance` to reconstruct USD. Tuning with `RandomizedSearchCV` across the 4 date-based folds on reconstructed USD MAE achieved `$136.00` 4-fold CV MAE."

---

### [2:00–2:30] Final Deliverables & Official Scoring (Stage 6)
**Screen action:** Show Stage 6 in `notebooks/main.ipynb` and `scorer_results/candidate_december.png`.

> "In Stage 6, I refitted the tuned pipeline on all 48,000 rows, generated 12,000 positive finite predictions in `validation_predictions.csv` (mean `$2,353.77`) and 31 December predictions in `december_chart_predictions.csv` (`$804.62–$808.19`), and ran `score.py`—which passed with exit code 0 and generated `candidate_december.png`."

---

### [2:30–2:50] Limitations & Conclusion
**Screen action:** Keep `candidate_december.png` on screen.

> "Two honest limitations: first, the ~1.4% extreme-rate tail isn't predictable from the 13 input columns without operational fields like accessorials or expedited service. Second, because `december-chart-inputs.csv` omits `market_index` and `quote_signal`, those use constant training fallbacks (`0.9888` and `2.0558`), so the `$804.62–$808.19` curve reflects calendar features rather than observed December market swings. Final test accuracy will be scored by Spotter after submission. Thanks!"
