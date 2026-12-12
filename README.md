# Freight Rate Prediction — Spotter ML Engineer Assessment

Clean, reproducible machine learning pipeline for predicting trucking freight load rates (`posted_rate` in USD) across US lanes, built with leak-free chronological date-based validation, unsupervised K-Means geographic zones, and Huber-loss LightGBM (`rate_per_mile` target with USD price reconstruction).

---

## 1. Repository Structure

```text
freight-rate-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── freight_model.py              # Feature preprocessor, KMeans zones, regressor, date splitter
│   └── freight_inference.py          # Model loader, city lookup, schema verification
├── artifacts/
│   ├── final_freight_rate_model.joblib
│   └── final_model_metadata.json
├── notebooks/
│   └── main.ipynb                    # Complete end-to-end pipeline (Stages 1–6)
├── predictions/
│   ├── validation_predictions.csv
│   └── december_chart_predictions.csv
├── reports/
│   ├── freight_rate_prediction_report.pdf
│   └── freight_rate_prediction_report.docx
├── scorer_results/
│   └── candidate_december.png
└── docs/
    ├── loom_walkthrough_script.md
    └── submission_manifest.md
```

*(Note: Raw assessment datasets and the supplied `score.py` are excluded from version control for confidentiality.)*

---

## 2. Dataset Overview

* **Historical development data (`48,000` rows, `2025-01-01` → `2025-10-31`):** `14` columns (`load_id`, `pickup`, `delivery`, `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `distance`, `equipment`, `weight`, `date`, `market_index`, `quote_signal`, target `posted_rate`).
* **Validation data (`12,000` rows, `2025-11-01` → `2025-12-31`):** Same `13` input columns without `posted_rate`; includes `8` unseen cities (`12.06%` of rows) and a lower `market_index` regime (`~0.927` mean vs `1.083` in train).
* **December chart inputs (`31` rows, `2025-12-01` → `2025-12-31`):** Fixed route (`Lexington` → `Fort Wayne`, `360` miles, `Dry Van`, `32,000` lb) with only `date` varying (omits coordinates, `market_index`, and `quote_signal`).

---

## 3. Technical Pipeline (`notebooks/main.ipynb`)

1. **Stage 1 — EDA:** Audited missing values (`weight`, `market_index`), `292` sign-flipped negative weights in train (`145` in val), `8` unseen cities in validation, `~1.4%–1.5%` extreme tail rates (`< $1.30/mi` or `> $4.00/mi`), covariance/correlation, and full-year (`Jan–Dec`) trends.
2. **Stages 2–4 — Cleaning, Date Splits & Feature Engineering (`39` features):**
   * `make_date_splits()` splits chronologically on unique calendar dates (4 expanding folds, zero date overlap).
   * `FreightFeaturePreprocessor` fits weight medians (by equipment + global) and historical daily `market_index` medians strictly on training folds, flags negative/missing values, fixes negative weights with `abs()`, and engineers `37` spatial, calendar, equipment, and interaction features.
   * `KMeansZoneTransformer` adds `2` unsupervised geographic cluster IDs (`pickup_zone`, `delivery_zone`, `k = 12`).
3. **Stage 5 — Model Family Comparison & Tuning:**
   * Compared `SVM (LinearSVR)` (`$140.96` MAE), `Bagging (RandomForest)` (`$124.16` MAE), `Boosting (LightGBM Huber)` (`$113.16` MAE), and `Boosting (LightGBM + KMeans Zones)` (**`$112.93` MAE**, `4.75%` MAPE) on Fold 4 (`Sep–Oct 2025`).
   * Tuned via `RandomizedSearchCV` (`12` candidates × `4` date-based folds) optimizing reconstructed USD MAE directly.
4. **Stage 6 — Final Fit, Predictions & Scoring:**
   * Refitted on all `48,000` rows, generated `12,000` validation predictions (`mean = $2,353.77`) and `31` December predictions (`$804.62–$808.19`, `mean = $807.04`), and validated with `score.py` (`exit code 0`).

---

## 4. Final Model & Evaluation

* **Final Hyperparameters (`artifacts/final_model_metadata.json`):**
  * Tuned: `n_estimators=500`, `learning_rate=0.02`, `num_leaves=95`, `min_child_samples=40`, `colsample_bytree=0.7`, `reg_alpha=0.1`, `reg_lambda=1.0`
  * Fixed: `objective="huber"`, `alpha=0.25`, `subsample=1.0`, `subsample_freq=0`, `kmeans_clusters=12`, `random_state=42`
* **Fold 4 (`Sep–Oct 2025`) Holdout Comparison:** `MAE = $112.93` | `RMSE = $640.43` | `MAPE = 4.75%`
* **4-Fold Date CV USD MAE (`48,000` rows):** **`$136.00`** *(model-selection CV score, not an independent test score)*.
* **Official Scorer (`score.py`):** Exit code `0`; validated `12,000` predictions and `31` December predictions and generated `scorer_results/candidate_december.png`.

---

## 5. Installation & Reproducibility

Tested on **Python 3.11.9**:

```bash
python -m pip install -r requirements.txt
```

Load the persisted pipeline from the repository root with `src` on `PYTHONPATH`:

```powershell
$env:PYTHONPATH = "src"
python -c "from freight_inference import load_freight_model; pipe = load_freight_model('artifacts/final_freight_rate_model.joblib'); print('Loaded OK')"
```

---

## 6. Limitations

* **Extreme freight-price tail:** `~1.4%–1.5%` of loads exhibit `~0.30×` or `~3.33×` rates relative to standard pricing (`ROC-AUC = 0.5146` from input features), reflecting unobserved operational/contractual factors not present in the dataset.
* **December fallback assumptions:** Because `december-chart-inputs.csv` omits `market_index` and `quote_signal`, predictions use training-derived fallbacks (`market_index = 0.98880` from `2025-10-31`, `quote_signal = 2.05575` training median), so the `$804.62–$808.19` variation reflects calendar features rather than observed December market swings.
* **Final test accuracy:** `score.py` performs structural and constraint validation only; final validation accuracy metrics are calculated by Spotter after submission.
