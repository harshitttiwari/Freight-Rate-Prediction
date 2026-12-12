# Freight Rate Prediction — Spotter ML Engineer Assessment

Machine learning pipeline for predicting trucking freight load rates (`posted_rate` in USD) across US lanes, built with leak-free chronological nested validation, Huber-loss LightGBM (`rate_per_mile` target with USD price reconstruction), and reproducible inference.

---

## 1. Repository Structure

```text
freight-rate-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── freight_model.py              # Feature preprocessor, custom regressor, date splitter
│   └── freight_inference.py          # Model loader, city lookup, schema verification
├── artifacts/
│   ├── final_freight_rate_model.joblib
│   └── final_model_metadata.json
├── notebooks/
│   ├── main.ipynb
│   ├── main_step1_temporal_fix.ipynb
│   ├── main_step2_usd_objective.ipynb
│   ├── main_step3_subsampling.ipynb
│   ├── main_step4_final_model.ipynb
│   ├── main_step5_inference_prep.ipynb
│   ├── main_step7_december_predictions.ipynb
│   └── main_step8_scoring.ipynb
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

## 3. Technical Pipeline

1. **EDA & Data Cleaning:** Identified `300` missing `weight` and `374` missing `market_index` values in training (`165` and `249` in validation), `292` sign-flipped negative weights in training (`145` in validation, corrected via `abs(weight)` + `weight_was_negative` flag), `8` unseen cities in validation, and `~1.4%–1.5%` extreme tail rates (`< $1.30/mi` or `> $4.00/mi`).
2. **Feature Engineering (`37` features):** Spatial features (`haversine_mi`, `circuity`, `delta_lat`, `delta_lon`, `bearing_sin/cos`) to generalize to unseen cities; cyclical calendar features (`dow`, `dom`, `doy`, `sin/cos`); equipment one-hot encoding; freight & market interactions (`log_distance`, `inv_distance`, `weight_per_mile`, `dist_x_market`, `dist_x_quote`, `market_x_quote`).
3. **Fold-Local Preprocessing (`FreightFeaturePreprocessor`):** Fits weight medians (by equipment and global) and historical daily `market_index` medians strictly on training folds; missing `market_index` uses the latest historical training median on or before the observation date.
4. **Target & Loss (`FreightRatePerMileRegressor`):** Trains `LGBMRegressor(objective="huber", alpha=0.25)` on `rate_per_mile = posted_rate / distance` across **all** training rows, then reconstructs USD prices (`predicted_rpm * distance`). Hyperparameters are tuned directly on reconstructed USD MAE.

---

## 4. Final Model & Evaluation

* **Final Hyperparameters (`artifacts/final_model_metadata.json`):**
  * Tuned: `n_estimators=500`, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=40`, `colsample_bytree=0.7`, `reg_alpha=0.1`, `reg_lambda=1.0`
  * Fixed: `objective="huber"`, `alpha=0.25`, `subsample=1.0`, `subsample_freq=0`, `random_state=42`
* **Nested Temporal Validation (4 outer × 3 inner date-based folds, `n = 37,941` pooled OOF):**
  * **All-Row Primary:** `MAE = $141.05` | `RMSE = $622.47` | `MAPE = 6.36%`
  * **Inlier Diagnostic (`$1.30–$4.00/mi`, `n = 37,417`):** `MAE = $91.02` | `RMSE = $168.11` | `MAPE = 4.07%`
  * **Tail Diagnostic (`524` rows):** `MAE = $3,713.59` | `RMSE = $5,102.64` | `MAPE = 169.58%` (`92.81%` of total squared error)
* **Final Model-Selection CV (4-fold date CV on all `48,000` rows):**
  * Mean USD MAE: `$136.47` (std `$36.05`) — *model-selection CV score, not an independent test score*.
* **Official Scorer (`score.py`):** Exit code `0`; validated `12,000` predictions and `31` December predictions and generated `scorer_results/candidate_december.png`.

---

## 5. Installation & Reproducibility

Tested on **Python 3.11.9**:

```bash
python -m pip install -r requirements.txt
```

Load the persisted pipeline and run inference (from the repository root with `src` on `PYTHONPATH`):

```powershell
# PowerShell
$env:PYTHONPATH = "src"
python -c "from freight_inference import load_freight_model; pipe = load_freight_model('artifacts/final_freight_rate_model.joblib'); print('Loaded OK:', len(pipe.named_steps['prep'].feature_names_out_), 'features')"
```

```bash
# Bash
PYTHONPATH=src python -c "from freight_inference import load_freight_model; pipe = load_freight_model('artifacts/final_freight_rate_model.joblib'); print('Loaded OK')"
```

---

## 6. Limitations

* **Extreme freight-price tail:** `~1.5%` of loads exhibit `~0.30×` or `~3.33×` rates relative to standard pricing; a Stage-1 classifier using available input features achieved `ROC-AUC = 0.5146`, confirming these events depend on unobserved operational/contractual factors not present in the dataset.
* **December fallback assumptions:** Because `december-chart-inputs.csv` omits `market_index` and `quote_signal`, predictions use constant training-derived fallbacks (`market_index = 0.98880` from `2025-10-31`, `quote_signal = 2.05575` training median), so the `$808.45–$810.95` variation reflects calendar features rather than actual December market swings.
* **Final test accuracy:** `score.py` performs structural and constraint validation only; final validation accuracy metrics are calculated by Spotter after submission.
