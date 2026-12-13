# Freight Rate Prediction — Spotter ML Engineer Assessment

Clean, modular machine learning pipeline for predicting trucking freight load rates (`posted_rate` in USD) across US lanes, built with leak-free chronological expanding date-based CV, `KMeans(12)` spatial zones, `rate_per_mile` target modeling, and Huber-loss LightGBM.

---

## 1. Repository Structure

```text
freight-rate-prediction/
├── README.md
├── requirements.txt
├── run_pipeline.py                   # End-to-end CLI runner (CV -> train -> predict -> score.py)
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py         # Data loading, extreme outlier filtering, December lookup
│   ├── splitting.py                  # 4-fold expanding chronological date-based splitter
│   ├── model_training.py             # UnifiedFreightPreprocessor + Huber LightGBM pipeline
│   └── prediction.py                 # Rate reconstruction, clipping, CSV export & score.py
├── notebooks/
│   └── main.ipynb                    # EDA, correlation analysis, MLP/LSTM/LightGBM benchmarks & CV
├── predictions/
│   ├── validation_predictions.csv    # 12,000 final predictions (load_id,predicted_rate)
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

*(Raw assessment CSVs and `score.py` are excluded from version control per `.gitignore`.)*

---

## 2. Dataset & Data Quality Findings

* **Development data (`48,000` rows, `2025-01-01` → `2025-10-31`):** `14` columns including `pickup`/`delivery`, coordinates, `distance`, `equipment`, `weight`, `date`, `market_index`, `quote_signal`, and target `posted_rate`.
* **Validation data (`12,000` rows, `2025-11-01` → `2025-12-31`):** `13` input columns (no `posted_rate`), includes `8` unseen cities (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`).
* **Data quality fixes:**
  * `weight`: `292` negative values in train (`145` in val) and `300` nulls (`165` in val) → converted negatives to `NaN`, added `weight_missing` flag, and imputed with fold-local training median.
  * `market_index`: `374` nulls in train (`249` in val) → imputed with fold-local same-day median (fallback to training median) + `market_index_missing` flag.
  * Extreme `rate_per_mile` noise (`< $1.00/mi` or `> $5.00/mi`) → filtered only on training folds while keeping validation folds completely unfiltered.

---

## 3. Validation Strategy & Results

* **Splitting (`src/splitting.py`):** 4-fold expanding chronological CV on unique calendar dates (`make_date_splits()`), ensuring zero date leakage.
* **Model (`src/model_training.py`):** `UnifiedFreightPreprocessor` (`KMeans(12)` spatial clusters, `log_distance`, `inv_distance`, `sin`/`cos` `day_of_year`, smoothed target encoding on `pickup`/`delivery`/`lane`, `equipment` one-hot) + `LGBMRegressor(objective='huber', n_estimators=600, learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.8)` predicting `rate_per_mile`.
* **4-Fold Expanding Date CV (unfiltered validation folds):**
  * Fold 1: **`$195.17`** | Fold 2: **`$128.45`** | Fold 3: **`$124.39`** | Fold 4 (`Sep–Oct 2025`): **`$108.26`**
  * **4-Fold Date CV Mean USD MAE:** **`$139.07`**
* **Model Comparison (Sep–Oct holdout, `9,523` rows):** Huber LightGBM `rate_per_mile` (`$113.90` MAE, `4.77%` MAPE) outperformed MLP (`$148.09` MAE), baseline LightGBM (`$160.29` MAE), and PyTorch LSTM (`$180.42` MAE).

---

## 4. Run Instructions

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

`run_pipeline.py` runs 4-fold CV, fits the final pipeline, exports `predictions/validation_predictions.csv` (`12,000` rows, mean `$2,362.74`) and `predictions/december_chart_predictions.csv` (`31` rows, `$807.90–$808.98`, mean `$808.38`), and runs `score.py` (`exit code 0`, creating `scorer_results/candidate_december.png`).
