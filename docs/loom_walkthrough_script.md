# 2–3 Minute Loom Walkthrough Script

**Target length:** ~2:30 (camera on, screen share showing `notebooks/main.ipynb`, `src/`, and `scorer_results/candidate_december.png`).

---

### 1. Intro & Problem Framing (~0:20)
- "Hi, I'm Harshit. Here is my solution for the Spotter Freight Rate Prediction challenge."
- "The goal is to predict `posted_rate` (total USD) for 12,000 loads in `validation.csv` (Nov–Dec 2025) and the 31-day fixed December lane in `december-chart-inputs.csv`."

### 2. Key EDA Findings & Data-Quality Issues (~0:40)
- "In `notebooks/main.ipynb`, `distance` has a `0.91` Pearson correlation with `posted_rate`, while `rate_per_mile = posted_rate / distance` reveals the true unit-pricing drivers: `equipment` (`Reefer > Flatbed > Dry Van`), `distance` taper, `weight`, and `market_index` (driven by seasonal dates)."
- "I found three key data-quality issues and fixed them without leakage inside `UnifiedFreightPreprocessor`:"
  1. "Negative and missing `weight` (`292` negative, `300` null in train): converted negatives to `NaN`, added a missingness flag, and imputed using fold-local training medians."
  2. "Missing `market_index` (`374` null in train): imputed using fold-local same-day medians since `market_index` tracks daily market conditions."
  3. "8 unseen cities in `validation.csv` + ~1.3% extreme `rate_per_mile` target spikes (`< $1.00/mi` or `> $5.00/mi`): handled unseen cities via `KMeans(12)` spatial zones and smoothed target encoding, and filtered extreme noise only on training folds."

### 3. Model Selection & Validation Approach (~0:45)
- "For validation, I used **4-fold expanding chronological date-based CV** (`src/splitting.py`) splitting strictly on unique calendar dates so future dates never leak into training."
- "I benchmarked LightGBM, Neural Network (MLP), PyTorch LSTM, and Bagging LightGBM. Because shipments are independent tabular loads rather than a continuous time series, **Huber-loss LightGBM predicting `rate_per_mile`** (`pred_rpm * distance`) performed best — achieving **`$108.26` USD MAE** on Fold 4 (`Sep–Oct 2025`) and **`$139.07`** mean MAE across all 4 folds."

### 4. Code Walkthrough & Final Verification (~0:45)
- Show `src/` and `run_pipeline.py`:
  - `src/data_preprocessing.py`: loads data, filters training outliers, enriches December inputs with city coordinates.
  - `src/splitting.py`: 4-fold expanding date splits.
  - `src/model_training.py`: `UnifiedFreightPreprocessor` + Huber `LGBMRegressor` inside a leak-free `Pipeline`.
  - `src/prediction.py`: reconstructs USD rates, clips to `>= $50`, writes `validation_predictions.csv` (`mean = $2,362.74`) and `december_chart_predictions.csv`, and runs `score.py` (`exit code 0`, generating `scorer_results/candidate_december.png`).
- "Thanks for watching!"
