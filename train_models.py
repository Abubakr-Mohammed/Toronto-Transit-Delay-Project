"""
train_models.py — Weekend 2, Day 2: modelling

Goal: how well can we predict TTC subway delays, and do weather
or events actually help?

Two tasks:
  Task A (regression)     — predict Min Delay (how many minutes)
  Task B (classification) — predict whether Min Delay > 5 minutes

Method, and why:
  * Time-based split: train on Jan 2024 – Aug 2026, test on
    Sep – Oct 2026. Never shuffle time-series data — a random
    split lets the model peek at the future (leakage).
  * Baselines first: a model that always guesses the average
    (Task A) or always guesses "not over 5" (Task B). Every real
    model has to beat these to be worth anything.
  * Model ladder: Linear/Logistic Regression -> Random Forest
    -> XGBoost, simple to powerful.
  * Ablation: run each model on base features, then +weather,
    then +weather+events. The change in score is exactly what
    each feature group contributes — no guessing.

Deliberately excluded features:
  * Min Gap — only known after the incident ends (leakage).
  * Code (delay cause) — borderline: arguably known when the
    incident is logged. Excluded for now; a good later experiment.
  * Station — 1,400+ spellings, too high-cardinality for a first
    pass. Also a good later experiment (e.g. top-20 stations).

Reads:  data/processed/ttc_delays_weather_events.csv
Writes: reports/model_results.csv
        reports/feature_importances.csv
"""

import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# XGBoost is optional: if it is not installed, the script still runs
# and tells you what to install.
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:
    # ImportError if not installed; XGBoostError on macOS when the
    # OpenMP runtime (libomp) is missing — fix: brew install libomp
    HAS_XGB = False
    print("XGBoost unavailable — skipping it. "
          "Install with: pip install xgboost (macOS also needs: brew install libomp)")

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# 1. Load the joined data from Weekend 2 Day 1
# ----------------------------------------------------------------------
df = pd.read_csv(
    "data/processed/ttc_delays_weather_events.csv", parse_dates=["datetime"]
)
df = df.sort_values("datetime").reset_index(drop=True)
print(f"Loaded {len(df):,} rows, {df['datetime'].min()} to {df['datetime'].max()}")

# ----------------------------------------------------------------------
# 2. Build features
# ----------------------------------------------------------------------
# Time features: delays have daily and weekly rhythms (rush hour etc.)
df["hour"] = df["datetime"].dt.hour
df["dayofweek"] = df["datetime"].dt.dayofweek  # Monday = 0
df["month"] = df["datetime"].dt.month
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
df["is_rush_hour"] = df["hour"].isin([7, 8, 16, 17]).astype(int)

# Line and Bound are categories -> one-hot encode them.
# Bound is missing in ~27k rows; "Unknown" is itself information.
df["Bound"] = df["Bound"].fillna("Unknown")
df = pd.get_dummies(df, columns=["Line", "Bound"], dtype=int)

line_cols = [c for c in df.columns if c.startswith("Line_")]
bound_cols = [c for c in df.columns if c.startswith("Bound_")]

# Boolean flags from the weather/events joins -> 0/1 integers
bool_cols = [
    "is_snowing", "is_raining",
    "is_event_day", "is_event_hour",
    "event_sports", "event_concert", "event_festival",
    "event_near_union", "event_line1", "event_line2",
]
for c in bool_cols:
    df[c] = df[c].astype(int)

# The three feature sets for the ablation
BASE = ["hour", "dayofweek", "month", "is_weekend", "is_rush_hour"] + line_cols + bound_cols
WEATHER = ["temp_c", "humidity_pct", "precip_mm", "snowfall_cm",
           "wind_kmh", "is_snowing", "is_raining"]
EVENTS = ["is_event_day", "is_event_hour", "event_sports", "event_concert",
          "event_festival", "event_near_union", "event_line1", "event_line2"]

FEATURE_SETS = {
    "base": BASE,
    "base+weather": BASE + WEATHER,
    "base+weather+events": BASE + WEATHER + EVENTS,
}

# ----------------------------------------------------------------------
# 3. Targets and the time-based split
# ----------------------------------------------------------------------
y_reg = df["Min Delay"]                      # Task A: minutes
y_clf = (df["Min Delay"] > 5).astype(int)    # Task B: over 5 minutes?

# Test = the last two months (Sep–Oct 2026), train = everything before.
test_mask = df["datetime"] >= "2026-09-01"
train_idx, test_idx = df.index[~test_mask], df.index[test_mask]
print(f"Train: {len(train_idx):,} rows | Test: {len(test_idx):,} rows "
      f"(Sep–Oct 2026)")
print(f"Test set: mean delay {y_reg[test_idx].mean():.2f} min, "
      f"{y_clf[test_idx].mean():.1%} over 5 minutes")

results = []

# ----------------------------------------------------------------------
# 4. Task A — predict delay minutes (regression)
# ----------------------------------------------------------------------
print("\n=== Task A: predict Min Delay (minutes) ===")

# Baseline: always guess the training average.
dummy = DummyRegressor(strategy="mean").fit(
    df.loc[train_idx, BASE], y_reg[train_idx]
)
pred = dummy.predict(df.loc[test_idx, BASE])
results.append({
    "task": "A_regression", "features": "—", "model": "Baseline (mean)",
    "rmse": np.sqrt(mean_squared_error(y_reg[test_idx], pred)),
    "mae": mean_absolute_error(y_reg[test_idx], pred),
    "r2": r2_score(y_reg[test_idx], pred),
})
print(f"{'—':22s} {'Baseline (mean)':18s} "
      f"RMSE {results[-1]['rmse']:.3f}  MAE {results[-1]['mae']:.3f}  "
      f"R² {results[-1]['r2']:.3f}")

regressors = {
    # Linear regression needs scaled inputs; the pipeline handles it.
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
    ),
}
if HAS_XGB:
    regressors["XGBoost"] = XGBRegressor(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        n_jobs=-1, random_state=RANDOM_STATE,
    )

best_reg_model, best_reg_features = None, None
for set_name, cols in FEATURE_SETS.items():
    for model_name, model in regressors.items():
        model.fit(df.loc[train_idx, cols], y_reg[train_idx])
        pred = model.predict(df.loc[test_idx, cols])
        row = {
            "task": "A_regression", "features": set_name, "model": model_name,
            "rmse": np.sqrt(mean_squared_error(y_reg[test_idx], pred)),
            "mae": mean_absolute_error(y_reg[test_idx], pred),
            "r2": r2_score(y_reg[test_idx], pred),
        }
        results.append(row)
        print(f"{set_name:22s} {model_name:18s} "
              f"RMSE {row['rmse']:.3f}  MAE {row['mae']:.3f}  R² {row['r2']:.3f}")
        if set_name == "base+weather+events" and model_name in ("XGBoost", "Random Forest"):
            best_reg_model, best_reg_features = model, cols

# ----------------------------------------------------------------------
# 5. Task B — predict delay over 5 minutes (classification)
# ----------------------------------------------------------------------
print("\n=== Task B: predict Min Delay > 5 minutes ===")

# Baseline: always guess the majority class ("not over 5").
# Note how high its accuracy looks — that is exactly why we also
# report AUC, precision, and recall.
dummy = DummyClassifier(strategy="most_frequent").fit(
    df.loc[train_idx, BASE], y_clf[train_idx]
)
pred = dummy.predict(df.loc[test_idx, BASE])
results.append({
    "task": "B_classification", "features": "—",
    "model": "Baseline (majority)",
    "accuracy": accuracy_score(y_clf[test_idx], pred),
    "roc_auc": 0.5,  # a constant guess has no ranking power
    "precision": 0.0, "recall": 0.0,
})
print(f"{'—':22s} {'Baseline (majority)':20s} "
      f"acc {results[-1]['accuracy']:.3f}  AUC 0.500  prec 0.000  recall 0.000")

classifiers = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
    ),
}
if HAS_XGB:
    classifiers["XGBoost"] = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        n_jobs=-1, random_state=RANDOM_STATE, eval_metric="logloss",
    )

for set_name, cols in FEATURE_SETS.items():
    for model_name, model in classifiers.items():
        model.fit(df.loc[train_idx, cols], y_clf[train_idx])
        pred = model.predict(df.loc[test_idx, cols])
        proba = model.predict_proba(df.loc[test_idx, cols])[:, 1]
        row = {
            "task": "B_classification", "features": set_name, "model": model_name,
            "accuracy": accuracy_score(y_clf[test_idx], pred),
            "roc_auc": roc_auc_score(y_clf[test_idx], proba),
            "precision": precision_score(y_clf[test_idx], pred, zero_division=0),
            "recall": recall_score(y_clf[test_idx], pred, zero_division=0),
        }
        results.append(row)
        print(f"{set_name:22s} {model_name:20s} "
              f"acc {row['accuracy']:.3f}  AUC {row['roc_auc']:.3f}  "
              f"prec {row['precision']:.3f}  recall {row['recall']:.3f}")

# ----------------------------------------------------------------------
# 6. Save results + what the best regression model relies on
# ----------------------------------------------------------------------
os.makedirs("reports", exist_ok=True)
results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_results.csv", index=False)
print("\nSaved reports/model_results.csv")

if best_reg_model is not None and hasattr(best_reg_model, "feature_importances_"):
    importances = (
        pd.DataFrame({
            "feature": best_reg_features,
            "importance": best_reg_model.feature_importances_,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importances.to_csv("reports/feature_importances.csv", index=False)
    print("Saved reports/feature_importances.csv")
    print("\nTop 10 features (full model, Task A):")
    print(importances.head(10).to_string(index=False))

print("\nDone. Send back the console output or a ZIP of reports/ for verification.")
