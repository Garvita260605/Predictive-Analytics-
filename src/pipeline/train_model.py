"""
Unit 5 - Model Training & Hyperparameter Tuning (flight delay prediction)

What this script does
1. Loads artifacts/train.csv and artifacts/test.csv (Unit 4 outputs).
2. Removes leakage columns (anything only known AFTER the flight departs).
3. Builds schedule-based features that are known in advance:
   - airport / carrier congestion (flights scheduled per day and per hour)
   - aircraft rotation (which leg of the day, turnaround buffer)
   - cyclic time features and categorical crosses (route, carrier x origin ...)
4. Encodes high-cardinality categoricals (origin, dest, route ...) with
   cross-fitted TargetEncoder instead of thousands of sparse one-hot columns.
5. Compares Logistic Regression, Random Forest and XGBoost with
   5-fold stratified cross-validation on ROC-AUC.
6. Tunes ONLY the best CV model with GridSearchCV (required grids).
7. Picks the decision threshold from out-of-fold predictions (max F1),
   never from the test set.
8. Refits on all training rows, evaluates ONCE on the test set,
   logs everything, and saves artifacts/model.pkl with pickle.
"""

import logging
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
RANDOM_STATE = 42
TARGET = "delay_status"
N_FOLDS = 5

# Rows used for cross-validation + grid search (keeps tuning time reasonable).
# Set to None to use every training row (slower, usually slightly better).
CV_SAMPLE_SIZE = 200_000

# After tuning, refit the chosen model on ALL training rows.
FINAL_FIT_ON_ALL_TRAIN = True

# Categorical columns with more unique values than this are target-encoded,
# the rest are one-hot encoded.
HIGH_CARDINALITY = 30

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

TRAIN_PATH = os.path.join(ARTIFACTS_DIR, "train.csv")
TEST_PATH = os.path.join(ARTIFACTS_DIR, "test.csv")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pkl")
COMPARISON_PATH = os.path.join(ARTIFACTS_DIR, "model_comparison.csv")

# Columns that are only known after departure/arrival -> leakage if used.
LEAKAGE_COLS = {
    "dep_time", "dep_delay", "dep_delay_new", "dep_del15", "dep_delay_group",
    "arr_time", "arr_delay", "arr_delay_new", "arr_del15", "arr_delay_group",
    "taxi_out", "taxi_in", "wheels_off", "wheels_on", "actual_elapsed_time",
    "air_time", "cancelled", "cancellation_code", "diverted",
    "carrier_delay", "weather_delay", "nas_delay", "security_delay",
    "late_aircraft_delay",
}

# Possible column names (the script uses whichever exist in your data).
DATE_CANDIDATES = ["flight_date", "fl_date", "date"]
CARRIER_CANDIDATES = ["op_unique_carrier", "op_carrier", "reporting_airline",
                      "carrier", "airline", "airline_code"]
TAIL_CANDIDATES = ["tail_num", "tail_number"]
ID_COLS = ["flight_id", "op_carrier_fl_num", "flight_number", "flight_num"]

# Required Unit 5 grids
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
    },
    "XGBoost": {
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.1, 0.3],
    },
}

# --------------------------------------------------
# LOGGING
# --------------------------------------------------
os.makedirs(LOGS_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "train_model.log"), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("train_model")


def first_present(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
log.info("Loading datasets...")
train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
test_df = pd.read_csv(TEST_PATH, low_memory=False)

train_df.columns = [c.strip().lower() for c in train_df.columns]
test_df.columns = [c.strip().lower() for c in test_df.columns]

if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError(f"'{TARGET}' must exist in both train.csv and test.csv.")

for name, df in (("train", train_df), ("test", test_df)):
    df.dropna(subset=[TARGET], inplace=True)
    df[TARGET] = df[TARGET].astype(int)

train_df = train_df[train_df[TARGET].isin([0, 1])].reset_index(drop=True)
test_df = test_df[test_df[TARGET].isin([0, 1])].reset_index(drop=True)

leaks = sorted(LEAKAGE_COLS & set(train_df.columns))
if leaks:
    log.warning("Dropping post-departure (leakage) columns: %s", leaks)
    train_df = train_df.drop(columns=leaks)
    test_df = test_df.drop(columns=[c for c in leaks if c in test_df.columns])

log.info("Train rows: %d | Test rows: %d", len(train_df), len(test_df))
log.info("Train delay rate: %.3f", train_df[TARGET].mean())


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------
def hhmm_to_minutes(series):
    v = pd.to_numeric(series, errors="coerce")
    hour = (v // 100).clip(0, 23)
    minute = (v % 100).clip(0, 59)
    return hour * 60 + minute


def add_features(df):
    """Row-level features + schedule features computed per date.

    Schedule features (congestion, aircraft rotation) use only the published
    timetable, never the target, so they are available before departure.
    They are computed on train+test together so counts reflect the full
    schedule of each day, not just the rows that happened to land in a split.
    """
    df = df.copy()
    origin = "origin" if "origin" in df.columns else None
    dest = "dest" if "dest" in df.columns else None
    carrier = first_present(df, CARRIER_CANDIDATES)
    tail = first_present(df, TAIL_CANDIDATES)
    date_col = first_present(df, DATE_CANDIDATES)

    # ---- time of day ----
    for col in ["crs_dep_time", "crs_arr_time"]:
        if col in df.columns:
            mins = hhmm_to_minutes(df[col])
            df[col + "_min"] = mins
            df[col + "_hour"] = (mins // 60)
            df[col + "_sin"] = np.sin(2 * np.pi * mins / 1440)
            df[col + "_cos"] = np.cos(2 * np.pi * mins / 1440)

    # ---- calendar ----
    if date_col is not None:
        d = pd.to_datetime(df[date_col], errors="coerce")
        df["_date_key"] = d.dt.strftime("%Y-%m-%d").fillna("NA")
        if "month" not in df.columns or df["month"].isna().all():
            df["month"] = d.dt.month
        if "day_of_month" not in df.columns:
            df["day_of_month"] = d.dt.day
        if "day_of_week" not in df.columns:
            df["day_of_week"] = d.dt.dayofweek + 1
        df["day_of_year"] = d.dt.dayofyear
    else:
        parts = [c for c in ["year", "month", "day_of_month"] if c in df.columns]
        if parts:
            df["_date_key"] = df[parts].astype(str).agg("-".join, axis=1)

    if "month" in df.columns:
        m = pd.to_numeric(df["month"], errors="coerce")
        df["month_sin"] = np.sin(2 * np.pi * m / 12)
        df["month_cos"] = np.cos(2 * np.pi * m / 12)
    if "day_of_week" in df.columns:
        dow = pd.to_numeric(df["day_of_week"], errors="coerce")
        df["is_weekend"] = dow.isin([6, 7]).astype(int)

    # ---- categorical crosses ----
    for c in [origin, dest, carrier]:
        if c:
            df[c] = df[c].fillna("UNKNOWN").astype(str)
    if origin and dest:
        df["route"] = df[origin] + "_" + df[dest]
    if carrier and origin:
        df["carrier_origin"] = df[carrier] + "_" + df[origin]
    if carrier and dest:
        df["carrier_dest"] = df[carrier] + "_" + df[dest]
    if origin and "crs_dep_time_hour" in df.columns:
        df["origin_dep_hour"] = df[origin] + "_" + df["crs_dep_time_hour"].astype(str)

    # ---- congestion (scheduled traffic) ----
    if "_date_key" in df.columns:
        def count(keys):
            keys = [k for k in keys if k is not None and k in df.columns]
            return df.groupby(keys, dropna=False)[keys[0]].transform("size")

        if origin:
            df["origin_flights_day"] = count(["_date_key", origin])
            if "crs_dep_time_hour" in df.columns:
                df["origin_flights_hour"] = count(["_date_key", origin, "crs_dep_time_hour"])
        if dest:
            df["dest_flights_day"] = count(["_date_key", dest])
            if "crs_arr_time_hour" in df.columns:
                df["dest_arrivals_hour"] = count(["_date_key", dest, "crs_arr_time_hour"])
        if carrier:
            df["carrier_flights_day"] = count(["_date_key", carrier])
        df["total_flights_day"] = count(["_date_key"])

        # ---- aircraft rotation: later legs inherit earlier delays ----
        if tail and "crs_dep_time_min" in df.columns:
            df[tail] = df[tail].fillna("UNKNOWN").astype(str)
            has_tail = df[tail] != "UNKNOWN"
            grp = df.loc[has_tail].sort_values("crs_dep_time_min").groupby(
                ["_date_key", tail], sort=False
            )
            df["leg_of_day"] = np.nan
            df.loc[has_tail, "leg_of_day"] = grp.cumcount() + 1
            df["legs_in_day"] = np.nan
            df.loc[has_tail, "legs_in_day"] = grp["crs_dep_time_min"].transform("size")
            if "crs_arr_time_min" in df.columns:
                prev_arr = grp["crs_arr_time_min"].shift(1)
                df["turnaround_min"] = np.nan
                df.loc[prev_arr.index, "turnaround_min"] = (
                    df.loc[prev_arr.index, "crs_dep_time_min"] - prev_arr
                )

    # ---- remove identifiers ----
    drop = [c for c in ID_COLS + DATE_CANDIDATES + ["_date_key"] if c in df.columns]
    if tail:
        drop.append(tail)
    df = df.drop(columns=drop)
    return df


log.info("Engineering features...")
t0 = time.time()
train_df["__split"] = "train"
test_df["__split"] = "test"
combined = pd.concat([train_df, test_df], ignore_index=True)
combined = add_features(combined)

train_df = combined[combined["__split"] == "train"].drop(columns="__split").reset_index(drop=True)
test_df = combined[combined["__split"] == "test"].drop(columns="__split").reset_index(drop=True)
del combined
log.info("Feature engineering done in %.1fs", time.time() - t0)

feature_cols = [c for c in train_df.columns if c != TARGET]
X_all = train_df[feature_cols].copy()
y_all = train_df[TARGET]
X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET]

categorical_cols = [c for c in feature_cols
                    if X_all[c].dtype == "object" or str(X_all[c].dtype) in ("category", "string", "str")]
numeric_cols = [c for c in feature_cols if c not in categorical_cols]

for c in categorical_cols:
    X_all[c] = X_all[c].fillna("UNKNOWN").astype(str)
    X_test[c] = X_test[c].fillna("UNKNOWN").astype(str)

high_card = [c for c in categorical_cols if X_all[c].nunique() > HIGH_CARDINALITY]
low_card = [c for c in categorical_cols if c not in high_card]

log.info("Numeric features (%d): %s", len(numeric_cols), numeric_cols)
log.info("One-hot features (%d): %s", len(low_card), low_card)
log.info("Target-encoded features (%d): %s", len(high_card), high_card)

# Sample for CV / tuning (stratified). Test set is never sampled or touched.
if CV_SAMPLE_SIZE and len(X_all) > CV_SAMPLE_SIZE:
    X_cv, _, y_cv, _ = train_test_split(
        X_all, y_all, train_size=CV_SAMPLE_SIZE,
        stratify=y_all, random_state=RANDOM_STATE,
    )
else:
    X_cv, y_cv = X_all, y_all
log.info("Rows used for CV/tuning: %d", len(X_cv))

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------
preprocessor = ColumnTransformer(
    [
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_cols),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                              sparse_output=False), low_card),
        # Cross-fitted target encoding: each row is encoded with statistics
        # from other folds, so the training target does not leak into it.
        ("te", TargetEncoder(target_type="binary", cv=5, shuffle=True,
                             random_state=RANDOM_STATE), high_card),
    ],
    remainder="drop",
)

# --------------------------------------------------
# CANDIDATE MODELS
# --------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=5,
        max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE,
    ),
}

try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.1,
        min_child_weight=5, subsample=0.85, colsample_bytree=0.8,
        reg_lambda=2.0, tree_method="hist", eval_metric="auc",
        n_jobs=-1, random_state=RANDOM_STATE,
    )
except ImportError:
    log.error("XGBoost is not installed (pip install xgboost). "
              "Unit 5 requires it; continuing with the other two models.")

pipelines = {
    name: Pipeline([("prep", clone(preprocessor)), ("model", est)])
    for name, est in models.items()
}

# --------------------------------------------------
# 5-FOLD CROSS-VALIDATION (ROC-AUC)
# --------------------------------------------------
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
cv_results = []

for name, pipe in pipelines.items():
    log.info("Cross-validating %s ...", name)
    t0 = time.time()
    scores = cross_val_score(pipe, X_cv, y_cv, cv=cv, scoring="roc_auc", n_jobs=1)
    cv_results.append({
        "model": name,
        "cv_auc_mean": scores.mean(),
        "cv_auc_std": scores.std(),
        "fold_scores": np.round(scores, 4).tolist(),
    })
    log.info("%s | CV ROC-AUC = %.4f +/- %.4f | folds=%s | %.0fs",
             name, scores.mean(), scores.std(), np.round(scores, 4).tolist(),
             time.time() - t0)

cv_table = pd.DataFrame(cv_results).sort_values("cv_auc_mean", ascending=False)
log.info("CV comparison:\n%s", cv_table.to_string(index=False))

best_name = cv_table.iloc[0]["model"]
log.info("Best CV model: %s -> tuning only this model.", best_name)

# --------------------------------------------------
# HYPERPARAMETER TUNING (best model only)
# --------------------------------------------------
grid = GridSearchCV(
    pipelines[best_name],
    param_grid=PARAM_GRIDS[best_name],
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    refit=True,
    verbose=1,
)
t0 = time.time()
grid.fit(X_cv, y_cv)
log.info("GridSearch done in %.0fs", time.time() - t0)

grid_table = pd.DataFrame(grid.cv_results_)[
    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
log.info("Grid results:\n%s", grid_table.to_string(index=False))
log.info("Best params: %s | tuned CV ROC-AUC = %.4f", grid.best_params_, grid.best_score_)

tuned_pipe = grid.best_estimator_

# --------------------------------------------------
# DECISION THRESHOLD (from out-of-fold predictions, not the test set)
# --------------------------------------------------
log.info("Choosing decision threshold from out-of-fold predictions...")
oof_proba = cross_val_predict(
    clone(tuned_pipe), X_cv, y_cv, cv=cv, method="predict_proba", n_jobs=1
)[:, 1]
prec, rec, thr = precision_recall_curve(y_cv, oof_proba)
f1s = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
best_idx = int(np.nanargmax(f1s[:-1]))
best_threshold = float(thr[best_idx])
log.info("OOF threshold=%.3f | precision=%.4f recall=%.4f F1=%.4f",
         best_threshold, prec[best_idx], rec[best_idx], f1s[best_idx])

# --------------------------------------------------
# FINAL FIT
# --------------------------------------------------
final_model = clone(tuned_pipe)
if FINAL_FIT_ON_ALL_TRAIN and len(X_all) > len(X_cv):
    log.info("Refitting tuned model on all %d training rows...", len(X_all))
    final_model.fit(X_all, y_all)
else:
    final_model = tuned_pipe

# --------------------------------------------------
# FINAL TEST EVALUATION (first and only time the test set is used)
# --------------------------------------------------
test_proba = final_model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= best_threshold).astype(int)
test_auc = roc_auc_score(y_test, test_proba)

log.info("========== FINAL TEST RESULTS (%s) ==========", best_name)
log.info("ROC-AUC:   %.4f", test_auc)
log.info("Accuracy:  %.4f", accuracy_score(y_test, test_pred))
log.info("Precision: %.4f", precision_score(y_test, test_pred, zero_division=0))
log.info("Recall:    %.4f", recall_score(y_test, test_pred, zero_division=0))
log.info("F1-score:  %.4f", f1_score(y_test, test_pred, zero_division=0))
log.info("Threshold: %.3f", best_threshold)
log.info("Classification report:\n%s", classification_report(
    y_test, test_pred, target_names=["No Delay", "Delay"], zero_division=0))
log.info("Confusion matrix [[TN FP] [FN TP]]:\n%s", confusion_matrix(y_test, test_pred))

gap = grid.best_score_ - test_auc
log.info("CV AUC (tuned) = %.4f | Test AUC = %.4f | gap = %.4f", grid.best_score_, test_auc, gap)
if gap > 0.02:
    log.warning("Test AUC is noticeably below CV AUC -> possible overfitting "
                "during tuning or a train/test distribution shift.")
else:
    log.info("CV and test AUC are close -> the CV estimate generalises.")

# --------------------------------------------------
# SAVE COMPARISON + MODEL
# --------------------------------------------------
cv_table["tuned_cv_auc"] = np.where(cv_table["model"] == best_name, grid.best_score_, np.nan)
cv_table["test_auc"] = np.where(cv_table["model"] == best_name, test_auc, np.nan)
cv_table.to_csv(COMPARISON_PATH, index=False)
log.info("Saved comparison table to %s", COMPARISON_PATH)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(
        {
            "model": final_model,
            "threshold": best_threshold,
            "target": TARGET,
            "selected_model": best_name,
            "best_params": grid.best_params_,
            "feature_columns": feature_cols,
            "cv_auc": float(grid.best_score_),
            "test_auc": float(test_auc),
        },
        f,
    )
log.info("Saved model to %s", MODEL_PATH)
log.info("Training and evaluation completed.")
