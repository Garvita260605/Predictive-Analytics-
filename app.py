import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"
TRAIN_PATH = BASE_DIR / "artifacts" / "train.csv"

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️")

@st.cache_resource
def load_package():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_schedule():
    df = pd.read_csv(TRAIN_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def hhmm_to_minutes(series):
    values = pd.to_numeric(series, errors="coerce")
    valid = values.notna()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[valid] = (
        (values.loc[valid] // 100) * 60 + values.loc[valid] % 100
    )
    return result.where(
        result.isna()
        | ((result % 60) < 60)
    )

def make_features(schedule, flight):
    # Combine the available historical schedule with the requested flight.
    combined = schedule.drop(
        columns=["delay_status"], errors="ignore"
    ).copy()

    combined["__is_new"] = 0
    new_row = pd.DataFrame([flight])
    new_row["__is_new"] = 1

    combined = pd.concat([combined, new_row], ignore_index=True)
    combined["_date_key"] = (
        combined["year"].astype(str)
        + "-"
        + combined["month"].astype(str).str.zfill(2)
        + "-"
        + combined["day_of_month"].astype(str).str.zfill(2)
    )

    for col in ["crs_dep_time", "crs_arr_time"]:
        mins = hhmm_to_minutes(combined[col])
        combined[col + "_min"] = mins
        combined[col + "_hour"] = mins // 60
        combined[col + "_sin"] = np.sin(2 * np.pi * mins / 1440)
        combined[col + "_cos"] = np.cos(2 * np.pi * mins / 1440)

    month = pd.to_numeric(combined["month"], errors="coerce")
    dow = pd.to_numeric(combined["day_of_week"], errors="coerce")
    combined["month_sin"] = np.sin(2 * np.pi * month / 12)
    combined["month_cos"] = np.cos(2 * np.pi * month / 12)
    combined["is_weekend"] = dow.isin([6, 7]).astype(int)

    carrier = combined["op_unique_carrier"].fillna("UNKNOWN").astype(str)
    origin = combined["origin"].fillna("UNKNOWN").astype(str)
    dest = combined["dest"].fillna("UNKNOWN").astype(str)

    combined["op_unique_carrier"] = carrier
    combined["origin"] = origin
    combined["dest"] = dest
    combined["route"] = origin + "_" + dest
    combined["carrier_origin"] = carrier + "_" + origin
    combined["carrier_dest"] = carrier + "_" + dest
    combined["origin_dep_hour"] = (
        origin + "_" + combined["crs_dep_time_hour"].astype(str)
    )

    keys = ["_date_key", "origin"]
    combined["origin_flights_day"] = (
        combined.groupby(keys)["origin"].transform("size")
    )
    combined["origin_flights_hour"] = (
        combined.groupby(["_date_key", "origin", "crs_dep_time_hour"])
        ["origin"].transform("size")
    )
    combined["dest_flights_day"] = (
        combined.groupby(["_date_key", "dest"])["dest"].transform("size")
    )
    combined["dest_arrivals_hour"] = (
        combined.groupby(["_date_key", "dest", "crs_arr_time_hour"])
        ["dest"].transform("size")
    )
    combined["carrier_flights_day"] = (
        combined.groupby(["_date_key", "op_unique_carrier"])
        ["op_unique_carrier"].transform("size")
    )
    combined["total_flights_day"] = (
        combined.groupby("_date_key")["year"].transform("size")
    )

    row = combined.loc[combined["__is_new"] == 1].iloc[0]
    return row

st.title("✈️ Flight Delay Prediction")
st.write("Estimate the likelihood of a flight delay using the trained XGBoost model.")

if not MODEL_PATH.exists() or not TRAIN_PATH.exists():
    st.error("Required model or training data file is missing.")
    st.stop()

try:
    package = load_package()
    model = package["model"]
    threshold = float(package["threshold"])
    feature_columns = package["feature_columns"]
    schedule = load_schedule()
except Exception as exc:
    st.error(f"Could not load model or schedule: {exc}")
    st.stop()

st.success("Trained model loaded successfully.")
st.caption(f"Model: {package.get('selected_model', 'Saved model')} | Threshold: {threshold:.3f}")

st.subheader("Enter flight details")

with st.form("flight_form"):
    c1, c2 = st.columns(2)

    with c1:
        year = st.selectbox("Year", sorted(schedule["year"].dropna().unique().tolist()))
        month = st.selectbox("Month", list(range(1, 13)))
        day = st.selectbox("Day of month", list(range(1, 32)))
        day_of_week = st.selectbox(
            "Day of week (1=Monday, 7=Sunday)", list(range(1, 8))
        )
        carrier = st.selectbox(
            "Airline",
            sorted(schedule["op_unique_carrier"].dropna().astype(str).unique())
        )

    with c2:
        origin = st.selectbox(
            "Origin airport",
            sorted(schedule["origin"].dropna().astype(str).unique())
        )
        dest = st.selectbox(
            "Destination airport",
            sorted(schedule["dest"].dropna().astype(str).unique())
        )
        dep_time = st.number_input(
            "Scheduled departure time (HHMM)", 0, 2359, 900, step=5
        )
        arr_time = st.number_input(
            "Scheduled arrival time (HHMM)", 0, 2359, 1100, step=5
        )
        elapsed = st.number_input(
            "Scheduled elapsed time (minutes)", 1.0, 1500.0, 120.0
        )
        distance = st.number_input(
            "Distance (miles)", 1.0, 10000.0, 500.0
        )

    submitted = st.form_submit_button("Predict flight delay")

if submitted:
    try:
        date = pd.Timestamp(int(year), int(month), int(day))
        actual_weekday = date.dayofweek + 1

        if actual_weekday != int(day_of_week):
            st.warning(
                f"The selected date falls on weekday {actual_weekday}. "
                "Please select the matching day of week."
            )
            st.stop()

        flight = {
            "year": int(year),
            "month": int(month),
            "day_of_month": int(day),
            "day_of_week": int(day_of_week),
            "op_unique_carrier": str(carrier),
            "origin": str(origin),
            "dest": str(dest),
            "crs_dep_time": int(dep_time),
            "crs_arr_time": int(arr_time),
            "crs_elapsed_time": float(elapsed),
            "distance": float(distance),
        }

        row = make_features(schedule, flight)
        X = pd.DataFrame(
            [{col: row[col] if col in row.index else np.nan
              for col in feature_columns}],
            columns=feature_columns,
        )

        probability = float(model.predict_proba(X)[0, 1])
        prediction = int(probability >= threshold)

        st.subheader("Prediction result")
        st.metric("Estimated delay probability", f"{probability:.1%}")

        if prediction:
            st.error("Predicted result: Delay")
        else:
            st.success("Predicted result: No Delay")

        st.caption(
            "Demonstration only. Schedule counts are approximated from the "
            "available training data, so this result is not a validated "
            "operational forecast."
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info(
            "Please check the entered date, time, and flight details. "
            "If the error persists, send the complete error message."
        )
