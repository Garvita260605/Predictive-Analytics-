import html
import pickle
from datetime import date, time, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
EDA_DIR = ARTIFACTS_DIR / "eda"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
TRAIN_PATH = ARTIFACTS_DIR / "train.csv"

TARGET = "delay_status"
REQUIRED = [
    "year", "month", "day_of_month", "day_of_week",
    "op_unique_carrier", "origin", "dest", "crs_dep_time",
    "crs_arr_time", "crs_elapsed_time", "distance",
]

AIRLINE_NAMES = {
    "9E": "Endeavor Air", "AA": "American Airlines", "AS": "Alaska Airlines",
    "B6": "JetBlue", "C5": "CommuteAir", "DL": "Delta Air Lines",
    "EV": "ExpressJet", "F9": "Frontier Airlines", "G4": "Allegiant Air",
    "G7": "GoJet Airlines", "HA": "Hawaiian Airlines", "MQ": "Envoy Air",
    "NK": "Spirit Airlines", "OH": "PSA Airlines", "OO": "SkyWest Airlines",
    "QX": "Horizon Air", "UA": "United Airlines", "WN": "Southwest Airlines",
    "YV": "Mesa Airlines", "YX": "Republic Airways", "ZW": "Air Wisconsin",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

COLORS = {"Low": "#16845b", "Moderate": "#d98a00", "High": "#c93f50"}
SOFT = {"Low": "#e9f9f1", "Moderate": "#fff4dd", "High": "#fff0f2"}

st.set_page_config(
    page_title="FlightIQ | Delay Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM DESIGN
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #f3f6fb; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #10213f; border-right: 1px solid #263c60; }
    [data-testid="stSidebar"] * { color: #edf4ff; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #a7bbd9; }

    .brand { font-size: 27px; font-weight: 800; color: #fff; letter-spacing: -1px; }
    .brand span { color: #65b7ff; }
    .sidebar-caption { color: #a9bddb; font-size: 10px; font-weight: 700; letter-spacing: 2px; margin-top: 3px; }

    .hero { position: relative; overflow: hidden;
            background: linear-gradient(120deg, #11284d 0%, #1756a4 58%, #2488ec 100%);
            border-radius: 24px; padding: 32px; color: white; margin-bottom: 25px;
            box-shadow: 0 14px 35px rgba(23, 83, 158, .18); }
    .hero-eyebrow { color: #bcdcff; font-size: 11px; font-weight: 800; letter-spacing: 2px; margin-bottom: 12px; }
    .hero h1 { color: white; font-size: clamp(28px, 4vw, 42px); line-height: 1.15; font-weight: 800;
               margin: 0 0 12px 0; letter-spacing: -1.4px; padding: 0; }
    .hero p { color: #e0edff; font-size: 14px; line-height: 1.8; margin: 0; max-width: 650px; }

    .section-title { color: #172b4d; font-size: 23px; font-weight: 800; letter-spacing: -.5px; margin: 8px 0 5px; }
    .section-subtitle { color: #7888a1; font-size: 13px; margin-bottom: 20px; }

    .panel { background: white; border: 1px solid #e4eaf4; border-radius: 18px; padding: 22px;
             box-shadow: 0 5px 22px rgba(21, 48, 86, .035); margin-bottom: 18px; }
    .panel-title { color: #1b3155; font-size: 15px; font-weight: 800; margin-bottom: 5px; }
    .panel-description { color: #8190a8; font-size: 12px; margin-bottom: 4px; }
    .step-no { display: inline-block; background: #e8f1ff; color: #1d64c8; border-radius: 8px;
               padding: 2px 8px; margin-right: 8px; font-size: 12px; }

    .stat-card { background: white; border: 1px solid #e5ebf5; border-radius: 16px; padding: 19px;
                 min-height: 120px; box-shadow: 0 4px 18px rgba(20, 45, 85, .035); }
    .stat-label { color: #7788a1; font-size: 10px; font-weight: 800; letter-spacing: 1px; }
    .stat-value { color: #162c50; font-size: 27px; font-weight: 800; margin: 9px 0 4px; overflow-wrap: anywhere; }
    .stat-note { color: #8b99ad; font-size: 11px; }

    .route-info { background: linear-gradient(135deg, #eef5ff, #f7fbff); border: 1px solid #d9e7fb;
                  border-radius: 14px; padding: 14px 16px; margin: 6px 0 4px; display: flex;
                  gap: 26px; flex-wrap: wrap; }
    .route-info.unknown { background: #fff8e8; border-color: #f6e2b3; }
    .ri-label { color: #7b8ba4; font-size: 10px; font-weight: 800; letter-spacing: 1px; }
    .ri-value { color: #15325b; font-size: 18px; font-weight: 800; }

    .arrival-box { background: #f6f9fe; border: 1px dashed #c5d8f3; border-radius: 10px;
                   padding: 9px 12px; margin-top: 2px; }
    .arrival-time { color: #15325b; font-size: 22px; font-weight: 800; }
    .arrival-note { color: #7b8ba4; font-size: 11px; }

    .route-card { background: linear-gradient(135deg, #ffffff, #f5f9ff); border: 1px solid #e1eaf7;
                  border-radius: 16px; padding: 20px; margin: 8px 0 18px; }
    .route-airport { color: #15325b; font-size: 30px; font-weight: 800; }
    .route-label { color: #7b8ba4; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
    .route-arrow { color: #287fe0; font-size: 28px; text-align: center; }

    .result-card { background: white; border: 1px solid #e4eaf4; border-radius: 20px; padding: 24px;
                   height: 100%; box-shadow: 0 6px 24px rgba(20, 45, 85, .04); }
    .result-label { color: #71839e; font-size: 11px; font-weight: 800; letter-spacing: 1px; }
    .result-status { font-size: 27px; font-weight: 800; margin: 17px 0 12px; line-height: 1.3; }
    .result-detail { color: #7586a0; font-size: 13px; line-height: 2; }
    .risk-badge { display: inline-block; border-radius: 8px; padding: 8px 12px; font-size: 11px; font-weight: 800; }

    .gauge-wrap { display: flex; justify-content: center; align-items: center; padding: 22px 0 15px; }
    .gauge { width: 190px; height: 190px; border-radius: 50%; display: flex; align-items: center;
             justify-content: center; position: relative; }
    .gauge-inner { width: 154px; height: 154px; background: white; border-radius: 50%; display: flex;
                   flex-direction: column; align-items: center; justify-content: center; }
    .gauge-number { color: #172d50; font-size: 36px; font-weight: 800; letter-spacing: -1px; }
    .gauge-caption { color: #7d8ca3; font-size: 10px; font-weight: 700; letter-spacing: 1px; }

    .scale { position: relative; height: 10px; border-radius: 999px; margin: 6px 0 4px;
             background: linear-gradient(90deg, #e9f9f1, #fff4dd 50%, #fff0f2); }
    .scale-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
    .scale-mark { position: absolute; top: -5px; bottom: -5px; width: 2px; background: #172b4d; }
    .scale-labels { display: flex; justify-content: space-between; color: #8191a8; font-size: 11px; }

    .tip { background: #e9f9f1; color: #0f6a48; border-radius: 12px; padding: 12px 14px; font-size: 14px; margin: 6px 0 10px; }
    .tip.neutral { background: #eef4ff; color: #1b4b8f; }

    .factor { display: grid; grid-template-columns: 1fr 160px 64px; gap: 14px; align-items: center;
              padding: 10px 0; border-bottom: 1px solid #edf1f7; font-size: 14px; color: #1b3155; }
    .factor:last-child { border-bottom: 0; }
    .factor small { color: #8191a8; display: block; font-size: 12px; }
    .bar { position: relative; height: 8px; background: #eef1f7; border-radius: 999px; }
    .bar i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
    .bar b { position: absolute; top: -4px; bottom: -4px; width: 2px; background: #172b4d; opacity: .6; }

    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #195dc2, #2787ed); color: white; border: 0;
        border-radius: 11px; min-height: 48px; font-weight: 700; transition: .2s ease; }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        color: white; border: 0; background: linear-gradient(100deg, #124a9f, #176bc5);
        box-shadow: 0 5px 15px rgba(31, 107, 205, .2); }
    [data-testid="stWidgetLabel"] p { color: #314665; font-weight: 600; font-size: 12px; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 9px; }
    div[data-testid="stAlert"] { border-radius: 12px; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] { background: white; border-radius: 10px 10px 0 0; padding: 8px 16px; }

    .footer { text-align: center; color: #8a98ad; font-size: 11px; padding: 30px 0 12px; }
    @media (max-width: 700px) {
        .hero { padding: 24px; border-radius: 17px; }
        .panel, .result-card { padding: 16px; }
        .factor { grid-template-columns: 1fr 90px 54px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPERS
# =========================================================
def hhmm_to_minutes(series):
    """Same as before: HHMM -> minutes after midnight, invalid times become NaN."""
    values = pd.to_numeric(series, errors="coerce")
    hours = np.floor(values / 100)
    minutes = values % 100
    valid = values.notna() & (values >= 0) & (values <= 2359) & (minutes < 60)
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[valid] = hours.loc[valid] * 60 + minutes.loc[valid]
    return result


def make_date_key(year, month, day):
    def norm(s):
        return pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)
    return norm(year) + "-" + norm(month).str.zfill(2) + "-" + norm(day).str.zfill(2)


def to_binary_target(series):
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.9:
        return (numeric > 0).astype(float).where(numeric.notna())
    text = series.astype(str).str.strip().str.lower()
    pos = {"1", "yes", "true", "delay", "delayed"}
    neg = {"0", "no", "false", "on time", "on-time", "ontime", "no delay", "not delayed"}
    return text.map(lambda v: 1.0 if v in pos else (0.0 if v in neg else np.nan))


def airline_label(code):
    name = AIRLINE_NAMES.get(code)
    return f"{name} ({code})" if name else code


def fmt_hhmm(hhmm):
    return f"{int(hhmm) // 100:02d}:{int(hhmm) % 100:02d}"


def fmt_duration(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60}h {minutes % 60:02d}m"


def to_hhmm(minutes):
    minutes = int(minutes) % 1440
    return (minutes // 60) * 100 + minutes % 60


# =========================================================
# LOAD MODEL AND DATA (once, then cached)
# =========================================================
@st.cache_resource(show_spinner="Loading model…")
def load_package():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_resource(show_spinner="Preparing flight schedule…")
def load_context():
    """Read train.csv once and pre-compute everything the app needs.

    The schedule-count features (flights per airport per day/hour, ...) are
    counted here once. For a new flight we look the count up and add 1 for the
    flight itself, which gives exactly the same numbers as concatenating the
    flight onto the schedule and grouping again, only much faster.
    """
    wanted = set(REQUIRED + [TARGET])
    df = pd.read_csv(TRAIN_PATH, usecols=lambda c: c.strip().lower() in wanted)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required training columns: " + ", ".join(missing))

    for col in ("op_unique_carrier", "origin", "dest"):
        df[col] = df[col].fillna("UNKNOWN").astype(str)
    df["_date_key"] = make_date_key(df["year"], df["month"], df["day_of_month"])
    df["_dep_min"] = hhmm_to_minutes(df["crs_dep_time"])
    df["_arr_min"] = hhmm_to_minutes(df["crs_arr_time"])
    df["_dep_hour"] = np.floor(df["_dep_min"] / 60)
    df["_arr_hour"] = np.floor(df["_arr_min"] / 60)
    df["crs_elapsed_time"] = pd.to_numeric(df["crs_elapsed_time"], errors="coerce")
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")

    def counts(keys):
        return df.groupby(keys).size().to_dict()

    ctx = {"n_rows": len(df)}
    ctx["counts"] = {
        "origin_flights_day": counts(["_date_key", "origin"]),
        "origin_flights_hour": counts(["_date_key", "origin", "_dep_hour"]),
        "dest_flights_day": counts(["_date_key", "dest"]),
        "dest_arrivals_hour": counts(["_date_key", "dest", "_arr_hour"]),
        "carrier_flights_day": counts(["_date_key", "op_unique_carrier"]),
        "total_flights_day": counts(["_date_key"]),
    }
    ctx["origin_hour_sorted"] = np.sort(np.fromiter(
        ctx["counts"]["origin_flights_hour"].values(), dtype=float))

    years = sorted(pd.to_numeric(df["year"], errors="coerce").dropna().astype(int).unique().tolist())
    if not years:
        raise ValueError("The training dataset does not contain any valid years.")
    ctx["years"] = years
    ctx["date_min"], ctx["date_max"] = date(years[0], 1, 1), date(years[-1], 12, 31)
    ctx["carriers"] = sorted(df["op_unique_carrier"].unique().tolist())
    ctx["airports"] = sorted(set(df["origin"]) | set(df["dest"]))

    # Historical delay rates (only if delay_status is in train.csv)
    has_target = TARGET in df.columns
    if has_target:
        df["_y"] = to_binary_target(df[TARGET])
        has_target = bool(df["_y"].notna().any())
    ctx["has_target"] = has_target
    if has_target:
        ctx["base_rate"] = float(df["_y"].mean())

        def rate(key):
            return df.groupby(key)["_y"].agg(["mean", "size"]).to_dict("index")

        ctx["rates"] = {
            "carrier": rate("op_unique_carrier"),
            "origin": rate("origin"),
            "hour": rate("_dep_hour"),
            "month": rate(pd.to_numeric(df["month"], errors="coerce")),
            "weekday": rate(pd.to_numeric(df["day_of_week"], errors="coerce")),
        }
        # Small summary table for the analytics page
        ctx["summary"] = (
            df.assign(month_num=pd.to_numeric(df["month"], errors="coerce"),
                      dow=pd.to_numeric(df["day_of_week"], errors="coerce"))
              .groupby(["origin", "op_unique_carrier", "month_num", "dow", "_dep_hour"])["_y"]
              .agg(flights="size", delays="sum").reset_index()
        )

    # Per-route facts used to auto-fill the form
    df["_tz"] = (df["_arr_min"] - df["_dep_min"] - df["crs_elapsed_time"]) % 1440
    agg = {"distance": ("distance", "median"), "elapsed": ("crs_elapsed_time", "median"),
           "tz": ("_tz", "median"), "flights": ("origin", "size")}
    if has_target:
        agg["delay_rate"] = ("_y", "mean")
    routes = df.groupby(["origin", "dest"]).agg(**agg)
    route_carriers = df.groupby(["origin", "dest"])["op_unique_carrier"].agg(
        lambda s: s.value_counts().index.tolist())

    route_stats = {}
    for key, row in routes.iterrows():
        tz = 0.0 if pd.isna(row["tz"]) else float(row["tz"])
        tz = ((round(tz / 60) * 60 + 720) % 1440) - 720   # round to whole hours, -12h..+12h
        route_stats[key] = {
            "distance": None if pd.isna(row["distance"]) else float(row["distance"]),
            "elapsed": None if pd.isna(row["elapsed"]) else float(row["elapsed"]),
            "tz": int(tz),
            "flights": int(row["flights"]),
            "delay_rate": float(row["delay_rate"]) if has_target and pd.notna(row.get("delay_rate")) else None,
            "carriers": route_carriers[key],
        }
    ctx["routes"] = route_stats

    destinations = {}
    for o, d in route_stats:
        destinations.setdefault(o, []).append(d)
    ctx["destinations"] = {o: sorted(ds) for o, ds in destinations.items()}
    ctx["default_route"] = max(route_stats, key=lambda k: route_stats[k]["flights"])
    return ctx


def build_features(ctx, flights, feature_columns):
    """Same features as the original make_features(), for one or many flights."""
    rows = []
    c = ctx["counts"]
    for flight in flights:
        f = dict(flight)
        carrier, origin, dest = (str(f[k]) for k in ("op_unique_carrier", "origin", "dest"))
        key = make_date_key(pd.Series([f["year"]]), pd.Series([f["month"]]),
                            pd.Series([f["day_of_month"]]))[0]

        for col in ("crs_dep_time", "crs_arr_time"):
            mins = float(hhmm_to_minutes(pd.Series([f[col]]))[0])
            f[col + "_min"] = mins
            f[col + "_hour"] = float(np.floor(mins / 60))
            f[col + "_sin"] = np.sin(2 * np.pi * mins / 1440)
            f[col + "_cos"] = np.cos(2 * np.pi * mins / 1440)

        month, dow = float(f["month"]), float(f["day_of_week"])
        f["month_sin"] = np.sin(2 * np.pi * month / 12)
        f["month_cos"] = np.cos(2 * np.pi * month / 12)
        f["is_weekend"] = int(dow in (6, 7))

        dep_hour, arr_hour = f["crs_dep_time_hour"], f["crs_arr_time_hour"]
        f["route"] = f"{origin}_{dest}"
        f["carrier_origin"] = f"{carrier}_{origin}"
        f["carrier_dest"] = f"{carrier}_{dest}"
        f["origin_dep_hour"] = f"{origin}_{dep_hour}"

        f["origin_flights_day"] = c["origin_flights_day"].get((key, origin), 0) + 1
        f["origin_flights_hour"] = c["origin_flights_hour"].get((key, origin, dep_hour), 0) + 1
        f["dest_flights_day"] = c["dest_flights_day"].get((key, dest), 0) + 1
        f["dest_arrivals_hour"] = c["dest_arrivals_hour"].get((key, dest, arr_hour), 0) + 1
        f["carrier_flights_day"] = c["carrier_flights_day"].get((key, carrier), 0) + 1
        f["total_flights_day"] = c["total_flights_day"].get(key, 0) + 1
        f["_date_key"] = key
        rows.append(f)

    X = pd.DataFrame([{col: r.get(col, np.nan) for col in feature_columns} for r in rows],
                     columns=feature_columns)
    return X, rows


def predict_probs(flights):
    X, _ = build_features(ctx, flights, feature_columns)
    return model.predict_proba(X)[:, 1].astype(float)


def risk_band(p):
    if p < threshold:
        return "Low"
    if p < threshold + (1 - threshold) / 3:
        return "Moderate"
    return "High"


# =========================================================
# FILE VALIDATION + LOADING
# =========================================================
if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()
if not TRAIN_PATH.exists():
    st.error(f"Training data not found: {TRAIN_PATH}")
    st.stop()

try:
    package = load_package()
    model = package["model"]
    threshold = float(package["threshold"])
    feature_columns = list(package["feature_columns"])
    ctx = load_context()
except Exception as exc:
    st.error(f"Could not load the model or training data: {exc}")
    st.stop()

ROUTES = ctx["routes"]
ss = st.session_state


# =========================================================
# FORM STATE + CALLBACKS
# =========================================================
FORM_KEYS = ["origin", "dest", "carrier", "flight_date", "dep_time", "elapsed",
             "distance", "manual_arr", "arr_time", "direct_only"]


def init_state():
    origin, dest = ctx["default_route"]
    route = ROUTES[(origin, dest)]
    default_day = min(max(date(ctx["years"][0], 6, 14), ctx["date_min"]), ctx["date_max"])
    defaults = {
        "origin": origin, "dest": dest, "carrier": route["carriers"][0],
        "flight_date": default_day, "dep_time": time(9, 0),
        "elapsed": float(round(route["elapsed"] or 120)),
        "distance": float(round(route["distance"] or 500)),
        "manual_arr": False, "arr_time": time(11, 0), "direct_only": True,
    }
    for key in FORM_KEYS:
        if key not in ss:
            ss[key] = defaults[key]
        else:
            # Re-assigning stops Streamlit from forgetting the value when the
            # widget is hidden (e.g. while you are on the Data Analytics page).
            ss[key] = ss[key]


def fill_route_defaults():
    route = ROUTES.get((ss.origin, ss.dest))
    if not route:
        return
    if route["elapsed"]:
        ss.elapsed = float(min(max(round(route["elapsed"]), 10), 1500))
    if route["distance"]:
        ss.distance = float(min(max(round(route["distance"]), 10), 6000))
    if ss.carrier not in route["carriers"]:
        ss.carrier = route["carriers"][0]


def on_origin_change():
    served = ctx["destinations"].get(ss.origin, [])
    if ss.direct_only and served and ss.dest not in served:
        ss.dest = served[0]
    fill_route_defaults()


def swap_airports():
    ss.origin, ss.dest = ss.dest, ss.origin
    fill_route_defaults()


def apply_and_predict(**changes):
    """Used by the 'try this' buttons: change one input and re-run the prediction."""
    if "dep_time" in changes and ss.manual_arr:
        shift = (changes["dep_time"].hour * 60 + changes["dep_time"].minute) - (
            ss.dep_time.hour * 60 + ss.dep_time.minute)
        new_arr = (ss.arr_time.hour * 60 + ss.arr_time.minute + shift) % 1440
        ss.arr_time = time(new_arr // 60, new_arr % 60)
    for key, value in changes.items():
        ss[key] = value
    if "dest" in changes or "origin" in changes:
        fill_route_defaults()
    ss._run_prediction = True


def arrival_minutes():
    if ss.manual_arr:
        return ss.arr_time.hour * 60 + ss.arr_time.minute
    route = ROUTES.get((ss.origin, ss.dest))
    tz = route["tz"] if route else 0
    return (ss.dep_time.hour * 60 + ss.dep_time.minute + ss.elapsed + tz) % 1440


def current_flight():
    d = ss.flight_date
    return {
        "year": int(d.year), "month": int(d.month), "day_of_month": int(d.day),
        "day_of_week": int(d.isoweekday()),
        "op_unique_carrier": str(ss.carrier), "origin": str(ss.origin), "dest": str(ss.dest),
        "crs_dep_time": int(ss.dep_time.hour * 100 + ss.dep_time.minute),
        "crs_arr_time": int(to_hhmm(arrival_minutes())),
        "crs_elapsed_time": float(ss.elapsed), "distance": float(ss.distance),
    }


def validate(flight):
    errors, warnings = [], []
    if flight["origin"] == flight["dest"]:
        errors.append("Departure and arrival airports must be different.")
    if not (ctx["date_min"] <= ss.flight_date <= ctx["date_max"]):
        errors.append(f"Pick a date between {ctx['date_min']:%d %b %Y} and {ctx['date_max']:%d %b %Y}.")
    if not (10 <= flight["crs_elapsed_time"] <= 1500):
        errors.append("Flight duration must be between 10 and 1500 minutes.")
    if not (10 <= flight["distance"] <= 6000):
        errors.append("Distance must be between 10 and 6000 miles.")
    route = ROUTES.get((flight["origin"], flight["dest"]))
    if route is None:
        warnings.append(f"{flight['origin']} → {flight['dest']} does not appear in the training data, "
                        "so this estimate is less reliable.")
    else:
        if route["distance"] and abs(flight["distance"] - route["distance"]) > 0.25 * route["distance"]:
            warnings.append(f"The distance is quite different from the usual {route['distance']:,.0f} miles.")
        if flight["op_unique_carrier"] not in route["carriers"]:
            warnings.append(f"{airline_label(flight['op_unique_carrier'])} did not fly this route "
                            "in the training data.")
    return errors, warnings


# =========================================================
# PREDICTION + WHAT-IF ANALYSIS
# =========================================================
def run_prediction(flight, warnings):
    prob = float(predict_probs([flight])[0])
    _, rows = build_features(ctx, [flight], feature_columns)
    feats = rows[0]

    # 1) Same flight at every departure hour 05:00-23:00
    dep_min = int(feats["crs_dep_time_min"])
    arr_min = int(feats["crs_arr_time_min"])
    hourly = []
    for hour in range(5, 24):
        new_dep = hour * 60 + dep_min % 60
        hourly.append({**flight, "crs_dep_time": to_hhmm(new_dep),
                       "crs_arr_time": to_hhmm(arr_min + new_dep - dep_min)})
    hourly_p = predict_probs(hourly)
    hourly_df = pd.DataFrame({
        "Departure": [fmt_hhmm(f["crs_dep_time"]) for f in hourly],
        "Arrival": [fmt_hhmm(f["crs_arr_time"]) for f in hourly],
        "Probability": hourly_p,
        "Current": [h == dep_min // 60 for h in range(5, 24)],
    })
    hourly_df["Risk"] = hourly_df["Probability"].map(risk_band)

    # 2) Same flight with every airline that flew this route
    route = ROUTES.get((flight["origin"], flight["dest"]))
    carriers = list(route["carriers"]) if route else []
    if flight["op_unique_carrier"] not in carriers:
        carriers.append(flight["op_unique_carrier"])
    airline_df = None
    if len(carriers) > 1:
        carriers = carriers[:10]
        probs = predict_probs([{**flight, "op_unique_carrier": c} for c in carriers])
        airline_df = pd.DataFrame({
            "Code": carriers, "Airline": [airline_label(c) for c in carriers],
            "Probability": probs, "Current": [c == flight["op_unique_carrier"] for c in carriers],
        }).sort_values("Probability")
        airline_df["Risk"] = airline_df["Probability"].map(risk_band)

    # 3) Same flight on nearby dates (±3 days)
    base = date(flight["year"], flight["month"], flight["day_of_month"])
    days = [base + timedelta(days=k) for k in range(-3, 4)
            if ctx["date_min"] <= base + timedelta(days=k) <= ctx["date_max"]]
    day_p = predict_probs([{**flight, "year": d.year, "month": d.month, "day_of_month": d.day,
                            "day_of_week": d.isoweekday()} for d in days])
    dates_df = pd.DataFrame({
        "Date": days, "Label": [f"{d:%a %d %b}" for d in days],
        "Probability": day_p, "Current": [d == base for d in days],
    })
    dates_df["Risk"] = dates_df["Probability"].map(risk_band)

    ss.flightiq_result = {
        "flight": flight, "probability": prob, "threshold": threshold,
        "warnings": warnings, "features": {k: feats[k] for k in (
            "origin_flights_hour", "origin_flights_day", "dest_arrivals_hour", "crs_dep_time_hour")},
        "hourly": hourly_df, "airlines": airline_df, "dates": dates_df,
    }


def bar_chart(df, x, x_title, horizontal=False, height=300):
    risk_scale = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
    enc_cat = alt.Y(f"{x}:N", sort=None, title=None) if horizontal else alt.X(f"{x}:N", sort=None, title=x_title)
    enc_val = (alt.X if horizontal else alt.Y)(
        "Probability:Q", title="Delay probability", axis=alt.Axis(format="%"))
    bars = alt.Chart(df).mark_bar(cornerRadius=5).encode(
        enc_cat, enc_val,
        color=alt.Color("Risk:N", scale=risk_scale, legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition(alt.datum.Current, alt.value(1.0), alt.value(0.55)),
        stroke=alt.condition(alt.datum.Current, alt.value("#172b4d"), alt.value("transparent")),
        strokeWidth=alt.condition(alt.datum.Current, alt.value(2), alt.value(0)),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip("Probability:Q", format=".1%"), alt.Tooltip("Risk:N")]
        + ([alt.Tooltip("Arrival:N")] if "Arrival" in df.columns else []),
    )
    rule_enc = {"x": "t:Q"} if horizontal else {"y": "t:Q"}
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        strokeDash=[6, 4], color="#172b4d").encode(**rule_enc)
    return (bars + rule).properties(height=height)


def factor_rows(result):
    """Historical context: how often similar flights were delayed in the data."""
    flight, feats = result["flight"], result["features"]
    out = []
    busy = int(feats["origin_flights_hour"])
    sorted_counts = ctx["origin_hour_sorted"]
    pct = 100 * np.searchsorted(sorted_counts, busy, side="right") / max(len(sorted_counts), 1)
    out.append(("text", f"Departures from {flight['origin']} in that hour",
                f"as busy as or busier than {pct:.0f}% of airport-hours", f"{busy}"))
    out.append(("text", f"Departures from {flight['origin']} that day", "scheduled flights",
                f"{int(feats['origin_flights_day'])}"))
    out.append(("text", f"Arrivals at {flight['dest']} in that hour", "scheduled flights",
                f"{int(feats['dest_arrivals_hour'])}"))
    if not ctx["has_target"]:
        return out

    def add(label, table, key):
        entry = ctx["rates"][table].get(key)
        if entry and entry["size"] >= 20:
            out.append(("rate", label, int(entry["size"]), float(entry["mean"])))

    route = ROUTES.get((flight["origin"], flight["dest"]))
    if route and route["delay_rate"] is not None and route["flights"] >= 20:
        out.append(("rate", f"Route {flight['origin']} → {flight['dest']}", route["flights"], route["delay_rate"]))
    add(airline_label(flight["op_unique_carrier"]), "carrier", flight["op_unique_carrier"])
    add(f"Departures from {flight['origin']}", "origin", flight["origin"])
    hour = int(feats["crs_dep_time_hour"])
    add(f"Departures {hour:02d}:00–{hour:02d}:59", "hour", float(hour))
    add(f"{WEEKDAYS[flight['day_of_week'] - 1]}s", "weekday", float(flight["day_of_week"]))
    add(f"Flights in {MONTHS[flight['month'] - 1]}", "month", float(flight["month"]))
    return out


init_state()


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown('<div class="brand">✈ Flight<span>IQ</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">FLIGHT INTELLIGENCE</div>', unsafe_allow_html=True)
    st.write("")
    st.divider()
    page = st.radio("WORKSPACE", ["Prediction Dashboard", "Data Analytics"])
    st.divider()
    st.markdown("### Model status")
    st.success("Model loaded")
    st.markdown(f"**Algorithm**  \n{package.get('selected_model', 'Saved model')}")
    st.markdown(f"**Decision threshold**  \n{threshold:.1%}")
    st.markdown(f"**Input features**  \n{len(feature_columns)}")
    if package.get("test_auc") is not None:
        st.markdown(f"**Test AUC**  \n{float(package['test_auc']):.3f}")
    if ctx["has_target"]:
        st.markdown(f"**Average delay rate**  \n{ctx['base_rate']:.1%}")
    st.divider()
    st.caption("Predictive Analytics Project")


# =========================================================
# PREDICTION PAGE
# =========================================================
if page == "Prediction Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">FLIGHT DELAY INTELLIGENCE PLATFORM</div>
            <h1>Your journey, predicted.</h1>
            <p>Pick a route and we fill in the usual flight time, distance and arrival for you.
            Then see your delay risk and find the best time, airline and day to fly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- At a glance ----------
    st.markdown('<div class="section-title">At a glance</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">The model and the data behind every prediction.</div>',
                unsafe_allow_html=True)
    stats = st.columns(4)
    stat_data = [
        ("TRAINING FLIGHTS", f"{ctx['n_rows']:,}", "Historical flight records"),
        ("AIRLINES", f"{len(ctx['carriers']):,}", "Unique carriers"),
        ("ROUTES", f"{len(ROUTES):,}", f"Between {len(ctx['airports']):,} airports"),
        ("AVERAGE DELAY RATE", f"{ctx['base_rate']:.1%}" if ctx["has_target"] else "—",
         "Share of delayed flights in the data"),
    ]
    for col, (label, value, note) in zip(stats, stat_data):
        with col:
            st.markdown(
                f"""<div class="stat-card"><div class="stat-label">{html.escape(label)}</div>
                <div class="stat-value">{html.escape(value)}</div>
                <div class="stat-note">{html.escape(note)}</div></div>""",
                unsafe_allow_html=True,
            )
    st.write("")

    # ---------- Form ----------
    st.markdown('<div class="section-title">Plan your flight</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Three quick steps. Fields update automatically as you choose.</div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        # STEP 1: route
        st.markdown('<div class="panel-title"><span class="step-no">01</span>Where are you flying?</div>',
                    unsafe_allow_html=True)
        c_from, c_swap, c_to = st.columns([5, 1, 5])
        with c_from:
            st.selectbox("Departure airport", ctx["airports"], key="origin", on_change=on_origin_change)
        with c_swap:
            st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
            st.button("⇄", on_click=swap_airports, help="Swap airports", use_container_width=True)

        served = [a for a in ctx["destinations"].get(ss.origin, []) if a != ss.origin]
        dest_options = served if (ss.direct_only and served) else [a for a in ctx["airports"] if a != ss.origin]
        if ss.dest not in dest_options:
            if ss.dest != ss.origin and ss.dest in ctx["airports"]:
                dest_options = dest_options + [ss.dest]
            else:
                ss.dest = dest_options[0]
                fill_route_defaults()
        with c_to:
            st.selectbox(
                "Arrival airport", dest_options, key="dest", on_change=fill_route_defaults,
                format_func=lambda a: f"{a}  ·  {ROUTES[(ss.origin, a)]['flights']:,} past flights"
                if (ss.origin, a) in ROUTES else a,
            )
        st.toggle(f"Only show airports with flights from {ss.origin} ({len(served)})", key="direct_only")

        route = ROUTES.get((ss.origin, ss.dest))
        if route:
            delay_html = (f'<div><div class="ri-label">HISTORICALLY DELAYED</div>'
                          f'<div class="ri-value">{route["delay_rate"]:.1%}</div></div>'
                          if route["delay_rate"] is not None else "")
            st.markdown(
                f"""<div class="route-info">
                  <div><div class="ri-label">PAST FLIGHTS</div><div class="ri-value">{route['flights']:,}</div></div>
                  <div><div class="ri-label">TYPICAL DURATION</div><div class="ri-value">{fmt_duration(route['elapsed'] or 0)}</div></div>
                  <div><div class="ri-label">DISTANCE</div><div class="ri-value">{route['distance'] or 0:,.0f} mi</div></div>
                  <div><div class="ri-label">AIRLINES</div><div class="ri-value">{len(route['carriers'])}</div></div>
                  {delay_html}</div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="route-info unknown">⚠️ <b>{ss.origin} → {ss.dest}</b> is not in the training data. '
                "You can still predict, but enter the duration and distance yourself.</div>",
                unsafe_allow_html=True,
            )

        st.divider()

        # STEP 2: date + airline
        st.markdown('<div class="panel-title"><span class="step-no">02</span>When and with whom?</div>',
                    unsafe_allow_html=True)
        c_date, c_air = st.columns(2)
        with c_date:
            st.date_input("Flight date", key="flight_date", min_value=ctx["date_min"],
                          max_value=ctx["date_max"], format="DD/MM/YYYY",
                          help="Limited to the years covered by the training data.")
            dow = ss.flight_date.isoweekday()
            st.caption(f"📅 {WEEKDAYS[dow - 1]} · {'weekend' if dow >= 6 else 'weekday'} "
                       "— day of week is set automatically")
        with c_air:
            on_route = route["carriers"] if route else []
            carrier_options = on_route + [c for c in ctx["carriers"] if c not in on_route]
            st.selectbox(
                "Airline", carrier_options, key="carrier",
                format_func=lambda c: f"{airline_label(c)}  ✓ flies this route" if c in on_route else airline_label(c),
            )
            if on_route:
                st.caption(f"✈️ {len(on_route)} airline(s) flew this route — listed first")

        st.divider()

        # STEP 3: times
        st.markdown('<div class="panel-title"><span class="step-no">03</span>Schedule</div>',
                    unsafe_allow_html=True)
        c_dep, c_arr, c_dur, c_dist = st.columns(4)
        with c_dep:
            st.time_input("Departure time (local)", key="dep_time", step=300)
        with c_dur:
            st.number_input("Duration (minutes)", key="elapsed", min_value=10.0, max_value=1500.0, step=5.0,
                            help="Filled in from the route's usual flight time. You can change it.")
            if route and route["elapsed"]:
                st.caption(f"Usual: {fmt_duration(route['elapsed'])}")
        with c_dist:
            st.number_input("Distance (miles)", key="distance", min_value=10.0, max_value=6000.0, step=10.0)
            if route and route["distance"]:
                st.caption(f"Usual: {route['distance']:,.0f} mi")
        with c_arr:
            if ss.manual_arr:
                st.time_input("Arrival time (local)", key="arr_time", step=300)
            else:
                arr = arrival_minutes()
                tz_note = ""
                if route and route["tz"]:
                    tz_note = f" · incl. {route['tz'] / 60:+.0f}h time zone"
                st.markdown(
                    f"""<div style="font-size:12px;font-weight:600;color:#314665;margin-bottom:6px">
                    Arrival time (local)</div><div class="arrival-box">
                    <div class="arrival-time">{arr // 60:02.0f}:{arr % 60:02.0f}</div>
                    <div class="arrival-note">auto: departure + duration{tz_note}</div></div>""",
                    unsafe_allow_html=True,
                )
            st.checkbox("Set arrival manually", key="manual_arr")

        st.write("")
        flight = current_flight()
        errors, warnings = validate(flight)
        clicked = st.button("✦  Calculate delay risk", use_container_width=True, type="primary")

    if clicked or ss.pop("_run_prediction", False):
        flight = current_flight()
        errors, warnings = validate(flight)
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                with st.spinner("Running the model…"):
                    run_prediction(flight, warnings)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # ---------- Results ----------
    result = ss.get("flightiq_result")
    if result:
        probability = result["probability"]
        f = result["flight"]
        band = risk_band(probability)
        color, soft = COLORS[band], SOFT[band]
        is_delay = probability >= threshold

        st.write("")
        st.markdown('<div class="section-title">Your prediction</div>', unsafe_allow_html=True)
        if f != current_flight():
            st.info("You've changed the flight details. Press **Calculate delay risk** to update this result.")
        else:
            st.markdown('<div class="section-subtitle">Estimated delay risk for your selected flight.</div>',
                        unsafe_allow_html=True)

        route_a, route_mid, route_b = st.columns([4, 1, 4])
        with route_a:
            st.markdown(f"""<div class="route-card"><div class="route-label">FROM</div>
                <div class="route-airport">{html.escape(f["origin"])}</div>
                <div style="color:#526b8c;font-weight:700">{fmt_hhmm(f["crs_dep_time"])}</div></div>""",
                        unsafe_allow_html=True)
        with route_mid:
            st.markdown(f'<div class="route-arrow" style="padding-top:30px">✈</div>'
                        f'<div style="text-align:center;color:#7b8ba4;font-size:12px">'
                        f'{fmt_duration(f["crs_elapsed_time"])}</div>', unsafe_allow_html=True)
        with route_b:
            st.markdown(f"""<div class="route-card"><div class="route-label">TO</div>
                <div class="route-airport">{html.escape(f["dest"])}</div>
                <div style="color:#526b8c;font-weight:700">{fmt_hhmm(f["crs_arr_time"])}</div></div>""",
                        unsafe_allow_html=True)

        left, right = st.columns([1.1, 0.9], gap="large")
        status = ("⚠️ Delay predicted" if is_delay else "✓ No delay predicted")
        flight_day = date(f["year"], f["month"], f["day_of_month"])
        with left:
            st.markdown(
                f"""<div class="result-card">
                <div class="result-label">PREDICTION SUMMARY</div>
                <div class="result-status" style="color:{color}">{status}</div>
                <span class="risk-badge" style="background:{soft};color:{color}">{band.upper()} RISK ·
                  {'above' if is_delay else 'below'} the {threshold:.1%} threshold</span>
                <hr style="border:0;border-top:1px solid #e7edf6;margin:22px 0">
                <div class="result-detail">
                  <b>Airline:</b> {html.escape(airline_label(f["op_unique_carrier"]))}<br>
                  <b>Date:</b> {WEEKDAYS[f["day_of_week"] - 1]}, {flight_day:%d %b %Y}<br>
                  <b>Flight duration:</b> {fmt_duration(f["crs_elapsed_time"])}<br>
                  <b>Distance:</b> {f["distance"]:,.0f} miles
                </div></div>""",
                unsafe_allow_html=True,
            )
        with right:
            angle = max(0.0, min(1.0, probability)) * 360
            st.markdown(
                f"""<div class="result-card">
                <div class="result-label">ESTIMATED DELAY PROBABILITY</div>
                <div class="gauge-wrap"><div class="gauge"
                     style="background:conic-gradient({color} {angle}deg,#e8eef7 {angle}deg)">
                  <div class="gauge-inner"><div class="gauge-number">{probability:.1%}</div>
                  <div class="gauge-caption">DELAY RISK</div></div></div></div>
                <div class="scale"><div class="scale-fill" style="width:{probability * 100:.1f}%;background:{color}"></div>
                  <div class="scale-mark" style="left:{threshold * 100:.1f}%"></div></div>
                <div class="scale-labels"><span>0%</span><span>▲ threshold {threshold:.1%}</span><span>100%</span></div>
                </div>""",
                unsafe_allow_html=True,
            )

        for w in result["warnings"]:
            st.warning(w)

        # ---------- What-if tabs ----------
        st.write("")
        st.markdown('<div class="section-title">Explore what changes the risk</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">The same flight with one thing changed. '
                    'The dashed line is the decision threshold; your choice is outlined.</div>',
                    unsafe_allow_html=True)
        tab_time, tab_air, tab_day, tab_ctx = st.tabs(
            ["⏰ Best time to fly", "✈️ Compare airlines", "📅 Nearby dates", "📊 Historical context"])

        with tab_time:
            hdf = result["hourly"]
            st.altair_chart(bar_chart(hdf, "Departure", "Departure time"), use_container_width=True)
            best = hdf.loc[hdf["Probability"].idxmin()]
            cur = hdf[hdf["Current"]]
            cur_p = float(cur["Probability"].iloc[0]) if len(cur) else probability
            if best["Probability"] < cur_p - 0.005:
                st.markdown(f'<div class="tip">💡 Lowest risk: departing at <b>{best["Departure"]}</b> — '
                            f'{best["Probability"]:.1%} vs {cur_p:.1%} at your time.</div>', unsafe_allow_html=True)
                h, m = (int(x) for x in best["Departure"].split(":"))
                st.button(f"Switch to {best['Departure']} and recalculate", key="best_time",
                          on_click=apply_and_predict, kwargs={"dep_time": time(h, m)})
            else:
                st.markdown('<div class="tip">✅ Your departure time is already among the lowest-risk options.</div>',
                            unsafe_allow_html=True)
            c1, c2 = st.columns([3, 2])
            with c1:
                pick = st.select_slider("Or try any departure time", options=hdf["Departure"].tolist(),
                                        value=best["Departure"])
            with c2:
                st.markdown('<div style="height:28px"></div>', unsafe_allow_html=True)
                h, m = (int(x) for x in pick.split(":"))
                st.button(f"Try {pick}", key="try_hour_btn", use_container_width=True,
                          on_click=apply_and_predict, kwargs={"dep_time": time(h, m)})

        with tab_air:
            adf = result["airlines"]
            if adf is None:
                st.info("Only one airline flew this route in the training data, so there is nothing to compare.")
            else:
                st.altair_chart(bar_chart(adf, "Airline", "Airline", horizontal=True,
                                          height=max(160, 38 * len(adf))), use_container_width=True)
                best = adf.iloc[0]
                if not best["Current"]:
                    st.markdown(f'<div class="tip">💡 <b>{best["Airline"]}</b> has the lowest predicted risk '
                                f'on this route ({best["Probability"]:.1%}).</div>', unsafe_allow_html=True)
                    st.button(f"Switch to {best['Airline']} and recalculate", key="best_air",
                              on_click=apply_and_predict, kwargs={"carrier": best["Code"]})
                else:
                    st.markdown('<div class="tip">✅ Your airline has the lowest predicted risk on this route.</div>',
                                unsafe_allow_html=True)

        with tab_day:
            ddf = result["dates"]
            st.altair_chart(bar_chart(ddf, "Label", "Date"), use_container_width=True)
            best = ddf.loc[ddf["Probability"].idxmin()]
            if not best["Current"] and best["Probability"] < probability - 0.005:
                st.markdown(f'<div class="tip">💡 Flying on <b>{best["Label"]}</b> lowers the risk to '
                            f'{best["Probability"]:.1%}.</div>', unsafe_allow_html=True)
                st.button(f"Switch to {best['Label']} and recalculate", key="best_day",
                          on_click=apply_and_predict, kwargs={"flight_date": best["Date"]})
            else:
                st.markdown('<div class="tip">✅ Your date is the lowest-risk day in this week.</div>',
                            unsafe_allow_html=True)

        with tab_ctx:
            st.caption("How busy the airports are and how often similar flights were delayed in the "
                       "training data. These are historical averages, not the model's reasoning.")
            rows_html = []
            base = ctx.get("base_rate")
            for kind, label, a, b in factor_rows(result):
                if kind == "text":
                    rows_html.append(f'<div class="factor"><span>{html.escape(label)}<small>{a}</small></span>'
                                     f'<span></span><b>{b}</b></div>')
                else:
                    n, rate = a, b
                    scale = max(base * 2, rate) * 1.05
                    diff = rate - base
                    word = ("about average" if abs(diff) < 0.01 else
                            f"{abs(diff):.1%} {'above' if diff > 0 else 'below'} average")
                    fill = "#c93f50" if diff > 0.01 else "#16845b"
                    rows_html.append(
                        f'<div class="factor"><span>{html.escape(label)}<small>{n:,} flights · {word}</small></span>'
                        f'<div class="bar"><i style="width:{rate / scale * 100:.0f}%;background:{fill}"></i>'
                        f'<b style="left:{base / scale * 100:.0f}%"></b></div><b>{rate:.1%}</b></div>')
            st.markdown('<div class="panel">' + "".join(rows_html) + "</div>", unsafe_allow_html=True)
            if base is not None:
                st.caption(f"The dark tick marks the overall average delay rate ({base:.1%}).")

        st.warning(
            "This is a model estimate, not a guaranteed flight outcome. Schedule-count features are "
            "approximated from the available training dataset. Validate the model before operational use."
        )
    else:
        st.markdown(
            """<div class="panel"><div class="panel-title">Ready to check your flight?</div>
            <div class="panel-description">Complete the three steps above and select
            <b>Calculate delay risk</b>. You'll get your delay risk plus the best time, airline and
            day to fly on this route.</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="footer">FlightIQ · Predictive Analytics Project · Powered by Streamlit and XGBoost</div>',
                unsafe_allow_html=True)


# =========================================================
# DATA ANALYTICS PAGE
# =========================================================
else:
    st.markdown(
        """<div class="hero"><div class="hero-eyebrow">EXPLORE THE DATA</div>
        <h1>Data Analytics</h1>
        <p>Filter the training data live, or browse the charts created during exploratory analysis.</p></div>""",
        unsafe_allow_html=True,
    )
    tab_live, tab_eda = st.tabs(["📈 Live insights", "🖼️ EDA charts"])

    with tab_live:
        if not ctx["has_target"]:
            st.info("train.csv has no delay_status column, so delay rates can't be shown.")
        else:
            summary = ctx["summary"]
            f1, f2 = st.columns(2)
            with f1:
                sel_origin = st.selectbox("Departure airport", ["All airports"] + ctx["airports"], key="an_origin")
            with f2:
                sel_carrier = st.selectbox("Airline", ["All airlines"] + ctx["carriers"], key="an_carrier",
                                           format_func=lambda c: c if c.startswith("All") else airline_label(c))
            data = summary
            if sel_origin != "All airports":
                data = data[data["origin"] == sel_origin]
            if sel_carrier != "All airlines":
                data = data[data["op_unique_carrier"] == sel_carrier]

            if data["flights"].sum() == 0:
                st.warning("No flights match these filters.")
            else:
                total, delays = int(data["flights"].sum()), float(data["delays"].sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Flights", f"{total:,}")
                m2.metric("Delay rate", f"{delays / total:.1%}",
                          delta=f"{delays / total - ctx['base_rate']:+.1%} vs overall", delta_color="inverse")
                m3.metric("Delayed flights", f"{int(delays):,}")

                def rate_by(col, labels=None):
                    g = data.groupby(col)[["flights", "delays"]].sum().reset_index()
                    g = g[g["flights"] >= 10]
                    g["Delay rate"] = g["delays"] / g["flights"]
                    if labels:
                        g[col] = g[col].map(labels)
                    return g

                def rate_chart(g, col, title, sort=None, kind="bar"):
                    base_chart = alt.Chart(g).encode(
                        x=alt.X(f"{col}:{'O' if kind == 'line' else 'N'}", title=title, sort=sort),
                        y=alt.Y("Delay rate:Q", axis=alt.Axis(format="%")),
                        tooltip=[col, alt.Tooltip("Delay rate:Q", format=".1%"), "flights"])
                    mark = (base_chart.mark_line(point=True, color="#2386e8") if kind == "line"
                            else base_chart.mark_bar(cornerRadius=4, color="#2386e8"))
                    avg = alt.Chart(pd.DataFrame({"y": [ctx["base_rate"]]})).mark_rule(
                        strokeDash=[5, 4], color="#c93f50").encode(y="y:Q")
                    return (mark + avg).properties(height=260)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Delay rate by departure hour**")
                    g = rate_by("_dep_hour")
                    g["Hour"] = g["_dep_hour"].astype(int)
                    st.altair_chart(rate_chart(g, "Hour", "Departure hour", kind="line"), use_container_width=True)
                with c2:
                    st.markdown("**Delay rate by month**")
                    g = rate_by("month_num", {i + 1: m for i, m in enumerate(MONTHS)})
                    st.altair_chart(rate_chart(g, "month_num", "Month", sort=MONTHS), use_container_width=True)
                c3, c4 = st.columns(2)
                with c3:
                    st.markdown("**Delay rate by day of week**")
                    g = rate_by("dow", {i + 1: d[:3] for i, d in enumerate(WEEKDAYS)})
                    st.altair_chart(rate_chart(g, "dow", "Day", sort=[d[:3] for d in WEEKDAYS]),
                                    use_container_width=True)
                with c4:
                    st.markdown("**Delay rate by airline**")
                    g = rate_by("op_unique_carrier", {c: airline_label(c) for c in ctx["carriers"]})
                    st.altair_chart(rate_chart(g, "op_unique_carrier", "Airline", sort="-y"),
                                    use_container_width=True)
                st.caption("Dashed red line = overall delay rate. Groups with fewer than 10 flights are hidden.")

    with tab_eda:
        chart_titles = {
            "01_missing_values.png": "Missing Values",
            "02_cancellation_distribution.png": "Cancellation Distribution",
            "03_arrival_delay_distribution.png": "Arrival Delay Distribution",
            "04_target_distribution.png": "Delay Target Distribution",
            "05_delay_by_airline.png": "Delay by Airline",
            "06_delay_by_month.png": "Delay by Month",
            "07_delay_by_day_of_week.png": "Delay by Day of Week",
            "08_delay_by_departure_hour.png": "Delay by Departure Hour",
            "09_delay_by_origin.png": "Delay by Origin Airport",
            "10_delay_by_destination.png": "Delay by Destination Airport",
            "11_distance_vs_arrival_delay.png": "Distance vs Arrival Delay",
            "12_departure_vs_arrival_delay.png": "Departure vs Arrival Delay",
            "13_correlation_matrix.png": "Correlation Matrix",
            "14_arrival_delay_boxplot.png": "Arrival Delay Boxplot",
        }
        chart_paths = sorted(EDA_DIR.glob("*.png")) if EDA_DIR.exists() else []
        if chart_paths:
            names = {p: chart_titles.get(p.name, p.stem.replace("_", " ").title()) for p in chart_paths}
            chosen = st.multiselect("Show charts", list(names.values()), default=list(names.values()))
            shown = [p for p in chart_paths if names[p] in chosen]
            st.caption(f"{len(shown)} of {len(chart_paths)} EDA charts shown.")
            for start in range(0, len(shown), 2):
                columns = st.columns(2)
                for index, path in enumerate(shown[start:start + 2]):
                    with columns[index]:
                        with st.container(border=True):
                            st.markdown(f"**{names[path]}**")
                            st.image(str(path), use_container_width=True)
        else:
            st.warning(f"No chart images found in: {EDA_DIR}")

    st.markdown('<div class="footer">FlightIQ · Data Analytics · Predictive Analytics Project</div>',
                unsafe_allow_html=True)
