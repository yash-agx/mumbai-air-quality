"""Mumbai PM2.5 dashboard - interpolated air quality across the metro region.

Run: streamlit run app.py

Pass 3: readable for a resident, not a data scientist. Map, AQI tooltips, a
provenance panel on click, model card. No time series yet.

Reads the artefacts model/interpolate.py writes. If they are missing the app
says which script to run rather than failing on an import.
"""

import dataclasses
import importlib.util
import json
import time
from datetime import datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent
TZ = "Asia/Kolkata"

# --------------------------------------------------------------------------
# CPCB National Air Quality Index - PM2.5 sub-index.
#
# Each band is a concentration range in ug/m3 mapped linearly onto an AQI
# range. CPCB's index is defined on a rolling 24-hour average, which is the
# window data.gov.in publishes on. The WAQI fallback and the stored history are
# both hourly, so a figure from either has CPCB's scale and categories but not
# its window.
# The top band has no published ceiling; 380 ug/m3 is the usual pin for 500.
# --------------------------------------------------------------------------
CPCB_PM25 = [
    #  conc_lo conc_hi  aqi_lo aqi_hi  category
    (0.0, 30.0, 0, 50, "Good"),
    (30.0, 60.0, 51, 100, "Satisfactory"),
    (60.0, 90.0, 101, 200, "Moderate"),
    (90.0, 120.0, 201, 300, "Poor"),
    (120.0, 250.0, 301, 400, "Very Poor"),
    (250.0, 380.0, 401, 500, "Severe"),
]

# CPCB's published "Associated Health Impacts", quoted from the National Air
# Quality Index (2014) category table.
CPCB_HEALTH = {
    "Good": "Minimal impact.",
    "Satisfactory": "May cause minor breathing discomfort to sensitive people.",
    "Moderate": "May cause breathing discomfort to people with lung disease such "
                "as asthma, and discomfort to people with heart disease, children "
                "and older adults.",
    "Poor": "May cause breathing discomfort to people on prolonged exposure, and "
            "discomfort to people with heart disease.",
    "Very Poor": "May cause respiratory illness to the people on prolonged "
                 "exposure. Effect may be more pronounced in people with lung and "
                 "heart diseases.",
    "Severe": "May cause respiratory impact even on healthy people, and serious "
              "health impacts on people with lung/heart disease. The health "
              "impacts may be experienced even during light physical activity.",
}
CPCB_SOURCE = ("Health guidance quoted from the Central Pollution Control Board, "
               "National Air Quality Index (2014), table of AQI categories and "
               "associated health impacts. CPCB calls the 101-200 band "
               "“Moderately Polluted”; shortened to Moderate here.")

# How long a live snapshot is reused before refetching. CPCB publishes roughly
# hourly, so a shorter window would just spend API calls on the same numbers.
LIVE_TTL = 900

# The forecast is published once a day.
FORECAST_TTL = 1800


def aqi_from_pm25(pm25):
    """CPCB AQI and category for a PM2.5 concentration in ug/m3.

    Linear interpolation inside the band that contains the concentration, which
    is the standard sub-index formula:

        AQI = aqi_lo + (aqi_hi - aqi_lo) * (C - conc_lo) / (conc_hi - conc_lo)

    Returns (aqi, category). Concentrations above the top band return 500.
    """
    if pm25 is None or not np.isfinite(pm25):
        return None, None
    c = max(float(pm25), 0.0)
    for lo, hi, alo, ahi, name in CPCB_PM25:
        if c <= hi:
            return int(round(alo + (ahi - alo) * (c - lo) / (hi - lo))), name
    return 500, CPCB_PM25[-1][4]


# Diverging blue <-> red about a neutral grey, centred on the hour's own median
# so the ramp is spent on real differences. The arms are lightness-matched.
DIV_LOW = ["#0d366b", "#1c5cab", "#2a78d6", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]
DIV_MID = "#f0efec"
DIV_HIGH = ["#fbd5d4", "#f4a9a8", "#ec7f7e", "#e34948", "#c73332", "#a02524", "#6b1717"]

SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
       "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_MAX = 100.0

MASK_GREY = [176, 174, 168]
MASK_ALPHA = 70

# Mask-reason layer. Validated as a categorical pair: CVD dE 9.2, normal-vision
# 27.6. Aqua is sub-3:1 on a light surface, so the legend labels both in text.
REASON_COLORS = {1: [27, 175, 122], 2: [235, 104, 52], 3: [140, 138, 132]}

# Plain-language mask groups, for the legend. Not "too far from a monitor":
# error does not track distance (r = -0.02). These cells are unlike anywhere we
# measure.
#
# Group 1 earns its name: a square joins it only when it is short of both
# buildings and road, so a built-up neighbourhood cannot land there on one
# measurement alone. A square is still described by its own measurements rather
# than by its group, via OUT_OF_BAND_WORDS below; these labels group the legend.
REASON_SHORT = {1: "Open land, water or forest",
                2: "Away from the roads and industry our monitors sit near",
                3: "Unlike anywhere we have a monitor"}
REASON_LONG = {
    1: "Every monitor sits in built-up Mumbai. This square has both fewer "
       "mapped buildings and less road around it than any of them - it is sea, "
       "forest or open ground - so there is nothing comparable to estimate "
       "from.",
    2: "This is inhabited ground, but it sits further from a main road or an "
       "industrial area than any of our monitors do. Monitors cluster near "
       "traffic and industry, so quieter neighbourhoods like this one have no "
       "close counterpart in the data.",
    3: "One of the land-use measurements here falls outside the range covered "
       "by all 39 monitors, so an estimate would be a guess.",
}

# What each measurement being outside the monitors' range actually says about a
# square. The mask records which measurements fell outside and on which side,
# so a grey square can be explained by what was measured there rather than by a
# guess at what sort of place it is.
OUT_OF_BAND_WORDS = {
    ("building_density_500m", "below"): "fewer mapped buildings within 500 m than at any monitor",
    ("building_density_500m", "above"): "more mapped buildings within 500 m than at any monitor",
    ("road_density_500m", "below"): "less road within 500 m than at any monitor",
    ("road_density_500m", "above"): "more road within 500 m than at any monitor",
    ("road_density_1km", "below"): "less road within 1 km than at any monitor",
    ("road_density_1km", "above"): "more road within 1 km than at any monitor",
    ("dist_major_road_m", "above"): "farther from a major road than any monitor",
    ("dist_major_road_m", "below"): "closer to a major road than any monitor",
    ("dist_industrial_m", "above"): "farther from industry than any monitor",
    ("dist_industrial_m", "below"): "closer to industry than any monitor",
    ("dist_coast_m", "above"): "farther inland than any monitor",
    ("dist_coast_m", "below"): "closer to the sea than any monitor",
}

# Which measurement leads when several are outside at once. Same precedence the
# mask kinds use: too little built form first, then distance from the traffic
# and industry the monitors sit near.
LEAD_ORDER = ("building_density_500m", "road_density_500m", "road_density_1km",
              "dist_major_road_m", "dist_industrial_m", "dist_coast_m")

# Why being outside that range means no number, said once.
BAND_CONTEXT = (
    "Every monitor stands in dense, built-up Mumbai, nearly all of them close "
    "to traffic or industry, so the range the model was fitted on is narrow. A "
    "square outside it is not necessarily empty ground - it is somewhere the "
    "network holds no counterpart for, and an estimate there would be "
    "extrapolation rather than interpolation. The building count is of mapped "
    "footprints, which under-represent dense informal housing, so a "
    "well-built-up area can read as sparse here.")

# Time-pattern series: palette slots 1 and 2, plus different line styles so the
# distinction never rests on colour alone.
C_MEASURED = "#2a78d6"
C_ESTIMATED = "#eb6834"
C_CITY = "#8c8a84"

FEATHER = 0.10
GRID_DEFAULT = 25

# Session keys for the location feature. The browser rounds the coordinates to
# ~1 km before posting them, so the exact position never reaches the server.
# The rounded point does, because the interpolation runs there.
GEO_KEY = "geo_position"
LOCATE_FLAG = "locate_requested"

st.set_page_config(page_title="Mumbai air quality", layout="wide")


def hex_to_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


DIV_RGB = np.array([hex_to_rgb(h) for h in DIV_LOW + [DIV_MID] + DIV_HIGH], float)
SEQ_RGB = np.array([hex_to_rgb(h) for h in SEQ], float)


def sample(ramp, t):
    pos = np.clip(t, 0, 1) * (len(ramp) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(ramp) - 1)
    f = (pos - lo)[:, None]
    return (ramp[lo] * (1 - f) + ramp[hi] * f).round().astype(int)


def diverging_colors(values, centre, half):
    t = np.clip((np.nan_to_num(values, nan=centre) - centre) / half, -1, 1)
    return sample(DIV_RGB, (t + 1) / 2)


def absolute_colors(values):
    return sample(SEQ_RGB, np.nan_to_num(values, nan=0.0) / SEQ_MAX)


def feather_alpha(n):
    """1 in the interior, tapering to 0 over the outer FEATHER of each axis.

    A hard rectangular edge of colour reads as a rendering bug rather than data.
    """
    d = np.minimum(np.arange(n), n - 1 - np.arange(n)) / max(n - 1, 1)
    f = np.clip(d / FEATHER, 0, 1)
    return np.minimum.outer(f, f).ravel()


# --------------------------------------------------------------------------
# Cache versioning.
#
# Streamlit's caches outlive the code that filled them. A process that is still
# running after a deploy keeps every cached value it already holds, so new page
# code can be served an object built by the previous version - which is exactly
# how this app once ran against a model module that predated a function it had
# started calling, and died with an AttributeError.
#
# So every cached function takes a `version` argument built from the files its
# result depends on: the model source, and the artefacts the model reads. Change
# any of them and the call is a different cache entry rather than a stale hit.
#
# Two rules this depends on, both verified against the installed Streamlit
# rather than assumed:
#   - the key is built from the arguments actually PASSED, so `version` has to
#     be handed over at the call site. A default value is invisible to the
#     cache, and the key would never change.
#   - arguments whose name starts with "_" are deliberately not hashed, so this
#     one must never be renamed to `_version`.
# --------------------------------------------------------------------------
MODEL_SOURCE = ROOT / "model" / "interpolate.py"
LIVE_SOURCE = ROOT / "data" / "live.py"
FORECAST_SOURCE = ROOT / "data" / "forecast_feed.py"
PROCESSED = ROOT / "data" / "processed"

# What a surface, a panel or a model card is computed from. The baked masks are
# in here too: they changed shape once, and cached surfaces built before that
# would have been served without the new per-cell flags.
MODEL_INPUTS = (MODEL_SOURCE,
                PROCESSED / "pm25_clean.parquet",
                PROCESSED / "station_features.parquet",
                PROCESSED / "model_card.json",
                PROCESSED / "feature_bounds.json",
                PROCESSED / "grid_masks.npz")


def fingerprint(*paths):
    """Size and modification time of each path, as one string.

    stat() rather than a content hash: this runs on every rerun and the parquet
    inputs are megabytes. A rewrite with identical bytes costs one needless
    recompute; the opposite mistake serves a stale answer until the process
    restarts. A missing file is itself a version, so the app can still reach
    the error message that explains which file to generate.
    """
    parts = []
    for path in paths:
        try:
            info = path.stat()
            parts.append(f"{path.name}:{info.st_size}:{info.st_mtime_ns}")
        except OSError:
            parts.append(f"{path.name}:missing")
    return "|".join(parts)


# Recomputed on every rerun, because Streamlit re-executes this file top to
# bottom each time. Seven stat() calls.
VERSION = fingerprint(*MODEL_INPUTS)
LIVE_VERSION = f"{VERSION}|{fingerprint(LIVE_SOURCE)}"
FORECAST_VERSION = fingerprint(FORECAST_SOURCE)


@st.cache_resource(show_spinner="Loading map data...")
def _engine(version):
    """The model module, with its KD-trees and model card already warm.

    cache_resource, not cache_data: this holds live scipy KD-trees and a loaded
    module, none of which survive a pickle round trip.
    """
    spec = importlib.util.spec_from_file_location(
        "interpolate", ROOT / "model" / "interpolate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.production()
    # No OSM warm-up: the masks are baked into data/processed/grid_masks.npz.
    if mod.grid_masks() is None:
        raise FileNotFoundError(
            f"{mod.GRID_MASK_PATH.name} is missing - run "
            f"'python model/interpolate.py --masks' to generate it.")
    return mod


# The cached functions keep their private names and the callers keep theirs:
# the version is threaded in here, once per function, rather than at the
# thirty-odd call sites.
def engine():
    return _engine(VERSION)


@st.cache_data(show_spinner=False)
def _panel(version):
    mod = engine()
    wide, feat, _ = mod.load()
    return wide, feat.reset_index()[["station_id", "site", "lat", "lon"]]


def panel():
    return _panel(VERSION)


@st.cache_data(show_spinner=False)
def _model_card(version):
    return json.loads(engine().CARD_PATH.read_text(encoding="utf-8"))


def model_card():
    return _model_card(VERSION)


def cloud_secret(name):
    """A live-feed credential: Streamlit secrets first, then .env.

    st.secrets raises rather than returning empty when no secrets file exists,
    which is the normal case locally, so the lookup is guarded and data/live.py
    falls through to the environment. Only the two live-feed credentials are
    needed in the cloud; OPENAQ_API_KEY belongs to the offline pipeline.
    """
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value) if value else None


@st.cache_data(ttl=LIVE_TTL, show_spinner="Fetching current readings...")
def _live_snapshot(version):
    """Current CPCB readings, refetched at most every LIVE_TTL seconds.

    data/live.py tries data.gov.in first and WAQI second, so both credentials
    are handed over and the result says which source answered.
    """
    spec = importlib.util.spec_from_file_location("live", ROOT / "data" / "live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, st_df = panel()
    # A plain dict, not the dataclass: st.cache_data pickles what it stores, and
    # a class defined in a module loaded by path is not importable by name.
    return dataclasses.asdict(mod.fetch_live(
        st_df, key=cloud_secret("DATAGOV_API_KEY"),
        token=cloud_secret("WAQI_TOKEN")))


def live_snapshot():
    # Keyed on data/live.py as well: the TTL would clear a stale reading
    # eventually, but not a reading fetched by superseded code.
    return _live_snapshot(LIVE_VERSION)


def forecast_feed():
    spec = importlib.util.spec_from_file_location("forecast_feed", FORECAST_SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_data(ttl=FORECAST_TTL, show_spinner=False)
def _forecast(version):
    return forecast_feed().fetch()


@st.cache_data(ttl=FORECAST_TTL, show_spinner=False)
def _second_forecast(version):
    feed = forecast_feed()
    return feed.fetch(feed.SECOND_URL)


def second_forecast():
    return _second_forecast(FORECAST_VERSION)


def forecast():
    # Cached as published; whether it is still current depends on the clock.
    feed, now = forecast_feed(), pd.Timestamp.now(tz="UTC")
    return feed.choose(feed.current(_forecast(FORECAST_VERSION), now),
                       second_forecast(), now)


def _unpack(s):
    return s.lats, s.lons, s.values, s.sigma, s.mask, s.mask_kind, s.meta


@st.cache_data(show_spinner=False)
def _surface(ts_iso, resolution, version):
    return _unpack(engine().predict_surface(pd.Timestamp(ts_iso),
                                            grid_resolution=resolution))


def surface(ts_iso, resolution):
    return _surface(ts_iso, resolution, VERSION)


@st.cache_data(show_spinner=False)
def _surface_from(items, resolution, ts_iso, version):
    """Surface built from an explicit set of readings (the live path).

    `items` is a tuple of (station_id, value) pairs rather than a Series so the
    cache can hash it.
    """
    return _unpack(engine().predict_surface(
        pd.Timestamp(ts_iso), grid_resolution=resolution,
        readings=pd.Series(dict(items), dtype=float)))


def surface_from(items, resolution, ts_iso):
    return _surface_from(items, resolution, ts_iso, VERSION)


def cell_polygons(lats, lons):
    dlat = (lats[1] - lats[0]) / 2 if len(lats) > 1 else 0.01
    dlon = (lons[1] - lons[0]) / 2 if len(lons) > 1 else 0.01
    glon, glat = np.meshgrid(lons, lats)
    return [[[x - dlon, y - dlat], [x + dlon, y - dlat],
             [x + dlon, y + dlat], [x - dlon, y + dlat]]
            for x, y in zip(glon.ravel(), glat.ravel())]


def out_of_band_words(flags):
    """What is outside the monitors' range in one cell, most telling first.

    Empty when the baked mask predates the per-cell flags, which is what the
    callers fall back to the group wording for.
    """
    pairs = engine().out_of_band(int(flags))
    pairs.sort(key=lambda pair: (LEAD_ORDER.index(pair[0])
                                 if pair[0] in LEAD_ORDER else len(LEAD_ORDER)))
    return [OUT_OF_BAND_WORDS[pair] for pair in pairs if pair in OUT_OF_BAND_WORDS]


def contributions(lat, lon, readings, stations, power, top_n=5):
    """Which monitors actually produced this cell's number, and how much.

    These are the IDW weights themselves, renormalised to percentages - the
    arithmetic that made the estimate, not an interpretation of it. Nothing here
    says why the air is dirty; it says where the number came from.
    """
    mod = engine()
    live = stations[stations["station_id"].isin(readings.index)].copy()
    d = mod.haversine_grid_km(np.array([lat]), np.array([lon]),
                              live["lat"].to_numpy(), live["lon"].to_numpy())[0]
    w = 1.0 / np.maximum(d, mod.MIN_DIST_KM) ** power
    live["km"] = d
    live["weight"] = 100 * w / w.sum()
    live["reading"] = live["station_id"].map(readings).astype(float)
    ranked = live.sort_values("weight", ascending=False)
    top = ranked.head(top_n)
    # How much of the answer the shown rows account for. At power 0.5 the
    # weighting is flat, so the top five carry only ~25-35% of it.
    return top, float(top["weight"].sum()), len(ranked)


@st.cache_data(show_spinner=False)
def _time_axes(version):
    """Local-time labels for every hour in the panel, plus the citywide mean."""
    wide, _ = panel()
    ist = wide.index.tz_convert(TZ)
    city = np.nanmean(wide.to_numpy(dtype=float), axis=1)
    return (pd.DataFrame({"hour": ist.hour, "month": ist.strftime("%Y-%m"),
                          "dow": ist.dayofweek}, index=range(len(wide))), city)


def time_axes():
    return _time_axes(VERSION)


@st.cache_data(show_spinner=False)
def _cell_history(lat, lon, power, version):
    """The full interpolated history for one cell, all 12k hours.

    No sampling and nothing precomputed: a cell's distances to the monitors are
    fixed, so the whole series is one matrix product against the panel rather
    than 12,294 separate surfaces. It costs about 7 ms.
    """
    wide, stations = panel()
    V = wide.to_numpy(dtype=float)
    avail = ~np.isnan(V)
    d = engine().haversine_grid_km(np.array([lat]), np.array([lon]),
                                   stations["lat"].to_numpy(),
                                   stations["lon"].to_numpy())[0]
    w = 1.0 / np.maximum(d, engine().MIN_DIST_KM) ** power
    den = avail @ w
    num = (np.nan_to_num(V) * avail) @ w
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def cell_history(lat, lon, power):
    return _cell_history(lat, lon, power, VERSION)


@st.cache_data(show_spinner=False)
def _monitor_history(station_id, version):
    wide, _ = panel()
    return wide[station_id].to_numpy(dtype=float)


def monitor_history(station_id):
    return _monitor_history(station_id, VERSION)


def diurnal(values, hours):
    """Mean by hour of day, as a 24-long array with gaps as NaN."""
    out = np.full(24, np.nan)
    g = pd.Series(values).groupby(hours).mean()
    out[g.index.to_numpy()] = g.to_numpy()
    return out


def shape_of(profile):
    """A profile with its level and amplitude removed - what is left is shape."""
    d = profile - np.nanmean(profile)
    sd = np.nanstd(d)
    return d / sd if sd > 0 else d


def cell_index(lat, lon, lats, lons):
    """Flat index of the grid cell containing a point, matching the ravel order."""
    i = int(np.argmin(np.abs(np.asarray(lats) - lat)))
    j = int(np.argmin(np.abs(np.asarray(lons) - lon)))
    return i * len(lons) + j


def km_outside(lat, lon, bbox):
    """How far a point sits outside the mapped rectangle, in km. 0 when inside."""
    lon_min, lat_min, lon_max, lat_max = bbox
    dlat = max(lat_min - lat, 0.0, lat - lat_max)
    dlon = max(lon_min - lon, 0.0, lon - lon_max)
    return float(np.hypot(dlat * 111.0,
                          dlon * 111.0 * np.cos(np.radians(lat))))


def swatch(color, label):
    c = f"rgb({color[0]},{color[1]},{color[2]})"
    return (f'<span style="display:inline-block;width:14px;height:14px;'
            f'background:{c};vertical-align:-2px;border-radius:2px"></span> {label}')


# ---------------------------------------------------------------- load
t_start = time.perf_counter()

try:
    wide, stations = panel()
    card = model_card()
except (SystemExit, FileNotFoundError) as e:
    st.error(str(e))
    st.stop()

local_index = wide.index.tz_convert(TZ)
first, last = local_index.min(), local_index.max()

# Readings sit on the UTC hour and IST is UTC+5:30, so the slider's IST hour is
# floored to the UTC hour containing it, as predict_surface does internally.
# The caption prints the timestamp actually drawn.
live_utc = wide.index[wide.notna().any(axis=1).to_numpy()]
latest = live_utc.max().tz_convert(TZ) + pd.Timedelta(minutes=30)

st.sidebar.title("Mumbai air quality")
st.sidebar.caption(f"{len(stations)} monitors across the metro region")

history = st.sidebar.toggle(
    "Browse history", value=False,
    help="Off shows current conditions. On lets you pick any past date and hour.")

if history:
    date = st.sidebar.date_input("Date", value=latest.date(),
                                 min_value=first.date(), max_value=last.date())
    hour = st.sidebar.slider("Hour (IST)", 0, 23, int(latest.hour))
else:
    date, hour = latest.date(), int(latest.hour)

scale = st.sidebar.radio(
    "Colour scale", ["Compare across the city", "Absolute AQI scale"],
    help="Comparing centres the colours on the citywide middle of whatever is "
         "shown, so you can see which areas are better or worse than the rest. "
         "Absolute fixes the scale so colours mean the same thing every time.")
explain = st.sidebar.toggle("Show why grey areas are grey", value=False)
resolution = st.sidebar.select_slider("Map detail", [15, 25, 40, 60],
                                      value=GRID_DEFAULT)

st.sidebar.divider()
if st.session_state.get(LOCATE_FLAG):
    if st.sidebar.button("Clear my location", width="stretch"):
        # Drop the flag and the component's stored value; nothing else held it.
        st.session_state.pop(LOCATE_FLAG, None)
        st.session_state.pop(GEO_KEY, None)
        st.rerun()
elif st.sidebar.button("Use my location", width="stretch"):
    st.session_state[LOCATE_FLAG] = True
    st.rerun()
st.sidebar.caption("Your location is only used to find your area on the map "
                   "and is never saved.")

# ---------------------------------------------------------------- location
# Asked for only when the button is pressed, and a denial arrives as data.
#
# The rounding happens in the browser, in this expression, not in Python: the
# exact reading is rounded to two decimals (~1 km, finer than the grid cell it
# picks) in the page that produced it, and only the rounded point is ever
# posted back to the server. The browser's own accuracy figure is dropped with
# it - it describes a precision nobody here holds any more.
#
# Why an expression instead of the library's get_geolocation(): that helper
# evaluates getLocation() and returns its whole position object, exact
# coordinates included. Wrapping it is what keeps the full-precision values
# inside the browser. The component evaluates this with eval() and resolves a
# promise if it gets one, so a .then chain is a valid expression here. The
# error shape is passed through untouched.
GEO_JS = """getLocation().then(p => (p && p.coords) ? {coords: {
    latitude: Number(p.coords.latitude.toFixed(2)),
    longitude: Number(p.coords.longitude.toFixed(2))}} : p)"""

geo = None
if st.session_state.get(LOCATE_FLAG):
    from streamlit_js_eval import streamlit_js_eval

    pos = streamlit_js_eval(js_expressions=GEO_JS, key=GEO_KEY)
    if pos is None:
        geo = {"state": "waiting"}
    elif isinstance(pos, dict) and pos.get("error"):
        err = pos["error"]
        geo = {"state": "denied" if err.get("code") == 1 else "unavailable",
               "message": str(err.get("message") or "")}
    elif isinstance(pos, dict) and pos.get("coords"):
        # Already rounded by the time it arrives; nothing to do but read it.
        c = pos["coords"]
        geo = {"state": "ok", "lat": float(c["latitude"]),
               "lon": float(c["longitude"])}
    else:
        geo = {"state": "unavailable", "message": "no position returned"}

# ---------------------------------------------------------------- source
# Live by default. If the feed's readings are hours old, draw those and date
# them; if it has none within a day, drop to the newest stored hour and say so
# rather than rendering nothing.
snap, live_ok, stale, fallback_reason = None, False, False, None
if not history:
    snap = live_snapshot()
    live_ok = snap["ok"]
    if not live_ok:
        stale = snap["stale"]
        fallback_reason = snap["error"]
from_feed = live_ok or stale

# One station value does not mean the same thing in all three modes, and the
# deployed app is on the one that is easiest to get wrong:
#
#   data.gov.in  CPCB's rolling 24-hour average, the window its AQI is defined
#                on (the same record carries the min and max across it)
#   WAQI         a single hour, stamped per station
#   history      hourly means from OpenAQ
#
# data.gov.in blocks Streamlit Cloud, so the deployed app is always on WAQI and
# must not call those readings day averages. live.py reports which it is rather
# than the app guessing from the source string.
rolling_24h = bool(from_feed and snap["rolling_24h"])
period_phrase = ("this 24-hour average" if rolling_24h
                 else "that hour" if stale else "this hour")

# The technical panel's sentence on what the drawn numbers cover. Written per
# source so the 24-hour description is never attached to hourly values.
if rolling_24h:
    window_note = ("These figures come from data.gov.in, which publishes that "
                   "24-hour average with the min and max across the window "
                   "alongside it, so they sit on CPCB's own window.")
elif from_feed:
    window_note = ("These figures come from the WAQI fallback, which stamps a "
                   "single hour per station, so they apply CPCB's breakpoints "
                   "to one hour and move around more than a daily number does.")
else:
    window_note = ("These figures come from the stored history, which is "
                   "hourly means, so they apply CPCB's breakpoints to one hour "
                   "and move around more than a daily number does.")

t_surface = time.perf_counter()
if from_feed:
    ts = snap["observed_at"] or pd.Timestamp.now(tz="UTC").floor("h")
    lats, lons, values, sigma, mask, kind, meta = surface_from(
        tuple(sorted(snap["readings"].items())), resolution, ts.isoformat())
else:
    ts = pd.Timestamp(datetime.combine(date, dtime(hour)),
                      tz=TZ).tz_convert("UTC").floor("h")
    lats, lons, values, sigma, mask, kind, meta = surface(ts.isoformat(), resolution)
t_surface = time.perf_counter() - t_surface

if meta["n_stations"] == 0:
    same_day = local_index[(local_index.date == date)
                           & wide.notna().any(axis=1).to_numpy()]
    hint = (f"Hours with readings on {date:%d %b}: "
            + ", ".join(f"{h:02d}" for h in sorted({t.hour for t in same_day}))
            if len(same_day) else f"No monitor reported at all on {date:%d %b}.")
    st.warning(f"No monitor reported for {date:%d %b %Y} {hour:02d}:00. {hint}")
    st.stop()

flat_v, flat_s = values.ravel(), sigma.ravel()
flat_m, flat_k = mask.ravel(), kind.ravel()
# Which measurements put each masked cell outside the band. Defaulted rather
# than required: a mask file baked before these existed still renders, falling
# back to the group wording.
flat_f = np.asarray(meta.get("mask_flags",
                             np.zeros(flat_v.size, dtype=np.int16))).ravel()
readings = (snap["readings"].dropna() if from_feed
            else (wide.loc[ts].dropna() if ts in wide.index
                  else pd.Series(dtype=float)))

# Centre on the median of the cells drawn, not of the reporting monitors: the
# monitor median can leave 98% of the map on one side of the ramp.
inrange = flat_v[~flat_m]
centre = float(np.median(inrange)) if inrange.size else float(readings.median())
half = max(float(np.percentile(np.abs(inrange - centre), 95)) if inrange.size else 0.0, 2.0)
station_median = float(readings.median())
centre_aqi, centre_cat = aqi_from_pm25(centre)

relative = scale.startswith("Compare")
colors = diverging_colors(flat_v, centre, half) if relative else absolute_colors(flat_v)
alpha = (175 * feather_alpha(len(lats))).round().astype(int)
fill = np.column_stack([colors, alpha])

if explain:
    fill[:, :3] = 232
    fill[:, 3] = (alpha * 0.45).astype(int)
    for k, rgb in REASON_COLORS.items():
        hit = flat_k == k
        fill[hit, :3] = rgb
        fill[hit, 3] = (alpha[hit] * 0.85).astype(int)
else:
    fill[flat_m, :3] = MASK_GREY
    fill[flat_m, 3] = (alpha[flat_m] * (MASK_ALPHA / 175)).astype(int)

# deck.gl escapes values put into a tooltip template, so these fields are
# plain text and the structure lives in the template below.
glon, glat = np.meshgrid(lons, lats)
rows = []
for v, sd, m, k, f in zip(flat_v, flat_s, flat_m, flat_k, flat_f):
    aqi, cat = aqi_from_pm25(v)
    if m:
        # The measurement, not the group: the group can call a built-up
        # neighbourhood open land, and the tooltip is where that was read.
        words = out_of_band_words(f)
        lead = words[0][0].upper() + words[0][1:] if words else REASON_SHORT[int(k)]
        extra = (f"and {len(words) - 1} other measurement"
                 f"{'s' if len(words) > 2 else ''} outside the range"
                 if len(words) > 1 else "")
        rows.append(("No estimate here", lead, extra,
                     "Click the square to see why"))
    else:
        rows.append((f"AQI {aqi} - {cat}", f"{v:.0f} ug/m3 PM2.5",
                     f"could be {sd:.0f} higher or lower",
                     "Click the square for where this comes from"))

cells = pd.DataFrame({
    "polygon": cell_polygons(lats, lons),
    "fill": [list(map(int, c)) for c in fill],
    "idx": np.arange(len(flat_v)),
    "lat": glat.ravel(), "lon": glon.ravel(),
    "title": [r[0] for r in rows], "line2": [r[1] for r in rows],
    "line3": [r[2] for r in rows], "line4": [r[3] for r in rows],
})

# Resolve the position to a grid cell now that the grid exists. Anything that
# is not a usable in-bbox point becomes a status the panel explains in words.
located = None
if geo is not None:
    if geo["state"] == "ok":
        bbox = engine().grid_masks()["bbox"]
        out_km = km_outside(geo["lat"], geo["lon"], bbox)
        if out_km > 0:
            located = {"state": "outside", "km": out_km,
                       "lat": geo["lat"], "lon": geo["lon"]}
        else:
            located = {"state": "inside",
                       "idx": cell_index(geo["lat"], geo["lon"], lats, lons),
                       "lat": geo["lat"], "lon": geo["lon"]}
    else:
        located = dict(geo)

# ---------------------------------------------------------------- monitors
pts = stations.copy()
pts["value"] = pts["station_id"].map(readings).astype(float)
live = pts["value"].notna()
vals = pts["value"].to_numpy()
pts["fill"] = [list(map(int, c)) + [255] for c in
               (diverging_colors(vals, centre, half) if relative else absolute_colors(vals))]
pts.loc[~live, "fill"] = pd.Series([[140, 138, 132, 90]] * int((~live).sum()),
                                   index=pts.index[~live])
p_title, p2 = [], []
for v in vals:
    if np.isfinite(v):
        aqi, cat = aqi_from_pm25(v)
        p_title.append(f"AQI {aqi} - {cat}")
        p2.append(f"{v:.0f} ug/m3 PM2.5 - measured here")
    else:
        p_title.append("Monitor offline")
        p2.append("no reading")
pts["title"], pts["line2"] = p_title, p2
pts["line3"] = pts["site"]
pts["line4"] = "Government monitoring station"

# ---------------------------------------------------------------- status
if live_ok:
    age_min = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    st.success(
        f"**Live** - {snap['n_reporting']} of {snap['n_total']} monitors reporting, "
        f"published {ts.tz_convert(TZ):%H:%M} "
        f"({'just now' if age_min < 5 else f'{age_min:.0f} min ago'}). "
        + (f"Each monitor value is a rolling 24-hour average, not a single "
           f"hour. " if rolling_24h else
           f"Each monitor value is a single-hour reading. ")
        + f"Source: {snap['source']}.")
elif stale:
    age_h = round((pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 3600)
    st.warning(
        f"Showing the last available readings, from {ts.tz_convert(TZ):%H:%M} "
        f"({age_h} hours ago). Monitors often go quiet overnight; live data "
        f"returns when they report again. "
        f"{snap['n_reporting']} of {snap['n_total']} monitors have a reading. "
        + (f"Each monitor value is a rolling 24-hour average, not a single "
           f"hour. " if rolling_24h else
           f"Each monitor value is a single-hour reading. ")
        + f"Source: {snap['source']}.")
elif history:
    st.info(f"**Browsing history** - showing "
            f"{ts.tz_convert(TZ):%d %b %Y, %H:%M}. Turn off *Browse history* in "
            f"the sidebar to return to current conditions.")
else:
    st.warning(
        f"**Live readings unavailable.** {fallback_reason}. Showing the most "
        f"recent readings we hold instead, from "
        f"{ts.tz_convert(TZ):%d %b %Y, %H:%M}."
        + (f"\n\n{snap['hint']}" if snap and snap.get("hint") else ""))
# WAQI's terms require the attribution to appear wherever its data is shown.
if from_feed and snap.get("attribution"):
    st.caption(snap["attribution"])

# ---------------------------------------------------------------- forecast
# Version B of scripts/17_forecast.py, issued daily by scripts/19. A citywide
# daily mean, which is the window CPCB's AQI is defined on.
LEAD_NAMES = {"first": "first model", "second": "second model",
              "average": "average of the two"}
outlook = None if history else forecast()
if outlook and outlook["ok"]:
    # The first model keeps its own published test.
    contested = outlook.get("lead", "first") != "first"
    o_test = outlook["test"] if contested else {"days": 72, "mae": 7.5, "gain": 0.198}
    o_report = "contest_backtest" if contested else "forecast"
    # From the rounded number, so the category always matches what is printed.
    o_aqi, o_cat = aqi_from_pm25(round(outlook["value"]))
    with st.container(border=True):
        st.markdown(
            f"**{outlook['label']}, {outlook['day']:%a %d %b}: around "
            f"{outlook['value']:.0f} ug/m3 PM2.5 on average across the city** "
            f"(AQI {o_aqi}, {o_cat}). Likely between {outlook['low']:.0f} and "
            f"{outlook['high']:.0f}.")
        st.caption(
            f"One number for the whole city, not for your area. Made from "
            f"monitor readings up to {outlook['readings_to']:%d %b} and the "
            f"weather forecast. In a test on {o_test['days']} days it was off by "
            f"{o_test['mae']:.1f} ug/m3 on average, {100 * o_test['gain']:.0f}% "
            f"better than assuming nothing changes. Weather data "
            f"by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0). "
            f"[How it was tested](https://github.com/yash-agx/mumbai-air-quality"
            f"/blob/main/reports/{o_report}.md)")
        if outlook.get("contest"):
            n = outlook["contest"]
            st.caption(
                f"**Two-model contest.** First model {n['first']:.0f}, second model "
                f"{n['second']:.0f}, average of the two {n['average']:.0f} ug/m3. "
                f"The number at the top is from the {LEAD_NAMES[outlook['lead']]}. "
                f"Real readings up to 31 March 2027 decide the final result. "
                f"[The rules](https://github.com/yash-agx/mumbai-air-quality"
                f"/blob/main/reports/preregistration_contest.md)")
elif outlook:
    st.caption(f"No citywide forecast for {outlook['day']:%a %d %b}: "
               f"{outlook['reason']}.")

# Back-test numbers from reports/contest_backtest.md. Tomorrow's second number
# is not shown until that model has earned it.
CONTEST = {"No change (tomorrow = latest day)": 9.40, "First model (used above)": 7.54,
           "Second model": 7.60, "Average of the two": 6.74}
if not history:
    with st.expander("Two forecast models, one city: which is better?"):
        st.markdown(
            "Two models were built separately. One asks how tomorrow will differ "
            "from the latest day. The other looks for past days with similar "
            "weather. Both were tested on the same 72 days that neither had seen.")
        st.markdown("| Forecast | Average miss (ug/m3) |\n|---|---:|\n" + "\n".join(
            f"| {k} | {v:.2f} |" for k, v in CONTEST.items()))
        st.caption(
            "Lower is better. The gaps between the bottom three are too small to "
            "call, so the first model stays. The deciding round is live, from "
            "20 December 2026 to 31 March 2027, and the winner takes over this "
            "forecast. [Rules](https://github.com/yash-agx/mumbai-air-quality/blob/"
            "main/reports/preregistration_contest.md) and [results](https://github."
            "com/yash-agx/mumbai-air-quality/blob/main/reports/contest_backtest.md)")

# ---------------------------------------------------------------- explainer
_when = (f"24-hour average to {ts.tz_convert(TZ):%H:%M}" if rolling_24h
         else f"latest reading {ts.tz_convert(TZ):%H:%M}" if live_ok
         else f"last available reading {ts.tz_convert(TZ):%H:%M}" if stale
         else f"{ts.tz_convert(TZ):%d %b %Y, %H:%M}")
st.markdown(f"#### Air quality across Mumbai, {_when}")
if relative:
    # Plain markdown, no inline HTML: a <span> mid-paragraph is escaped and
    # printed as literal tags, unlike the block-level <div> in the legend.
    st.markdown(
        f"Colours compare each area with the citywide middle for "
        f"{period_phrase} "
        f"(**AQI {centre_aqi}, {centre_cat}**). **Blue is cleaner** than the "
        f"rest of the city, **red is dirtier**. Grey areas are ones we cannot "
        f"put a number on, because they look nothing like anywhere we have a "
        f"monitor.")
else:
    st.markdown(
        "Darker blue means more PM2.5 on a fixed scale, so a colour means the "
        "same thing at every hour. Grey areas are ones we cannot put a number "
        "on, because they look nothing like anywhere we have a monitor.")

# ---------------------------------------------------------------- map
map_layers = []
if located is not None and located["state"] == "inside":
    # The square, not a point. A dot would draw the eye to a position the app
    # does not have: the coordinates behind it are rounded to about a
    # kilometre, and what is actually known is which cell they land in. The
    # outline claims exactly that much and no more.
    here = pd.DataFrame([{"polygon": cells["polygon"].iloc[located["idx"]]}])
    # Two rings, the pale one underneath: a single dark outline disappears
    # against the darkest steps of either ramp, and a single white one against
    # the palest. Not pickable, so the cell's own tooltip still comes through.
    for colour, width in (([255, 255, 255], 6), ([11, 11, 11], 2)):
        map_layers.append(
            pdk.Layer("PolygonLayer", here, id=f"here_{width}",
                      get_polygon="polygon", filled=False, stroked=True,
                      get_line_color=colour, line_width_min_pixels=width,
                      pickable=False))

deck = pdk.Deck(
    layers=[
        pdk.Layer("PolygonLayer", cells, id="cells", get_polygon="polygon",
                  get_fill_color="fill", stroked=False, pickable=True,
                  auto_highlight=True),
        # White ring so a monitor stays legible against the darkest ramp steps.
        pdk.Layer("ScatterplotLayer", pts, id="monitors", get_position=["lon", "lat"],
                  get_fill_color="fill", get_line_color=[255, 255, 255],
                  line_width_min_pixels=2, stroked=True, radius_min_pixels=6,
                  radius_max_pixels=9, get_radius=200, pickable=True,
                  auto_highlight=True),
    ] + map_layers,
    initial_view_state=pdk.ViewState(latitude=19.12, longitude=72.95, zoom=9.2),
    map_style="light",
    tooltip={"html": "<div style='font-weight:600;margin-bottom:2px'>{title}</div>"
                     "<div>{line2}</div><div>{line3}</div>"
                     "<div style='opacity:.7;margin-top:3px'>{line4}</div>",
             "style": {"backgroundColor": "#0b0b0b", "color": "#fff",
                       "fontSize": "12px", "padding": "8px", "borderRadius": "4px"}},
)
event = st.pydeck_chart(deck, height=560, on_select="rerun",
                        selection_mode="single-object", key="map")

# ---------------------------------------------------------------- legend
if explain:
    counts, total = meta["mask_reasons"], values.size
    parts = [swatch(REASON_COLORS[k], f"{REASON_SHORT[k]} ({100 * counts[n] / total:.0f}%)")
             for k, n in ((1, "_empty"), (2, "_remote"), (3, "_other")) if counts[n]]
    st.markdown(" &nbsp;&nbsp; ".join(parts)
                + "<br/><span style='color:#52514e'>Pale squares are ones we can "
                  "estimate. The orange group is the one worth knowing about: "
                  "built-up neighbourhoods that simply have no monitor like "
                  "them. Click any grey square to see which measurement put it "
                  "outside the range.</span>", unsafe_allow_html=True)
elif relative:
    bar = "".join(f'<span style="display:inline-block;width:19px;height:12px;'
                  f'background:{c}"></span>' for c in DIV_LOW + [DIV_MID] + DIV_HIGH)
    lo_a, _ = aqi_from_pm25(max(centre - half, 0))
    hi_a, _ = aqi_from_pm25(centre + half)
    st.markdown(
        f'<div style="font-size:13px">{bar}<br/><span style="color:#52514e">'
        f'AQI {lo_a} &nbsp;&larr; cleaner &nbsp;&nbsp;'
        f'<b>citywide middle: AQI {centre_aqi}</b>'
        f'&nbsp;&nbsp; dirtier &rarr;&nbsp; AQI {hi_a}</span> &nbsp;&nbsp;'
        + swatch(MASK_GREY, "No estimate") + '</div>', unsafe_allow_html=True)
else:
    bar = "".join(f'<span style="display:inline-block;width:20px;height:12px;'
                  f'background:{c}"></span>' for c in SEQ)
    st.markdown(f'<div style="font-size:13px">{bar} &nbsp;cleaner &rarr; dirtier'
                f' &nbsp;&nbsp;{swatch(MASK_GREY, "No estimate")}</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- why panel
st.divider()
# Streamlit hands back an attribute-dict; accept plain-dict access too so the
# panel does not depend on which of the two a given version returns.
picked = None
sel = getattr(event, "selection", None)
if sel is None and isinstance(event, dict):
    sel = event.get("selection")
if sel:
    objs = (sel.get("objects") if hasattr(sel, "get") else None) or {}
    for layer in ("cells", "monitors"):
        if objs.get(layer):
            picked = (layer, objs[layer][0])
            break

def cell_estimate(i, cell_lat, cell_lon):
    """The estimate, health guidance and provenance for one grid cell.

    Shared by the map-click path and the my-location path so both give the same
    answer in the same words.
    """
    v, sd = flat_v[i], flat_s[i]
    masked, k = bool(flat_m[i]), int(flat_k[i])
    aqi, cat = aqi_from_pm25(v)

    if masked:
        words = out_of_band_words(flat_f[i])
        if words:
            st.warning(f"**No estimate here.** Against the 39 monitors, this "
                       f"square has {'; '.join(words)}.\n\n{BAND_CONTEXT}")
        else:
            st.warning(f"**No estimate here - {REASON_SHORT[k].lower()}.**\n\n"
                       f"{REASON_LONG[k]}")
        # A refusal alone is unhelpful, so offer the nearest real reading,
        # labelled as a reading rather than an estimate for this square.
        near, _, _ = contributions(cell_lat, cell_lon, readings, stations,
                                   card["idw_power"], top_n=1)
        if len(near):
            r = near.iloc[0]
            n_aqi, n_cat = aqi_from_pm25(r["reading"])
            st.markdown(
                f"The nearest monitor is **{r['site']}**, {r['km']:.1f} km away, "
                f"reading **AQI {n_aqi} - {n_cat}** "
                f"({r['reading']:.0f} ug/m3). That is a measurement at the "
                f"monitor, not an estimate for this square.")
            st.caption(CPCB_SOURCE)
        return

    diff = v - centre
    if abs(diff) < 1:
        comparison = f"about the same as the citywide middle for {period_phrase}"
    else:
        comparison = (f"{abs(diff):.0f} ug/m3 "
                      f"{'dirtier' if diff > 0 else 'cleaner'} than the "
                      f"citywide middle for {period_phrase}")
    st.markdown(
        f"**AQI {aqi} - {cat}** &nbsp;·&nbsp; {v:.0f} ug/m3 PM2.5, "
        f"could be {sd:.0f} higher or lower.\n\n"
        f"That is {comparison} (AQI {centre_aqi}, {centre_cat}).\n\n"
        f"**Health guidance ({cat}):** {CPCB_HEALTH[cat]}")
    st.caption(CPCB_SOURCE)

    con, share, n_all = contributions(cell_lat, cell_lon, readings, stations,
                                      card["idw_power"])
    st.markdown("**Which monitors this number came from**")
    st.dataframe(pd.DataFrame({
        "Monitor": con["site"],
        "Distance": con["km"].map("{:.1f} km".format),
        "Its reading": [f"{r:.0f} ug/m3 (AQI {aqi_from_pm25(r)[0]})"
                        for r in con["reading"]],
        "Share of this estimate": con["weight"].map("{:.1f}%".format),
    }), hide_index=True, width="stretch")
    st.markdown(
        f"These {len(con)} monitors together account for **{share:.0f}%** of "
        f"the estimate. The other {n_all - len(con)} reporting monitors make "
        f"up the remaining {100 - share:.0f}% in smaller shares - the "
        f"calculation spreads weight deliberately widely, which is why this "
        f"map stays close to a citywide average.")
    st.caption(
        "These shares are the actual weights used in the calculation. They "
        "show where the number came from, not what caused the pollution: "
        "our own testing found road, building and industry data do not "
        "explain why one area differs from another.")


# The located cell takes the panel when there is one; a map click still works
# and is what the panel falls back to.
if located is not None:
    st.markdown("#### Air quality where you are")
    state = located["state"]
    if state == "waiting":
        st.info("Waiting for your browser to share a location. If nothing "
                "happens, your browser may be blocking it - the map and "
                "everything else still work.")
    elif state == "denied":
        st.info("Location permission was declined, so nothing has changed. "
                "Click any square on the map to get the same estimate for a "
                "place of your choosing.")
    elif state == "unavailable":
        st.info(f"Your browser could not provide a location"
                f"{' (' + located['message'] + ')' if located.get('message') else ''}. "
                f"This happens on desktops without GPS or on an insecure "
                f"connection. Click any square on the map instead.")
    elif state == "outside":
        st.warning(
            f"**You are about {located['km']:.0f} km outside the area this map "
            f"covers.** It spans the Mumbai metropolitan region only, so there "
            f"is no estimate for where you are - a number here would be made "
            f"up rather than interpolated.")
    else:
        cell_lat = float(lats[located["idx"] // len(lons)])
        cell_lon = float(lons[located["idx"] % len(lons)])
        cell_estimate(located["idx"], cell_lat, cell_lon)
        st.caption(
            f"Matched to a {meta['cell_km']:.1f} km square near you. Your "
            f"browser rounds your coordinates to about a kilometre before "
            f"sending them, so your exact position never leaves your device. "
            f"The rounded point reaches this app's server, because the "
            f"estimate is computed there, and it is used to pick a square and "
            f"nothing else: it is not saved, logged, or put in the page "
            f"address, and it is gone when you close the tab.")
    st.divider()

if picked is None:
    if located is None:
        st.markdown("#### Why this number?")
        st.markdown("Click any square or monitor on the map to see exactly "
                    "which monitors produced its estimate.")
elif picked[0] == "monitors":
    obj = picked[1]
    st.markdown(f"#### {obj.get('line3', 'This monitor')}")
    v = obj.get("value")
    if v is None or not np.isfinite(float(v)):
        st.info("This monitor did not report a reading.")
    else:
        aqi, cat = aqi_from_pm25(float(v))
        st.markdown(f"**AQI {aqi} - {cat}** &nbsp;·&nbsp; {float(v):.0f} ug/m3 PM2.5")
        st.markdown(f"This is a **measured** reading, not an estimate. "
                    f"**Health guidance ({cat}):** {CPCB_HEALTH[cat]}")
        st.caption(CPCB_SOURCE)
else:
    obj = picked[1]
    st.markdown("#### Why this number?")
    cell_estimate(int(obj["idx"]), float(obj["lat"]), float(obj["lon"]))


# ---------------------------------------------------------------- time patterns
# The located cell takes priority over a map click; both give a grid index.
focus = None
if located is not None and located["state"] == "inside":
    fi = located["idx"]
    focus = (fi, float(lats[fi // len(lons)]), float(lons[fi % len(lons)]),
             "your location")
elif picked is not None and picked[0] == "cells":
    fi = int(picked[1]["idx"])
    focus = (fi, float(picked[1]["lat"]), float(picked[1]["lon"]),
             "the selected square")


def pattern_figure(x, series, xlabel, ylabel="PM2.5 (ug/m3)", kind="line"):
    fig = go.Figure()
    for name, y, colour, dash, width in series:
        if y is None:
            continue
        if kind == "bar":
            fig.add_bar(x=x, y=y, name=name, marker_color=colour, opacity=0.85)
        else:
            fig.add_scatter(x=x, y=y, name=name, mode="lines",
                            line=dict(color=colour, dash=dash, width=width))
    fig.update_layout(
        height=330, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title=xlabel, yaxis_title=ylabel,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e8e7e3"))
    return fig


with st.expander("Time patterns at this place", expanded=False):
    if focus is None:
        st.markdown("Click a square on the map, or use your location, to see how "
                    "the air there changes through the day and the year.")
    else:
        fi, f_lat, f_lon, f_label = focus
        axes, city = time_axes()
        near, _, _ = contributions(f_lat, f_lon, readings, stations,
                                   card["idw_power"], top_n=1)
        est = cell_history(round(f_lat, 4), round(f_lon, 4), card["idw_power"])
        has_monitor = len(near) > 0
        if has_monitor:
            mrow = near.iloc[0]
            meas = monitor_history(int(mrow["station_id"]))
            m_name = f"{mrow['site']} ({mrow['km']:.1f} km away)"
        else:
            meas, m_name = None, None

        st.caption(
            "Solid blue is **measured** at the nearest monitor"
            + (f", {m_name}" if has_monitor else "")
            + f". Dashed orange is the **estimate** for {f_label}, which is "
            + "calculated, not observed. Grey is the average across all monitors.")

        tabs = st.tabs(["Hour of day", "Season", "Day of week", "Shape comparison"])
        d_meas = diurnal(meas, axes["hour"]) if has_monitor else None
        d_est = diurnal(est, axes["hour"])
        d_city = diurnal(city, axes["hour"])

        with tabs[0]:
            st.plotly_chart(pattern_figure(
                list(range(24)),
                [("Nearest monitor - MEASURED", d_meas, C_MEASURED, "solid", 2.5),
                 ("This square - ESTIMATED", d_est, C_ESTIMATED, "dash", 2.5),
                 ("All monitors - average", d_city, C_CITY, "dot", 1.5)],
                "Hour of day (IST)"), width="stretch")
            if has_monitor:
                peak, trough = int(np.nanargmax(d_meas)), int(np.nanargmin(d_meas))
                st.markdown(
                    f"Measured here, the air is dirtiest around **{peak:02d}:00** "
                    f"and cleanest around **{trough:02d}:00**, a swing of "
                    f"**{np.nanmax(d_meas) - np.nanmin(d_meas):.0f} ug/m3**.")

        with tabs[1]:
            months = sorted(axes["month"].unique())

            def by_month(v):
                if v is None:
                    return None
                return (pd.Series(v).groupby(axes["month"]).mean()
                        .reindex(months).to_numpy())

            st.plotly_chart(pattern_figure(
                months,
                [("Nearest monitor - MEASURED", by_month(meas), C_MEASURED, "solid", 2.5),
                 ("This square - ESTIMATED", by_month(est), C_ESTIMATED, "dash", 2.5),
                 ("All monitors - average", by_month(city), C_CITY, "dot", 1.5)],
                "Month"), width="stretch")
            st.markdown(
                "Mumbai's pollution season runs roughly November to February. "
                "The monsoon months wash the air clean and show as the trough.")

        with tabs[2]:
            names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

            def by_dow(v):
                if v is None:
                    return None
                return (pd.Series(v).groupby(axes["dow"]).mean()
                        .reindex(range(7)).to_numpy())

            b_meas, b_est = by_dow(meas), by_dow(est)
            st.plotly_chart(pattern_figure(
                names,
                [("Nearest monitor - MEASURED", b_meas, C_MEASURED, "solid", 2.5),
                 ("This square - ESTIMATED", b_est, C_ESTIMATED, "dash", 2.5),
                 ("All monitors - average", by_dow(city), C_CITY, "dot", 1.5)],
                "Day of week", kind="bar"), width="stretch")
            if has_monitor:
                wd, we = float(np.nanmean(b_meas[:5])), float(np.nanmean(b_meas[5:]))
                st.markdown(
                    f"Measured: weekdays average **{wd:.1f} ug/m3**, weekends "
                    f"**{we:.1f}** - a difference of **{wd - we:+.1f} ug/m3** "
                    f"({100 * (wd - we) / we:+.0f}%).")

        with tabs[3]:
            st.plotly_chart(pattern_figure(
                list(range(24)),
                [("Nearest monitor - MEASURED",
                  shape_of(d_meas) if has_monitor else None, C_MEASURED, "solid", 2.5),
                 ("This square - ESTIMATED", shape_of(d_est), C_ESTIMATED, "dash", 2.5),
                 ("All monitors - average", shape_of(d_city), C_CITY, "dot", 1.5)],
                "Hour of day (IST)", ylabel="Shape (level and swing removed)"),
                width="stretch")

            r_est = float(np.corrcoef(shape_of(d_est), shape_of(d_city))[0, 1])
            parts = [
                "With each curve's level and swing removed, what is left is its "
                "*shape* - when in the day the peaks and troughs fall.",
                f"**The estimate is the citywide curve.** Its shape matches the "
                f"all-monitor average at **r = {r_est:.3f}**, differing from the "
                f"city only by a level shift of "
                f"**{np.nanmean(d_est) - np.nanmean(d_city):+.1f} ug/m3**. Across "
                f"all 39 monitor locations the median is r = 0.997 - "
                f"interpolation reproduces the city's daily rhythm, never a "
                f"local one.",
            ]
            if has_monitor:
                r_meas = float(np.corrcoef(shape_of(d_meas), shape_of(d_city))[0, 1])
                parts.insert(1,
                             f"**The measured monitor has a shape of its own.** It "
                             f"matches the citywide curve at only "
                             f"**r = {r_meas:.3f}** (median across all monitors "
                             f"0.758), on a level shift of "
                             f"**{np.nanmean(d_meas) - np.nanmean(d_city):+.1f} "
                             f"ug/m3**.")
            st.markdown("\n\n".join(parts))
            st.info(
                "**Daily rhythm really does vary between places, and the "
                "interpolation cannot follow it.** A monitor's own hour-of-day "
                "profile reproduces across independent halves of the record at "
                "r = 0.889, so the shape is measured reliably - yet two different "
                "monitors agree only at r = 0.504 (p < 1e-19). That difference is "
                "real, not sampling noise. The estimate flattens it away, for the "
                "same reason the map stays close to a citywide average: spatial "
                "correlation dies below the spacing of the network.")

# ---------------------------------------------------------------- model card
st.divider()
st.subheader("How this map is made")

cv = card["cv"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Method", "Distance weighting")
c2.metric("Typical error", f"{cv['rmse']:.0f} ug/m3",
          help="Root-mean-square error when a whole monitor is hidden from the "
               "model and it has to predict that location")
c3.metric("Average miss", f"{cv['mae']:.0f} ug/m3", help="Mean absolute error")
c4.metric("Tested on", f"{cv['n_stations']} monitors",
          help=f"{cv['n_folds']} folds, {cv['n_station_hours']:,} station-hours")

left, right = st.columns([1, 1.35])
comp = (pd.DataFrame(card["comparison"]).T
          .rename_axis("model").reset_index().sort_values("RMSE"))
base = comp.loc[comp["model"] == "idw", "RMSE"].iloc[0]
comp["vs IDW"] = ((comp["RMSE"] - base) / base * 100).map("{:+.2f}%".format)
left.dataframe(comp, hide_index=True, width="stretch")

right.markdown(f"""
**No method beat simply averaging every monitor by more than 0.5%.** Averaging
scores {card['comparison']['regional_mean']['RMSE']:.2f}; the winner, distance
weighting, scores {base:.2f}. That gap is the entire value this map adds over
quoting one number for the whole city.

Why: once each hour's citywide level is taken out, air quality stops being
predictable from distance beyond about 2 km - and Mumbai's monitors sit 1-40 km
apart. Kriging and a machine-learning model using road, building and industry
data both did worse than plain distance weighting.

**So read the map as the city average, tilted slightly** - not as a precise
street-level picture.
""")

with st.expander("Technical details"):
    total_ms = 1000 * (time.perf_counter() - t_start)
    r = meta["mask_reasons"]
    st.markdown(f"""
| | |
|---|---|
| Source | {(snap['source'] + (', live' if live_ok else ', last available readings')) if from_feed else ('cached history (browsing)' if history else 'cached history (live feed unavailable)')} |
| Timestamp drawn | {ts.tz_convert(TZ):%Y-%m-%d %H:%M} IST ({ts:%H:%M} UTC) |
| Monitors reporting | {meta['n_stations']} of {len(stations)} |
| Live fetch | {"ok" if live_ok else (fallback_reason or "not attempted (browsing history)")} |
| Grid | {resolution} x {resolution}, {meta['cell_km']:.1f} km cells |
| Masked cells | {100 * meta['masked_fraction']:.1f}% ({r['_empty']} empty, {r['_remote']} remote, {r['_other']} other) |
| Colour centre | map median {centre:.1f} ug/m3, +/- {half:.1f} spread |
| Monitor median | {station_median:.1f} ug/m3 |
| Model | IDW, power {card['idw_power']:g}, extrapolation band {meta['band'][0]}-{meta['band'][1]} |
| Uncertainty | sigma = max({card['uncertainty']['floor']:.2f}, {card['uncertainty']['a']:.2f} + {card['uncertainty']['b']:.3f} x prediction) |
| Render | surface {1000 * t_surface:.0f} ms, page {total_ms:.0f} ms |

**On the AQI figures and what one value covers.** CPCB defines the National
AQI on a 24-hour average concentration, which is not what every source here
supplies. {window_note} Whichever it is, this is the PM2.5 sub-index alone,
not the official published AQI, which CPCB takes as the worst of eight
pollutants.

**On the error bar.** Uncertainty is calibrated against held-out monitors and
scales with the concentration, not with distance from a monitor - error against
distance-to-nearest-monitor measured r = -0.02. Being far from a monitor is not,
by itself, a reason to distrust a square.
""")
    # Only when the fallback is what answered: the attribution field is set
    # for WAQI alone, and readers should know the readings were converted.
    if from_feed and snap.get("attribution"):
        st.markdown(f"""
**On the live source.** data.gov.in could not be reached, so these readings
come from {snap['source']}. WAQI publishes the US EPA AQI rather than a
concentration, so each value was converted back to ug/m3 with the pre-2024 EPA
PM2.5 breakpoints. That conversion is approximate: the AQI arrives as an
integer, so a value lands in a 1-2 ug/m3 bin at the clean end and a wider one
higher up. The two feeds also do not cover the same window: in a 13-station
check on 2026-11-11 the converted values ran a median 68 ug/m3 below
data.gov.in for the same station, which stamps a 24-hour average where WAQI
stamped a single hour. Read a fallback map as where the city is worse, not as
numbers comparable with the primary source. {snap['attribution']}.
""")
