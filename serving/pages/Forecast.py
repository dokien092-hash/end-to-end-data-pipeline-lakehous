"""
Forecast dashboard (no-ML):
- Chart 1: Trips-only hourly forecast (baseline by DOW×HOD + recent level ratio)
- Chart 2: Weather multiplier forecast (learned from real data + applied on weather forecast)
- Chart 3: Combined forecast = Chart 1 × Chart 2
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


st.set_page_config(page_title="Forecast", page_icon="📈", layout="wide")
st.title("Forecast")

now_utc = datetime.now(timezone.utc)
now_nyc = now_utc.astimezone(ZoneInfo("America/New_York"))

TRAIN_START_DEFAULT = os.getenv("FORECAST_HIST_START", "2025-06-01")
TRAIN_END_DEFAULT = os.getenv("FORECAST_HIST_END", "2025-11-30")
API_BASE_URL = os.getenv("API_BASE_URL", "http://analytics-api:8000/api/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "demo-api-key-2024")


def _headers() -> dict:
    return {"X-API-Key": API_KEY}


@st.cache_data(show_spinner=False, ttl=120)
def _fetch_trips_hourly_forecast(horizon_hours: int, recent_days: int, train_start: str, train_end: str) -> pd.DataFrame:
    try:
        r = requests.get(
            f"{API_BASE_URL}/analytics/trips-hourly-forecast",
            headers=_headers(),
            params={
                "horizon_hours": int(horizon_hours),
                "recent_days": int(recent_days),
                "train_start": train_start,
                "train_end": train_end,
            },
            timeout=120,
        )
        payload = r.json()
    except Exception:
        return pd.DataFrame()
    if not payload.get("success"):
        return pd.DataFrame()
    rows = ((payload.get("data") or {}).get("series")) or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts_iso"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    return df


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_weather_multipliers(train_start: str, train_end: str) -> dict:
    try:
        r = requests.get(
            f"{API_BASE_URL}/analytics/weather-multipliers",
            headers=_headers(),
            params={"start_date": train_start, "end_date": train_end},
            timeout=180,
        )
        payload = r.json()
    except Exception:
        return {}
    if not payload.get("success"):
        return {}
    return (payload.get("data") or {}).get("multipliers") or {}


@st.cache_data(show_spinner=False, ttl=300)
def _fetch_weather_forecast(hours: int) -> tuple[list[dict], dict]:
    try:
        r = requests.get(
            f"{API_BASE_URL}/weather/forecast",
            headers=_headers(),
            params={"hours": int(max(24, hours))},
            timeout=15,
        )
        payload = r.json()
    except Exception:
        return [], {}
    if not payload.get("success"):
        return [], {}
    data = payload.get("data") or {}
    return list(data.get("forecast_3h") or []), data


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_temperature_multipliers(train_start: str, train_end: str, metric: str) -> dict:
    """
    Learn temperature→multiplier mapping from historical *hourly* data, controlling for seasonality.
    Uses /analytics/temperature-multipliers (ClickHouse aggregates).
    Output:
      {
        "bins": [{"t_min":..., "t_max":..., "mult":...}, ...],
        "n_hours": ...,
      }
    """
    try:
        r = requests.get(
            f"{API_BASE_URL}/analytics/temperature-multipliers",
            headers=_headers(),
            params={
                "start_date": (train_start or "").strip(),
                "end_date": (train_end or "").strip(),
                "metric": "revenue" if metric == "revenue" else "trip_count",
                "bin_c": 2.0,
            },
            timeout=60,
        )
        payload = r.json()
    except Exception:
        return {}
    if not payload.get("success"):
        return {}
    data = payload.get("data") or {}
    bins = list(data.get("bins") or [])
    if not bins:
        return {}
    return {"bins": bins, "n_hours": int(data.get("n_hours") or 0)}


def _temp_multiplier_for_value(temp_c: float, model: dict) -> float:
    """Piecewise-constant multiplier from temperature bins."""
    bins = (model or {}).get("bins") or []
    if not bins:
        return 1.0
    try:
        x = float(temp_c)
    except Exception:
        return 1.0
    for b in bins:
        if float(b["t_min"]) <= x < float(b["t_max"]):
            return float(b.get("mult") or 1.0)
    # Outside range → clamp to nearest edge
    if x < float(bins[0]["t_min"]):
        return float(bins[0].get("mult") or 1.0)
    return float(bins[-1].get("mult") or 1.0)


def _forecast_row_for_time(fc_rows: list[dict], t: pd.Timestamp) -> dict | None:
    """Pick latest forecast point with ts <= t (UTC)."""
    if not fc_rows:
        return None
    target = t.to_pydatetime().astimezone(timezone.utc)
    best = None
    best_ts = None
    for row in fc_rows:
        ts_raw = row.get("ts")
        if ts_raw is None:
            continue
        ts = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc)
        if ts <= target and (best_ts is None or ts > best_ts):
            best = row
            best_ts = ts
    return best or fc_rows[0]


def _weather_multipliers_for_hour(condition: str, temp_c: float, mults: dict) -> tuple[float, float, list[str]]:
    """
    Returns (trip_mult, revenue_mult, tags) using multipliers computed from historical real data.
    - apply bucket multiplier (rain/snow/drizzle/clouds/clear/fog/thunderstorm/other)
    """
    c = (condition or "").lower()
    trip_m = 1.0
    rev_m = 1.0
    tags: list[str] = []

    def _bucket(cond: str) -> str:
        if "snow" in cond:
            return "snow"
        if "rain" in cond:
            return "rain"
        if "drizzle" in cond:
            return "drizzle"
        if any(k in cond for k in ["mist", "fog", "haze", "smoke", "dust", "sand", "ash"]):
            return "fog"
        if "cloud" in cond:
            return "clouds"
        if "clear" in cond:
            return "clear"
        return "other"

    b = _bucket(c)
    m = mults.get(b) or {}
    trip_m *= float(m.get("trip_mult") or 1.0)
    rev_m *= float(m.get("revenue_mult") or 1.0)
    if b != "other":
        tags.append(b)
    return trip_m, rev_m, tags


def _tags_to_emoji(tags: list[str]) -> str:
    parts: list[str] = []
    if any(t == "snow" for t in tags):
        parts.append("❄️")
    if any(t == "rain" for t in tags):
        parts.append("🌧️")
    if any(t.startswith("cold<") for t in tags):
        parts.append("🥶")
    return " ".join(parts)


# (UI simplified) fixed defaults; no sidebar controls
metric_choice = "Doanh thu"
use_revenue = True
train_start = TRAIN_START_DEFAULT
train_end = TRAIN_END_DEFAULT
recent_days = 14
horizon_hours = 24


trips_fc_df = _fetch_trips_hourly_forecast(
    horizon_hours=int(horizon_hours),
    recent_days=int(recent_days),
    train_start=train_start.strip(),
    train_end=train_end.strip(),
)
mults = _fetch_weather_multipliers(train_start.strip(), train_end.strip())
fc_rows, fc_meta = _fetch_weather_forecast(int(horizon_hours))
temp_model = _fetch_temperature_multipliers(
    train_start.strip(),
    train_end.strip(),
    metric="revenue" if use_revenue else "trip_count",
)

with st.expander("Weather forecast table (raw from OpenWeather API)", expanded=False):
    if not fc_rows:
        st.info("Không lấy được weather forecast từ API. Kiểm tra `OPENWEATHER_API_KEY` và endpoint `/weather/forecast`.")
    else:
        df_fc = pd.DataFrame(fc_rows).copy()
        if not df_fc.empty:
            df_fc["ts_utc"] = pd.to_datetime(df_fc.get("ts_iso"), utc=True, errors="coerce")
            show_cols = [c for c in ["ts_utc", "ts_iso", "temperature_celsius", "humidity_percent", "weather_condition"] if c in df_fc.columns]
            st.dataframe(df_fc.loc[:, show_cols].sort_values("ts_utc"), use_container_width=True, height=320)
        loc = (fc_meta or {}).get("location") if isinstance(fc_meta, dict) else None
        updated = (fc_meta or {}).get("updated_at_utc") if isinstance(fc_meta, dict) else None
        if isinstance(loc, dict) and loc:
            st.caption(f"Location: {loc.get('name','NYC')} · lat={loc.get('lat')} lon={loc.get('lon')} · updated_at_utc={updated}")

if trips_fc_df.empty:
    st.error("Không lấy được trips-only forecast. Kiểm tra API `/analytics/trips-hourly-forecast` và dữ liệu `taxi.trips_v2`.")
    st.stop()

ts_x = trips_fc_df["ts"]
baseline_y = trips_fc_df["baseline_revenue"] if use_revenue else trips_fc_df["baseline_trip_count"]

# Compute weather multipliers per hour ahead once (used across charts).
weather_mult: list[float] = []
temp_mult: list[float] = []
for t in ts_x:
    fc = _forecast_row_for_time(fc_rows, t) if fc_rows else None
    cond = (fc or {}).get("weather_condition") or ""
    temp_c = float((fc or {}).get("temperature_celsius") or 0.0)
    trip_m, rev_m, _tags = _weather_multipliers_for_hour(cond, temp_c, mults or {})
    m = float(rev_m if use_revenue else trip_m)
    weather_mult.append(m)
    temp_mult.append(_temp_multiplier_for_value(temp_c, temp_model))

baseline_arr = pd.to_numeric(baseline_y, errors="coerce").fillna(0.0).astype(float).to_numpy()
final_from_baseline = (
    baseline_arr
    * pd.Series(weather_mult).astype(float).to_numpy()
    * pd.Series(temp_mult).astype(float).to_numpy()
).tolist()

st.subheader("1. Forecast")

fig1 = go.Figure()
fig1.add_trace(
    go.Scatter(
        x=ts_x,
        y=baseline_y,
        mode="lines",
        name="Weekly hourly baseline (dow×hour mean)",
        line=dict(dash="dot", width=2, color="rgb(160,160,160)"),
        hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>%{y:,.2f}<extra></extra>",
    )
)
fig1.update_layout(
    title=f"Weekly hourly baseline (dow×hour mean) — {metric_choice}",
    xaxis_title="Time (UTC)",
    yaxis_title="Value",
    hovermode="x unified",
    height=420,
    template="plotly_dark",
    margin=dict(l=10, r=10, t=60, b=10),
)
st.plotly_chart(fig1, use_container_width=True)


st.subheader("2. Weather multiplier")

if not mults:
    st.info("Không lấy được multipliers từ data thật → fallback multiplier = 1.0.")

if not fc_rows:
    st.info("Không có weather forecast (cần `OPENWEATHER_API_KEY`) → Chart 2 = 1.0.")

fig2 = go.Figure()
fig2.add_trace(
    go.Scatter(
        x=ts_x,
        y=weather_mult,
        mode="lines",
        name="Weather multiplier",
        connectgaps=True,
        line=dict(width=2.6, color="rgb(234,67,53)"),
        hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>×%{y:.3f}<extra></extra>",
    )
)
fig2.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="rgb(170,170,170)")
fig2.update_layout(
    title=f"Weather multiplier — {'revenue' if use_revenue else 'trip_count'}",
    xaxis_title="Time (UTC)",
    yaxis_title="Multiplier (×)",
    hovermode="x unified",
    height=320,
    # Keep the look consistent with Chart 2b (clean line chart)
    annotations=[],
    template="plotly_dark",
    margin=dict(l=10, r=10, t=60, b=10),
)
fig2.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
fig2.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
st.plotly_chart(fig2, use_container_width=True)

with st.expander("Condition multipliers (learned from historical)", expanded=False):
    if not mults:
        st.info("Không có multipliers (API `/analytics/weather-multipliers`).")
    else:
        rows = []
        for k, v in (mults or {}).items():
            if k == "cold_revenue_extra":
                continue
            rows.append(
                {
                    "condition_bucket": k,
                    "trip_mult": float((v or {}).get("trip_mult") or 1.0),
                    "revenue_mult": float((v or {}).get("revenue_mult") or 1.0),
                    "n_hours": int((v or {}).get("n_hours") or 0),
                }
            )
        df_m = pd.DataFrame(rows)
        if df_m.empty:
            st.info("Không có bucket nào có đủ dữ liệu (n_hours=0).")
        else:
            df_m = df_m.sort_values("n_hours", ascending=False)
            st.dataframe(df_m, use_container_width=True, height=260)

st.subheader("2b. Temperature multiplier")
if not temp_model:
    st.info("Không học được temperature multiplier từ data lịch sử → fallback = 1.0.")

fig2b = go.Figure()
fig2b.add_trace(
    go.Scatter(
        x=ts_x,
        y=temp_mult,
        mode="lines",
        name="Temperature multiplier",
        connectgaps=True,
        line=dict(width=2.6, color="rgb(255,167,38)"),
        hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>×%{y:.3f}<extra></extra>",
    )
)
fig2b.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="rgb(170,170,170)")
fig2b.update_layout(
    title=f"Temperature multiplier — {'revenue' if use_revenue else 'trip_count'}",
    xaxis_title="Time (UTC)",
    yaxis_title="Multiplier (×)",
    hovermode="x unified",
    height=320,
    template="plotly_dark",
    margin=dict(l=10, r=10, t=60, b=10),
)
st.plotly_chart(fig2b, use_container_width=True)

if temp_model:
    st.caption(
        f"Temperature model: {temp_model.get('n_hours', 0)} hours · "
        f"bins={len(temp_model.get('bins') or [])} · "
        "hourly ratios vs baseline (dow×hour) from ClickHouse."
    )

with st.expander("Temperature multipliers (bins)", expanded=False):
    bins = (temp_model or {}).get("bins") or []
    if not bins:
        st.info("Không có temperature bins.")
    else:
        df_t = pd.DataFrame(bins).copy()
        for c in ["t_min", "t_max", "mult"]:
            if c in df_t.columns:
                df_t[c] = pd.to_numeric(df_t[c], errors="coerce")
        if {"t_min", "t_max"}.issubset(set(df_t.columns)):
            df_t = df_t.sort_values(["t_min", "t_max"])
        st.dataframe(df_t, use_container_width=True, height=260)

if mults:
    rain = mults.get("rain") or {}
    snow = mults.get("snow") or {}
    _ = rain, snow

loc = fc_meta.get("location") if isinstance(fc_meta, dict) else None
if isinstance(loc, dict) and loc:
    st.caption(f"Weather forecast source: {loc.get('name', 'NYC')}")


st.subheader("3. Final forecast")

combined_weather_and_temp = (
    baseline_arr
    * pd.Series(weather_mult).astype(float).to_numpy()
    * pd.Series(temp_mult).astype(float).to_numpy()
).tolist()

fig3 = go.Figure()
fig3.add_trace(
    go.Scatter(
        x=ts_x,
        y=combined_weather_and_temp,
        mode="lines",
        name="Final forecast",
        connectgaps=True,
        line=dict(width=3.0, color="rgb(0,153,102)"),
        customdata=pd.DataFrame(
            {
                "baseline": baseline_arr,
                "cond_mult": pd.Series(weather_mult).astype(float),
                "temp_mult": pd.Series(temp_mult).astype(float),
            }
        ).to_numpy(),
        hovertemplate=(
            "%{x|%Y-%m-%d %H:%M} UTC<br>"
            "Final=%{y:,.2f}<br>"
            "Baseline=%{customdata[0]:,.2f}<br>"
            "Cond mult=×%{customdata[1]:.3f}<br>"
            "Temp mult=×%{customdata[2]:.3f}"
            "<extra></extra>"
        ),
    )
)
fig3.update_layout(
    title=f"Combined forecast — {metric_choice}",
    xaxis_title="Time (UTC)",
    yaxis_title="Value",
    hovermode="x unified",
    height=420,
)
st.plotly_chart(fig3, use_container_width=True)
