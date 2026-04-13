from __future__ import annotations

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from datetime import date, datetime, timedelta
import time
import json
import numpy as np
import logging

# Suppress FutureWarnings from plotly/pandas datetime conversions
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*DatetimeProperties.to_pydatetime.*')
warnings.filterwarnings('ignore', message='.*The behavior of DatetimeProperties.*')

logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="real-time monitoring",
    page_icon="■",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Layout: keep dashboard full-width (avoid "centered" padding).
st.markdown(
    """
<style>
  /* Main content container */
  .block-container {
    max-width: 100% !important;
    padding-top: 1rem !important;
    padding-right: 1.25rem !important;
    padding-left: 1.25rem !important;
    padding-bottom: 1rem !important;
  }

  /* Reduce excess top whitespace in some Streamlit versions */
  header[data-testid="stHeader"] { height: 0; }
  div[data-testid="stToolbar"] { visibility: hidden; height: 0; position: fixed; }
</style>
""",
    unsafe_allow_html=True,
)

# Configuration
# Docker: analytics-api. Local: e.g. API_BASE_URL=http://127.0.0.1:8000/api/v1
API_BASE_URL = os.getenv("API_BASE_URL", "http://analytics-api:8000/api/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "demo-api-key-2024")
# Bật dữ liệu mẫu khi API/DB chưa có (tắt: DASHBOARD_DEMO_DATA=0)
DASHBOARD_DEMO_DATA = os.getenv("DASHBOARD_DEMO_DATA", "1").lower() in ("1", "true", "yes")


def demo_data_enabled() -> bool:
    return DASHBOARD_DEMO_DATA


def _api_root_url() -> str:
    """Strip /api/v1 for /health etc."""
    u = API_BASE_URL.rstrip("/")
    suffix = "/api/v1"
    if u.endswith(suffix):
        return u[: -len(suffix)]
    return u


def is_api_reachable() -> bool:
    try:
        r = requests.get(f"{_api_root_url()}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# Helper functions
def get_api_headers():
    return {"X-API-Key": API_KEY}


def fetch_data(endpoint, params=None):
    """Fetch data from API; returns None on failure (logs only — no full-page error)."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/{endpoint}",
            headers=get_api_headers(),
            params=params,
            timeout=20,  # allow a bit more time for heavy queries
        )
        if response.status_code == 200:
            return response.json()
        logger.debug("fetch_data non-200: %s %s", endpoint, response.status_code)
        return None
    except Exception as e:
        logger.warning("fetch_data failed %s: %s", endpoint, e)
        return None


def post_data(endpoint, params=None):
    """POST to API; returns JSON or None on failure."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/{endpoint}",
            headers=get_api_headers(),
            params=params,
            timeout=20,
        )
        if response.status_code == 200:
            return response.json()
        logger.debug("post_data non-200: %s %s", endpoint, response.status_code)
        return None
    except Exception as e:
        logger.warning("post_data failed %s: %s", endpoint, e)
        return None


def render_weather_forecast_panel(hours: int = 24) -> None:
    """Render real forecast (3-hour granularity) for Dashboard."""
    w = fetch_data("weather/forecast", {"hours": int(hours)})
    if not (w and w.get("success")):
        st.caption("Weather source: OpenWeather forecast — không tải được (kiểm tra `OPENWEATHER_API_KEY`).")
        return

    data = w.get("data") or {}
    meta = w.get("meta") or {}
    cur = data.get("current") or {}
    rows = data.get("forecast_3h") or []

    st.caption(
        f"Weather source: **OpenWeather 5-day / 3-hour forecast** | "
        f"granularity: **{meta.get('granularity_hours', 3)}h** | "
        f"cache TTL: **{meta.get('cache_ttl_seconds', '?')}s**"
    )

    if rows:
        dfw = pd.DataFrame(rows)
        if "ts_iso" in dfw.columns:
            dfw["ts_utc"] = pd.to_datetime(dfw["ts_iso"], errors="coerce", utc=True)
            dfw = dfw.dropna(subset=["ts_utc"]).sort_values("ts_utc").copy()
        # Friendly columns
        keep = []
        for c in ["ts_utc", "temperature_celsius", "humidity_percent", "weather_condition"]:
            if c in dfw.columns:
                keep.append(c)
        dfw = dfw[keep].copy() if keep else dfw
        if "ts_utc" in dfw.columns:
            dfw["time_utc"] = dfw["ts_utc"].dt.strftime("%Y-%m-%d %H:%M UTC")
            dfw = dfw.drop(columns=["ts_utc"], errors="ignore")

        # Simple chart: temperature + humidity
        try:
            if "time_utc" in dfw.columns:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                if "temperature_celsius" in dfw.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=dfw["time_utc"],
                            y=dfw["temperature_celsius"],
                            mode="lines+markers",
                            name="Temp (°C)",
                        ),
                        secondary_y=False,
                    )
                if "humidity_percent" in dfw.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=dfw["time_utc"],
                            y=dfw["humidity_percent"],
                            mode="lines+markers",
                            name="Humidity (%)",
                        ),
                        secondary_y=True,
                    )
                fig.update_layout(
                    height=250,
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                fig.update_xaxes(tickangle=-35)
                fig.update_yaxes(title_text="°C", secondary_y=False)
                fig.update_yaxes(title_text="%", secondary_y=True)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            logger.debug("Weather forecast chart failed: %s", e)

        with st.expander("Xem forecast 3h (raw)", expanded=False):
            st.dataframe(dfw, use_container_width=True, height=260)
    else:
        st.caption("Forecast rỗng từ OpenWeather.")


def extract_time_series_from_response(resp) -> list:
    """Parse `analytics/time-series` JSON into a list of {timestamp, value} dicts."""
    if not resp or not resp.get("success"):
        return []
    data = resp.get("data")
    if data is None:
        return []
    if isinstance(data, dict):
        return list(data.get("series") or [])
    if isinstance(data, list):
        return data
    return []


def time_series_all_values_zero(series: list, eps: float = 1e-9) -> bool:
    """True if series is empty or every numeric `value` is ~0 (e.g. empty warehouse still returns hourly buckets)."""
    if not series:
        return True
    for p in series:
        if not isinstance(p, dict):
            continue
        try:
            v = float(p.get("value", 0) or 0)
        except (TypeError, ValueError):
            continue
        if abs(v) > eps:
            return False
    return True


def _normalize_ts_for_merge(series: pd.Series) -> pd.Series:
    """Parse as UTC then drop tz so trip/revenue series merge on one key (avoids _x/_y columns)."""
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    # String round-trip: stable naive wall clock matching across drivers (naive vs aware)
    return pd.to_datetime(ts.dt.strftime("%Y-%m-%d %H:%M:%S"), errors="coerce")


def empty_stats_placeholder() -> dict:
    """KPI-safe defaults when dashboard/stats is unavailable."""
    return {
        "total_trips_today": 0,
        "total_revenue_today": 0.0,
        "avg_fare_today": 0.0,
        "active_zones": 0,
        "top_zones": [],
    }


def demo_stats_payload() -> dict:
    """KPI + top zones + weather fields for UI when API stats missing."""
    return {
        "total_trips_today": 12_847,
        "total_revenue_today": 384_920.50,
        "avg_fare_today": 18.75,
        "active_zones": 12,
        "top_zones": [
            {"zone_name": "Manhattan Core", "trips": 4200, "revenue": 145_000.0},
            {"zone_name": "JFK / Airport", "trips": 2100, "revenue": 98_500.0},
            {"zone_name": "Brooklyn Downtown", "trips": 1850, "revenue": 62_300.0},
            {"zone_name": "LaGuardia", "trips": 1620, "revenue": 71_200.0},
            {"zone_name": "Queens Midtown", "trips": 980, "revenue": 28_400.0},
        ],
        "weather_condition": "partly cloudy",
        "peak_hour": "17:00–19:00",
        "temperature": 22.0,
        "humidity": 58.0,
    }


def demo_hourly_series(start_dt: datetime, end_dt: datetime) -> tuple[list, list]:
    """Synthetic hourly trip_count + revenue for the selected range (deterministic)."""
    start_floor = start_dt.replace(minute=0, second=0, microsecond=0)
    end_ceil = end_dt.replace(minute=0, second=0, microsecond=0)
    hours = pd.date_range(start=start_floor, end=end_ceil, freq="h", inclusive="both")
    if len(hours) == 0:
        hours = pd.date_range(end=end_ceil, periods=72, freq="h")
    rng = np.random.default_rng(42)
    hod = hours.hour.to_numpy()
    base = 650.0 + 380.0 * np.sin((hod.astype(float) - 6.0) * np.pi / 12.0) ** 2
    trips = np.maximum(40.0, base + rng.normal(0, 75.0, size=len(hours)))
    revenue = trips * (14.5 + rng.normal(0, 2.5, size=len(hours)))
    revenue = np.maximum(100.0, revenue)
    trip_series = [
        {"timestamp": t.isoformat(), "value": float(v)} for t, v in zip(hours, trips)
    ]
    revenue_series = [
        {"timestamp": t.isoformat(), "value": float(v)} for t, v in zip(hours, revenue)
    ]
    return trip_series, revenue_series


def demo_recent_trips_rows(n: int = 8) -> list[dict]:
    """A few fake rows for the recent-trips table."""
    now = datetime.now().replace(second=0, microsecond=0)
    rows = []
    for i in range(n):
        pu = now - timedelta(hours=i * 2 + 1)
        do = pu + timedelta(minutes=18 + i * 3)
        rows.append(
            {
                "pickup_datetime": pu.isoformat(),
                "dropoff_datetime": do.isoformat(),
                "passenger_count": 1 + (i % 2),
                "fare_amount": 12.5 + i * 1.2,
                "total_amount": 16.0 + i * 1.5,
            }
        )
    return rows


def demo_map_dataframe() -> pd.DataFrame:
    """Scatter points around NYC for map fallback."""
    return pd.DataFrame(
        {
            "lat": [40.758, 40.728, 40.679, 40.749, 40.761],
            "lon": [-73.986, -73.994, -73.944, -73.968, -73.978],
            "activity": [120, 85, 64, 95, 72],
        }
    )


# Dashboard components
def render_status_metrics(api_live: bool, kpi_source: str, charts_source: str):
    """Connectivity + where KPI / charts data come from (live API vs demo)."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Analytics API", "OK" if api_live else "Unreachable")
    with col2:
        st.metric("Last refresh (UI)", datetime.now().strftime("%H:%M:%S"))
    with col3:
        st.metric("KPI source", kpi_source)
    with col4:
        st.metric("Charts (main)", charts_source)

def render_kpi_cards(stats_data):
    """Render KPI cards"""
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate deltas if available (compare today vs yesterday)
    trips_delta = stats_data.get('trips_delta', None)
    revenue_delta = stats_data.get('revenue_delta', None)
    fare_delta = stats_data.get('fare_delta', None)
    zones_delta = stats_data.get('zones_delta', None)
    
    with col1:
        st.metric(
            "Total Trips Today",
            f"{stats_data['total_trips_today']:,}",
            delta=trips_delta
        )
    
    with col2:
        st.metric(
            "Total Revenue Today",
            f"${stats_data['total_revenue_today']:,.2f}",
            delta=revenue_delta
        )
    
    with col3:
        st.metric(
            "Average Fare",
            f"${stats_data['avg_fare_today']:.2f}",
            delta=fare_delta
        )
    
    with col4:
        st.metric(
            "Active Zones",
            stats_data['active_zones'],
            delta=zones_delta
        )

def render_time_series_chart(time_series_data):
    """Render time series chart.

    - For short ranges (<= 31 days): show hourly data
    - For longer ranges: aggregate to daily to avoid over-plotting
    """
    df = pd.DataFrame(time_series_data)
    if df.empty:
        return px.line(title="Trip Volume Over Time")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    span_days = (df["timestamp"].max() - df["timestamp"].min()).days + 1

    if span_days > 31:
        # Aggregate to daily totals for long ranges
        df["date"] = df["timestamp"].dt.date
        df_agg = (
            df.groupby("date", as_index=False)["value"]
            .sum()
            .rename(columns={"date": "timestamp"})
        )
        # Convert back to datetime for plotly - use values to avoid FutureWarning
        df_agg["timestamp"] = pd.to_datetime(df_agg["timestamp"])
        # Convert to numpy array for Plotly compatibility
        x_data = df_agg["timestamp"].values
        x_col = "timestamp"
        title = "Trip Volume Over Time (Daily Aggregated)"
    else:
        df_agg = df
        # Convert to numpy array for Plotly compatibility
        x_data = df_agg["timestamp"].values
        x_col = "timestamp"
        title = "Trip Volume Over Time"

    # Create figure with DataFrame but use values for x to avoid FutureWarning
    fig = px.line(
        df_agg,
        x=x_col,
        y="value",
        title=title,
        labels={"value": "Number of Trips", x_col: "Time"},
    )
    # Update x-axis data to use numpy array
    if len(fig.data) > 0:
        fig.data[0].x = x_data

    # Make the y-axis scale more readable, especially when values are
    # relatively flat (e.g. synthetic backfilled data).
    max_val = float(df_agg["value"].max()) if not df_agg.empty else 0.0
    y_max = max_val * 1.2 if max_val > 0 else 1.0

    fig.update_layout(
        height=400,
        xaxis_title="Time",
        yaxis_title="Number of Trips",
        yaxis=dict(range=[0, y_max]),
        hovermode="x unified",
    )

    return fig


def render_time_series_trips_and_revenue(trip_series, revenue_series):
    """Render time series chart with two lines: trips and revenue.
    For long ranges (>14 days), aggregates to daily and adds markers for better visibility.
    """
    trips_df = pd.DataFrame(trip_series)
    revenue_df = pd.DataFrame(revenue_series)

    if trips_df.empty and revenue_df.empty:
        return px.line(title="Trip Volume & Revenue Over Time")

    for df in (trips_df, revenue_df):
        if not df.empty and "value" in df.columns:
            df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)

    # Normalize and merge on timestamp (same naive key for trip + revenue)
    for df in (trips_df, revenue_df):
        if not df.empty and "timestamp" in df.columns:
            try:
                df["timestamp"] = _normalize_ts_for_merge(df["timestamp"])
            except Exception as e:
                logger.warning("Failed to normalize timestamp: %s", e)
                return px.line(title="Trip Volume & Revenue Over Time (Error)")

    df = pd.merge(
        trips_df.rename(columns={"value": "trips"}),
        revenue_df.rename(columns={"value": "revenue"}),
        on="timestamp",
        how="outer",
    ).sort_values("timestamp")

    # Fill missing with 0 for nicer lines
    df["trips"] = df["trips"].fillna(0)
    df["revenue"] = df["revenue"].fillna(0)

    # Ensure timestamp is datetime
    if "timestamp" not in df.columns or df.empty:
        return px.line(title="Trip Volume & Revenue Over Time (No Data)")

    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return px.line(title="Trip Volume & Revenue Over Time (No Data)")

    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
        df["trips"] = pd.to_numeric(df["trips"], errors="coerce").fillna(0.0)
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    except Exception as e:
        logger.warning("Error processing timestamp data: %s", e)
        return px.line(title="Trip Volume & Revenue Over Time (Error)")

    ts_min = df["timestamp"].min()
    ts_max = df["timestamp"].max()
    if pd.isna(ts_min) or pd.isna(ts_max):
        return px.line(title="Trip Volume & Revenue Over Time (No Data)")

    # Compute span and aggregate for long ranges
    span_days = (ts_max - ts_min).days + 1
    title_suffix = ""
    if span_days > 90:
        # Very long: aggregate to weekly
        df_agg = df.groupby(pd.Grouper(key="timestamp", freq="1W", label="left")).agg(
            {"trips": "sum", "revenue": "sum"}
        ).reset_index()
        title_suffix = " (Weekly)"
        tickformat = "%b %d"
        dtick_ms = 86400000 * 7  # 1 week in ms
    elif span_days > 14:
        # Long: aggregate to daily
        df["date"] = df["timestamp"].dt.date
        df_agg = df.groupby("date", as_index=False).agg({"trips": "sum", "revenue": "sum"})
        df_agg["timestamp"] = pd.to_datetime(df_agg["date"])
        df_agg = df_agg.drop(columns=["date"])
        title_suffix = " (Daily)"
        tickformat = "%b %d"
        dtick_ms = 86400000 * max(1, span_days // 10)  # ~10 ticks over range
    else:
        df_agg = df
        tickformat = "%b %d"  # e.g. Feb 01
        dtick_ms = None  # Let Plotly auto-select tick spacing

    timestamps = df_agg["timestamp"].values
    use_markers = len(df_agg) <= 31  # Add markers when few points

    fig = make_subplots(
        specs=[[{"secondary_y": True}]],
        subplot_titles=[f"Trip Volume & Revenue Over Time{title_suffix}"],
    )

    trip_scatter = dict(
        x=timestamps,
        y=df_agg["trips"],
        name="Trips",
        mode="lines+markers" if use_markers else "lines",
        line=dict(color="deepskyblue", width=2 if use_markers else 1.5),
    )
    if use_markers:
        trip_scatter["marker"] = dict(size=6)
    fig.add_trace(go.Scatter(**trip_scatter), secondary_y=False)

    rev_scatter = dict(
        x=timestamps,
        y=df_agg["revenue"],
        name="Revenue ($)",
        mode="lines+markers" if use_markers else "lines",
        line=dict(color="lightgreen", width=2 if use_markers else 1.5),
    )
    if use_markers:
        rev_scatter["marker"] = dict(size=6)
    fig.add_trace(go.Scatter(**rev_scatter), secondary_y=True)

    fig.update_yaxes(title_text="Number of Trips", secondary_y=False)
    fig.update_yaxes(title_text="Revenue ($)", secondary_y=True)

    max_trips = float(df_agg["trips"].max()) if not df_agg.empty else 0.0
    max_rev = float(df_agg["revenue"].max()) if not df_agg.empty else 0.0
    # Flat zeros otherwise get an awkward default symmetric range (e.g. -1..1)
    if max_trips <= 0:
        fig.update_yaxes(range=[0, 1], secondary_y=False)
    if max_rev <= 0:
        fig.update_yaxes(range=[0, 1], secondary_y=True)

    layout_updates = dict(
        height=400,
        xaxis_title="Time",
        hovermode="x unified",
    )
    xaxis_config = dict(tickformat=tickformat, tickangle=-25)
    if dtick_ms is not None:
        xaxis_config["dtick"] = dtick_ms
    layout_updates["xaxis"] = xaxis_config
    fig.update_layout(**layout_updates)

    return fig

def render_zone_performance(top_zones):
    """Render zone performance chart"""
    df = pd.DataFrame(top_zones)
    if df.empty:
        return px.bar(title="Top Zones Performance")

    # Be tolerant to different API schemas / field names.
    # Expected (dashboard demo): zone_name, trips, revenue
    # Possible alternatives: zone, name, total_trips, trip_count, total_revenue, revenue_total
    rename_map = {}
    if "zone_name" not in df.columns:
        for c in ("zone", "name", "zone", "pu_zone", "pickup_zone"):
            if c in df.columns:
                rename_map[c] = "zone_name"
                break
    if "trips" not in df.columns:
        for c in ("total_trips", "trip_count", "trips_count", "pickup_count"):
            if c in df.columns:
                rename_map[c] = "trips"
                break
    if "revenue" not in df.columns:
        for c in ("total_revenue", "revenue_total", "revenue_sum"):
            if c in df.columns:
                rename_map[c] = "revenue"
                break
    if rename_map:
        df = df.rename(columns=rename_map)

    # If still missing required columns, return a safe empty chart.
    required = {"zone_name", "trips", "revenue"}
    if not required.issubset(set(df.columns)):
        return px.bar(title="Top Zones Performance (missing data)")

    df["zone_name"] = df["zone_name"].astype(str)
    df["trips"] = pd.to_numeric(df["trips"], errors="coerce").fillna(0.0)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Trip Count by Zone', 'Revenue by Zone'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Trip count bar chart
    fig.add_trace(
        go.Bar(
            x=df['zone_name'],
            y=df['trips'],
            name='Trips',
            marker_color='lightblue'
        ),
        row=1, col=1
    )
    
    # Revenue bar chart
    fig.add_trace(
        go.Bar(
            x=df['zone_name'],
            y=df['revenue'],
            name='Revenue',
            marker_color='lightgreen'
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        title_text="Top 5 Zones Performance"
    )
    
    return fig

def render_real_time_map(minutes_back: int = 60, simulated: bool = True) -> tuple[object | None, pd.DataFrame]:
    """Render real-time activity map using API data if available."""
    # Query the selected window first, then fallback to a longer window if empty.
    activity_response = fetch_data(
        "realtime/activity",
        {"minutes_back": int(minutes_back)},
    )
    activity_df = pd.DataFrame()
    if activity_response and activity_response.get("success"):
        records = activity_response["data"]
        # If no data in selected window, try last 180 minutes
        if not records:
            activity_response = fetch_data(
                "realtime/activity",
                {"minutes_back": 180},
            )
            if activity_response and activity_response.get("success"):
                records = activity_response["data"]
        if records:
            # Use real zone activity data with coordinates from API
            df = pd.DataFrame(records)
            activity_df = df.copy()
            # Use lat/lon from API if available (now provided by get_real_time_activity)
            if "lat" not in df.columns or "lon" not in df.columns:
                # Fallback: use approximate NYC center if coordinates missing
                base_lat, base_lon = 40.7128, -74.0060
                df["lat"] = base_lat
                df["lon"] = base_lon
                st.warning(
                    "Toạ độ zone không có trong API — tạm dùng trung tâm NYC làm điểm mặc định."
                )
            # Use activity_score or pickup_count for size/color if available
            if "activity_score" in df.columns:
                activity_col = "activity_score"
            elif "pickup_count" in df.columns:
                activity_col = "pickup_count"
            else:
                activity_col = None
            
            # Prepare map data with required columns
            if activity_col:
                map_data = df[["lat", "lon", activity_col]].copy()
                map_data.rename(columns={activity_col: "activity"}, inplace=True)
            else:
                map_data = df[["lat", "lon"]].copy()
                map_data["activity"] = 1  # Default value if no activity column
        else:
            map_data = pd.DataFrame(columns=["lat", "lon", "activity"])
    else:
        map_data = pd.DataFrame(columns=["lat", "lon", "activity"])

    if (map_data.empty or "activity" not in map_data.columns) and demo_data_enabled():
        map_data = demo_map_dataframe()

    try:
        if map_data.empty or "activity" not in map_data.columns:
            st.info("Không có dữ liệu real-time map (API không phản hồi hoặc demo tắt).")
            return None, activity_df
        
        fig = px.scatter_mapbox(
            map_data,
            lat='lat',
            lon='lon',
            size='activity',
            color='activity',
            color_continuous_scale='Viridis',
            title='Real-time Zone Activity',
            zoom=10,
            height=500
        )
        
        fig.update_layout(
            mapbox_style="open-street-map",
            margin={"r":0,"t":40,"l":0,"b":0}
        )
        
        return fig, activity_df
    except Exception as e:
        # Fallback to simple scatter plot if mapbox fails
        if map_data.empty or "activity" not in map_data.columns:
            st.info("Không có dữ liệu real-time map.")
            return None, activity_df

        fig = px.scatter(
            map_data,
            x='lon',
            y='lat',
            size='activity',
            color='activity',
            color_continuous_scale='Viridis',
            title='Real-time Zone Activity (Scatter Plot)',
            height=500
        )
        return fig, activity_df

def render_analytics_section(filters=None):
    """(Deprecated) ML hourly predictions were removed from Dashboard per request."""
    st.info("Đã bỏ phần **Dự đoán ML (theo giờ)** khỏi trang Dashboard.")

def render_sidebar():
    """Render sidebar controls"""
    # Sidebar simplified per request:
    # Keep only real-time controls (generator/live feed/map/refresh/export).
    today = datetime.now().date()
    start_date = today - timedelta(days=7)
    end_date = today
    boroughs = ["All City"]
    fare_range = (0, 100)
    
    # Refresh controls
    st.sidebar.subheader("Refresh")
    auto_refresh = st.sidebar.checkbox("Auto Refresh (30s)")

    st.sidebar.subheader("Live feed & Map")
    st.sidebar.caption("⚙️ Generator có thể bật/tắt để tránh tràn dữ liệu.")
    try:
        gen_status = fetch_data("admin/generator") or {}
        gen_enabled = bool(((gen_status.get("data") or {}) or {}).get("enabled", True)) if gen_status.get("success") else True
    except Exception:
        gen_enabled = True

    gen_toggle = st.sidebar.toggle("Enable realtime data generator", value=gen_enabled)
    if gen_toggle != gen_enabled:
        r = post_data("admin/generator", {"enabled": bool(gen_toggle)}) or {}
        if r.get("success"):
            st.sidebar.success("Updated generator setting.")
        else:
            st.sidebar.error("Không cập nhật được generator (API lỗi).")

    # (Removed) per request: New trips window / max rows / map window sliders.
    # Use fixed defaults to keep UI minimal.
    live_minutes = 5
    live_max_rows = 120
    map_window = 30
    
    if st.sidebar.button("Refresh Now"):
        st.rerun()
    
    # Export options
    st.sidebar.subheader("Export")
    if st.sidebar.button("Export Dashboard Data"):
        # Export current dashboard stats as JSON
        try:
            stats_response = fetch_data("dashboard/stats")
            if stats_response:
                export_data = {
                    "exported_at": datetime.now().isoformat(),
                    "stats": stats_response
                }
                st.sidebar.download_button(
                    label="Download JSON",
                    data=json.dumps(export_data, indent=2),
                    file_name=f"dashboard_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            else:
                st.sidebar.error("Unable to fetch data for export")
        except Exception as e:
            st.sidebar.error(f"Export failed: {e}")
    
    return {
        'start_date': start_date,
        'end_date': end_date,
        'boroughs': boroughs,
        'fare_range': fare_range,
        'auto_refresh': auto_refresh,
        'live_minutes': int(live_minutes),
        'live_max_rows': int(live_max_rows),
        'map_window_minutes': int(map_window),
        'generator_enabled': bool(gen_toggle),
    }

# Main dashboard
def main():
    st.title("real-time monitoring")

    filters = render_sidebar()

    api_live = is_api_reachable()
    use_simulated = bool(filters.get("generator_enabled", True))
    stats_response = fetch_data("dashboard/stats")
    stats_from_api = bool(stats_response and "total_trips_today" in stats_response)

    if stats_from_api:
        stats_data = stats_response
        kpi_source = "API"
        if demo_data_enabled():
            trips_today = int(stats_data.get("total_trips_today") or 0)
            rev_today = float(stats_data.get("total_revenue_today") or 0)
            if trips_today == 0 and rev_today == 0:
                stats_data = demo_stats_payload()
                kpi_source = "Demo"
    elif demo_data_enabled():
        stats_data = demo_stats_payload()
        kpi_source = "Demo"
        st.info(
            "KPI đang dùng **dữ liệu mẫu (demo)** — bật API/DB thật hoặc đặt `DASHBOARD_DEMO_DATA=0` để tắt."
        )
    else:
        stats_data = empty_stats_placeholder()
        kpi_source = "Unavailable"
        st.warning(
            "Không tải được `dashboard/stats` và demo đang **tắt** (`DASHBOARD_DEMO_DATA=0`). "
            "KPI = 0; kiểm tra `API_BASE_URL` và analytics-api."
        )

    # Normalize borough filters for API calls (drop 'All City')
    borough_filters = [b for b in filters['boroughs'] if b != "All City"] if filters.get('boroughs') else []

    # Enrich current conditions with real weather forecast (independent of trips).
    # This keeps weather "real" even when trips are simulated / historical.
    try:
        w = fetch_data("weather/forecast", {"hours": 24})
        if w and w.get("success"):
            cur = (w.get("data") or {}).get("current") or {}
            stats_data["weather_condition"] = cur.get("weather_condition", "N/A")
            stats_data["temperature"] = cur.get("temperature_celsius", None)
            stats_data["humidity"] = cur.get("humidity_percent", None)
    except Exception:
        pass

    # Date range for time series
    start_date = filters.get("start_date", datetime.now() - timedelta(days=7))
    end_date = filters.get("end_date", datetime.now())
    if isinstance(start_date, datetime):
        start_date_dt = start_date
    else:
        start_date_dt = datetime.combine(start_date, datetime.min.time())
    if isinstance(end_date, datetime):
        end_date_dt = end_date.replace(hour=23, minute=59, second=59)
    else:
        end_date_dt = datetime.combine(end_date, datetime.max.time().replace(microsecond=0))

    common_ts_params = {
        "start_date": start_date_dt.isoformat(),
        "end_date": end_date_dt.isoformat(),
    }
    if borough_filters:
        common_ts_params["boroughs"] = borough_filters

    trips_ts_resp = fetch_data(
        "analytics/time-series",
        {"metric": "trip_count", **common_ts_params},
    )
    revenue_ts_resp = fetch_data(
        "analytics/time-series",
        {"metric": "revenue", **common_ts_params},
    )
    ts_ok = (
        trips_ts_resp
        and trips_ts_resp.get("success")
        and revenue_ts_resp
        and revenue_ts_resp.get("success")
    )
    trip_series: list = []
    revenue_series: list = []
    if ts_ok:
        trip_series = extract_time_series_from_response(trips_ts_resp)
        revenue_series = extract_time_series_from_response(revenue_ts_resp)
        if not trip_series or not revenue_series:
            ts_ok = False
        elif demo_data_enabled() and time_series_all_values_zero(
            trip_series
        ) and time_series_all_values_zero(revenue_series):
            # API often returns 200 + hourly buckets filled with 0 when DB/Iceberg is empty
            ts_ok = False

    if ts_ok:
        charts_source = "API"
    elif demo_data_enabled():
        trip_series, revenue_series = demo_hourly_series(start_date_dt, end_date_dt)
        charts_source = "Demo"
    else:
        trip_series, revenue_series = [], []
        charts_source = "Unavailable"

    render_status_metrics(api_live, kpi_source, charts_source)

    # Render KPI cards
    st.header("Key Performance Indicators")
    if not stats_from_api and not demo_data_enabled():
        st.caption("KPI = 0 vì không có `dashboard/stats` và demo đang tắt.")
    render_kpi_cards(stats_data)

    st.divider()

    # Main charts section
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Trip volume & revenue")
        if trip_series and revenue_series:
            try:
                fig_timeseries = render_time_series_trips_and_revenue(
                    trip_series, revenue_series
                )
                st.plotly_chart(fig_timeseries, use_container_width=True)
            except Exception as e:
                logger.warning("Main time-series chart failed: %s", e)
                if demo_data_enabled():
                    trip_fb, rev_fb = demo_hourly_series(start_date_dt, end_date_dt)
                    st.info(
                        "Lỗi khi vẽ biểu đồ từ dữ liệu API — đang hiển thị **dữ liệu mẫu**."
                    )
                    fig_timeseries = render_time_series_trips_and_revenue(
                        trip_fb, rev_fb
                    )
                    st.plotly_chart(fig_timeseries, use_container_width=True)
                else:
                    st.error(f"Không vẽ được biểu đồ chuỗi thời gian: {e}")

            # Live feed: fetch recent trips from a wider window (hours_back=24) then
            # filter to last X minutes client-side. This is robust for demo datasets
            # where the latest pickups may not be near "now".
            # (keeps it working even if API doesn't have a dedicated endpoint yet).
            recent_resp = fetch_data(
                "trips/recent",
                {"limit": 500, "hours_back": 24},
            )
            trips_raw = None
            if recent_resp and recent_resp.get("success") and recent_resp.get("data"):
                trips_raw = recent_resp["data"]
            elif demo_data_enabled():
                trips_raw = demo_recent_trips_rows(8)

            if trips_raw:
                try:
                    now = datetime.now()
                    live_minutes = int(filters.get("live_minutes", 5))
                    live_max_rows = int(filters.get("live_max_rows", 120))
                    cutoff = now - timedelta(minutes=live_minutes)

                    # If there are no "now-ish" trips (common in static historical datasets),
                    # pin the live window to the latest pickup_datetime observed so the UI
                    # still behaves like a stream.
                    pickups = pd.to_datetime(
                        [t.get("pickup_datetime") for t in trips_raw if isinstance(t, dict)],
                        errors="coerce",
                    )
                    if len(pickups) and pd.notna(pickups).any():
                        latest_pu = pickups.max()
                        if isinstance(latest_pu, pd.Timestamp) and latest_pu.to_pydatetime() < cutoff:
                            cutoff = latest_pu.to_pydatetime() - timedelta(minutes=live_minutes)

                    # Maintain a simple append-only buffer in session_state so the table "streams"
                    # new rows across reruns.
                    buf_key = "live_trips_buffer"
                    seen_key = "live_trips_seen"
                    if buf_key not in st.session_state:
                        st.session_state[buf_key] = []
                    if seen_key not in st.session_state:
                        st.session_state[seen_key] = set()

                    new_rows = []
                    for t in trips_raw:
                        pu = pd.to_datetime(t.get("pickup_datetime"), errors="coerce")
                        if pd.isna(pu):
                            continue
                        if pu.to_pydatetime() < cutoff:
                            continue
                        do_raw = t.get("dropoff_datetime")
                        do = pd.to_datetime(do_raw, errors="coerce") if do_raw else pd.NaT

                        # Stable-ish unique key
                        trip_key = (
                            str(t.get("trip_id") or "")
                            or f"{t.get('vendor_id','')}-{t.get('pickup_datetime','')}-{t.get('dropoff_datetime','')}-{t.get('pickup_location_id','')}-{t.get('dropoff_location_id','')}"
                        )
                        if trip_key in st.session_state[seen_key]:
                            continue
                        st.session_state[seen_key].add(trip_key)

                        if not pd.isna(do) and pd.Timestamp(do) > pd.Timestamp(now):
                            status = "Chưa trả khách"
                        else:
                            status = "Đã trả khách"
                        do_str = do.strftime("%d/%m %H:%M") if not pd.isna(do) else "-"
                        new_rows.append(
                            {
                                "pickup_dt": pu.to_pydatetime(),
                                "Thời điểm đón": pu.strftime("%d/%m %H:%M"),
                                "Thời điểm trả": do_str,
                                "Khách": int(t.get("passenger_count") or 0),
                                "Cước phí ($)": round(float(t.get("fare_amount") or 0), 2),
                                "Tổng ($)": round(float(t.get("total_amount") or 0), 2),
                                "Trạng thái": status,
                            }
                        )

                    # Append newest first
                    if new_rows:
                        # keep only rows in window (drop old from buffer)
                        st.session_state[buf_key].extend(new_rows)

                    buf = [
                        r for r in st.session_state[buf_key]
                        if isinstance(r.get("pickup_dt"), datetime) and r["pickup_dt"] >= cutoff
                    ]
                    # Sort desc by pickup_dt, cap rows
                    buf.sort(key=lambda r: r.get("pickup_dt") or datetime.min, reverse=True)
                    buf = buf[:live_max_rows]
                    st.session_state[buf_key] = buf

                    if buf:
                        df_live = pd.DataFrame(buf).drop(columns=["pickup_dt"], errors="ignore")
                        cap = f"New trips in last {live_minutes} minutes (append dần)"
                        if not (recent_resp and recent_resp.get("success") and recent_resp.get("data")):
                            cap += " — dữ liệu mẫu"
                        st.caption(cap)
                        st.dataframe(
                            df_live,
                            use_container_width=True,
                            height=280,
                            column_config={
                                "Trạng thái": st.column_config.TextColumn("Trạng thái", width="medium"),
                            },
                        )
                    else:
                        st.caption(f"Chưa có chuyến mới trong {live_minutes} phút gần nhất.")
                except Exception as e:
                    st.warning(f"Lỗi khi tải chuyến gần đây: {e}")
            else:
                st.caption("Không có dữ liệu chuyến gần đây.")
        else:
            st.warning(
                "Không có chuỗi thời gian (API lỗi và demo tắt). Bật `DASHBOARD_DEMO_DATA=1` để xem bản mẫu."
            )
    
    with col2:
        # Top zones performance
        if stats_data.get('top_zones'):
            fig_zones = render_zone_performance(stats_data['top_zones'])
            st.plotly_chart(fig_zones, use_container_width=True)
        
        # Current conditions
        st.subheader("Current Conditions")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Weather", stats_data.get('weather_condition', 'N/A'))
            st.metric("Peak Hour", stats_data.get('peak_hour', 'N/A'))
        with col2:
            # Try to get temperature/humidity from weather API if available (round to 1 decimal)
            temp = stats_data.get('temperature', None)
            humidity = stats_data.get('humidity', None)
            temp_str = f"{round(float(temp), 1)}°C" if temp is not None else "N/A"
            humidity_str = f"{round(float(humidity), 1)}%" if humidity is not None else "N/A"
            st.metric("Temperature", temp_str)
            st.metric("Humidity", humidity_str)

        # Real forecast panel (always real weather; independent of trips)
        render_weather_forecast_panel(hours=24)
    
    st.divider()
    
    # Activity map (near-real-time)
    st.header("Bản đồ hoạt động zone")
    st.caption(
        "Hoạt động zone theo cửa sổ 15/30/60 phút (fallback 180 phút nếu trống). "
        "Khi API trống và bật demo, map dùng điểm mẫu quanh NYC."
    )
    map_window = int(filters.get("map_window_minutes", 30))
    fig_map, activity_df = render_real_time_map(minutes_back=map_window, simulated=bool(use_simulated))
    if fig_map:
        st.caption(f"Showing zone activity in the last {map_window} minutes (fallback 180m if empty).")
        st.plotly_chart(fig_map, use_container_width=True)
        if not activity_df.empty:
            # Quick "top zones" table for the selected window
            cols = []
            if "zone_name" in activity_df.columns:
                cols.append("zone_name")
            if "trip_count" in activity_df.columns:
                cols.append("trip_count")
            if "total_revenue" in activity_df.columns:
                cols.append("total_revenue")
            if cols:
                out = activity_df[cols].copy()
                if "trip_count" in out.columns:
                    out["trip_count"] = pd.to_numeric(out["trip_count"], errors="coerce").fillna(0)
                    out = out.sort_values("trip_count", ascending=False).head(10)
                st.caption(f"Top zones in last {map_window} minutes")
                st.dataframe(out, use_container_width=True, height=260)
    else:
        st.info("No real-time activity data available.")
    
    # (Removed) ML hourly analytics section
    
    # Auto-refresh
    if filters['auto_refresh']:
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Dashboard error: {e}")
        st.info("Try refreshing the page or check if the API service is running.")
