from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any, Optional

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import json
from pathlib import Path


st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")
st.title("Analytics")


# Docker: analytics-api. Local: e.g. API_BASE_URL=http://127.0.0.1:8000/api/v1
API_BASE_URL = os.getenv("API_BASE_URL", "http://analytics-api:8000/api/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "demo-api-key-2024")


def _api_root_url() -> str:
    u = API_BASE_URL.rstrip("/")
    suffix = "/api/v1"
    if u.endswith(suffix):
        return u[: -len(suffix)]
    return u


def _get_api_headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY}


@st.cache_data(show_spinner=False, ttl=20)
def is_api_reachable() -> bool:
    try:
        r = requests.get(f"{_api_root_url()}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


@st.cache_data(show_spinner=False, ttl=60)
def fetch_json(endpoint: str, params: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    try:
        resp = requests.get(
            f"{API_BASE_URL}/{endpoint.lstrip('/')}",
            headers=_get_api_headers(),
            params=params,
            timeout=30,
        )
        if resp.status_code != 200:
            return None
        return resp.json()
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def load_taxi_zones_geojson() -> dict:
    geo_path = Path(__file__).resolve().parents[1] / "assets" / "taxi_zones.geojson"
    return json.loads(geo_path.read_text())


def _parse_series(resp: Optional[dict[str, Any]]) -> pd.DataFrame:
    empty = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([], utc=True),
            "value": pd.Series([], dtype="float64"),
        }
    )
    if not resp or not resp.get("success"):
        return empty
    data = resp.get("data") or {}
    series = data.get("series") if isinstance(data, dict) else None
    if not series:
        return empty
    df = pd.DataFrame(series)
    if df.empty:
        return empty
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["timestamp", "value"]).sort_values("timestamp")
    return df


def _kpi_card(label: str, value: Any, help_text: Optional[str] = None) -> None:
    if help_text:
        st.metric(label, value, help=help_text)
    else:
        st.metric(label, value)


# Shared colors for dark charts (used across sections, including Peak time)
ACCENT = "#6C7BFF"  # minimal but eye-catching
ACCENT_SOFT = "rgba(108,123,255,0.35)"
TEXT_MUTED = "rgba(148,163,184,0.9)"


def _aggregate_series(df: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """Aggregate hourly series to daily/weekly for historical analytics."""
    if df.empty:
        return pd.DataFrame(columns=["ts", "value"])
    out = df.copy()
    ts = out["timestamp"]
    if granularity == "Hourly":
        out["ts"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        return out[["ts", "value"]]
    if granularity == "Daily":
        out["ts"] = ts.dt.tz_convert("UTC").dt.floor("D").dt.tz_localize(None)
        return out.groupby("ts", as_index=False)["value"].sum()
    # Weekly (week start Monday)
    out["ts"] = (ts.dt.tz_convert("UTC") - pd.to_timedelta(ts.dt.weekday, unit="D")).dt.floor("D").dt.tz_localize(None)
    return out.groupby("ts", as_index=False)["value"].sum()


def _previous_period_range(start_d, end_d):
    days = (end_d - start_d).days
    prev_end = start_d - timedelta(days=1)
    prev_start = prev_end - timedelta(days=days)
    return prev_start, prev_end


api_live = is_api_reachable()

if not api_live:
    st.warning(
        "Không kết nối được Analytics API. Hãy kiểm tra `API_BASE_URL` / Docker service `analytics-api`."
    )
    st.stop()


with st.sidebar:
    st.subheader("Filters")
    st.caption("Các filter áp dụng cho toàn bộ biểu đồ trong trang Analytics.")

    today = datetime.now().date()
    preset = st.radio(
        "Date preset",
        options=["6 months (06/2025–11/2025)", "By month", "Custom"],
        index=0,
        horizontal=True,
        help="Trang này tập trung 6 tháng ingest thật. Chọn 'By month' để lọc theo từng tháng.",
    )

    # Project-specific: real ingested window
    ing_start = date(2025, 6, 1)
    ing_end = date(2025, 11, 30)

    if preset == "6 months (06/2025–11/2025)":
        start_date = ing_start
        end_date = ing_end
        st.caption(f"Đang chọn: {start_date} → {end_date}")
    elif preset == "By month":
        month_options = [
            ("2025-06", "Jun 2025"),
            ("2025-07", "Jul 2025"),
            ("2025-08", "Aug 2025"),
            ("2025-09", "Sep 2025"),
            ("2025-10", "Oct 2025"),
            ("2025-11", "Nov 2025"),
        ]
        month_key = st.selectbox(
            "Month",
            options=[m[0] for m in month_options],
            format_func=lambda k: dict(month_options).get(k, k),
            index=0,
            help="Lọc đúng 1 tháng (UTC).",
        )
        y, m = month_key.split("-")
        y_i = int(y)
        m_i = int(m)
        start_date = date(y_i, m_i, 1)
        # end = last day of month
        if m_i == 12:
            end_date = date(y_i, 12, 31)
        else:
            end_date = date(y_i, m_i + 1, 1) - timedelta(days=1)
        st.caption(f"Đang chọn: {start_date} → {end_date}")
    else:
        default_start = ing_start
        default_end = ing_end
        start_date = st.date_input("Start date", value=default_start)
        end_date = st.date_input("End date", value=default_end)

    if start_date > end_date:
        st.error("Start date phải <= End date.")
        st.stop()

    # Guardrail: this project only has reliable historical data in 06/2025–11/2025.
    # If user picks dates outside, clamp to the ingested window so the page doesn't look "broken".
    orig_start, orig_end = start_date, end_date
    start_date = max(start_date, ing_start)
    end_date = min(end_date, ing_end)
    if (start_date, end_date) != (orig_start, orig_end):
        st.info(
            f"Khoảng bạn chọn ({orig_start} → {orig_end}) không nằm trong window ingest thật. "
            f"Trang đã tự điều chỉnh về **{start_date} → {end_date}**."
        )

    borough_options = ["All City", "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "Unknown"]
    boroughs_selected = st.multiselect(
        "Borough (vùng)",
        options=borough_options,
        default=["All City"],
        help="Chọn 1+ borough để lọc Trips/Revenue theo vùng. 'All City' = không lọc.",
    )
    boroughs = [b for b in boroughs_selected if b != "All City"] or None

    st.divider()
    # Fixed controls (keep UI simple for reporting/demo)
    granularity = "Daily"
    show_compare = False

    metric_choice = "revenue"

    # Always request ClickHouse when available (API still falls back when needed).
    use_clickhouse = True

    zones_limit = 25

    month_options = pd.date_range(
        start=pd.to_datetime(start_date).replace(day=1),
        end=pd.to_datetime(end_date).replace(day=1),
        freq="MS",
    )
    map_month = (month_options[-1].date() if len(month_options) else start_date)


params_range = {
    "start_date": datetime.combine(start_date, datetime.min.time()).isoformat(),
    "end_date": datetime.combine(end_date, datetime.max.time().replace(microsecond=0)).isoformat(),
    "use_clickhouse": bool(use_clickhouse),
}

ts_params = dict(params_range)
if boroughs:
    ts_params["boroughs"] = boroughs

# When the user selects Daily/Weekly, request aggregated series from API to avoid
# expensive hourly queries across long ranges.
api_granularity = {"Hourly": "hour", "Daily": "day", "Weekly": "week"}.get(granularity, "day")
ts_params["granularity"] = api_granularity


st.subheader("Overview")

# KPI row: derive from time-series and zone metrics; show totals in selected range.
ts_main = _parse_series(fetch_json("analytics/time-series", {**ts_params, "metric": metric_choice}))
ts_trips = _parse_series(fetch_json("analytics/time-series", {**ts_params, "metric": "trip_count"}))
ts_revenue = _parse_series(fetch_json("analytics/time-series", {**ts_params, "metric": "revenue"}))
ts_avg_fare = _parse_series(fetch_json("analytics/time-series", {**ts_params, "metric": "avg_fare"}))

if ts_main.empty:
    # Retry once without borough filter (a too-strict borough filter can lead to empty series)
    if boroughs:
        ts_params_no_b = dict(ts_params)
        ts_params_no_b.pop("boroughs", None)
        ts_main = _parse_series(fetch_json("analytics/time-series", {**ts_params_no_b, "metric": metric_choice}))
        ts_trips = _parse_series(fetch_json("analytics/time-series", {**ts_params_no_b, "metric": "trip_count"}))
        ts_revenue = _parse_series(fetch_json("analytics/time-series", {**ts_params_no_b, "metric": "revenue"}))
        ts_avg_fare = _parse_series(fetch_json("analytics/time-series", {**ts_params_no_b, "metric": "avg_fare"}))

    if ts_main.empty:
        st.warning("Không có dữ liệu time-series cho khoảng ngày/filters đã chọn.")
        st.caption("Gợi ý: chọn preset **6 months (06/2025–11/2025)** hoặc bỏ filter Borough.")
        st.stop()

total_trips = float(ts_trips["value"].sum()) if not ts_trips.empty else 0.0
total_revenue = float(ts_revenue["value"].sum()) if not ts_revenue.empty else 0.0
avg_fare_overall = (total_revenue / total_trips) if total_trips > 0 else 0.0
periods_covered = int(len(ts_main))

delta_trips = None
delta_revenue = None
delta_avg_fare = None
if show_compare:
    prev_start, prev_end = _previous_period_range(start_date, end_date)
    prev_params_range = {
        "start_date": datetime.combine(prev_start, datetime.min.time()).isoformat(),
        "end_date": datetime.combine(prev_end, datetime.max.time().replace(microsecond=0)).isoformat(),
        "use_clickhouse": bool(use_clickhouse),
    }
    prev_ts_params = dict(prev_params_range)
    if boroughs:
        prev_ts_params["boroughs"] = boroughs
    prev_ts_params["granularity"] = api_granularity

    prev_trips = _parse_series(fetch_json("analytics/time-series", {**prev_ts_params, "metric": "trip_count"}))
    prev_revenue = _parse_series(fetch_json("analytics/time-series", {**prev_ts_params, "metric": "revenue"}))
    prev_total_trips = float(prev_trips["value"].sum()) if not prev_trips.empty else 0.0
    prev_total_revenue = float(prev_revenue["value"].sum()) if not prev_revenue.empty else 0.0
    prev_avg_fare = (prev_total_revenue / prev_total_trips) if prev_total_trips > 0 else 0.0

    def _pct(cur: float, prev: float) -> Optional[float]:
        if prev == 0:
            return None
        return (cur - prev) / prev * 100.0

    delta_trips = _pct(total_trips, prev_total_trips)
    delta_revenue = _pct(total_revenue, prev_total_revenue)
    delta_avg_fare = _pct(avg_fare_overall, prev_avg_fare)

zones_resp_for_kpi = fetch_json(
    "analytics/zones",
    {
        **params_range,
        "limit": int(zones_limit),
        "use_clickhouse": bool(use_clickhouse),
        **({"boroughs": boroughs} if boroughs else {}),
    },
)
zones_df_for_kpi = pd.DataFrame((zones_resp_for_kpi or {}).get("data") or [])

# For borough distribution (donut), don't restrict to Top N zones — otherwise only a couple
# of boroughs may appear (e.g., Queens/Manhattan dominating top zones).
zones_resp_all = fetch_json(
    "analytics/zones",
    {
        **params_range,
        "limit": 500,
        "use_clickhouse": bool(use_clickhouse),
        **({"boroughs": boroughs} if boroughs else {}),
    },
)
zones_df_all = pd.DataFrame((zones_resp_all or {}).get("data") or [])

avg_distance = None
if not zones_df_for_kpi.empty and "avg_distance" in zones_df_for_kpi.columns and "total_trips" in zones_df_for_kpi.columns:
    z = zones_df_for_kpi.copy()
    z["avg_distance"] = pd.to_numeric(z["avg_distance"], errors="coerce")
    z["total_trips"] = pd.to_numeric(z["total_trips"], errors="coerce").fillna(0)
    denom = float(z["total_trips"].sum())
    if denom > 0:
        avg_distance = float((z["avg_distance"] * z["total_trips"]).sum() / denom)

# KPI cards row (mimic PowerBI)
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    _kpi_card("Total revenue", f"{total_revenue:,.0f}")
with k2:
    _kpi_card("Trips number", f"{total_trips:,.0f}")
with k3:
    _kpi_card("Avg fare per trip", f"{avg_fare_overall:,.2f}")
with k4:
    _kpi_card("Avg trip distance", f"{avg_distance:,.2f}" if avg_distance is not None else "N/A")
with k5:
    _kpi_card("Buckets covered", f"{periods_covered:,}")

# (removed) peak hour info line in Overview


st.subheader("Trends")

trend_col1, trend_col2 = st.columns([1.0, 0.0001])
with trend_col1:
    trips_agg = _aggregate_series(ts_trips, granularity).rename(columns={"value": "trip_count"})
    revenue_agg = _aggregate_series(ts_revenue, granularity).rename(columns={"value": "revenue"})
    df_trend = trips_agg.merge(revenue_agg, on="ts", how="outer").sort_values("ts")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_trend["ts"], y=df_trend["trip_count"], mode="lines", name="Trips", line=dict(color="#1f77b4", width=2)))
    fig.add_trace(go.Scatter(x=df_trend["ts"], y=df_trend["revenue"], mode="lines", name="Revenue", line=dict(color="#2ca02c", width=2), yaxis="y2"))
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Time (UTC)"),
        yaxis=dict(title="Trips", rangemode="tozero", gridcolor="rgba(0,0,0,0.06)"),
        yaxis2=dict(
            title="Revenue",
            overlaying="y",
            side="right",
            rangemode="tozero",
            gridcolor="rgba(0,0,0,0.04)",
        ),
    )
    x_start = datetime.combine(start_date, datetime.min.time())
    x_end = datetime.combine(end_date, datetime.max.time().replace(microsecond=0))
    fig.update_xaxes(range=[x_start, x_end])
    st.plotly_chart(fig, use_container_width=True)

with trend_col2:
    # removed: redundant secondary metric chart
    pass


st.subheader("Pick-up / Drop-off locations by districts (Taxi Zones)")
try:
    zones_geojson = load_taxi_zones_geojson()
except Exception as e:
    zones_geojson = None
    st.warning(f"Không tìm thấy `serving/assets/taxi_zones.geojson` để vẽ map: {e}")

if zones_geojson:
    month_start = pd.to_datetime(map_month).to_pydatetime().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    month_end = (pd.to_datetime(month_start) + pd.offsets.MonthEnd(0)).to_pydatetime().replace(
        hour=23, minute=59, second=59, microsecond=0
    )

    flows_params = {
        "start_date": month_start.isoformat(),
        "end_date": month_end.isoformat(),
        "use_clickhouse": bool(use_clickhouse),
        "source": "auto",
    }
    if boroughs:
        flows_params["boroughs"] = boroughs

    flows_resp = fetch_json("analytics/flows/zones", flows_params)
    rows = ((flows_resp or {}).get("data") or {}).get("rows") or []
    flows_df = pd.DataFrame(rows)

    if flows_df.empty:
        st.warning("Không có dữ liệu flows cho tháng đã chọn.")
    else:
        flows_df["zone_id"] = pd.to_numeric(flows_df["zone_id"], errors="coerce")
        flows_df["pickup_trips"] = pd.to_numeric(flows_df.get("pickup_trips"), errors="coerce").fillna(0)
        flows_df["dropoff_trips"] = pd.to_numeric(flows_df.get("dropoff_trips"), errors="coerce").fillna(0)
        flows_df = flows_df.dropna(subset=["zone_id"]).copy()
        flows_df["zone_id"] = flows_df["zone_id"].astype(int)

        # Use single-hue scales per map (Pick-up=blue, Drop-off=yellow),
        # and clip each map to 5–95th percentile so high-volume zones
        # don't wash out the rest.
        # For pickup, use log scale for color so low-volume zones aren't washed out.
        flows_df["pickup_trips_log"] = np.log1p(flows_df["pickup_trips"].clip(lower=0).to_numpy(dtype=float))
        pu_max = float(flows_df["pickup_trips_log"].max()) if not flows_df.empty else 0.0
        pu_lo = float(flows_df["pickup_trips_log"].quantile(0.02)) if pu_max > 0 else 0.0
        pu_hi = float(flows_df["pickup_trips_log"].quantile(0.98)) if pu_max > 0 else 1.0

        do_max = float(flows_df["dropoff_trips"].max()) if not flows_df.empty else 0.0
        do_lo = float(flows_df["dropoff_trips"].quantile(0.05)) if do_max > 0 else 0.0
        do_hi = float(flows_df["dropoff_trips"].quantile(0.95)) if do_max > 0 else 1.0

        mcol1, mcol2 = st.columns(2)
        with mcol1:
            fig_pu = px.choropleth_mapbox(
                flows_df,
                geojson=zones_geojson,
                locations="zone_id",
                featureidkey="properties.zone_id",
                color="pickup_trips_log",
                color_continuous_scale="Blues",
                range_color=(pu_lo, pu_hi),
                mapbox_style="carto-positron",
                zoom=9.5,
                center={"lat": 40.72, "lon": -73.94},
                opacity=0.60,
                height=430,
                title=f"Pick-up locations · {month_start.strftime('%Y-%m')}",
                hover_data={"pickup_trips": ":,.0f", "zone_id": True, "pickup_trips_log": False},
            )
            fig_pu.update_layout(margin=dict(l=10, r=10, t=50, b=10))
            fig_pu.update_coloraxes(colorbar_title="Pickups")
            st.plotly_chart(fig_pu, use_container_width=True)
        with mcol2:
            fig_do = px.choropleth_mapbox(
                flows_df,
                geojson=zones_geojson,
                locations="zone_id",
                featureidkey="properties.zone_id",
                color="dropoff_trips",
                color_continuous_scale="YlOrBr",
                range_color=(do_lo, do_hi),
                mapbox_style="carto-positron",
                zoom=9.5,
                center={"lat": 40.72, "lon": -73.94},
                opacity=0.60,
                height=430,
                title=f"Drop-off locations · {month_start.strftime('%Y-%m')}",
                hover_data={"dropoff_trips": ":,.0f", "zone_id": True},
            )
            fig_do.update_layout(margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_do, use_container_width=True)


st.subheader("Top zones")
zones_df = zones_df_for_kpi.copy()
zones_df_donut = zones_df_all.copy()

if zones_df.empty:
    st.warning("Không có dữ liệu zones cho khoảng ngày đã chọn.")
else:
    ACCENT = "#6C7BFF"  # minimal but eye-catching
    ACCENT_SOFT = "rgba(108,123,255,0.35)"
    TEXT_MUTED = "rgba(148,163,184,0.9)"

    # API already filters by borough when selected; keep client-side filter as a guardrail.
    if boroughs and "borough" in zones_df.columns:
        zones_df = zones_df[zones_df["borough"].isin(boroughs)].copy()

    # Heuristics: common column names used by db_service/clickhouse_service
    zone_name_col = "zone_name" if "zone_name" in zones_df.columns else ("zone" if "zone" in zones_df.columns else None)
    trips_col = "total_trips" if "total_trips" in zones_df.columns else ("trips" if "trips" in zones_df.columns else None)
    revenue_col = "total_revenue" if "total_revenue" in zones_df.columns else ("revenue" if "revenue" in zones_df.columns else None)

    zc1, zc2, zc3 = st.columns([1.0, 1.0, 1.1])
    with zc1:
        if trips_col and zone_name_col:
            ztop = zones_df.sort_values(trips_col, ascending=False).head(15)
            ztop = ztop.iloc[::-1].copy()  # show biggest on top for horizontal bars
            colors = [ACCENT_SOFT] * len(ztop)
            for i in range(1, min(3, len(colors)) + 1):
                colors[-i] = ACCENT
            fig_z = go.Figure(
                go.Bar(
                    x=ztop[trips_col],
                    y=ztop[zone_name_col],
                    orientation="h",
                    marker=dict(color=colors),
                    hovertemplate="%{y}<br>Trips=%{x:,.0f}<extra></extra>",
                )
            )
            fig_z.update_layout(
                template="plotly_dark",
                height=520,
                title="Top zones by trips",
                margin=dict(l=10, r=10, t=50, b=10),
                xaxis=dict(title=None, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                yaxis=dict(title=None, automargin=True),
                showlegend=False,
                font=dict(color="rgba(226,232,240,0.95)"),
                title_font=dict(color="rgba(226,232,240,0.95)"),
            )
            st.plotly_chart(fig_z, use_container_width=True)
        else:
            if not zone_name_col:
                st.info("API zones thiếu cột zone name (zone_name/zone).")
            else:
                st.info("API zones chưa trả về cột trips (total_trips/trips).")

    with zc2:
        if revenue_col and zone_name_col:
            ztop_r = zones_df.sort_values(revenue_col, ascending=False).head(15)
            ztop_r = ztop_r.iloc[::-1].copy()
            colors = [ACCENT_SOFT] * len(ztop_r)
            for i in range(1, min(3, len(colors)) + 1):
                colors[-i] = ACCENT
            fig_zr = go.Figure(
                go.Bar(
                    x=ztop_r[revenue_col],
                    y=ztop_r[zone_name_col],
                    orientation="h",
                    marker=dict(color=colors),
                    hovertemplate="%{y}<br>Revenue=%{x:,.0f}<extra></extra>",
                )
            )
            fig_zr.update_layout(
                template="plotly_dark",
                height=520,
                title="Top zones by revenue",
                margin=dict(l=10, r=10, t=50, b=10),
                xaxis=dict(title=None, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                yaxis=dict(title=None, automargin=True),
                showlegend=False,
                font=dict(color="rgba(226,232,240,0.95)"),
                title_font=dict(color="rgba(226,232,240,0.95)"),
            )
            st.plotly_chart(fig_zr, use_container_width=True)
        else:
            if not zone_name_col:
                st.info("API zones thiếu cột zone name (zone_name/zone).")
            else:
                st.info("API zones chưa trả về cột revenue (total_revenue/revenue).")

    with zc3:
        # If user filtered to a single borough, a borough donut is not useful.
        # Show zone distribution within that borough instead.
        zone_col_for_donut = zone_name_col or "zone_name"
        if boroughs and len(boroughs) == 1:
            if zone_col_for_donut in zones_df.columns and trips_col:
                zz = zones_df.copy()
                zz[zone_col_for_donut] = zz[zone_col_for_donut].fillna("Unknown Zone")
                zz[trips_col] = pd.to_numeric(zz[trips_col], errors="coerce").fillna(0)
                zz = zz.sort_values(trips_col, ascending=False).head(12)
                fig_d = px.pie(
                    zz,
                    names=zone_col_for_donut,
                    values=trips_col,
                    hole=0.65,
                    title=f"Trips distribution by zone · {boroughs[0]}",
                    template="plotly_white",
                )
                fig_d.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
                st.plotly_chart(fig_d, use_container_width=True)
            else:
                st.info("Donut theo zone cần cột zone name + trips.")
        else:
            if "borough" in zones_df_donut.columns and trips_col:
                b = zones_df_donut.copy()
                b["borough"] = b["borough"].fillna("Unknown")
                b[trips_col] = pd.to_numeric(b[trips_col], errors="coerce").fillna(0)
                bsum = b.groupby("borough", as_index=False)[trips_col].sum().sort_values(trips_col, ascending=False)
                donut_colors = [
                    ACCENT,
                    "rgba(108,123,255,0.65)",
                    "rgba(148,163,184,0.85)",
                    "rgba(148,163,184,0.60)",
                    "rgba(148,163,184,0.45)",
                    "rgba(148,163,184,0.35)",
                    "rgba(148,163,184,0.25)",
                ]
                fig_d = px.pie(
                    bsum,
                    names="borough",
                    values=trips_col,
                    hole=0.65,
                    title="Trips distribution by borough",
                    template="plotly_dark",
                    color_discrete_sequence=donut_colors,
                )
                fig_d.update_traces(textinfo="percent", textfont=dict(color="rgba(226,232,240,0.95)"))
                fig_d.update_layout(
                    height=520,
                    margin=dict(l=10, r=10, t=50, b=10),
                    legend=dict(orientation="h", font=dict(color=TEXT_MUTED)),
                    font=dict(color="rgba(226,232,240,0.95)"),
                    title_font=dict(color="rgba(226,232,240,0.95)"),
                )
                st.plotly_chart(fig_d, use_container_width=True)
            else:
                st.info("Donut cần cột borough + trips.")

    with st.expander("Zones table (raw)", expanded=False):
        st.dataframe(zones_df, use_container_width=True, height=280)


st.subheader("Peak time (Hour & Day-of-week)")

    # Always compute peak hour/day from HOURLY trips, regardless of the chosen
    # API granularity for the main trend charts.
peak_ts_params = dict(ts_params)
peak_ts_params["granularity"] = "hour"
ts_trips_hourly = _parse_series(fetch_json("analytics/time-series", {**peak_ts_params, "metric": "trip_count"}))
df_heat = ts_trips_hourly.copy()
if df_heat.empty:
    st.info("Không đủ dữ liệu để vẽ heatmap.")
else:
    df_heat["timestamp"] = pd.to_datetime(df_heat["timestamp"], utc=True, errors="coerce")
    df_heat = df_heat.dropna(subset=["timestamp"]).copy()
    if df_heat.empty:
        st.info("Không đủ dữ liệu để vẽ heatmap.")
    else:
        df_heat["dow"] = df_heat["timestamp"].dt.dayofweek  # Monday=0
        df_heat["hour"] = df_heat["timestamp"].dt.hour
        heat = (
            df_heat.groupby(["dow", "hour"])["value"]
            .mean()
            .reset_index()
            .rename(columns={"value": "avg_trip_count"})
        )
        # Peak hour and peak day (aggregated)
        by_hour = heat.groupby("hour", as_index=False)["avg_trip_count"].mean().sort_values("hour")
        by_dow = heat.groupby("dow", as_index=False)["avg_trip_count"].mean().sort_values("dow")

        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        by_dow["dow_name"] = by_dow["dow"].astype(int).map(lambda i: dow_names[i] if 0 <= i < 7 else str(i))

        peak_hour_row = by_hour.loc[by_hour["avg_trip_count"].idxmax()] if not by_hour.empty else None
        peak_dow_row = by_dow.loc[by_dow["avg_trip_count"].idxmax()] if not by_dow.empty else None

        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            st.metric(
                "Peak hour (UTC)",
                f"{int(peak_hour_row['hour']):02d}:00" if peak_hour_row is not None else "N/A",
            )
        with pc2:
            st.metric(
                "Peak day",
                str(peak_dow_row["dow_name"]) if peak_dow_row is not None else "N/A",
            )
        with pc3:
            peak_val = float(peak_hour_row["avg_trip_count"]) if peak_hour_row is not None else 0.0
            st.metric("Peak avg trips", f"{peak_val:,.0f}")

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            peak_hour = int(peak_hour_row["hour"]) if peak_hour_row is not None else None
            hour_colors = [
                (ACCENT if (peak_hour is not None and int(h) == peak_hour) else ACCENT_SOFT)
                for h in by_hour["hour"].tolist()
            ]
            fig_h1 = go.Figure(
                go.Bar(
                    x=by_hour["hour"],
                    y=by_hour["avg_trip_count"],
                    marker=dict(color=hour_colors),
                    hovertemplate="Hour=%{x}:00<br>Avg trips=%{y:,.0f}<extra></extra>",
                )
            )
            fig_h1.update_layout(
                template="plotly_dark",
                height=320,
                title="Avg trips by hour (selected range)",
                margin=dict(l=10, r=10, t=50, b=10),
                xaxis=dict(title="Hour (UTC)", dtick=1, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                yaxis=dict(title="Avg trips", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                showlegend=False,
                font=dict(color="rgba(226,232,240,0.95)"),
                title_font=dict(color="rgba(226,232,240,0.95)"),
            )
            st.plotly_chart(fig_h1, use_container_width=True)
        with c2:
            peak_day = str(peak_dow_row["dow_name"]) if peak_dow_row is not None else None
            day_colors = [
                (ACCENT if (peak_day is not None and str(d) == peak_day) else ACCENT_SOFT)
                for d in by_dow["dow_name"].tolist()
            ]
            fig_h2 = go.Figure(
                go.Bar(
                    x=by_dow["dow_name"],
                    y=by_dow["avg_trip_count"],
                    marker=dict(color=day_colors),
                    hovertemplate="Day=%{x}<br>Avg trips=%{y:,.0f}<extra></extra>",
                )
            )
            fig_h2.update_layout(
                template="plotly_dark",
                height=320,
                title="Avg trips by day-of-week (selected range)",
                margin=dict(l=10, r=10, t=50, b=10),
                xaxis=dict(title="Day", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                yaxis=dict(title="Avg trips", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                showlegend=False,
                font=dict(color="rgba(226,232,240,0.95)"),
                title_font=dict(color="rgba(226,232,240,0.95)"),
            )
            st.plotly_chart(fig_h2, use_container_width=True)

with st.expander("Gợi ý đọc peak time (seasonality)", expanded=False):
    st.markdown(
        "- Biểu đồ cho thấy **giờ cao điểm** và **ngày cao điểm** dựa trên trung bình trips trong khoảng chọn.\n"
        "- Chọn **6 tháng** sẽ nhìn seasonality ổn định hơn so với chỉ 1 tháng."
    )


st.subheader("Weather impact (explain / drivers)")
weather_resp = fetch_json("analytics/weather-impact", params_range)
weather_df = pd.DataFrame((weather_resp or {}).get("data") or [])
if weather_df.empty:
    st.warning("Không có dữ liệu weather-impact cho khoảng ngày đã chọn.")
else:
    # Time-series only (X = date):
    #  - Trips (daily total) vs Temperature (°C)
    #  - Keep this view only to avoid duplicated/unclear axes.
    need_weather = {"date", "temperature_celsius"}
    if not need_weather.issubset(set(weather_df.columns)):
        st.info("Dữ liệu weather-impact thiếu `date` hoặc `temperature_celsius`; mở bảng raw để xem schema.")
    else:
        w = weather_df.copy()
        w["date"] = pd.to_datetime(w["date"], utc=True, errors="coerce").dt.tz_convert("UTC").dt.floor("D").dt.tz_localize(None)
        w["temperature_celsius"] = pd.to_numeric(w["temperature_celsius"], errors="coerce")
        if "weather_condition" in w.columns:
            w["weather_condition"] = (
                w["weather_condition"]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
            )
        else:
            w["weather_condition"] = "unknown"
        w = w.dropna(subset=["date", "temperature_celsius"]).copy()

        trips_daily_params = dict(ts_params)
        trips_daily_params["granularity"] = "day"
        trips = _parse_series(fetch_json("analytics/time-series", {**trips_daily_params, "metric": "trip_count"}))
        if not trips.empty:
            trips["timestamp"] = pd.to_datetime(trips["timestamp"], utc=True, errors="coerce")
            trips = trips.dropna(subset=["timestamp"]).copy()
            trips["date"] = trips["timestamp"].dt.tz_convert("UTC").dt.floor("D").dt.tz_localize(None)
            trips["value"] = pd.to_numeric(trips["value"], errors="coerce").fillna(0.0)
            trips_d = trips.groupby("date", as_index=False)["value"].sum().rename(columns={"value": "trip_count"})
        else:
            trips_d = pd.DataFrame(columns=["date", "trip_count"])

        df_scatter = w.merge(trips_d, on="date", how="left")
        df_scatter["trip_count"] = pd.to_numeric(df_scatter.get("trip_count"), errors="coerce").fillna(0.0)
        df_scatter = df_scatter.dropna(subset=["temperature_celsius", "trip_count"]).copy()
        df_scatter = df_scatter.sort_values("date")

        if df_scatter.empty:
            st.info("Không đủ dữ liệu để vẽ chart theo ngày (thiếu temperature hoặc trip_count theo ngày).")
        else:
            st.caption("X = thời gian (ngày) · Trips (trục trái) · Nhiệt độ (trục phải) · Hover để xem condition")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_scatter["date"],
                    y=df_scatter["trip_count"],
                    mode="lines+markers",
                    name="Trips",
                    line=dict(color="#6C7BFF", width=2),
                    marker=dict(size=5),
                    customdata=np.stack(
                        [
                            df_scatter["temperature_celsius"].to_numpy(dtype=float),
                            df_scatter["weather_condition"].astype(str).to_numpy(),
                        ],
                        axis=1,
                    ),
                    hovertemplate=(
                        "Date=%{x|%Y-%m-%d}<br>"
                        "Trips=%{y:,.0f}<br>"
                        "Temp=%{customdata[0]:.1f}°C<br>"
                        "Condition=%{customdata[1]}"
                        "<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_scatter["date"],
                    y=df_scatter["temperature_celsius"],
                    mode="lines",
                    name="Temperature (°C)",
                    line=dict(color="#E45756", width=2, dash="dash"),
                    yaxis="y2",
                    hovertemplate="Date=%{x|%Y-%m-%d}<br>Temp=%{y:.1f}°C<extra></extra>",
                )
            )
            fig.update_layout(
                template="plotly_white",
                height=520,
                title="Trips & Temperature over time (daily)",
                margin=dict(l=10, r=10, t=60, b=10),
                hovermode="x unified",
                xaxis=dict(title="Date (UTC)"),
                yaxis=dict(title="Trips (daily total)", rangemode="tozero"),
                yaxis2=dict(
                    title="Temperature (°C)",
                    overlaying="y",
                    side="right",
                    showgrid=False,
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Weather condition view (scatter): like classic "weather impact" plot
            # X: trips/day, Y: avg fare/day, color: condition, size: temperature (optional)
            need_cols = {"weather_condition", "trip_count", "temperature_celsius"}
            if "avg_fare_amount" not in df_scatter.columns:
                # Compute avg fare per day from revenue/trips when API doesn't provide it
                rev_daily_params = dict(ts_params)
                rev_daily_params["granularity"] = "day"
                rev_ts = _parse_series(fetch_json("analytics/time-series", {**rev_daily_params, "metric": "revenue"}))
                if not rev_ts.empty:
                    rev_ts["timestamp"] = pd.to_datetime(rev_ts["timestamp"], utc=True, errors="coerce")
                    rev_ts = rev_ts.dropna(subset=["timestamp"]).copy()
                    rev_ts["date"] = rev_ts["timestamp"].dt.tz_convert("UTC").dt.floor("D").dt.tz_localize(None)
                    rev_ts["value"] = pd.to_numeric(rev_ts["value"], errors="coerce").fillna(0.0)
                    rev_d = rev_ts.groupby("date", as_index=False)["value"].sum().rename(columns={"value": "revenue"})
                    df_scatter = df_scatter.merge(rev_d, on="date", how="left")
                    df_scatter["revenue"] = pd.to_numeric(df_scatter.get("revenue"), errors="coerce").fillna(0.0)
                    df_scatter["avg_fare_amount"] = np.where(
                        df_scatter["trip_count"].to_numpy(dtype=float) > 0,
                        df_scatter["revenue"].to_numpy(dtype=float) / df_scatter["trip_count"].to_numpy(dtype=float),
                        0.0,
                    )

            if {"weather_condition", "trip_count", "avg_fare_amount"}.issubset(set(df_scatter.columns)):
                dfw = df_scatter.copy()
                dfw["avg_fare_amount"] = pd.to_numeric(dfw["avg_fare_amount"], errors="coerce")
                dfw = dfw.dropna(subset=["trip_count", "avg_fare_amount"]).copy()
                if not dfw.empty:
                    fig_w = px.scatter(
                        dfw,
                        x="trip_count",
                        y="avg_fare_amount",
                        color="weather_condition",
                        size="temperature_celsius" if "temperature_celsius" in dfw.columns else None,
                        template="plotly_white",
                        height=420,
                        title="Trips vs Avg fare by weather condition (daily)",
                        labels={
                            "trip_count": "Trips/day",
                            "avg_fare_amount": "Avg fare ($)",
                            "weather_condition": "Condition",
                            "temperature_celsius": "Temp (°C)",
                        },
                        hover_name="date",
                        hover_data={"date": False, "temperature_celsius": ":.1f", "trip_count": ":,.0f", "avg_fare_amount": ":.2f"},
                    )
                    fig_w.update_layout(
                        margin=dict(l=10, r=10, t=60, b=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    st.plotly_chart(fig_w, use_container_width=True)

    with st.expander("Weather impact table (raw)", expanded=False):
        st.dataframe(weather_df, use_container_width=True, height=280)

