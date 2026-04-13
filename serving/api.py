from fastapi import FastAPI, HTTPException, Depends, Query, Security
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import List, Optional
from datetime import datetime, timedelta, date, time, timezone
import os
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import logging
import json as _json
import time as _time
import requests
import random
import threading
from config import settings
from database import DatabaseService
from clickhouse_service import get_clickhouse_service
from models import TripResponse, ZoneMetrics, WeatherImpact, RealTimeActivity, APIResponse, DashboardStats

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Shared control file (mounted via ./data:/app/data) to enable/disable realtime generator inserts.
GENERATOR_CONTROL_FILE = Path(os.getenv("GENERATOR_CONTROL_FILE", "/app/data/generator_control.json"))

_GEN_THREAD: threading.Thread | None = None
_GEN_STOP: threading.Event | None = None
_GEN_ZONE_CACHE: list[tuple[int, str, str]] | None = None  # (zone_id, zone_name, borough)


def _read_generator_enabled() -> bool:
    try:
        if not GENERATOR_CONTROL_FILE.exists():
            return True
        obj = _json.loads(GENERATOR_CONTROL_FILE.read_text() or "{}")
        return bool(obj.get("enabled", True))
    except Exception:
        return True


def _write_generator_enabled(enabled: bool) -> None:
    GENERATOR_CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
    GENERATOR_CONTROL_FILE.write_text(
        _json.dumps({"enabled": bool(enabled), "updated_at": datetime.utcnow().isoformat()})
    )

# Initialize database services
db_service = None
clickhouse_service = None
if settings:
    db_service = DatabaseService(settings.database_url)
    clickhouse_service = get_clickhouse_service()
    if clickhouse_service:
        logger.info("ClickHouse service available for real-time queries")

# Weather (OpenWeather)
_WEATHER_CACHE: dict = {"ts": 0.0, "data": None}


def _get_openweather_key() -> Optional[str]:
    k = os.getenv("OPENWEATHER_API_KEY") or ""
    return k.strip() or None


def _fetch_openweather_forecast(lat: float = 40.7128, lon: float = -74.0060) -> dict:
    """
    Fetch 5-day / 3-hour forecast from OpenWeather (units=metric).
    """
    api_key = _get_openweather_key()
    if not api_key:
        raise HTTPException(status_code=503, detail="OPENWEATHER_API_KEY is not set")

    url = "https://api.openweathermap.org/data/2.5/forecast"
    resp = requests.get(
        url,
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
        timeout=10,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"OpenWeather error: {resp.status_code}")
    payload = resp.json()

    rows: list[dict] = []
    for item in payload.get("list", []) or []:
        dt_txt = item.get("dt_txt")
        ts = item.get("dt")
        main = item.get("main") or {}
        weather_list = item.get("weather") or []
        condition = (weather_list[0].get("main") if weather_list else None) or "unknown"
        rows.append(
            {
                "ts": int(ts) if ts is not None else None,
                "ts_iso": (datetime.utcfromtimestamp(int(ts)).isoformat() + "Z") if ts is not None else dt_txt,
                "temperature_celsius": float(main.get("temp") or 0.0),
                "humidity_percent": float(main.get("humidity") or 0.0),
                "weather_condition": str(condition).lower(),
            }
        )

    city = payload.get("city") or {}
    return {
        "location": {
            "name": city.get("name") or "NYC",
            "lat": float(city.get("coord", {}).get("lat") or lat),
            "lon": float(city.get("coord", {}).get("lon") or lon),
        },
        "updated_at_utc": datetime.utcnow().isoformat() + "Z",
        "forecast_3h": rows,
    }




@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Lakehouse Analytics API starting up...")
    global _GEN_THREAD, _GEN_STOP

    # Start a lightweight realtime simulator that writes directly into ClickHouse.
    # This makes the dashboard "live" without needing raw trip ingestion.
    if clickhouse_service and getattr(clickhouse_service, "client", None):
        if _GEN_THREAD is None or not _GEN_THREAD.is_alive():
            _GEN_STOP = threading.Event()

            # Ensure generator tables exist (demo-friendly).
            try:
                db = getattr(clickhouse_service, "database", "taxi_db")
                clickhouse_service.client.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {db}.realtime_trips
                    (
                        trip_id String,
                        vendor_id UInt8,
                        pickup_datetime DateTime,
                        dropoff_datetime DateTime,
                        passenger_count UInt8,
                        trip_distance Float32,
                        pickup_location_id UInt16,
                        dropoff_location_id UInt16,
                        fare_amount Float32,
                        total_amount Float32,
                        payment_type String,
                        created_at DateTime
                    )
                    ENGINE = MergeTree
                    ORDER BY (pickup_datetime, trip_id)
                    TTL pickup_datetime + toIntervalHour(6)
                    """
                )
            except Exception as e:
                logger.warning(f"Could not ensure ClickHouse table realtime_trips: {e}")

            # Seed "yesterday" aggregates once so KPI deltas are meaningful in demo mode.
            try:
                db = getattr(clickhouse_service, "database", "taxi_db")
                now_utc = datetime.utcnow()
                start_today = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
                start_yesterday = start_today - timedelta(days=1)
                end_yesterday = start_yesterday + (now_utc - start_today)

                y0 = start_yesterday.strftime("%Y-%m-%d %H:%M:%S")
                y1 = end_yesterday.strftime("%Y-%m-%d %H:%M:%S")
                n_prev = clickhouse_service.client.execute(
                    f"""
                    SELECT count()
                    FROM {db}.hourly_trip_aggregations
                    WHERE hour >= toDateTime('{y0}')
                      AND hour <= toDateTime('{y1}')
                    """
                )[0][0]

                if int(n_prev or 0) == 0:
                    zones = []
                    try:
                        zones = clickhouse_service.client.execute(
                            f"SELECT LocationID FROM {db}.taxi_zones ORDER BY LocationID LIMIT 25"
                        )
                        zones = [int(r[0]) for r in (zones or [])]
                    except Exception:
                        zones = []

                    if zones:
                        seed_rows = []
                        hours = int((end_yesterday - start_yesterday).total_seconds() // 3600) + 1
                        hours = max(1, min(24, hours))

                        for h in range(hours):
                            hour_ts = start_yesterday + timedelta(hours=h)
                            for zone_id in zones:
                                # Generate stable-ish but varied aggregates:
                                # baseline trips around 15-60 per hour-zone
                                base = 25 + (zone_id % 9) * 3 + (h % 6) * 2
                                trip_count = int(max(3, base + random.randint(-5, 8)))
                                avg_fare = float(max(8.0, random.gauss(14.0, 2.5)))
                                total_revenue = float(trip_count) * avg_fare
                                seed_rows.append(
                                    (hour_ts, int(zone_id), int(trip_count), float(total_revenue), float(avg_fare))
                                )

                        clickhouse_service.client.execute(
                            f"INSERT INTO {db}.hourly_trip_aggregations (hour, zone_id, trip_count, total_revenue, avg_fare) VALUES",
                            seed_rows,
                        )
                        logger.info(
                            "Seeded yesterday baseline into ClickHouse hourly_trip_aggregations (%d rows)",
                            len(seed_rows),
                        )
            except Exception as e:
                logger.warning(f"Could not seed yesterday baseline aggregates: {e}")

            def _load_zones_for_generator() -> list[tuple[int, str, str]]:
                global _GEN_ZONE_CACHE
                if _GEN_ZONE_CACHE is not None:
                    return _GEN_ZONE_CACHE
                db = getattr(clickhouse_service, "database", "taxi_db")
                try:
                    rows = clickhouse_service.client.execute(
                        f"SELECT LocationID, Zone, Borough FROM {db}.taxi_zones"
                    )
                    _GEN_ZONE_CACHE = [(int(r[0]), str(r[1]), str(r[2])) for r in rows]
                except Exception:
                    _GEN_ZONE_CACHE = []
                return _GEN_ZONE_CACHE

            def _generator_loop():
                db = getattr(clickhouse_service, "database", "taxi_db")
                zones = _load_zones_for_generator()
                if not zones:
                    logger.warning("Realtime generator: no taxi_zones found in ClickHouse; generator disabled")
                    return

                sleep_s = float(os.getenv("GENERATOR_TICK_SECONDS", "2.0") or "2.0")
                max_trips = int(os.getenv("GENERATOR_MAX_TRIPS_PER_TICK", "4") or "4")
                while _GEN_STOP is not None and not _GEN_STOP.is_set():
                    try:
                        if not _read_generator_enabled():
                            _time.sleep(max(0.5, sleep_s))
                            continue

                        n = max(1, random.randint(1, max_trips))
                        now = datetime.utcnow()
                        hour = now.replace(minute=0, second=0, microsecond=0)
                        rt_rows = []
                        hr_rows = []
                        trip_rows = []
                        for _ in range(n):
                            zone_id, zone_name, borough = random.choice(zones)
                            fare = float(max(3.0, random.gauss(14.0, 6.0)))
                            total = float(max(fare, fare + max(0.0, random.gauss(2.0, 1.5))))
                            dist = float(max(0.2, random.gauss(2.0, 1.2)))
                            passengers = int(max(1, min(4, round(random.gauss(1.3, 0.7)))))
                            dropoff_dt = now + timedelta(minutes=int(max(3, random.gauss(12, 6))))
                            pu2 = int(zone_id)
                            do2 = int(random.choice(zones)[0])
                            trip_id = f"sim-{int(now.timestamp())}-{random.randint(1000, 9999)}-{pu2}-{do2}"
                            rt_rows.append((zone_id, zone_name, borough, 1, fare, fare, now))
                            # hourly_trip_aggregations is a SummingMergeTree, so we insert additive rows.
                            hr_rows.append((hour, zone_id, 1, fare, float(fare)))
                            trip_rows.append(
                                (
                                    trip_id,
                                    1,
                                    now,
                                    dropoff_dt,
                                    passengers,
                                    dist,
                                    pu2,
                                    do2,
                                    float(fare),
                                    float(total),
                                    "simulated",
                                    now,
                                )
                            )

                        clickhouse_service.client.execute(
                            f"INSERT INTO {db}.realtime_activity (zone_id, zone_name, borough, trip_count, total_revenue, avg_fare, last_update) VALUES",
                            rt_rows,
                        )
                        clickhouse_service.client.execute(
                            f"INSERT INTO {db}.hourly_trip_aggregations (hour, zone_id, trip_count, total_revenue, avg_fare) VALUES",
                            hr_rows,
                        )
                        clickhouse_service.client.execute(
                            f"""
                            INSERT INTO {db}.realtime_trips
                            (trip_id, vendor_id, pickup_datetime, dropoff_datetime, passenger_count, trip_distance,
                             pickup_location_id, dropoff_location_id, fare_amount, total_amount, payment_type, created_at)
                            VALUES
                            """,
                            trip_rows,
                        )
                    except Exception as e:
                        logger.warning(f"Realtime generator tick failed: {e}")
                    finally:
                        _time.sleep(max(0.5, sleep_s))

            _GEN_THREAD = threading.Thread(target=_generator_loop, name="clickhouse-realtime-generator", daemon=True)
            _GEN_THREAD.start()
            logger.info("ClickHouse realtime generator started")

    yield
    # Shutdown
    logger.info("Lakehouse Analytics API shutting down...")
    if _GEN_STOP is not None:
        _GEN_STOP.set()
    _GEN_STOP = None
    _GEN_THREAD = None

# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Lakehouse Analytics API",
    description="REST API for real-time and historical taxi analytics",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# API Key authentication
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def get_api_key(api_key: str = Security(api_key_header)):
    if settings and api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow()}


@app.get("/api/v1/weather/forecast")
async def get_weather_forecast(
    hours: int = Query(24, ge=3, le=120, description="How many hours ahead to return (rounded to 3h steps)"),
    api_key: str = Depends(get_api_key),
):
    """
    Real weather forecast for Dashboard (independent of taxi trips).

    Source: OpenWeather 5-day / 3-hour forecast.
    OpenWeather forecast granularity is 3 hours.
    """
    try:
        # Cache to avoid spamming OpenWeather (Dashboard refreshes often).
        ttl_s = int(os.getenv("OPENWEATHER_CACHE_TTL_SECONDS", "600") or "600")
        now = _time.time()
        if _WEATHER_CACHE.get("data") is not None and (now - float(_WEATHER_CACHE.get("ts") or 0)) < ttl_s:
            data = _WEATHER_CACHE["data"]
        else:
            data = _fetch_openweather_forecast()
            _WEATHER_CACHE["ts"] = now
            _WEATHER_CACHE["data"] = data

        rows = data.get("forecast_3h") or []
        # 3-hour steps → approximate number of rows to cover requested hours
        n = max(1, int((hours + 2) // 3))
        out = rows[:n]
        current = out[0] if out else None
        return APIResponse(
            success=True,
            message="OpenWeather 5-day / 3-hour forecast",
            data={"current": current, "forecast_3h": out, "location": data.get("location")},
            meta={"cache_ttl_seconds": ttl_s, "granularity_hours": 3},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching OpenWeather forecast: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/admin/generator")
async def get_generator_status(api_key: str = Depends(get_api_key)):
    return APIResponse(success=True, message="Generator status", data={"enabled": _read_generator_enabled()})


@app.post("/api/v1/admin/generator")
async def set_generator_status(enabled: bool = Query(...), api_key: str = Depends(get_api_key)):
    _write_generator_enabled(enabled)
    return APIResponse(success=True, message="Generator updated", data={"enabled": _read_generator_enabled()})

# Dashboard endpoints
@app.get("/api/v1/dashboard/stats", response_model=DashboardStats)
async def get_dashboard_stats(
    simulated: bool = Query(False, description="Deprecated. Dashboard stats are served from ClickHouse when available."),
    api_key: str = Depends(get_api_key),
):
    """Get key statistics for dashboard"""
    try:
        # Prefer ClickHouse so the dashboard is realtime even without raw trips.
        if clickhouse_service and getattr(clickhouse_service, "client", None):
            db = getattr(clickhouse_service, "database", "taxi_db")
            # UTC day boundaries (consistent across containers).
            now_utc = datetime.utcnow()
            start_today = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
            start_yesterday = start_today - timedelta(days=1)
            # Compare "today so far" vs "yesterday same time-of-day"
            end_yesterday = start_yesterday + (now_utc - start_today)

            def _pct_delta(cur: float, prev: float) -> str | None:
                try:
                    if prev is None:
                        return None
                    prev_f = float(prev)
                    cur_f = float(cur)
                    if prev_f == 0:
                        # No baseline -> don't show misleading "infinite" deltas.
                        return None
                    pct = (cur_f - prev_f) / prev_f * 100.0
                    return f"{pct:+.1f}%"
                except Exception:
                    return None

            rows = clickhouse_service.client.execute(
                f"""
                SELECT
                    sum(trip_count) AS trips,
                    sum(total_revenue) AS revenue,
                    if(sum(trip_count) = 0, 0, sum(total_revenue) / sum(trip_count)) AS avg_fare
                FROM {db}.hourly_trip_aggregations
                WHERE hour >= toDateTime('{start_today.strftime("%Y-%m-%d %H:%M:%S")}')
                  AND hour <= toDateTime('{now_utc.strftime("%Y-%m-%d %H:%M:%S")}')
                """
            )
            total_trips_today = int(rows[0][0] or 0) if rows else 0
            total_revenue_today = float(rows[0][1] or 0.0) if rows else 0.0
            avg_fare_today = float(rows[0][2] or 0.0) if rows else 0.0

            prev_rows = clickhouse_service.client.execute(
                f"""
                SELECT
                    count() AS n,
                    sum(trip_count) AS trips,
                    sum(total_revenue) AS revenue,
                    if(sum(trip_count) = 0, 0, sum(total_revenue) / sum(trip_count)) AS avg_fare
                FROM {db}.hourly_trip_aggregations
                WHERE hour >= toDateTime('{start_yesterday.strftime("%Y-%m-%d %H:%M:%S")}')
                  AND hour <= toDateTime('{end_yesterday.strftime("%Y-%m-%d %H:%M:%S")}')
                """
            )
            prev_n = int(prev_rows[0][0] or 0) if prev_rows else 0
            total_trips_prev = float(prev_rows[0][1] or 0.0) if prev_rows else 0.0
            total_revenue_prev = float(prev_rows[0][2] or 0.0) if prev_rows else 0.0
            avg_fare_prev = float(prev_rows[0][3] or 0.0) if prev_rows else 0.0

            if prev_n <= 0:
                # No yesterday baseline available (common in generator-only demo).
                total_trips_prev = 0.0
                total_revenue_prev = 0.0
                avg_fare_prev = 0.0

            peak_rows = clickhouse_service.client.execute(
                f"""
                SELECT
                    toHour(hour) AS h,
                    sum(trip_count) AS trips
                FROM {db}.hourly_trip_aggregations
                WHERE hour >= toDateTime('{start_today.strftime("%Y-%m-%d %H:%M:%S")}')
                  AND hour <= toDateTime('{now_utc.strftime("%Y-%m-%d %H:%M:%S")}')
                GROUP BY h
                ORDER BY trips DESC
                LIMIT 1
                """
            )
            peak_hour = (f"{int(peak_rows[0][0]):02d}:00" if peak_rows else "—")

            active_rows = clickhouse_service.client.execute(
                f"""
                SELECT countDistinct(zone_id)
                FROM {db}.realtime_activity
                WHERE last_update >= now() - INTERVAL 60 MINUTE
                """
            )
            active_zones = int(active_rows[0][0] or 0) if active_rows else 0

            # Compare active zones vs previous hour (yesterday data isn't kept because TTL=2h).
            prev_active_rows = clickhouse_service.client.execute(
                f"""
                SELECT countDistinct(zone_id)
                FROM {db}.realtime_activity
                WHERE last_update < now() - INTERVAL 60 MINUTE
                  AND last_update >= now() - INTERVAL 120 MINUTE
                """
            )
            active_zones_prev = float(prev_active_rows[0][0] or 0.0) if prev_active_rows else 0.0

            top_rows = clickhouse_service.client.execute(
                f"""
                SELECT
                    zone_id,
                    anyHeavy(zone_name) AS zone_name,
                    sum(trip_count) AS trip_count,
                    sum(total_revenue) AS total_revenue
                FROM {db}.realtime_activity
                WHERE last_update >= now() - INTERVAL 60 MINUTE
                GROUP BY zone_id
                ORDER BY trip_count DESC
                LIMIT 10
                """
            )
            top_zones = [
                {
                    "zone_id": int(r[0]),
                    "zone_name": str(r[1]),
                    "trip_count": int(r[2]),
                    "total_revenue": float(r[3]),
                }
                for r in (top_rows or [])
            ]

            stats = {
                "total_trips_today": total_trips_today,
                "total_revenue_today": total_revenue_today,
                "avg_fare_today": avg_fare_today,
                "active_zones": active_zones,
                "peak_hour": peak_hour,
                "weather_condition": "unknown",
                "top_zones": top_zones,
                "trips_delta": _pct_delta(total_trips_today, total_trips_prev),
                "revenue_delta": _pct_delta(total_revenue_today, total_revenue_prev),
                "fare_delta": _pct_delta(avg_fare_today, avg_fare_prev),
                "zones_delta": _pct_delta(active_zones, active_zones_prev),
            }
            return DashboardStats(**stats)

        # Fallback to PostgreSQL if ClickHouse is not available.
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        stats = db_service.get_dashboard_stats(simulated=bool(simulated))
        return DashboardStats(**stats)
    except Exception as e:
        logger.error(f"Error getting dashboard stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Trip endpoints
@app.get("/api/v1/trips/recent")
async def get_recent_trips(
    limit: int = Query(100, ge=1, le=1000),
    hours_back: int = Query(24, ge=1, le=168),
    simulated: bool = Query(False, description="Deprecated. When ClickHouse is available, returns realtime_trips."),
    api_key: str = Depends(get_api_key)
):
    """Get recent trips"""
    try:
        # Prefer ClickHouse realtime trips when available.
        if clickhouse_service and getattr(clickhouse_service, "client", None):
            db = getattr(clickhouse_service, "database", "taxi_db")
            cutoff = (datetime.utcnow() - timedelta(hours=int(hours_back))).strftime("%Y-%m-%d %H:%M:%S")
            rows = clickhouse_service.client.execute(
                f"""
                SELECT
                    trip_id,
                    vendor_id,
                    pickup_datetime,
                    dropoff_datetime,
                    passenger_count,
                    trip_distance,
                    pickup_location_id,
                    dropoff_location_id,
                    fare_amount,
                    total_amount,
                    payment_type
                FROM {db}.realtime_trips
                WHERE pickup_datetime >= toDateTime('{cutoff}')
                  AND pickup_datetime <= now()
                ORDER BY pickup_datetime DESC
                LIMIT {int(limit)}
                """
            )
            cols = [
                "trip_id",
                "vendor_id",
                "pickup_datetime",
                "dropoff_datetime",
                "passenger_count",
                "trip_distance",
                "pickup_location_id",
                "dropoff_location_id",
                "fare_amount",
                "total_amount",
                "payment_type",
            ]
            trips_df = pd.DataFrame(rows or [], columns=cols)
            trips = trips_df.to_dict("records")
        else:
            if not db_service:
                raise HTTPException(status_code=503, detail="Database service not available")
            trips_df = db_service.get_recent_trips(limit, hours_back, simulated=bool(simulated))
            trips = trips_df.to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Retrieved {len(trips)} recent trips",
            data=trips
        )
    except Exception as e:
        logger.error(f"Error getting recent trips: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Analytics endpoints
@app.get("/api/v1/analytics/zones")
async def get_zone_metrics(
    start_date: datetime = Query(...),
    end_date: datetime = Query(...),
    boroughs: Optional[List[str]] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key)
):
    """Zone metrics for a date range."""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        # Validate date range
        date_diff = (end_date - start_date).days
        if date_diff > 365:
            raise HTTPException(
                status_code=400,
                detail=f"Date range too large: {date_diff} days. Maximum: 365 days."
            )
        if date_diff < 0:
            raise HTTPException(status_code=400, detail="start_date must be before end_date")
        
        # Prefer ClickHouse when available; fallback to PostgreSQL if CH not available or returns no data
        use_ch = use_clickhouse and clickhouse_service

        metrics_df = None
        if use_ch and clickhouse_service:
            metrics_df = clickhouse_service.get_zone_metrics(start_date, end_date, boroughs=boroughs)

        # Fallback to PostgreSQL if ClickHouse is not used or returned no data
        if (metrics_df is None or metrics_df.empty) and db_service:
            metrics_df = db_service.get_zone_metrics(start_date, end_date, boroughs=boroughs)

        if metrics_df is None or metrics_df.empty:
            raise HTTPException(status_code=503, detail="No data available for the requested range")
        
        metrics = metrics_df.head(limit).to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Retrieved metrics for {len(metrics)} zones",
            data=metrics
        )
    except Exception as e:
        # Let HTTPException (e.g. 503 "No data") pass through unchanged
        # so the dashboard can handle it gracefully.
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error getting zone metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/analytics/weather-impact")
async def get_weather_impact(
    start_date: datetime = Query(...),
    end_date: datetime = Query(...),
    boroughs: Optional[List[str]] = Query(None),
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key)
):
    """Weather impact for a date range."""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        # Validate date range
        date_diff = (end_date - start_date).days
        if date_diff > 365:
            raise HTTPException(
                status_code=400,
                detail=f"Date range too large: {date_diff} days. Maximum: 365 days."
            )
            if date_diff < 0:
                raise HTTPException(status_code=400, detail="start_date must be before end_date")
        
        # Prefer ClickHouse for larger windows, but fallback to PostgreSQL when CH returns no rows.
        use_ch = use_clickhouse and clickhouse_service and date_diff > 30

        impact_df = None
        if use_ch and clickhouse_service:
            impact_df = clickhouse_service.get_weather_impact(start_date, end_date, boroughs=boroughs)

        if (impact_df is None or impact_df.empty) and db_service:
            impact_df = db_service.get_weather_impact(start_date, end_date, boroughs=boroughs)

        if impact_df is None or impact_df.empty:
            raise HTTPException(status_code=503, detail="No weather impact data available for the requested range")

        impact_data = impact_df.to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Retrieved weather impact for {len(impact_data)} days",
            data=impact_data
        )
    except Exception as e:
        # Let HTTPException (e.g. 503 "No data") pass through unchanged
        # so the dashboard can show a friendly message.
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error getting weather impact: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/historical-hour-dow-profile")
async def get_historical_hour_dow_profile(
    start_date: date = Query(date(2025, 6, 1), description="Inclusive start date (UTC calendar day)"),
    end_date: date = Query(date(2025, 11, 30), description="Inclusive end date (UTC calendar day)"),
    api_key: str = Depends(get_api_key),
):
    """
    Mean trip_count and revenue per (day-of-week, hour-of-day) from PostgreSQL `taxi.trips_v2`.

    PostgreSQL EXTRACT(DOW): 0=Sunday .. 6=Saturday.
    For each calendar day/hour bucket (UTC wall-clock hour of pickup), aggregates trips and revenue,
    then averages across all days that share the same (dow, hod).

    Used for non-ML benchmark profiles (Chart 1) and rule-based weather scaling (Chart 2).
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 400:
            raise HTTPException(status_code=400, detail="Date range too large (max ~400 days).")

        start_ts = datetime.combine(start_date, time.min)
        end_ts = datetime.combine(end_date, time.min) + timedelta(days=1)

        q = """
            WITH day_hour AS (
              SELECT
                pickup_datetime::date AS d,
                EXTRACT(dow FROM pickup_datetime)::int AS dow,
                EXTRACT(hour FROM pickup_datetime)::int AS hod_count,
                COUNT(*)::bigint AS trips,
                COALESCE(SUM(total_amount), 0)::double precision AS revenue
              FROM taxi.trips_v2
              WHERE pickup_datetime >= CAST(:start_ts AS timestamp)
                AND pickup_datetime < CAST(:end_ts AS timestamp)
                AND fare_amount > 0
              GROUP BY 1, 2, 3
            ),
            agg AS (
              SELECT
                dow,
                hod_count AS hod,
                AVG(trips)::double precision AS mean_trip_count,
                AVG(revenue)::double precision AS mean_revenue
              FROM day_hour
              GROUP BY dow, hod_count
            )
            SELECT dow, hod, mean_trip_count, mean_revenue
            FROM agg
            ORDER BY dow, hod;
        """
        df = db_service.execute_query(
            q,
            {
                "start_ts": start_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": end_ts.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        if df is None or df.empty:
            raise HTTPException(
                status_code=503,
                detail="No trips in range for hourly/dow profile (check taxi.trips_v2 and dates).",
            )

        records = []
        for _, r in df.iterrows():
            records.append(
                {
                    "dow": int(r["dow"]),
                    "hour": int(r["hod"]),
                    "mean_trip_count": float(r["mean_trip_count"] or 0.0),
                    "mean_revenue": float(r["mean_revenue"] or 0.0),
                }
            )

        return APIResponse(
            success=True,
            message="Historical mean trip_count and revenue by DOW (PG) and hour (UTC)",
            data={
                "profile": records,
                "meta": {
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                    "dow_legend": "PostgreSQL: 0=Sunday .. 6=Saturday",
                },
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error building historical hour/dow profile: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/weather-multipliers")
async def get_weather_multipliers(
    start_date: date = Query(date(2025, 6, 1), description="Inclusive start date (UTC calendar day)"),
    end_date: date = Query(date(2025, 11, 30), description="Inclusive end date (UTC calendar day)"),
    api_key: str = Depends(get_api_key),
):
    """
    Compute heuristic multipliers from *real* data by joining:
    - ClickHouse aggregates (preferred when available):
        - hourly_trip_aggregations (hourly trip_count, revenue)
        - weather (hourly condition)
      OR fallback to PostgreSQL:
        - taxi.trips_v2 (hourly trip_count, revenue)
        - taxi.weather_historical (hourly condition)

    Output includes:
    - rain/snow multipliers vs baseline (baseline = mean for same dow+hour over the window)
    """
    try:
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 400:
            raise HTTPException(status_code=400, detail="Date range too large (max ~400 days).")

        start_ts = datetime.combine(start_date, time.min)
        end_ts = datetime.combine(end_date, time.min) + timedelta(days=1)

        # Prefer ClickHouse aggregates when available (Forecast should not depend on Postgres).
        if clickhouse_service and getattr(clickhouse_service, "client", None):
            sd = start_ts.strftime("%Y-%m-%d %H:%M:%S")
            ed = end_ts.strftime("%Y-%m-%d %H:%M:%S")
            q_ch = f"""
                WITH
                trips_h AS (
                  SELECT
                    hour AS ts_hour,
                    if(toDayOfWeek(hour) = 7, 0, toDayOfWeek(hour)) AS dow,  -- PG-like: 0=Sun..6=Sat
                    toHour(hour) AS hod,
                    sum(trip_count) AS trip_count,
                    sum(total_revenue) AS revenue
                  FROM hourly_trip_aggregations
                  WHERE hour >= toStartOfHour(toDateTime('{sd}'))
                    AND hour <  toStartOfHour(toDateTime('{ed}'))
                  GROUP BY ts_hour, dow, hod
                ),
                w_h AS (
                  SELECT
                    toStartOfHour(date) AS ts_hour,
                    lower(anyHeavy(weather_condition)) AS cond
                  FROM weather
                  WHERE date >= toDateTime('{sd}')
                    AND date <  toDateTime('{ed}')
                  GROUP BY ts_hour
                ),
                joined AS (
                  SELECT
                    t.ts_hour,
                    t.dow,
                    t.hod,
                    t.trip_count,
                    t.revenue,
                    ifNull(w.cond, 'unknown') AS cond
                  FROM trips_h t
                  LEFT JOIN w_h w ON w.ts_hour = t.ts_hour
                ),
                baseline AS (
                  SELECT
                    dow,
                    hod,
                    avg(trip_count) AS base_trip,
                    avg(revenue) AS base_rev
                  FROM joined
                  GROUP BY dow, hod
                ),
                feats AS (
                  SELECT
                    j.*,
                    b.base_trip,
                    b.base_rev,
                    multiIf(
                      (j.cond LIKE '%thunderstorm%' OR j.cond LIKE '%storm%'), 'thunderstorm',
                      j.cond LIKE '%snow%', 'snow',
                      (j.cond LIKE '%rain%'), 'rain',
                      (j.cond LIKE '%drizzle%'), 'drizzle',
                      (j.cond LIKE '%mist%' OR j.cond LIKE '%fog%' OR j.cond LIKE '%haze%' OR j.cond LIKE '%smoke%' OR j.cond LIKE '%dust%' OR j.cond LIKE '%sand%' OR j.cond LIKE '%ash%'), 'fog',
                      (j.cond LIKE '%cloud%'), 'clouds',
                      (j.cond LIKE '%clear%'), 'clear',
                      'other'
                    ) AS bucket
                  FROM joined j
                  INNER JOIN baseline b ON b.dow = j.dow AND b.hod = j.hod
                ),
                mult_weather AS (
                  SELECT
                    bucket,
                    avg(trip_count / nullIf(base_trip, 0)) AS trip_mult,
                    avg(revenue / nullIf(base_rev, 0)) AS rev_mult,
                    count() AS n
                  FROM feats
                  GROUP BY bucket
                )
                SELECT
                  bucket, trip_mult, rev_mult, n
                FROM mult_weather
            """
            ch_rows = clickhouse_service.client.execute(q_ch)  # type: ignore[union-attr]
            if not ch_rows:
                raise HTTPException(status_code=503, detail="No ClickHouse data available to compute multipliers.")

            # Convert rows into a dict keyed by bucket (keep only buckets with data).
            by_bucket: dict[str, dict] = {}
            for bucket, trip_mult, rev_mult, n in ch_rows:
                b = str(bucket or "other").lower()
                n_i = int(n or 0)
                if n_i <= 0:
                    continue
                by_bucket[b] = {
                    "trip_mult": float(trip_mult or 1.0),
                    "revenue_mult": float(rev_mult or 1.0),
                    "n_hours": n_i,
                }

            # Keep backward-compatible scalar keys used by older UIs.
            r = {
                "by_bucket": by_bucket,
                "rain_trip_mult": (by_bucket.get("rain") or {}).get("trip_mult"),
                "rain_rev_mult": (by_bucket.get("rain") or {}).get("revenue_mult"),
                "rain_n": (by_bucket.get("rain") or {}).get("n_hours"),
                "snow_trip_mult": (by_bucket.get("snow") or {}).get("trip_mult"),
                "snow_rev_mult": (by_bucket.get("snow") or {}).get("revenue_mult"),
                "snow_n": (by_bucket.get("snow") or {}).get("n_hours"),
                "drizzle_trip_mult": (by_bucket.get("drizzle") or {}).get("trip_mult"),
                "drizzle_rev_mult": (by_bucket.get("drizzle") or {}).get("revenue_mult"),
                "drizzle_n": (by_bucket.get("drizzle") or {}).get("n_hours"),
                "fog_trip_mult": (by_bucket.get("fog") or {}).get("trip_mult"),
                "fog_rev_mult": (by_bucket.get("fog") or {}).get("revenue_mult"),
                "fog_n": (by_bucket.get("fog") or {}).get("n_hours"),
                "clouds_trip_mult": (by_bucket.get("clouds") or {}).get("trip_mult"),
                "clouds_rev_mult": (by_bucket.get("clouds") or {}).get("revenue_mult"),
                "clouds_n": (by_bucket.get("clouds") or {}).get("n_hours"),
                "clear_trip_mult": (by_bucket.get("clear") or {}).get("trip_mult"),
                "clear_rev_mult": (by_bucket.get("clear") or {}).get("revenue_mult"),
                "clear_n": (by_bucket.get("clear") or {}).get("n_hours"),
                "other_trip_mult": (by_bucket.get("other") or {}).get("trip_mult"),
                "other_rev_mult": (by_bucket.get("other") or {}).get("revenue_mult"),
                "other_n": (by_bucket.get("other") or {}).get("n_hours"),
            }
        else:
            if not db_service:
                raise HTTPException(status_code=503, detail="Database service not available")
            q = """
                WITH trips_h AS (
                  SELECT
                    date_trunc('hour', pickup_datetime) AS ts_hour,
                    EXTRACT(dow FROM pickup_datetime)::int AS dow,
                    EXTRACT(hour FROM pickup_datetime)::int AS hod,
                    COUNT(*)::double precision AS trip_count,
                    COALESCE(SUM(total_amount), 0)::double precision AS revenue
                  FROM taxi.trips_v2
                  WHERE pickup_datetime >= CAST(:start_ts AS timestamp)
                    AND pickup_datetime < CAST(:end_ts AS timestamp)
                    AND fare_amount > 0
                  GROUP BY 1, 2, 3
                ),
                w_h AS (
                  SELECT
                    date_trunc('hour', "timestamp") AS ts_hour,
                    AVG(temperature_celsius)::double precision AS temp_c,
                    mode() WITHIN GROUP (ORDER BY COALESCE(NULLIF(weather_condition, ''), 'unknown')) AS cond_raw
                  FROM taxi.weather_historical
                  WHERE "timestamp" >= CAST(:start_ts AS timestamp)
                    AND "timestamp" < CAST(:end_ts AS timestamp)
                  GROUP BY 1
                ),
                joined AS (
                  SELECT
                    t.ts_hour,
                    t.dow,
                    t.hod,
                    t.trip_count,
                    t.revenue,
                    COALESCE(w.temp_c, NULL) AS temp_c,
                    COALESCE(LOWER(w.cond_raw), 'unknown') AS cond
                  FROM trips_h t
                  LEFT JOIN w_h w ON w.ts_hour = t.ts_hour
                ),
                baseline AS (
                  SELECT
                    dow,
                    hod,
                    AVG(trip_count)::double precision AS base_trip,
                    AVG(revenue)::double precision AS base_rev
                  FROM joined
                  GROUP BY 1, 2
                ),
                feats AS (
                  SELECT
                    j.*,
                    b.base_trip,
                    b.base_rev,
                    CASE
                      WHEN j.cond LIKE '%snow%' THEN 'snow'
                      WHEN j.cond LIKE '%rain%' OR j.cond LIKE '%drizzle%' THEN 'rain'
                      ELSE 'other'
                    END AS bucket,
                    CASE WHEN j.temp_c IS NOT NULL AND j.temp_c < 5 THEN 1 ELSE 0 END AS is_cold
                  FROM joined j
                  JOIN baseline b ON b.dow = j.dow AND b.hod = j.hod
                ),
                mult_weather AS (
                  SELECT
                    bucket,
                    AVG(trip_count / NULLIF(base_trip, 0))::double precision AS trip_mult,
                    AVG(revenue / NULLIF(base_rev, 0))::double precision AS rev_mult,
                    COUNT(*)::bigint AS n
                  FROM feats
                  WHERE bucket IN ('rain', 'snow')
                  GROUP BY 1
                ),
                cold_effect AS (
                  SELECT
                    AVG(
                      (revenue / NULLIF(base_rev, 0))
                      / NULLIF(
                        CASE
                          WHEN bucket = 'snow' THEN (SELECT rev_mult FROM mult_weather WHERE bucket='snow')
                          WHEN bucket = 'rain' THEN (SELECT rev_mult FROM mult_weather WHERE bucket='rain')
                          ELSE 1.0
                        END
                      , 0)
                    ) FILTER (WHERE is_cold = 1)::double precision AS cold_factor,
                    COUNT(*) FILTER (WHERE is_cold = 1)::bigint AS n_cold
                  FROM feats
                )
                SELECT
                  (SELECT trip_mult FROM mult_weather WHERE bucket='rain')  AS rain_trip_mult,
                  (SELECT rev_mult  FROM mult_weather WHERE bucket='rain')  AS rain_rev_mult,
                  (SELECT n        FROM mult_weather WHERE bucket='rain')  AS rain_n,
                  (SELECT trip_mult FROM mult_weather WHERE bucket='snow') AS snow_trip_mult,
                  (SELECT rev_mult  FROM mult_weather WHERE bucket='snow') AS snow_rev_mult,
                  (SELECT n        FROM mult_weather WHERE bucket='snow') AS snow_n,
                  (SELECT cold_factor FROM cold_effect) AS cold_rev_factor,
                  (SELECT n_cold FROM cold_effect) AS cold_n;
            """

            df = db_service.execute_query(
                q,
                {
                    "start_ts": start_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_ts": end_ts.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
            if df is None or df.empty:
                raise HTTPException(status_code=503, detail="No data available to compute multipliers.")
            r = df.iloc[0].to_dict()

        def _f(x, default: float) -> float:
            try:
                return float(x) if x is not None and pd.notna(x) else float(default)
            except Exception:
                return float(default)

        out = {
            "window": {"start_date": start_date.isoformat(), "end_date": end_date.isoformat()},
            "multipliers": {
                "rain": {
                    "trip_mult": _f(r.get("rain_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("rain_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("rain_n"), 0)),
                },
                "snow": {
                    "trip_mult": _f(r.get("snow_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("snow_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("snow_n"), 0)),
                },
                "drizzle": {
                    "trip_mult": _f(r.get("drizzle_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("drizzle_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("drizzle_n"), 0)),
                },
                "fog": {
                    "trip_mult": _f(r.get("fog_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("fog_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("fog_n"), 0)),
                },
                "clouds": {
                    "trip_mult": _f(r.get("clouds_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("clouds_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("clouds_n"), 0)),
                },
                "clear": {
                    "trip_mult": _f(r.get("clear_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("clear_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("clear_n"), 0)),
                },
                "other": {
                    "trip_mult": _f(r.get("other_trip_mult"), 1.0),
                    "revenue_mult": _f(r.get("other_rev_mult"), 1.0),
                    "n_hours": int(_f(r.get("other_n"), 0)),
                },
                "cold_revenue_extra": {
                    "temp_c_lt": 5.0,
                    # Forecast page can ignore this; keep key for backward compatibility.
                    "revenue_mult": _f(r.get("cold_rev_factor"), 1.0) if "cold_rev_factor" in r else 1.0,
                    "n_hours": int(_f(r.get("cold_n"), 0)) if "cold_n" in r else 0,
                },
            },
            "notes": [
                "Baseline is computed per (dow, hour) mean within the window.",
                "Rain/Snow multipliers are ratios vs that baseline on hours labeled rain/snow in historical weather.",
            ],
        }

        # Keep only buckets that actually have support in the window.
        # (This avoids implying conditions that do not exist in the data, e.g. thunderstorm.)
        out["multipliers"] = {
            k: v for k, v in out["multipliers"].items() if k == "cold_revenue_extra" or int((v or {}).get("n_hours") or 0) > 0
        }

        return APIResponse(success=True, message="Weather multipliers computed from historical data", data=out)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing weather multipliers: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/trips-hourly-forecast")
async def get_trips_hourly_forecast(
    horizon_hours: int = Query(24, ge=1, le=120, description="How many hours ahead to forecast"),
    recent_days: int = Query(14, ge=1, le=90, description="Recent window to compute level ratio"),
    train_start: date = Query(date(2025, 6, 1), description="Training window start date (inclusive)"),
    train_end: date = Query(date(2025, 11, 30), description="Training window end date (inclusive)"),
    start_ts: Optional[datetime] = Query(None, description="Forecast start timestamp (UTC). Default: now()"),
    api_key: str = Depends(get_api_key),
):
    """
    Non-ML hourly forecast driven ONLY by trips history (no weather).

    Steps:
    - Build baseline mean per (dow, hour) from ClickHouse aggregates (preferred) or taxi.trips_v2 over [train_start, train_end]
    - Compute recent level ratio per (dow, hour) from the last `recent_days` inside the historical window
      (anchored at train_end) so we don't accidentally learn from simulated/realtime data
      as avg(actual / baseline) for matching (dow, hour)
    - Forecast next `horizon_hours` as baseline(dow_t, hour_t) * ratio(dow_t, hour_t)
    """
    try:
        if train_end < train_start:
            raise HTTPException(status_code=400, detail="train_end must be >= train_start")

        start_dt = (start_ts or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(tzinfo=None)
        train_start_ts = datetime.combine(train_start, time.min)
        train_end_ts = datetime.combine(train_end, time.min) + timedelta(days=1)
        # Anchor recent window at the end of the training range (train_end).
        recent_end_dt = train_end_ts
        recent_start_dt = recent_end_dt - timedelta(days=int(recent_days))

        # Prefer ClickHouse serving aggregates when available.
        if clickhouse_service and getattr(clickhouse_service, "client", None):
            ts0 = train_start_ts.strftime("%Y-%m-%d %H:%M:%S")
            ts1 = train_end_ts.strftime("%Y-%m-%d %H:%M:%S")
            rs0 = recent_start_dt.strftime("%Y-%m-%d %H:%M:%S")
            rs1 = recent_end_dt.strftime("%Y-%m-%d %H:%M:%S")

            q_ch = f"""
                WITH
                train_h AS (
                  SELECT
                    hour AS ts_hour,
                    if(toDayOfWeek(hour) = 7, 0, toDayOfWeek(hour)) AS dow,
                    toHour(hour) AS hod,
                    sum(trip_count) AS trip_count,
                    sum(total_revenue) AS revenue
                  FROM hourly_trip_aggregations
                  WHERE hour >= toStartOfHour(toDateTime('{ts0}'))
                    AND hour <  toStartOfHour(toDateTime('{ts1}'))
                  GROUP BY ts_hour, dow, hod
                ),
                baseline AS (
                  SELECT
                    dow,
                    hod,
                    avg(trip_count) AS base_trip,
                    avg(revenue) AS base_rev
                  FROM train_h
                  GROUP BY dow, hod
                ),
                recent_h AS (
                  SELECT
                    hour AS ts_hour,
                    if(toDayOfWeek(hour) = 7, 0, toDayOfWeek(hour)) AS dow,
                    toHour(hour) AS hod,
                    sum(trip_count) AS trip_count,
                    sum(total_revenue) AS revenue
                  FROM hourly_trip_aggregations
                  WHERE hour >= toStartOfHour(toDateTime('{rs0}'))
                    AND hour <  toStartOfHour(toDateTime('{rs1}'))
                  GROUP BY ts_hour, dow, hod
                ),
                ratios AS (
                  SELECT
                    r.dow AS dow,
                    r.hod AS hod,
                    avg(r.trip_count / nullIf(b.base_trip, 0)) AS trip_ratio,
                    avg(r.revenue / nullIf(b.base_rev, 0)) AS rev_ratio
                  FROM recent_h r
                  INNER JOIN baseline b ON b.dow = r.dow AND b.hod = r.hod
                  GROUP BY dow, hod
                )
                SELECT
                  b.dow AS dow,
                  b.hod AS hod,
                  b.base_trip AS base_trip,
                  b.base_rev AS base_rev,
                  ifNull(rt.trip_ratio, 1.0) AS trip_ratio,
                  ifNull(rt.rev_ratio, 1.0) AS rev_ratio
                FROM baseline b
                LEFT JOIN ratios rt ON rt.dow = b.dow AND rt.hod = b.hod
                ORDER BY dow, hod
            """
            ch_rows = clickhouse_service.client.execute(q_ch)  # type: ignore[union-attr]
            if not ch_rows:
                raise HTTPException(status_code=503, detail="No ClickHouse baseline data available for trips-hourly-forecast.")
            df = pd.DataFrame(ch_rows, columns=["dow", "hod", "base_trip", "base_rev", "trip_ratio", "rev_ratio"])
        else:
            if not db_service:
                raise HTTPException(status_code=503, detail="Database service not available")
            q = """
                WITH trips_h AS (
                  SELECT
                    date_trunc('hour', pickup_datetime) AS ts_hour,
                    EXTRACT(dow FROM pickup_datetime)::int AS dow,
                    EXTRACT(hour FROM pickup_datetime)::int AS hod,
                    COUNT(*)::double precision AS trip_count,
                    COALESCE(SUM(total_amount), 0)::double precision AS revenue
                  FROM taxi.trips_v2
                  WHERE pickup_datetime >= CAST(:train_start_ts AS timestamp)
                    AND pickup_datetime < CAST(:train_end_ts AS timestamp)
                    AND fare_amount > 0
                  GROUP BY 1, 2, 3
                ),
                baseline AS (
                  SELECT
                    dow,
                    hod,
                    AVG(trip_count)::double precision AS base_trip,
                    AVG(revenue)::double precision AS base_rev
                  FROM trips_h
                  GROUP BY 1, 2
                ),
                recent_h AS (
                  SELECT
                    date_trunc('hour', pickup_datetime) AS ts_hour,
                    EXTRACT(dow FROM pickup_datetime)::int AS dow,
                    EXTRACT(hour FROM pickup_datetime)::int AS hod,
                    COUNT(*)::double precision AS trip_count,
                    COALESCE(SUM(total_amount), 0)::double precision AS revenue
                  FROM taxi.trips_v2
                  WHERE pickup_datetime >= CAST(:recent_start_ts AS timestamp)
                    AND pickup_datetime < CAST(:recent_end_ts AS timestamp)
                    AND fare_amount > 0
                  GROUP BY 1, 2, 3
                ),
                ratios AS (
                  SELECT
                    r.dow,
                    r.hod,
                    AVG(r.trip_count / NULLIF(b.base_trip, 0))::double precision AS trip_ratio,
                    AVG(r.revenue / NULLIF(b.base_rev, 0))::double precision AS rev_ratio,
                    COUNT(*)::bigint AS n
                  FROM recent_h r
                  JOIN baseline b ON b.dow = r.dow AND b.hod = r.hod
                  GROUP BY 1, 2
                )
                SELECT
                  b.dow,
                  b.hod,
                  b.base_trip,
                  b.base_rev,
                  COALESCE(rt.trip_ratio, 1.0)::double precision AS trip_ratio,
                  COALESCE(rt.rev_ratio, 1.0)::double precision AS rev_ratio
                FROM baseline b
                LEFT JOIN ratios rt ON rt.dow = b.dow AND rt.hod = b.hod
                ORDER BY b.dow, b.hod;
            """

            df = db_service.execute_query(
                q,
                {
                    "train_start_ts": train_start_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "train_end_ts": train_end_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "recent_start_ts": recent_start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "recent_end_ts": recent_end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
            if df is None or df.empty:
                raise HTTPException(status_code=503, detail="No baseline data available for trips-hourly-forecast.")

        # Build lookup for baseline+ratios
        lut: dict[tuple[int, int], dict] = {}
        for _, r in df.iterrows():
            key = (int(r["dow"]), int(r["hod"]))
            lut[key] = {
                "base_trip": float(r.get("base_trip") or 0.0),
                "base_rev": float(r.get("base_rev") or 0.0),
                "trip_ratio": float(r.get("trip_ratio") or 1.0),
                "rev_ratio": float(r.get("rev_ratio") or 1.0),
            }

        series: list[dict] = []
        for i in range(int(horizon_hours)):
            t = start_dt + timedelta(hours=i)
            dow = int(t.weekday() + 1) % 7  # python Mon=0..Sun=6 -> PG Sun=0..Sat=6
            hod = int(t.hour)
            v = lut.get((dow, hod), {"base_trip": 0.0, "base_rev": 0.0, "trip_ratio": 1.0, "rev_ratio": 1.0})
            base_trip = float(v["base_trip"])
            base_rev = float(v["base_rev"])
            trip_ratio = float(v["trip_ratio"])
            rev_ratio = float(v["rev_ratio"])
            series.append(
                {
                    "ts_iso": t.replace(tzinfo=timezone.utc).isoformat(),
                    "dow": dow,
                    "hour": hod,
                    "baseline_trip_count": base_trip,
                    "baseline_revenue": base_rev,
                    "trip_ratio": trip_ratio,
                    "revenue_ratio": rev_ratio,
                    "forecast_trip_count": base_trip * trip_ratio,
                    "forecast_revenue": base_rev * rev_ratio,
                }
            )

        return APIResponse(
            success=True,
            message="Trips-only hourly forecast (baseline dow/hour × recent level ratio)",
            data={
                "meta": {
                    "horizon_hours": int(horizon_hours),
                    "recent_days": int(recent_days),
                    "train_start": train_start.isoformat(),
                    "train_end": train_end.isoformat(),
                    "start_ts": start_dt.replace(tzinfo=timezone.utc).isoformat(),
                    "dow_legend": "PostgreSQL: 0=Sunday .. 6=Saturday",
                },
                "series": series,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing trips hourly forecast: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/weather-series-3h")
async def get_weather_series_3h(
    start_date: datetime = Query(..., description="Start datetime (ISO)"),
    end_date: datetime = Query(..., description="End datetime (ISO)"),
    api_key: str = Depends(get_api_key),
):
    """
    Weather time-series aggregated to 3-hour buckets from PostgreSQL `taxi.weather_historical`.

    This is designed to match OpenWeather's 3-hour forecast cadence and can be joined to
    trip aggregates for non-ML forecasting.
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 370:
            raise HTTPException(status_code=400, detail="Date range too large (max 370 days).")

        q = """
            WITH w AS (
              SELECT
                (
                  date_trunc('hour', "timestamp")
                  - (EXTRACT(hour FROM "timestamp")::int % 3) * INTERVAL '1 hour'
                ) AS bucket_3h,
                temperature_celsius,
                humidity_percent,
                COALESCE(NULLIF(weather_condition, ''), 'unknown') AS weather_condition
              FROM taxi.weather_historical
              WHERE "timestamp" >= :start_date
                AND "timestamp" <= :end_date
            ),
            agg AS (
              SELECT
                bucket_3h,
                AVG(temperature_celsius)::float AS temperature_celsius,
                AVG(humidity_percent)::float AS humidity_percent,
                MIN(weather_condition) AS weather_condition
              FROM w
              GROUP BY bucket_3h
              ORDER BY bucket_3h
            )
            SELECT * FROM agg;
        """
        df = db_service.execute_query(q, {"start_date": start_date, "end_date": end_date})
        if df is None or df.empty:
            raise HTTPException(status_code=503, detail="No weather_historical data available for the requested range")

        df["bucket_3h"] = pd.to_datetime(df["bucket_3h"], utc=True, errors="coerce")
        df = df.dropna(subset=["bucket_3h"]).sort_values("bucket_3h")
        out = []
        for _, r in df.iterrows():
            out.append(
                {
                    "timestamp": r["bucket_3h"].isoformat(),
                    "temperature_celsius": float(r.get("temperature_celsius") or 0.0),
                    "humidity_percent": float(r.get("humidity_percent") or 0.0),
                    "weather_condition": str(r.get("weather_condition") or "unknown"),
                }
            )

        return APIResponse(
            success=True,
            message="Weather series (3-hour buckets) from weather_historical",
            data={"series": out, "meta": {"granularity_hours": 3, "points": int(len(out))}},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting weather series 3h: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/temperature-multipliers")
async def get_temperature_multipliers(
    start_date: date = Query(date(2025, 6, 1), description="Inclusive start date (UTC calendar day)"),
    end_date: date = Query(date(2025, 11, 30), description="Inclusive end date (UTC calendar day)"),
    bin_c: float = Query(2.0, ge=0.5, le=10.0, description="Temperature bin width in °C"),
    metric: str = Query("revenue", regex="^(revenue|trip_count)$"),
    api_key: str = Depends(get_api_key),
):
    """
    Learn temperature multipliers from *hourly* historical data, controlling for seasonality:
    - Build baseline per (dow, hour) from ClickHouse hourly aggregates
    - Join hourly weather (temperature) by hour
    - Compute ratio = metric / baseline(dow, hour)
    - Bin by temperature and average ratio per bin
    """
    try:
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 400:
            raise HTTPException(status_code=400, detail="Date range too large (max ~400 days).")
        if not clickhouse_service or not getattr(clickhouse_service, "client", None):
            raise HTTPException(status_code=503, detail="ClickHouse not available (required for temperature-multipliers).")

        start_ts = datetime.combine(start_date, time.min)
        end_ts = datetime.combine(end_date, time.min) + timedelta(days=1)
        sd = start_ts.strftime("%Y-%m-%d %H:%M:%S")
        ed = end_ts.strftime("%Y-%m-%d %H:%M:%S")

        # Extract hourly trips/revenue and join temperature by hour.
        # Baseline: mean metric per (dow, hod) over the window.
        q = f"""
            WITH
            trips_h AS (
              SELECT
                hour AS ts_hour,
                if(toDayOfWeek(hour) = 7, 0, toDayOfWeek(hour)) AS dow,
                toHour(hour) AS hod,
                sum(trip_count) AS trip_count,
                sum(total_revenue) AS revenue
              FROM hourly_trip_aggregations
              WHERE hour >= toStartOfHour(toDateTime('{sd}'))
                AND hour <  toStartOfHour(toDateTime('{ed}'))
              GROUP BY ts_hour, dow, hod
            ),
            w_h AS (
              SELECT
                toStartOfHour(date) AS ts_hour,
                avg(temperature_celsius) AS temp_c
              FROM weather
              WHERE date >= toDateTime('{sd}')
                AND date <  toDateTime('{ed}')
              GROUP BY ts_hour
            ),
            joined AS (
              SELECT
                t.ts_hour,
                t.dow,
                t.hod,
                t.trip_count,
                t.revenue,
                w.temp_c AS temp_c
              FROM trips_h t
              LEFT JOIN w_h w ON w.ts_hour = t.ts_hour
            ),
            baseline AS (
              SELECT
                dow,
                hod,
                avg(trip_count) AS base_trip,
                avg(revenue) AS base_rev
              FROM joined
              GROUP BY dow, hod
            )
            SELECT
              j.temp_c AS temp_c,
              ifNull(j.trip_count / nullIf(b.base_trip, 0), NULL) AS trip_ratio,
              ifNull(j.revenue / nullIf(b.base_rev, 0), NULL) AS rev_ratio
            FROM joined j
            INNER JOIN baseline b ON b.dow = j.dow AND b.hod = j.hod
            WHERE j.temp_c IS NOT NULL
        """

        rows = clickhouse_service.client.execute(q)  # type: ignore[union-attr]
        if not rows:
            raise HTTPException(status_code=503, detail="No data available to compute temperature multipliers.")

        df = pd.DataFrame(rows, columns=["temp_c", "trip_ratio", "rev_ratio"])
        df["temp_c"] = pd.to_numeric(df["temp_c"], errors="coerce")
        df["trip_ratio"] = pd.to_numeric(df["trip_ratio"], errors="coerce")
        df["rev_ratio"] = pd.to_numeric(df["rev_ratio"], errors="coerce")
        df = df.dropna(subset=["temp_c"]).copy()
        if df.empty:
            raise HTTPException(status_code=503, detail="No valid temperature rows after parsing.")

        ratio_col = "rev_ratio" if metric == "revenue" else "trip_ratio"
        df = df.dropna(subset=[ratio_col]).copy()
        if df.empty:
            raise HTTPException(status_code=503, detail="No valid ratio rows after parsing.")

        # Bin temperatures
        bw = float(bin_c)
        tmin = float(df["temp_c"].min())
        tmax = float(df["temp_c"].max())
        lo = max(-20.0, (int(tmin // bw) - 1) * bw)
        hi = min(50.0, (int(tmax // bw) + 2) * bw)
        if hi <= lo:
            raise HTTPException(status_code=503, detail="Insufficient temperature range to bin.")

        edges = list(pd.interval_range(start=lo, end=hi, freq=bw, closed="left"))
        if not edges:
            raise HTTPException(status_code=503, detail="Failed to build temperature bins.")

        df["bin"] = pd.cut(
            df["temp_c"],
            bins=[iv.left for iv in edges] + [edges[-1].right],
            right=False,
            include_lowest=True,
        )
        grp = df.groupby("bin", dropna=True, observed=True)[ratio_col].mean().reset_index()
        grp = grp.dropna(subset=[ratio_col]).copy()
        if grp.empty:
            raise HTTPException(status_code=503, detail="No binned ratios available.")

        bins_out: list[dict] = []
        for _, r in grp.iterrows():
            iv = r["bin"]
            if iv is None:
                continue
            bins_out.append(
                {
                    "t_min": float(iv.left),
                    "t_max": float(iv.right),
                    "mult": float(r[ratio_col]),
                }
            )

        return APIResponse(
            success=True,
            message="Temperature multipliers computed from hourly ClickHouse aggregates",
            data={
                "window": {"start_date": start_date.isoformat(), "end_date": end_date.isoformat()},
                "metric": metric,
                "bin_c": bw,
                "n_hours": int(len(df)),
                "bins": bins_out,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing temperature multipliers: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/analytics/flows/zones")
async def get_zone_flows(
    start_date: datetime = Query(...),
    end_date: datetime = Query(...),
    boroughs: Optional[List[str]] = Query(None),
    source: str = Query("auto", regex="^(auto|postgres|clickhouse)$"),
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key),
):
    """Get pickup/dropoff counts by zone for mapping."""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")

        use_ch = use_clickhouse and clickhouse_service and source in ("auto", "clickhouse")
        if source == "clickhouse" and not clickhouse_service:
            raise HTTPException(status_code=503, detail="ClickHouse not available")

        flows_df = None
        data_source_used = None
        if use_ch and clickhouse_service:
            flows_df = clickhouse_service.get_zone_flows(start_date, end_date, boroughs=boroughs)
            data_source_used = "clickhouse"

        force_ch = source == "clickhouse"
        force_pg = source == "postgres"

        if (force_pg or (not force_ch and (flows_df is None or flows_df.empty))) and db_service:
            flows_df = db_service.get_zone_flows(start_date, end_date, boroughs=boroughs)
            data_source_used = "postgres"

        if force_ch and (flows_df is None or flows_df.empty):
            raise HTTPException(status_code=503, detail="No ClickHouse data available for the requested range")

        if flows_df is None or flows_df.empty:
            raise HTTPException(status_code=503, detail="No data available for the requested range")

        data = flows_df.to_dict("records")
        return APIResponse(
            success=True,
            message=f"Zone flows for {len(data)} zones",
            data={"rows": data, "meta": {"data_source_used": data_source_used, "zones": int(len(data))}},
        )
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        logger.error("Error getting zone flows: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/analytics/time-series")
async def get_time_series(
    metric: str = Query("trip_count", regex="^(trip_count|revenue|avg_fare)$"),
    granularity: str = Query("hour", regex="^(hour|day|week|month)$"),
    days_back: int = Query(None, ge=1, le=365),
    start_date: datetime = Query(None),
    end_date: datetime = Query(None),
    boroughs: Optional[List[str]] = Query(None),
    source: str = Query("auto", regex="^(auto|postgres|clickhouse)$"),
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key)
):
    """Get time series data for charts
    
    Can use either:
    - days_back: Number of days back from now (default: 7, max: 365)
    - start_date + end_date: Specific date range (max: 365 days)
    
    Note: ClickHouse provides better performance for large date ranges.
    """
    try:
        # Decide whether to use ClickHouse
        date_diff = None
        if start_date and end_date:
            date_diff = (end_date - start_date).days
            if date_diff > 365:
                raise HTTPException(
                    status_code=400,
                    detail=f"Date range too large: {date_diff} days. Maximum allowed: 365 days."
                )
            if date_diff < 0:
                raise HTTPException(status_code=400, detail="start_date must be before end_date")
        
        # Data source selection:
        # - clickhouse: force ClickHouse (error if unavailable)
        # - postgres: force PostgreSQL
        # - auto: prefer ClickHouse, but fallback to PostgreSQL if coverage is clearly incomplete
        use_ch = use_clickhouse and clickhouse_service and source in ("auto", "clickhouse")
        force_pg = source == "postgres"
        force_ch = source == "clickhouse"

        if force_ch and not clickhouse_service:
            raise HTTPException(status_code=503, detail="ClickHouse not available")

        ts_df = None
        data_source_used = None
        expected_points = None
        if use_ch and clickhouse_service:
            try:
                if start_date and end_date:
                    if granularity == "hour":
                        ts_df = clickhouse_service.get_hourly_trip_counts(
                            start_date=start_date,
                            end_date=end_date,
                            boroughs=boroughs,
                        )
                    else:
                        ts_df = clickhouse_service.get_time_series_agg(
                            metric=metric,
                            granularity=granularity,
                            start_date=start_date,
                            end_date=end_date,
                            boroughs=boroughs,
                        )
                else:
                    days = days_back if days_back else 7
                    # days_back path stays hourly
                    ts_df = clickhouse_service.get_hourly_trip_counts(days_back=days, boroughs=boroughs)
                data_source_used = "clickhouse"
            except Exception as ch_err:
                # For AUTO, treat CH errors as "no data" and fallback to PostgreSQL.
                # For forced ClickHouse, raise a 503 with details.
                if force_ch:
                    raise HTTPException(status_code=503, detail=f"ClickHouse query failed: {ch_err}")
                ts_df = None
                data_source_used = None

            # Coverage guard for AUTO: if ClickHouse has only a small fraction of expected buckets,
            # fallback to PostgreSQL to show full historical data.
            #
            # expected buckets depend on granularity (hour/day/week/month).
            if source == "auto" and start_date and end_date and ts_df is not None and not ts_df.empty and db_service:
                if granularity == "hour":
                    start_floor = start_date.replace(minute=0, second=0, microsecond=0)
                    end_floor = end_date.replace(minute=0, second=0, microsecond=0)
                    expected_points = int((end_floor - start_floor).total_seconds() // 3600) + 1
                elif granularity == "day":
                    expected_points = (end_date.date() - start_date.date()).days + 1
                elif granularity == "week":
                    # Monday-based week buckets. We'll approximate by counting Mondays in range plus one.
                    start_monday = start_date.date() - timedelta(days=start_date.date().weekday())
                    end_monday = end_date.date() - timedelta(days=end_date.date().weekday())
                    expected_points = ((end_monday - start_monday).days // 7) + 1
                elif granularity == "month":
                    expected_points = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month) + 1
                else:
                    expected_points = None

                if expected_points and expected_points > 0 and len(ts_df) < int(0.7 * expected_points):
                    ts_df = None
                    data_source_used = None

        # Fallback to PostgreSQL if ClickHouse not used or returned no data
        if (force_pg or (not force_ch and (ts_df is None or ts_df.empty))) and db_service:
            if start_date and end_date:
                if granularity == "hour":
                    ts_df = db_service.get_hourly_trip_counts(
                        start_date=start_date,
                        end_date=end_date,
                        boroughs=boroughs,
                    )
                else:
                    ts_df = db_service.get_time_series_agg(
                        metric=metric,
                        granularity=granularity,
                        start_date=start_date,
                        end_date=end_date,
                        boroughs=boroughs,
                    )
            else:
                days = days_back if days_back else 7
                ts_df = db_service.get_hourly_trip_counts(
                    days_back=days,
                    boroughs=boroughs,
                )
            data_source_used = "postgres"

        if force_ch and (ts_df is None or ts_df.empty):
            raise HTTPException(status_code=503, detail="No ClickHouse data available for the requested range")

        if ts_df is None or ts_df.empty:
            raise HTTPException(status_code=503, detail="No data available for the requested range")
        
        metric_mapping = {
            "trip_count": "trip_count",
            "revenue": "total_revenue", 
            "avg_fare": "avg_fare"
        }
        
        if metric not in metric_mapping:
            raise HTTPException(status_code=400, detail="Invalid metric")
        
        series_data = []
        for _, row in ts_df.iterrows():
            series_data.append({
                "timestamp": row['hour'].isoformat(),
                "value": float(row[metric_mapping[metric]])
            })
        
        meta = {
            "data_source_used": data_source_used,
            "expected_points": expected_points,
            "points": int(len(ts_df)),
        }
        
        return APIResponse(
            success=True,
            message=f"Time series data for {metric}",
            data={
                "metric_name": metric,
                "unit": "count" if metric == "trip_count" else "currency",
                "series": series_data,
                "meta": meta,
            }
        )
    except Exception as e:
        # Let HTTPException (e.g. 503 "No data") pass through unchanged
        # so the dashboard can handle it gracefully.
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error getting time series: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Real-time endpoints
@app.get("/api/v1/realtime/activity")
async def get_real_time_activity(
    minutes_back: int = Query(60, ge=5, le=240),
    simulated: bool = Query(False, description="Deprecated. Real-time activity is served from ClickHouse when available."),
    api_key: str = Depends(get_api_key)
):
    """
    Get real-time zone activity.
    Uses ClickHouse if available for better performance, falls back to PostgreSQL.
    """
    try:
        # Prefer ClickHouse for real-time queries; fallback to PostgreSQL on error or empty result
        activity_df = None
        if clickhouse_service:
            try:
                activity_df = clickhouse_service.get_real_time_activity(minutes_back)
            except Exception as ch_err:
                logger.warning(f"ClickHouse real-time query failed, falling back to PostgreSQL: {ch_err}")
                activity_df = None
        if (activity_df is None or activity_df.empty) and db_service:
            activity_df = db_service.get_real_time_activity(minutes_back, simulated=bool(simulated))

        # No pickups in the requested realtime window -> explicit "no data"
        # (dashboard should show an empty state instead of bịa dữ liệu).
        if activity_df is None or activity_df.empty:
            raise HTTPException(status_code=503, detail=f"No real-time activity available in last {minutes_back} minutes")
        
        activity_data = activity_df.to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Real-time activity for last {minutes_back} minutes",
            data=activity_data
        )
    except Exception as e:
        # Let HTTPException (e.g. 503 "No data") pass through unchanged
        # so the dashboard can handle it gracefully.
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error getting real-time activity: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Data export endpoints
@app.get("/api/v1/export/trips")
async def export_trips(
    start_date: datetime = Query(...),
    end_date: datetime = Query(...),
    format: str = Query("json", regex="^(json|csv)$"),
    api_key: str = Depends(get_api_key)
):
    """Export trip data in various formats"""
    try:
        # This would implement data export functionality
        # For now, return a simple response
        return APIResponse(
            success=True,
            message=f"Export functionality for {format} format",
            data={"export_url": f"/downloads/trips_{start_date.date()}_{end_date.date()}.{format}"}
        )
    except Exception as e:
        logger.error(f"Error exporting trips: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
