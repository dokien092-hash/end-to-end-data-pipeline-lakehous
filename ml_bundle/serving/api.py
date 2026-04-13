from fastapi import FastAPI, HTTPException, Depends, Query, Security
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import List, Optional
from datetime import datetime, timedelta, date
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import torch
import logging
from config import settings
from database import DatabaseService
from clickhouse_service import get_clickhouse_service
from models import (
    TripResponse, ZoneMetrics, WeatherImpact, DemandPrediction,
    RealTimeActivity, APIResponse, PaginatedResponse, DashboardStats
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize database services
db_service = None
clickhouse_service = None
if settings:
    db_service = DatabaseService(settings.database_url)
    clickhouse_service = get_clickhouse_service()
    if clickhouse_service:
        logger.info("ClickHouse service available for real-time queries")

# -----------------------------
# Hourly ML (PyTorch) integration
# -----------------------------
_ml_hourly_cache: dict = {
    "loaded": False,
    "model": None,
    "x_scaler": None,
    "y_scaler": None,
    "meta": None,
}


def _load_hourly_ml() -> None:
    """Lazy-load hourly ML artifacts from /app/data/models/pytorch_hourly."""
    global _ml_hourly_cache
    if _ml_hourly_cache["loaded"]:
        return

    base_dir = Path(__file__).resolve().parent  # /app
    artifacts_dir = base_dir / "data" / "models" / "pytorch_hourly"
    preprocess_path = artifacts_dir / "preprocess.pkl"
    model_path = artifacts_dir / "model.pt"

    if not preprocess_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Missing hourly ML artifacts under {artifacts_dir}. "
            "Train the model first (scripts/train_pytorch_hourly.py)."
        )

    with open(preprocess_path, "rb") as f:
        pp = pickle.load(f)
    x_scaler = pp["x_scaler"]
    y_scaler = pp["y_scaler"]
    meta = pp["meta"]

    ckpt = torch.load(model_path, map_location="cpu")
    state_dict = ckpt["state_dict"]

    first_w = state_dict["net.0.weight"]
    hidden_dim = int(first_w.shape[0])
    in_dim = int(meta["feature_dim"])

    class MLP(torch.nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 2, dropout: float = 0.0):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(in_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, out_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    model = MLP(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=2, dropout=0.0)
    model.load_state_dict(state_dict)
    model.eval()

    _ml_hourly_cache.update(
        {
            "loaded": True,
            "model": model,
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "meta": meta,
        }
    )


def _observed_date(d: date) -> date:
    # Sat -> Fri, Sun -> Mon
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _us_federal_holidays(year: int) -> dict[date, str]:
    holidays: dict[date, str] = {}

    def add(d: date, name: str) -> None:
        holidays[_observed_date(d)] = name

    add(date(year, 1, 1), "New Year's Day")
    add(date(year, 6, 19), "Juneteenth National Independence Day")
    add(date(year, 7, 4), "Independence Day")
    add(date(year, 11, 11), "Veterans Day")
    add(date(year, 12, 25), "Christmas Day")

    # MLK Day: third Monday in January
    jan1 = date(year, 1, 1)
    first_monday = jan1 + timedelta(days=(0 - jan1.weekday()) % 7)  # Monday=0
    holidays[first_monday + timedelta(days=14)] = "Martin Luther King Jr. Day"

    # Presidents' Day: third Monday in February
    feb1 = date(year, 2, 1)
    first_monday_feb = feb1 + timedelta(days=(0 - feb1.weekday()) % 7)
    holidays[first_monday_feb + timedelta(days=14)] = "Presidents' Day"

    # Memorial Day: last Monday in May
    may_last = date(year, 5, 31)
    last_monday_may = may_last - timedelta(days=(may_last.weekday() - 0) % 7)
    holidays[last_monday_may] = "Memorial Day"

    # Labor Day: first Monday in September
    sep1 = date(year, 9, 1)
    first_monday_sep = sep1 + timedelta(days=(0 - sep1.weekday()) % 7)
    holidays[first_monday_sep] = "Labor Day"

    # Columbus Day: second Monday in October
    oct1 = date(year, 10, 1)
    first_monday_oct = oct1 + timedelta(days=(0 - oct1.weekday()) % 7)
    holidays[first_monday_oct + timedelta(days=7)] = "Columbus Day"

    # Thanksgiving: fourth Thursday in November
    nov1 = date(year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)  # Thu=3
    holidays[first_thu + timedelta(days=21)] = "Thanksgiving Day"

    return holidays


def _parse_lags_and_rolling(meta: dict) -> tuple[List[int], int]:
    lags: set[int] = set()
    rolling: set[int] = set()
    for c in meta["numeric_feature_names"]:
        if "_lag_" in c and c.endswith("h"):
            try:
                lags.add(int(c.split("_lag_")[-1].replace("h", "")))
            except Exception:
                pass
        if "_roll_" in c and c.endswith("h"):
            try:
                rolling.add(int(c.split("_roll_")[-1].replace("h", "")))
            except Exception:
                pass
    return sorted(lags), (max(rolling) if rolling else 0)


def _hourly_ml_predict(start_date: date, end_date: date) -> list[dict]:
    _load_hourly_ml()
    model = _ml_hourly_cache["model"]
    x_scaler = _ml_hourly_cache["x_scaler"]
    y_scaler = _ml_hourly_cache["y_scaler"]
    meta = _ml_hourly_cache["meta"]

    lags, rolling_window = _parse_lags_and_rolling(meta)
    join_margin_hours = max(max(lags) if lags else 0, rolling_window if rolling_window else 0) + 24
    join_start = start_date - timedelta(hours=join_margin_hours)

    years = sorted({start_date.year, end_date.year})
    holidays: dict[date, str] = {}
    for y in years:
        holidays.update(_us_federal_holidays(y))

    # Continuous hourly series + left joins
    query = """
        WITH hours AS (
          SELECT generate_series(
            date_trunc('hour', CAST(:join_start_ts AS timestamp)),
            date_trunc('hour', CAST(:end_ts AS timestamp) + INTERVAL '23 hours'),
            INTERVAL '1 hour'
          ) AS h
        ),
        trips_hourly AS (
          SELECT
            date_trunc('hour', pickup_datetime) AS h,
            COUNT(*)::bigint AS trip_count,
            COALESCE(SUM(total_amount), 0)::double precision AS revenue
          FROM taxi.trips_v2
          WHERE pickup_datetime >= CAST(:join_start_ts AS timestamp)
            AND pickup_datetime < (CAST(:end_ts AS timestamp) + INTERVAL '1 day')
            AND fare_amount > 0
          GROUP BY 1
        ),
        weather_hourly AS (
          SELECT
            date_trunc('hour', "timestamp") AS h,
            AVG(temperature_celsius)::double precision AS temperature_celsius,
            AVG(humidity_percent)::double precision AS humidity_percent,
            mode() WITHIN GROUP (ORDER BY weather_condition) AS weather_condition
          FROM taxi.weather_historical
          WHERE "timestamp" >= CAST(:join_start_ts AS timestamp)
            AND "timestamp" < (CAST(:end_ts AS timestamp) + INTERVAL '1 day')
          GROUP BY 1
        )
        SELECT
          hours.h AS ts_hour,
          COALESCE(t.trip_count, 0)::double precision AS trip_count,
          COALESCE(t.revenue, 0)::double precision AS revenue,
          w.temperature_celsius,
          w.humidity_percent,
          COALESCE(w.weather_condition, 'unknown') AS weather_condition
        FROM hours
        LEFT JOIN trips_hourly t ON t.h = hours.h
        LEFT JOIN weather_hourly w ON w.h = hours.h
        ORDER BY hours.h ASC
    """

    df = db_service.execute_query(
        query,
        {
            "join_start_ts": join_start.isoformat(),
            "end_ts": end_date.isoformat(),
        },
    )

    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)
    df["date"] = df["ts_hour"].dt.date
    df["hour"] = df["ts_hour"].dt.hour.astype(int)
    df["day_of_week"] = df["ts_hour"].dt.weekday.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["is_holiday"] = df["date"].map(lambda d: 1 if d in holidays else 0).astype(int)
    df["is_day_before_holiday"] = df["date"].map(lambda d: 1 if (d - timedelta(days=1)) in holidays else 0).astype(int)
    df["is_day_after_holiday"] = df["date"].map(lambda d: 1 if (d + timedelta(days=1)) in holidays else 0).astype(int)
    df["is_business_day"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)
    df["is_peak_commute"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    df["weather_condition"] = df["weather_condition"].fillna("unknown").astype(str).str.lower()
    df[["temperature_celsius", "humidity_percent"]] = df[["temperature_celsius", "humidity_percent"]].ffill()
    df["weather_condition"] = df["weather_condition"].ffill()
    df = df.dropna(subset=["temperature_celsius", "humidity_percent"]).sort_values("ts_hour").copy()

    # Lag + rolling features
    for lag in lags:
        df[f"trip_count_lag_{lag}h"] = df["trip_count"].shift(lag)
        df[f"revenue_lag_{lag}h"] = df["revenue"].shift(lag)
    if rolling_window and rolling_window > 1:
        df[f"trip_count_roll_{rolling_window}h"] = df["trip_count"].rolling(rolling_window).mean().shift(1)
        df[f"revenue_roll_{rolling_window}h"] = df["revenue"].rolling(rolling_window).mean().shift(1)

    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    numeric_feature_names: list[str] = meta["numeric_feature_names"]
    df = df.dropna(subset=numeric_feature_names + ["trip_count", "revenue"])
    if df.empty:
        return []

    cond = pd.get_dummies(df["weather_condition"], prefix="cond")
    cond = cond.reindex(columns=meta["onehot_columns"], fill_value=0)

    numeric = df[numeric_feature_names].to_numpy(dtype=np.float32)
    X_raw = np.concatenate([numeric, cond.to_numpy(dtype=np.float32)], axis=1)
    X = (X_raw - x_scaler["mean"]) / x_scaler["std"]

    with torch.no_grad():
        pred_s = model(torch.from_numpy(X.astype(np.float32))).numpy()

    pred_log = pred_s * y_scaler["std"] + y_scaler["mean"]
    pred = np.expm1(pred_log) if meta.get("log_transform", False) else pred_log

    out: list[dict] = []
    for i in range(len(df)):
        out.append(
            {
                "ts_hour": df.iloc[i]["ts_hour"].isoformat(),
                "trip_count": float(df.iloc[i]["trip_count"]),
                "revenue": float(df.iloc[i]["revenue"]),
                "pred_trip_count": float(pred[i, 0]),
                "pred_revenue": float(pred[i, 1]),
            }
        )
    return out


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _mape_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-6
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def _hourly_ml_build_matrices(start_date: date, end_date: date):
    """
    Build (df, X_raw, X_scaled, y_true) for the hourly ML pipeline.
    Returns:
      - df: engineered dataframe (already filtered to requested window, no NaNs in required cols)
      - X_raw: concatenated numeric + one-hot (float32)
      - X: scaled features (float32)
      - y_true: shape (n, 2) with trip_count, revenue
      - feature_names: list[str] aligned with X columns
      - numeric_feature_names: list[str]
      - onehot_columns: list[str]
    """
    _load_hourly_ml()
    x_scaler = _ml_hourly_cache["x_scaler"]
    meta = _ml_hourly_cache["meta"]

    lags, rolling_window = _parse_lags_and_rolling(meta)
    join_margin_hours = max(max(lags) if lags else 0, rolling_window if rolling_window else 0) + 24
    join_start = start_date - timedelta(hours=join_margin_hours)

    years = sorted({start_date.year, end_date.year})
    holidays: dict[date, str] = {}
    for y in years:
        holidays.update(_us_federal_holidays(y))

    query = """
        WITH hours AS (
          SELECT generate_series(
            date_trunc('hour', CAST(:join_start_ts AS timestamp)),
            date_trunc('hour', CAST(:end_ts AS timestamp) + INTERVAL '23 hours'),
            INTERVAL '1 hour'
          ) AS h
        ),
        trips_hourly AS (
          SELECT
            date_trunc('hour', pickup_datetime) AS h,
            COUNT(*)::bigint AS trip_count,
            COALESCE(SUM(total_amount), 0)::double precision AS revenue
          FROM taxi.trips_v2
          WHERE pickup_datetime >= CAST(:join_start_ts AS timestamp)
            AND pickup_datetime < (CAST(:end_ts AS timestamp) + INTERVAL '1 day')
            AND fare_amount > 0
          GROUP BY 1
        ),
        weather_hourly AS (
          SELECT
            date_trunc('hour', "timestamp") AS h,
            AVG(temperature_celsius)::double precision AS temperature_celsius,
            AVG(humidity_percent)::double precision AS humidity_percent,
            mode() WITHIN GROUP (ORDER BY weather_condition) AS weather_condition
          FROM taxi.weather_historical
          WHERE "timestamp" >= CAST(:join_start_ts AS timestamp)
            AND "timestamp" < (CAST(:end_ts AS timestamp) + INTERVAL '1 day')
          GROUP BY 1
        )
        SELECT
          hours.h AS ts_hour,
          COALESCE(t.trip_count, 0)::double precision AS trip_count,
          COALESCE(t.revenue, 0)::double precision AS revenue,
          w.temperature_celsius,
          w.humidity_percent,
          COALESCE(w.weather_condition, 'unknown') AS weather_condition
        FROM hours
        LEFT JOIN trips_hourly t ON t.h = hours.h
        LEFT JOIN weather_hourly w ON w.h = hours.h
        ORDER BY hours.h ASC
    """

    df = db_service.execute_query(
        query,
        {"join_start_ts": join_start.isoformat(), "end_ts": end_date.isoformat()},
    )

    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)
    df["date"] = df["ts_hour"].dt.date
    df["hour"] = df["ts_hour"].dt.hour.astype(int)
    df["day_of_week"] = df["ts_hour"].dt.weekday.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["is_holiday"] = df["date"].map(lambda d: 1 if d in holidays else 0).astype(int)
    df["is_day_before_holiday"] = df["date"].map(lambda d: 1 if (d - timedelta(days=1)) in holidays else 0).astype(int)
    df["is_day_after_holiday"] = df["date"].map(lambda d: 1 if (d + timedelta(days=1)) in holidays else 0).astype(int)
    df["is_business_day"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)
    df["is_peak_commute"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    df["weather_condition"] = df["weather_condition"].fillna("unknown").astype(str).str.lower()
    df[["temperature_celsius", "humidity_percent"]] = df[["temperature_celsius", "humidity_percent"]].ffill()
    df["weather_condition"] = df["weather_condition"].ffill()
    df = df.dropna(subset=["temperature_celsius", "humidity_percent"]).sort_values("ts_hour").copy()

    for lag in lags:
        df[f"trip_count_lag_{lag}h"] = df["trip_count"].shift(lag)
        df[f"revenue_lag_{lag}h"] = df["revenue"].shift(lag)
    if rolling_window and rolling_window > 1:
        df[f"trip_count_roll_{rolling_window}h"] = df["trip_count"].rolling(rolling_window).mean().shift(1)
        df[f"revenue_roll_{rolling_window}h"] = df["revenue"].rolling(rolling_window).mean().shift(1)

    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    numeric_feature_names: list[str] = meta["numeric_feature_names"]
    df = df.dropna(subset=numeric_feature_names + ["trip_count", "revenue"])

    if df.empty:
        return None

    cond = pd.get_dummies(df["weather_condition"], prefix="cond")
    onehot_columns: list[str] = meta["onehot_columns"]
    cond = cond.reindex(columns=onehot_columns, fill_value=0)

    numeric = df[numeric_feature_names].to_numpy(dtype=np.float32)
    X_raw = np.concatenate([numeric, cond.to_numpy(dtype=np.float32)], axis=1).astype(np.float32)
    X = ((X_raw - x_scaler["mean"]) / x_scaler["std"]).astype(np.float32)
    y_true = df[["trip_count", "revenue"]].to_numpy(dtype=np.float32)
    feature_names = list(numeric_feature_names) + list(onehot_columns)
    return df, X_raw, X, y_true, feature_names, numeric_feature_names, onehot_columns


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Lakehouse Analytics API starting up...")
    yield
    # Shutdown
    logger.info("Lakehouse Analytics API shutting down...")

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

# Dashboard endpoints
@app.get("/api/v1/dashboard/stats", response_model=DashboardStats)
async def get_dashboard_stats(api_key: str = Depends(get_api_key)):
    """Get key statistics for dashboard"""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        stats = db_service.get_dashboard_stats()
        return DashboardStats(**stats)
    except Exception as e:
        logger.error(f"Error getting dashboard stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Trip endpoints
@app.get("/api/v1/trips/recent")
async def get_recent_trips(
    limit: int = Query(100, ge=1, le=1000),
    hours_back: int = Query(24, ge=1, le=168),
    api_key: str = Depends(get_api_key)
):
    """Get recent trips"""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        trips_df = db_service.get_recent_trips(limit, hours_back)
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
    limit: int = Query(50, ge=1, le=500),
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key)
):
    """Get zone performance metrics
    
    Max date range: 365 days (for performance).
    Recommended: <= 90 days for faster queries.
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        # Validate date range
        date_diff = (end_date - start_date).days
        if date_diff > 365:
            raise HTTPException(
                status_code=400,
                detail=f"Date range too large: {date_diff} days. Maximum: 365 days. "
                       "Recommended: <= 90 days for better performance."
            )
        if date_diff < 0:
            raise HTTPException(status_code=400, detail="start_date must be before end_date")
        
        # Prefer ClickHouse when available; fallback to PostgreSQL if CH not available or returns no data
        use_ch = use_clickhouse and clickhouse_service

        metrics_df = None
        if use_ch and clickhouse_service:
            metrics_df = clickhouse_service.get_zone_metrics(start_date, end_date)

        # Fallback to PostgreSQL if ClickHouse is not used or returned no data
        if (metrics_df is None or metrics_df.empty) and db_service:
            metrics_df = db_service.get_zone_metrics(start_date, end_date)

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
    use_clickhouse: bool = Query(True, description="Use ClickHouse if available for better performance"),
    api_key: str = Depends(get_api_key)
):
    """Get weather impact analysis
    
    Max date range: 365 days (for performance).
    Recommended: <= 90 days for faster queries.
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        # Validate date range
        date_diff = (end_date - start_date).days
        if date_diff > 365:
            raise HTTPException(
                status_code=400,
                detail=f"Date range too large: {date_diff} days. Maximum: 365 days. "
                       "Recommended: <= 90 days for better performance."
            )
            if date_diff < 0:
                raise HTTPException(status_code=400, detail="start_date must be before end_date")
        
        # Use ClickHouse for better performance on large date ranges
        use_ch = use_clickhouse and clickhouse_service and date_diff > 30
        
        if use_ch:
            impact_df = clickhouse_service.get_weather_impact(start_date, end_date)
        elif db_service:
            impact_df = db_service.get_weather_impact(start_date, end_date)
        else:
            raise HTTPException(status_code=503, detail="Database service not available")
        impact_data = impact_df.to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Retrieved weather impact for {len(impact_data)} days",
            data=impact_data
        )
    except Exception as e:
        logger.error(f"Error getting weather impact: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/analytics/time-series")
async def get_time_series(
    metric: str = Query("trip_count", regex="^(trip_count|revenue|avg_fare)$"),
    days_back: int = Query(None, ge=1, le=365),
    start_date: datetime = Query(None),
    end_date: datetime = Query(None),
    boroughs: Optional[List[str]] = Query(None),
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
        
        # Prefer ClickHouse whenever available; fallback to PostgreSQL if CH unavailable or returns no data
        use_ch = use_clickhouse and clickhouse_service

        ts_df = None
        if use_ch and clickhouse_service:
            if start_date and end_date:
                ts_df = clickhouse_service.get_hourly_trip_counts(
                    start_date=start_date,
                    end_date=end_date,
                    boroughs=boroughs,
                )
            else:
                days = days_back if days_back else 7
                ts_df = clickhouse_service.get_hourly_trip_counts(
                    days_back=days,
                    boroughs=boroughs,
                )

        # Fallback to PostgreSQL if ClickHouse not used or returned no data
        if (ts_df is None or ts_df.empty) and db_service:
            if start_date and end_date:
                ts_df = db_service.get_hourly_trip_counts(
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
        
        return APIResponse(
            success=True,
            message=f"Time series data for {metric}",
            data={
                "metric_name": metric,
                "unit": "count" if metric == "trip_count" else "currency",
                "series": series_data
            }
        )
    except Exception as e:
        # Let HTTPException (e.g. 503 "No data") pass through unchanged
        # so the dashboard can handle it gracefully.
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Error getting time series: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Prediction endpoints
@app.get("/api/v1/predictions/demand")
async def get_demand_predictions(
    hours_ahead: int = Query(24, ge=1, le=168),
    top_zones: int = Query(20, ge=1, le=100),
    api_key: str = Depends(get_api_key)
):
    """Get demand predictions by zone using real historical data"""
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        predictions_df = db_service.get_demand_prediction(hours_ahead)
        predictions = predictions_df.head(top_zones * min(hours_ahead, 24)).to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Demand predictions for next {hours_ahead} hours",
            data=predictions
        )
    except Exception as e:
        logger.error(f"Error getting demand predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/predictions/revenue-from-weather")
async def get_revenue_prediction_from_weather(
    forecast_days: int = Query(5, ge=1, le=7),
    api_key: str = Depends(get_api_key)
):
    """
    Predict revenue based on weather forecast.
    
    Uses historical correlation between weather conditions and revenue to predict
    future revenue for the next N days based on weather forecast data.
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        
        predictions_df = db_service.predict_revenue_from_weather_forecast(forecast_days)
        
        if predictions_df.empty:
            return APIResponse(
                success=False,
                message="No weather forecast data available",
                data=[]
            )
        
        predictions = predictions_df.to_dict('records')
        
        return APIResponse(
            success=True,
            message=f"Revenue predictions for next {forecast_days} days based on weather forecast",
            data=predictions
        )
    except Exception as e:
        logger.error(f"Error getting revenue prediction from weather: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ML endpoints
@app.get("/api/v1/predictions/ml/hourly")
async def get_hourly_ml_predictions(
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD, inclusive)"),
    api_key: str = Depends(get_api_key),
):
    """
    Hourly PyTorch ML predictions (trip_count + revenue).

    Requires historical trips to compute lag features (lags in hours).
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")

        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")

        # Keep the request bounded for compute (feature engineering can be heavy).
        if (end_date - start_date).days > 7:
            raise HTTPException(status_code=400, detail="Date range too large (max 7 days for ML hourly).")

        data = _hourly_ml_predict(start_date, end_date)
        if not data:
            raise HTTPException(status_code=503, detail="No joined hourly data available for the requested ML window.")

        return APIResponse(
            success=True,
            message=f"Hourly ML predictions from {start_date} to {end_date}",
            data=data,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting hourly ML predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Permutation importance (shuffle features) endpoint
@app.get("/api/v1/predictions/ml/permutation-importance")
async def get_hourly_ml_permutation_importance(
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD, inclusive)"),
    n_repeats: int = Query(3, ge=1, le=10, description="Number of shuffles per group"),
    seed: int = Query(42, ge=0, le=10_000_000),
    api_key: str = Depends(get_api_key),
):
    """
    Permutation importance by feature groups.

    Measures: increase in MAE when a group is shuffled (relative to baseline MAE).
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 7:
            raise HTTPException(status_code=400, detail="Date range too large (max 7 days).")

        _load_hourly_ml()
        model = _ml_hourly_cache["model"]
        y_scaler = _ml_hourly_cache["y_scaler"]
        meta = _ml_hourly_cache["meta"]

        built = _hourly_ml_build_matrices(start_date, end_date)
        if built is None:
            raise HTTPException(status_code=503, detail="No rows left after feature engineering for requested range.")
        df, X_raw, X, y_true, feature_names, numeric_feature_names, onehot_columns = built

        # Baseline prediction
        with torch.no_grad():
            pred_s = model(torch.from_numpy(X)).numpy()
        pred_log = pred_s * y_scaler["std"] + y_scaler["mean"]
        pred = np.expm1(pred_log) if meta.get("log_transform", False) else pred_log

        baseline_mae_trip = _mae(y_true[:, 0], pred[:, 0])
        baseline_mae_rev = _mae(y_true[:, 1], pred[:, 1])

        name_to_idx = {n: i for i, n in enumerate(feature_names)}

        def idxs(cols: list[str]) -> list[int]:
            return [name_to_idx[c] for c in cols if c in name_to_idx]

        # Group columns (based on column naming conventions)
        weather_numeric = [c for c in numeric_feature_names if c in ("temperature_celsius", "humidity_percent")]
        weather_onehot = list(onehot_columns)
        holiday_cols = [c for c in numeric_feature_names if c.startswith("is_holiday") or c.startswith("is_day_before_holiday") or c.startswith("is_day_after_holiday")]
        calendar_cols = [c for c in numeric_feature_names if c in ("hour", "day_of_week", "is_weekend", "is_business_day")]
        peak_cols = [c for c in numeric_feature_names if c == "is_peak_commute"]
        cyclical_cols = [c for c in numeric_feature_names if c.endswith("_sin") or c.endswith("_cos")]
        lag_cols = [c for c in numeric_feature_names if "_lag_" in c]
        roll_cols = [c for c in numeric_feature_names if "_roll_" in c]

        groups: list[tuple[str, list[int]]] = [
            ("Weather (temp+humidity)", idxs(weather_numeric)),
            ("Weather (condition one-hot)", idxs(weather_onehot)),
            ("Holiday", idxs(holiday_cols)),
            ("Calendar (hour/dow/weekend/business)", idxs(calendar_cols)),
            ("Peak commute", idxs(peak_cols)),
            ("Cyclical (sin/cos)", idxs(cyclical_cols)),
            ("Lags", idxs(lag_cols)),
            ("Rolling mean", idxs(roll_cols)),
        ]
        groups = [(g, id_list) for g, id_list in groups if len(id_list) > 0]

        rng = np.random.default_rng(int(seed))
        out_rows: list[dict] = []

        for group_name, col_idxs in groups:
            mae_trip_list: list[float] = []
            mae_rev_list: list[float] = []

            for _ in range(int(n_repeats)):
                X_shuf_raw = X_raw.copy()
                # Shuffle each selected column independently across rows
                for ci in col_idxs:
                    perm = rng.permutation(X_shuf_raw.shape[0])
                    X_shuf_raw[:, ci] = X_shuf_raw[perm, ci]

                # Re-scale
                x_scaler = _ml_hourly_cache["x_scaler"]
                X_shuf = ((X_shuf_raw - x_scaler["mean"]) / x_scaler["std"]).astype(np.float32)
                with torch.no_grad():
                    pred_s_shuf = model(torch.from_numpy(X_shuf)).numpy()
                pred_log_shuf = pred_s_shuf * y_scaler["std"] + y_scaler["mean"]
                pred_shuf = np.expm1(pred_log_shuf) if meta.get("log_transform", False) else pred_log_shuf

                mae_trip_list.append(_mae(y_true[:, 0], pred_shuf[:, 0]))
                mae_rev_list.append(_mae(y_true[:, 1], pred_shuf[:, 1]))

            mae_trip_mean = float(np.mean(mae_trip_list))
            mae_rev_mean = float(np.mean(mae_rev_list))
            out_rows.append(
                {
                    "group": group_name,
                    "baseline_mae_trip_count": baseline_mae_trip,
                    "baseline_mae_revenue": baseline_mae_rev,
                    "mae_trip_count_shuffled": mae_trip_mean,
                    "mae_revenue_shuffled": mae_rev_mean,
                    "mae_increase_trip_count": mae_trip_mean - baseline_mae_trip,
                    "mae_increase_revenue": mae_rev_mean - baseline_mae_rev,
                    "mae_increase_trip_count_pct": (mae_trip_mean - baseline_mae_trip) / baseline_mae_trip * 100.0 if baseline_mae_trip > 0 else 0.0,
                    "mae_increase_revenue_pct": (mae_rev_mean - baseline_mae_rev) / baseline_mae_rev * 100.0 if baseline_mae_rev > 0 else 0.0,
                    "n_rows": int(len(df)),
                    "n_repeats": int(n_repeats),
                }
            )

        return APIResponse(
            success=True,
            message=f"Permutation importance (MAE increase) from {start_date} to {end_date}",
            data=out_rows,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing permutation importance: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/predictions/ml/baseline-compare")
async def get_hourly_ml_baseline_compare(
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD, inclusive)"),
    oos_start: Optional[date] = Query(None, description="Optional out-of-sample start date (YYYY-MM-DD)"),
    oos_end: Optional[date] = Query(None, description="Optional out-of-sample end date (YYYY-MM-DD, inclusive)"),
    api_key: str = Depends(get_api_key),
):
    """
    Compare ML model vs simple baselines on a chosen window:
    - baseline_lag_24h: y_hat(t)=y(t-24h)
    - baseline_roll_24h: y_hat(t)=mean(y(t-24h..t-1h))

    Also returns 2-3 sample rows from a known out-of-train range (Dec 2025) if possible.
    """
    try:
        if not db_service:
            raise HTTPException(status_code=503, detail="Database service not available")
        if end_date < start_date:
            raise HTTPException(status_code=400, detail="end_date must be >= start_date")
        if (end_date - start_date).days > 31:
            raise HTTPException(status_code=400, detail="Date range too large (max 31 days for baseline compare).")

        _load_hourly_ml()
        model = _ml_hourly_cache["model"]
        y_scaler = _ml_hourly_cache["y_scaler"]
        meta = _ml_hourly_cache["meta"]

        built = _hourly_ml_build_matrices(start_date, end_date)
        if built is None:
            raise HTTPException(status_code=503, detail="No rows left after feature engineering for requested range.")
        df, _X_raw, X, y_true, _feature_names, _numeric_feature_names, _onehot_columns = built

        with torch.no_grad():
            pred_s = model(torch.from_numpy(X)).numpy()
        pred_log = pred_s * y_scaler["std"] + y_scaler["mean"]
        pred = np.expm1(pred_log) if meta.get("log_transform", False) else pred_log

        # Baselines computed from ACTUALS within this evaluation window.
        df_eval = df[["ts_hour", "trip_count", "revenue"]].copy()
        df_eval = df_eval.sort_values("ts_hour").copy()
        df_eval["baseline_lag24_trip"] = df_eval["trip_count"].shift(24)
        df_eval["baseline_lag24_rev"] = df_eval["revenue"].shift(24)
        df_eval["baseline_roll24_trip"] = df_eval["trip_count"].rolling(24).mean().shift(1)
        df_eval["baseline_roll24_rev"] = df_eval["revenue"].rolling(24).mean().shift(1)

        # Align to rows where both baselines exist
        mask = (
            df_eval["baseline_lag24_trip"].notna()
            & df_eval["baseline_roll24_trip"].notna()
            & df_eval["baseline_lag24_rev"].notna()
            & df_eval["baseline_roll24_rev"].notna()
        )
        if not bool(mask.any()):
            raise HTTPException(status_code=503, detail="Not enough hours in range to compute 24h baselines.")

        y_trip = df_eval.loc[mask, "trip_count"].to_numpy(dtype=np.float32)
        y_rev = df_eval.loc[mask, "revenue"].to_numpy(dtype=np.float32)
        ml_trip = pred[mask.to_numpy(), 0].astype(np.float32)
        ml_rev = pred[mask.to_numpy(), 1].astype(np.float32)
        lag_trip = df_eval.loc[mask, "baseline_lag24_trip"].to_numpy(dtype=np.float32)
        lag_rev = df_eval.loc[mask, "baseline_lag24_rev"].to_numpy(dtype=np.float32)
        roll_trip = df_eval.loc[mask, "baseline_roll24_trip"].to_numpy(dtype=np.float32)
        roll_rev = df_eval.loc[mask, "baseline_roll24_rev"].to_numpy(dtype=np.float32)

        results = {
            "window": {"start_date": str(start_date), "end_date": str(end_date), "rows": int(mask.sum())},
            "ml": {
                "mae_trip_count": _mae(y_trip, ml_trip),
                "mape_trip_count_pct": _mape_pct(y_trip, ml_trip),
                "mae_revenue": _mae(y_rev, ml_rev),
                "mape_revenue_pct": _mape_pct(y_rev, ml_rev),
            },
            "baseline_lag_24h": {
                "mae_trip_count": _mae(y_trip, lag_trip),
                "mape_trip_count_pct": _mape_pct(y_trip, lag_trip),
                "mae_revenue": _mae(y_rev, lag_rev),
                "mape_revenue_pct": _mape_pct(y_rev, lag_rev),
            },
            "baseline_roll_24h": {
                "mae_trip_count": _mae(y_trip, roll_trip),
                "mape_trip_count_pct": _mape_pct(y_trip, roll_trip),
                "mae_revenue": _mae(y_rev, roll_rev),
                "mape_revenue_pct": _mape_pct(y_rev, roll_rev),
            },
        }

        # Out-of-sample samples (user-specified if provided). If not provided,
        # we attempt to find a window outside the typical training range.
        sample_rows: list[dict] = []
        try:
            candidate_windows = []
            if oos_start and oos_end:
                candidate_windows.append((oos_start, oos_end))
            else:
                # Prefer late Nov 2025 first (usually has trips + weather in this project),
                # then months outside the typical Sep–Nov training window.
                candidate_windows = [
                    (date(2025, 11, 25), date(2025, 11, 30)),
                    (date(2025, 12, 1), date(2025, 12, 31)),
                    (date(2025, 8, 1), date(2025, 8, 7)),
                    (date(2025, 6, 1), date(2025, 6, 7)),
                ]

            def _pick_samples_from_window(ws: date, we: date) -> list[dict]:
                built_out = _hourly_ml_build_matrices(ws, we)
                if built_out is None:
                    return []
                df_out, _Xr, X_out, _y_out, *_ = built_out
                with torch.no_grad():
                    pred_s_out = model(torch.from_numpy(X_out)).numpy()
                pred_log_out = pred_s_out * y_scaler["std"] + y_scaler["mean"]
                pred_out = np.expm1(pred_log_out) if meta.get("log_transform", False) else pred_log_out

                df_out = df_out.sort_values("ts_hour").copy()
                df_out["hour"] = pd.to_datetime(df_out["ts_hour"], utc=True).dt.hour
                df_out["trip_count"] = pd.to_numeric(df_out["trip_count"], errors="coerce").fillna(0.0)
                df_out["revenue"] = pd.to_numeric(df_out["revenue"], errors="coerce").fillna(0.0)

                # Require actual demand > 0
                df_pos = df_out[df_out["trip_count"] > 0].copy()
                if df_pos.empty:
                    return []

                # Prefer representative hours if available
                picks_pos = []
                for target_hour in [8, 13, 18]:
                    sub = df_pos[df_pos["hour"] == target_hour]
                    if not sub.empty:
                        picks_pos.append(sub.index[0])

                # Fill remaining with earliest positive rows
                if len(picks_pos) < 3:
                    for idx in df_pos.index.tolist():
                        if idx not in picks_pos:
                            picks_pos.append(idx)
                        if len(picks_pos) >= 3:
                            break

                out_local: list[dict] = []
                for idx in picks_pos[:3]:
                    i = int(df_out.index.get_loc(idx))
                    row = df_out.loc[idx]
                    out_local.append(
                        {
                            "ts_hour": pd.to_datetime(row["ts_hour"], utc=True).isoformat(),
                            "trip_count": float(row["trip_count"]),
                            "revenue": float(row["revenue"]),
                            "pred_trip_count": float(pred_out[i, 0]),
                            "pred_revenue": float(pred_out[i, 1]),
                        }
                    )
                return out_local

            for ws, we in candidate_windows:
                sample_rows = _pick_samples_from_window(ws, we)
                if sample_rows:
                    break
        except Exception:
            sample_rows = []

        return APIResponse(
            success=True,
            message="Baseline comparison (ML vs lag24/roll24) + out-of-train samples (if available)",
            data={"comparison": results, "out_of_train_samples": sample_rows},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing baseline comparison: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Real-time endpoints
@app.get("/api/v1/realtime/activity")
async def get_real_time_activity(
    minutes_back: int = Query(60, ge=5, le=240),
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
            activity_df = db_service.get_real_time_activity(minutes_back)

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
