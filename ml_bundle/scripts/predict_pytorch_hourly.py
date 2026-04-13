#!/usr/bin/env python3
"""
Predict hourly (trip_count, revenue) using the trained hourly PyTorch model.

Artifacts:
  - data/models/pytorch_hourly/model.pt
  - data/models/pytorch_hourly/preprocess.pkl

Example:
  docker compose --profile manual run --rm \
    -e DATABASE_URL=postgresql+psycopg2://postgres:postgres@postgres:5432/taxi_db \
    backfill-weather python scripts/predict_pytorch_hourly.py --start 2025-11-01 --end 2025-11-01
"""

from __future__ import annotations

import argparse
import os
import pickle
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sqlalchemy import create_engine, text
from torch import nn


def _parse_iso_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _observed_date(d: date) -> date:
    """Observed date rule for US federal holidays."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def us_federal_holidays(year: int) -> Dict[date, str]:
    holidays: Dict[date, str] = {}

    def add(d: date, name: str) -> None:
        holidays[_observed_date(d)] = name

    add(date(year, 1, 1), "New Year's Day")
    add(date(year, 6, 19), "Juneteenth National Independence Day")
    add(date(year, 7, 4), "Independence Day")
    add(date(year, 11, 11), "Veterans Day")
    add(date(year, 12, 25), "Christmas Day")

    # MLK Day: third Monday in January
    jan1 = date(year, 1, 1)
    first_monday = jan1 + timedelta(days=(0 - jan1.weekday()) % 7)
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
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    holidays[first_thu + timedelta(days=21)] = "Thanksgiving Day"

    return holidays


def load_hourly_series(db_url: str, start: date, end: date) -> pd.DataFrame:
    engine = create_engine(db_url, pool_pre_ping=True)
    with engine.connect() as conn:
        q = text(
            """
            WITH hours AS (
              SELECT generate_series(
                date_trunc('hour', CAST(:start_ts AS timestamp)),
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
              WHERE pickup_datetime >= CAST(:start_ts AS timestamp)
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
              WHERE "timestamp" >= CAST(:start_ts AS timestamp)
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
        )
        df = pd.read_sql(q, conn, params={"start_ts": start.isoformat(), "end_ts": end.isoformat()})

    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)
    df["date"] = df["ts_hour"].dt.date
    df["hour"] = df["ts_hour"].dt.hour.astype(int)
    df["day_of_week"] = df["ts_hour"].dt.weekday.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    years = sorted({start.year, end.year})
    holidays: Dict[date, str] = {}
    for y in years:
        holidays.update(us_federal_holidays(y))

    df["is_holiday"] = df["date"].map(lambda d: 1 if d in holidays else 0).astype(int)
    df["is_day_before_holiday"] = df["date"].map(lambda d: 1 if (d - timedelta(days=1)) in holidays else 0).astype(int)
    df["is_day_after_holiday"] = df["date"].map(lambda d: 1 if (d + timedelta(days=1)) in holidays else 0).astype(int)
    df["is_business_day"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)
    df["is_peak_commute"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    for c in ["temperature_celsius", "humidity_percent", "trip_count", "revenue"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["weather_condition"] = df["weather_condition"].fillna("unknown").astype(str).str.lower()

    df[["temperature_celsius", "humidity_percent"]] = df[["temperature_celsius", "humidity_percent"]].ffill()
    df["weather_condition"] = df["weather_condition"].ffill()
    df = df.dropna(subset=["temperature_celsius", "humidity_percent"])
    return df


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 2, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--artifacts", default="data/models/pytorch_hourly", help="Artifacts directory")
    args = ap.parse_args()

    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:postgres@postgres:5432/taxi_db",
    )

    start = _parse_iso_date(args.start)
    end = _parse_iso_date(args.end)
    artifacts = Path(args.artifacts)
    model_path = artifacts / "model.pt"
    preprocess_path = artifacts / "preprocess.pkl"
    if not model_path.exists() or not preprocess_path.exists():
        raise SystemExit("Missing hourly artifacts. Run scripts/train_pytorch_hourly.py first.")

    with open(preprocess_path, "rb") as f:
        pp = pickle.load(f)
    x_scaler = pp["x_scaler"]
    y_scaler = pp["y_scaler"]
    meta = pp["meta"]

    numeric_feature_names: List[str] = meta["numeric_feature_names"]
    lag_hours: List[int] = []
    roll_h = 0
    for c in numeric_feature_names:
        if "_lag_" in c and c.endswith("h"):
            try:
                lag_hours.append(int(c.split("_")[-1].replace("h", "")))
            except Exception:
                pass
        if "trip_count_roll_" in c and c.endswith("h"):
            try:
                roll_h = int(c.split("_")[-1].replace("h", ""))
            except Exception:
                pass
    margin = max(max(lag_hours) if lag_hours else 0, roll_h) + 24
    join_start = start - timedelta(hours=margin)

    df = load_hourly_series(db_url, join_start, end)
    df = df.sort_values("ts_hour").copy()
    for lag in sorted(set(lag_hours)):
        df[f"trip_count_lag_{lag}h"] = df["trip_count"].shift(lag)
        df[f"revenue_lag_{lag}h"] = df["revenue"].shift(lag)
    if roll_h and roll_h > 1:
        df[f"trip_count_roll_{roll_h}h"] = df["trip_count"].rolling(roll_h).mean().shift(1)
        df[f"revenue_roll_{roll_h}h"] = df["revenue"].rolling(roll_h).mean().shift(1)

    df = df[(df["ts_hour"].dt.date >= start) & (df["ts_hour"].dt.date <= end)].copy()
    df = df.dropna(subset=numeric_feature_names + ["trip_count", "revenue"])
    if df.empty:
        raise SystemExit("No rows left after feature engineering for requested range.")

    cond = pd.get_dummies(df["weather_condition"], prefix="cond")
    cond = cond.reindex(columns=meta["onehot_columns"], fill_value=0)
    X_raw = np.concatenate(
        [df[numeric_feature_names].to_numpy(dtype=np.float32), cond.to_numpy(dtype=np.float32)],
        axis=1,
    )
    X = (X_raw - x_scaler["mean"]) / x_scaler["std"]

    ckpt = torch.load(model_path, map_location="cpu")
    first_w = ckpt["state_dict"]["net.0.weight"]
    hidden_dim = int(first_w.shape[0])
    model = MLP(in_dim=int(meta["feature_dim"]), hidden_dim=hidden_dim, out_dim=2, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        pred_s = model(torch.from_numpy(X.astype(np.float32))).numpy()

    pred_log = pred_s * y_scaler["std"] + y_scaler["mean"]
    pred = np.expm1(pred_log) if meta.get("log_transform", False) else pred_log

    out = df[["ts_hour", "trip_count", "revenue"]].copy()
    out["pred_trip_count"] = pred[:, 0]
    out["pred_revenue"] = pred[:, 1]
    print(out.head(200).to_string(index=False))


if __name__ == "__main__":
    main()

