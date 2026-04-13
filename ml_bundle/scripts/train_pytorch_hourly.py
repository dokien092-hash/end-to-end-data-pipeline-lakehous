

from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sqlalchemy import create_engine, text
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    start_date: str = os.getenv("TRAIN_START_DATE", "2025-09-01")
    end_date: str = os.getenv("TRAIN_END_DATE", "2025-11-30")
    test_start_date: str = os.getenv("TEST_START_DATE", "2025-11-01")
    test_end_date: str = os.getenv("TEST_END_DATE", "2025-11-30")

    batch_size: int = int(os.getenv("BATCH_SIZE", "128"))
    epochs: int = int(os.getenv("EPOCHS", "200"))
    lr: float = float(os.getenv("LR", "0.001"))
    hidden_dim: int = int(os.getenv("HIDDEN_DIM", "128"))
    dropout: float = float(os.getenv("DROPOUT", "0.15"))
    seed: int = int(os.getenv("SEED", "42"))
    out_dir: str = os.getenv("MODEL_OUT_DIR", "data/models/pytorch_hourly")

    log_transform: bool = os.getenv("LOG_TRANSFORM", "1") == "1"
    lag_hours_csv: str = os.getenv("LAG_HOURS", "1,2,3,24,168")
    rolling_window_hours: int = int(os.getenv("ROLLING_WINDOW_HOURS", "24"))
    patience: int = int(os.getenv("PATIENCE", "30"))

    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:postgres@postgres:5432/taxi_db",
    )


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parse_iso_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _observed_date(d: date) -> date:
    """Observed date rule for US federal holidays."""
    # Saturday -> Friday; Sunday -> Monday
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def us_federal_holidays(year: int) -> Dict[date, str]:
    """
    US federal holidays with *observed* dates.
    This lets the model learn holiday effects without external dependencies.
    """

    holidays: Dict[date, str] = {}

    def add(d: date, name: str) -> None:
        holidays[_observed_date(d)] = name

    # Fixed-date holidays
    add(date(year, 1, 1), "New Year's Day")
    add(date(year, 6, 19), "Juneteenth National Independence Day")
    add(date(year, 7, 4), "Independence Day")
    add(date(year, 11, 11), "Veterans Day")
    add(date(year, 12, 25), "Christmas Day")

    # MLK Day: third Monday in January
    jan1 = date(year, 1, 1)
    first_monday = jan1 + timedelta(days=(0 - jan1.weekday()) % 7)  # Monday=0
    mlk_day = first_monday + timedelta(days=14)
    holidays[mlk_day] = "Martin Luther King Jr. Day"

    # Presidents' Day: third Monday in February
    feb1 = date(year, 2, 1)
    first_monday_feb = feb1 + timedelta(days=(0 - feb1.weekday()) % 7)
    pres_day = first_monday_feb + timedelta(days=14)
    holidays[pres_day] = "Presidents' Day"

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
    columbus_day = first_monday_oct + timedelta(days=7)
    holidays[columbus_day] = "Columbus Day"

    # Thanksgiving: fourth Thursday in November
    nov1 = date(year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)  # Thursday=3
    thanksgiving = first_thu + timedelta(days=21)
    holidays[thanksgiving] = "Thanksgiving Day"

    return holidays


def load_hourly_dataset(db_url: str, start: date, end: date) -> pd.DataFrame:
    """
    Build a continuous hourly series, then left join trips/weather aggregates.
    Weather uses historical table; it may not have every hour -> we forward-fill in pandas.
    """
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
        df = pd.read_sql(
            q,
            conn,
            params={"start_ts": start.isoformat(), "end_ts": end.isoformat()},
        )

    if df.empty:
        raise RuntimeError("No hourly data returned for requested range.")

    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)
    df["date"] = df["ts_hour"].dt.date
    df["hour"] = df["ts_hour"].dt.hour.astype(int)
    df["day_of_week"] = df["ts_hour"].dt.weekday.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Build a holiday set for the years covered by the query window.
    years = sorted({start.year, end.year})
    holidays: Dict[date, str] = {}
    for y in years:
        holidays.update(us_federal_holidays(y))

    df["is_holiday"] = df["date"].map(lambda d: 1 if d in holidays else 0).astype(int)
    df["holiday_name"] = df["date"].map(lambda d: holidays.get(d, "")).astype(str)
    df["is_day_before_holiday"] = df["date"].map(lambda d: 1 if (d - timedelta(days=1)) in holidays else 0).astype(int)
    df["is_day_after_holiday"] = df["date"].map(lambda d: 1 if (d + timedelta(days=1)) in holidays else 0).astype(int)
    df["is_business_day"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)

    # Peak commute: 7-10 and 16-19
    df["is_peak_commute"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    # Cyclical encoding for hour and DOW
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    for c in ["temperature_celsius", "humidity_percent", "trip_count", "revenue"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["weather_condition"] = df["weather_condition"].fillna("unknown").astype(str).str.lower()

    # Forward-fill weather columns (forecast-like cadence may be sparse).
    df[["temperature_celsius", "humidity_percent"]] = df[["temperature_celsius", "humidity_percent"]].ffill()
    df["weather_condition"] = df["weather_condition"].ffill()

    # Drop any remaining missing weather at very beginning (if present)
    df = df.dropna(subset=["temperature_celsius", "humidity_percent"])

    return df


def add_lag_and_rolling(df: pd.DataFrame, lag_hours: List[int], roll_h: int) -> pd.DataFrame:
    df = df.sort_values("ts_hour").copy()
    for lag in lag_hours:
        df[f"trip_count_lag_{lag}h"] = df["trip_count"].shift(lag)
        df[f"revenue_lag_{lag}h"] = df["revenue"].shift(lag)
    if roll_h and roll_h > 1:
        df[f"trip_count_roll_{roll_h}h"] = df["trip_count"].rolling(roll_h).mean().shift(1)
        df[f"revenue_roll_{roll_h}h"] = df["revenue"].rolling(roll_h).mean().shift(1)
    return df


def fit_standard_scaler(X: np.ndarray) -> Dict[str, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def apply_standard_scaler(X: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    return (X - scaler["mean"]) / scaler["std"]


def fit_y_scaler(y: np.ndarray) -> Dict[str, np.ndarray]:
    mean = y.mean(axis=0)
    std = y.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def apply_y_scaler(y: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    return (y - scaler["mean"]) / scaler["std"]


def invert_y_scaler(y_scaled: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    return y_scaled * scaler["std"] + scaler["mean"]


def build_features(
    df: pd.DataFrame,
    onehot_columns: List[str] | None,
    numeric_feature_names: List[str],
    log_transform: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    y_raw = df[["trip_count", "revenue"]].to_numpy(dtype=np.float32)
    y = np.log1p(y_raw) if log_transform else y_raw

    base_numeric = df[numeric_feature_names].to_numpy(dtype=np.float32)
    cond = pd.get_dummies(df["weather_condition"], prefix="cond")
    if onehot_columns is None:
        onehot_columns = cond.columns.tolist()
    cond = cond.reindex(columns=onehot_columns, fill_value=0)
    X = np.concatenate([base_numeric, cond.to_numpy(dtype=np.float32)], axis=1)

    meta = {
        "numeric_feature_names": numeric_feature_names,
        "onehot_columns": onehot_columns,
        "feature_dim": int(X.shape[1]),
        "target_names": ["trip_count", "revenue"],
        "log_transform": log_transform,
    }
    return X, y, meta


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 2, dropout: float = 0.15):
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


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def mae_by_hour_of_day(hours: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[List[float | None], List[int]]:
    """
    Compute MAE per hour-of-day (0..23) for one target series.

    Returns:
      - mae_list: length 24, items are float or None (if no samples for that hour)
      - count_list: length 24, number of samples per hour
    """
    hours = hours.astype(int)
    abs_err = np.abs(y_pred - y_true)
    mae_list: List[float | None] = []
    count_list: List[int] = []
    for h in range(24):
        mask = hours == h
        count = int(mask.sum())
        count_list.append(count)
        if count == 0:
            mae_list.append(None)
        else:
            mae_list.append(float(abs_err[mask].mean()))
    return mae_list, count_list


def main() -> None:
    cfg = TrainConfig()
    _set_seed(cfg.seed)

    start = _parse_iso_date(cfg.start_date)
    end = _parse_iso_date(cfg.end_date)
    test_start = _parse_iso_date(cfg.test_start_date)
    test_end = _parse_iso_date(cfg.test_end_date)

    lag_hours = [int(x.strip()) for x in cfg.lag_hours_csv.split(",") if x.strip()]
    max_lag = max(lag_hours) if lag_hours else 0
    join_start = start - timedelta(hours=max(max_lag, cfg.rolling_window_hours) + 24)

    df_all = load_hourly_dataset(cfg.database_url, join_start, end)
    df_all = add_lag_and_rolling(df_all, lag_hours=lag_hours, roll_h=cfg.rolling_window_hours)

    # Keep only the official train/test windows after feature generation
    df_all = df_all[(df_all["ts_hour"].dt.date >= start) & (df_all["ts_hour"].dt.date <= end)].copy()

    df_train = df_all[(df_all["ts_hour"].dt.date >= start) & (df_all["ts_hour"].dt.date < test_start)].copy()
    df_test = df_all[(df_all["ts_hour"].dt.date >= test_start) & (df_all["ts_hour"].dt.date <= test_end)].copy()

    numeric_feature_names = [
        "temperature_celsius",
        "humidity_percent",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "is_business_day",
        "is_peak_commute",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]
    for lag in lag_hours:
        numeric_feature_names.append(f"trip_count_lag_{lag}h")
        numeric_feature_names.append(f"revenue_lag_{lag}h")
    if cfg.rolling_window_hours and cfg.rolling_window_hours > 1:
        numeric_feature_names.append(f"trip_count_roll_{cfg.rolling_window_hours}h")
        numeric_feature_names.append(f"revenue_roll_{cfg.rolling_window_hours}h")

    df_train = df_train.dropna(subset=numeric_feature_names + ["trip_count", "revenue"])
    df_test = df_test.dropna(subset=numeric_feature_names + ["trip_count", "revenue"])
    if df_train.empty or df_test.empty:
        raise RuntimeError("Train/test became empty after feature engineering. Check date ranges.")

    X_train_raw, y_train, meta = build_features(
        df_train, onehot_columns=None, numeric_feature_names=numeric_feature_names, log_transform=cfg.log_transform
    )
    X_test_raw, y_test, _ = build_features(
        df_test, onehot_columns=meta["onehot_columns"], numeric_feature_names=numeric_feature_names, log_transform=cfg.log_transform
    )

    x_scaler = fit_standard_scaler(X_train_raw)
    X_train = apply_standard_scaler(X_train_raw, x_scaler)
    X_test = apply_standard_scaler(X_test_raw, x_scaler)

    y_scaler = fit_y_scaler(y_train)
    y_train_s = apply_y_scaler(y_train, y_scaler)
    y_test_s = apply_y_scaler(y_test, y_scaler)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_s)),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test_s)),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    model = MLP(in_dim=X_train.shape[1], hidden_dim=cfg.hidden_dim, out_dim=2, dropout=cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    best_test_loss = float("inf")
    best_state = None
    no_improve = 0
    train_loss_per_epoch: list[float] = []
    test_loss_per_epoch: list[float] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        test_losses = []
        with torch.no_grad():
            for xb, yb in test_loader:
                pred = model(xb)
                test_losses.append(loss_fn(pred, yb).item())

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        test_loss = float(np.mean(test_losses)) if test_losses else 0.0
        train_loss_per_epoch.append(train_loss)
        test_loss_per_epoch.append(test_loss)
        scheduler.step(test_loss)

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch in (1, 5, 10) or epoch % 25 == 0 or epoch == cfg.epochs:
            print(f"epoch={epoch:03d} train_loss={train_loss:.4f} test_loss={test_loss:.4f}")

        if no_improve >= cfg.patience:
            print(f"Early stopping at epoch={epoch} (no improvement for {cfg.patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        y_pred_s = model(torch.from_numpy(X_test)).numpy()

    y_pred = invert_y_scaler(y_pred_s, y_scaler)
    if cfg.log_transform:
        y_test_raw = np.expm1(y_test)
        y_pred_raw = np.expm1(y_pred)
    else:
        y_test_raw = y_test
        y_pred_raw = y_pred

    # MAE per hour-of-day (only for the test window that survives feature engineering)
    hours_used = df_test["hour"].to_numpy()
    mae_hour_trip, counts_hour_trip = mae_by_hour_of_day(hours_used, y_test_raw[:, 0], y_pred_raw[:, 0])
    mae_hour_revenue, counts_hour_revenue = mae_by_hour_of_day(hours_used, y_test_raw[:, 1], y_pred_raw[:, 1])

    metrics = {
        "config": asdict(cfg),
        "rows": {"train_rows": int(len(df_train)), "test_rows": int(len(df_test))},
        "targets": meta["target_names"],
        "mae_trip_count": mae(y_test_raw[:, 0], y_pred_raw[:, 0]),
        "mae_revenue": mae(y_test_raw[:, 1], y_pred_raw[:, 1]),
        "mape_trip_count_pct": mape(y_test_raw[:, 0], y_pred_raw[:, 0]),
        "mape_revenue_pct": mape(y_test_raw[:, 1], y_pred_raw[:, 1]),
        "best_test_loss": float(best_test_loss),
        "train_loss_per_epoch": [float(x) for x in train_loss_per_epoch],
        "test_loss_per_epoch": [float(x) for x in test_loss_per_epoch],
        "epochs_trained": int(len(train_loss_per_epoch)),
        "mae_by_hour_trip_count": mae_hour_trip,
        "mae_by_hour_revenue": mae_hour_revenue,
        "counts_by_hour": counts_hour_trip,
    }

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save({"state_dict": model.state_dict(), "meta": meta}, out_dir / "model.pt")
    with open(out_dir / "preprocess.pkl", "wb") as f:
        pickle.dump({"x_scaler": x_scaler, "y_scaler": y_scaler, "meta": meta}, f)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save a small sample (first 72 hours of test) for dashboard display
    sample_n = min(72, len(df_test))
    sample_df = df_test.iloc[:sample_n][["ts_hour", "trip_count", "revenue"]].copy()
    sample_df["pred_trip_count"] = y_pred_raw[:sample_n, 0]
    sample_df["pred_revenue"] = y_pred_raw[:sample_n, 1]
    sample_df.to_csv(out_dir / "pred_sample.csv", index=False)

    print("\n Hourly training complete")
    print(f"- Saved model: {out_dir / 'model.pt'}")
    print(f"- Saved preprocess: {out_dir / 'preprocess.pkl'}")
    print(f"- Saved metrics: {out_dir / 'metrics.json'}")
    print(f"- Saved sample preds: {out_dir / 'pred_sample.csv'}")


if __name__ == "__main__":
    main()

