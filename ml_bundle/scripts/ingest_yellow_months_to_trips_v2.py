#!/usr/bin/env python3
"""
Ingest selected months of NYC yellow taxi trips Parquet into taxi.trips_v2.

Safe mode:
  - Deletes rows in taxi.trips_v2 for the selected months before inserting
    (to avoid duplicates on re-runs).

Usage:
  python scripts/ingest_yellow_months_to_trips_v2.py --year 2025 --months 1,2,3,4,5,6 -y
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
import re
from typing import Iterable, List

import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/taxi_db",
)


def _parse_months(s: str) -> List[int]:
    months: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        m = int(part)
        if m < 1 or m > 12:
            raise ValueError(f"Invalid month: {m}")
        months.append(m)
    return sorted(set(months))


def _month_start_end(year: int, month: int) -> tuple[datetime, datetime]:
    start = datetime(year, month, 1)
    if month == 12:
        end = datetime(year + 1, 1, 1)
    else:
        end = datetime(year, month + 1, 1)
    return start, end


def _map_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Map Parquet columns -> trips_v2 schema (subset used by your ML/dashboard queries)
    return pd.DataFrame(
        {
            "vendor_id": df["VendorID"],
            "pickup_datetime": df["tpep_pickup_datetime"],
            "dropoff_datetime": df["tpep_dropoff_datetime"],
            "passenger_count": df["passenger_count"],
            "trip_distance": df["trip_distance"],
            "rate_code_id": df.get("RatecodeID"),
            "store_and_fwd_flag": df.get("store_and_fwd_flag"),
            "pu_location_id": df.get("PULocationID"),
            "do_location_id": df.get("DOLocationID"),
            "payment_type": df.get("payment_type"),
            "fare_amount": df["fare_amount"],
            "extra": df.get("extra"),
            "mta_tax": df.get("mta_tax"),
            "tip_amount": df.get("tip_amount"),
            "tolls_amount": df.get("tolls_amount"),
            "improvement_surcharge": df.get("improvement_surcharge"),
            "total_amount": df["total_amount"],
            "congestion_surcharge": df.get("congestion_surcharge"),
            "airport_fee": df.get("Airport_fee"),
            "cbd_congestion_fee": df.get("cbd_congestion_fee"),
        }
    )


def _load_one_parquet(path: Path, engine, chunksize: int) -> None:
    print(f"\n=== Loading {path.name} ===")
    pf = pq.ParquetFile(path)
    total_rows = pf.metadata.num_rows
    print(f"  rows in file: {total_rows:,}")

    # Read in batches to avoid high RAM usage.
    # NOTE: `chunksize` is used as `batch_size` for iter_batches.
    for batch_idx, batch in enumerate(pf.iter_batches(batch_size=int(chunksize))):
        df = batch.to_pandas()
        out = _map_columns(df)
        out["pickup_datetime"] = pd.to_datetime(out["pickup_datetime"])
        out["dropoff_datetime"] = pd.to_datetime(out["dropoff_datetime"])

        # Drop obviously bad rows
        out = out.dropna(
            subset=["pickup_datetime", "dropoff_datetime", "fare_amount", "total_amount"]
        )

        if out.empty:
            continue

        start_row = batch_idx * int(chunksize)
        end_row = start_row + len(out) - 1
        print(f"    - inserting batch rows {start_row:,}–{end_row:,}")

        out.to_sql(
            "trips_v2",
            engine,
            schema="taxi",
            if_exists="append",
            index=False,
            method="multi",
            chunksize=5_000,
        )


def _delete_months(engine, year: int, months: List[int]) -> None:
    print(f"\n=== Deleting trips for year={year} months={months} ===")
    with engine.begin() as conn:
        for m in months:
            start, end = _month_start_end(year, m)
            conn.execute(
                text(
                    """
                    DELETE FROM taxi.trips_v2
                    WHERE pickup_datetime >= :start_dt
                      AND pickup_datetime < :end_dt
                    """
                ),
                {"start_dt": start, "end_dt": end},
            )
            print(f"  deleted month {year}-{m:02d}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest selected months into taxi.trips_v2 (with safe delete).")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--months", type=str, required=True, help="Comma-separated months, e.g. 1,2,3,4,5,6")
    ap.add_argument("--chunksize", type=int, default=100_000)
    ap.add_argument("-y", "--yes", action="store_true", help="Non-interactive confirmation")
    args = ap.parse_args()

    months = _parse_months(args.months)
    if not months:
        raise SystemExit("No valid months provided.")

    parquet_paths: List[Path] = []
    for m in months:
        p = DATA_DIR / f"yellow_tripdata_{args.year}-{m:02d}.parquet"
        if not p.exists():
            raise SystemExit(f"Missing parquet file: {p}")
        parquet_paths.append(p)

    if not args.yes:
        confirm = input(
            f"This will DELETE taxi.trips_v2 rows for {args.year}-months={months} then insert {len(parquet_paths)} parquet files. Continue? (y/N): "
        ).strip().lower()
        if confirm != "y":
            print("Cancelled.")
            return

    engine = create_engine(DB_URL, pool_pre_ping=True, pool_recycle=300)
    _delete_months(engine, args.year, months)
    for p in parquet_paths:
        _load_one_parquet(p, engine, chunksize=args.chunksize)

    print("\n✅ Ingestion complete.")


if __name__ == "__main__":
    main()

