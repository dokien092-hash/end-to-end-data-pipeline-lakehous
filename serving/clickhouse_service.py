"""
ClickHouse Service for real-time analytics queries.
This service provides optimized OLAP queries using ClickHouse.
"""

import os
import pandas as pd
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from clickhouse_driver import Client
import logging

logger = logging.getLogger(__name__)


class ClickHouseService:
    """Service for querying ClickHouse for real-time analytics"""
    
    def __init__(self):
        self.host = os.getenv("CLICKHOUSE_HOST", "clickhouse")
        # Use port 9000 internally (container port), but 9001 externally
        self.port = int(os.getenv("CLICKHOUSE_PORT", "9000"))
        self.user = os.getenv("CLICKHOUSE_USER", "default")
        self.password = os.getenv("CLICKHOUSE_PASSWORD", "clickhouse")
        self.database = os.getenv("CLICKHOUSE_DB", "taxi_db")
        
        try:
            self.client = Client(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database
            )
            # Test connection
            self.client.execute("SELECT 1")
            logger.info("ClickHouse connection established")
        except Exception as e:
            logger.error(f"Failed to connect to ClickHouse: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """Check if ClickHouse is available"""
        return self.client is not None
    
    def get_hourly_trip_counts(
        self,
        days_back: int = None,
        start_date: datetime = None,
        end_date: datetime = None,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get hourly trip counts from ClickHouse.
        Much faster than PostgreSQL for large date ranges.
        """
        if not self.client:
            raise Exception("ClickHouse not available")
        
        # Build date filter
        if start_date and end_date:
            date_filter = f"pickup_datetime >= '{start_date.isoformat()}' AND pickup_datetime <= '{end_date.isoformat()}'"
        elif days_back:
            date_filter = f"pickup_datetime >= now() - INTERVAL {days_back} DAY"
        else:
            date_filter = "pickup_datetime >= now() - INTERVAL 7 DAY"
        
        # Build borough filter
        borough_filter = ""
        if boroughs:
            borough_ids = self._get_zone_ids_by_boroughs(boroughs)
            if borough_ids:
                borough_filter = f"AND pu_location_id IN ({','.join(map(str, borough_ids))})"
        
        # Use pre-aggregated table for speed (hourly per zone).
        # We re-aggregate across zones here to return city/borough totals.
        if start_date and end_date:
            sd = start_date.strftime("%Y-%m-%d %H:%M:%S")
            ed = end_date.strftime("%Y-%m-%d %H:%M:%S")
            hour_filter = (
                f"hour >= toStartOfHour(toDateTime('{sd}')) "
                f"AND hour <= toStartOfHour(toDateTime('{ed}'))"
            )
        elif days_back:
            hour_filter = f"hour >= toStartOfHour(now() - INTERVAL {days_back} DAY)"
        else:
            hour_filter = "hour >= toStartOfHour(now() - INTERVAL 7 DAY)"

        query = f"""
            SELECT
                hour,
                trip_count,
                total_revenue,
                if(trip_count = 0, 0, total_revenue / trip_count) AS avg_fare
            FROM
            (
                SELECT
                    hour,
                    sum(trip_count) AS trip_count,
                    sum(total_revenue) AS total_revenue
                FROM hourly_trip_aggregations
                WHERE {hour_filter}
                  {borough_filter.replace('pu_location_id', 'zone_id')}
                GROUP BY hour
            )
            ORDER BY hour
        """
        
        result = self.client.execute(query)
        
        # Query returns: hour, trip_count, total_revenue, avg_fare
        df = pd.DataFrame(result, columns=["hour", "trip_count", "total_revenue", "avg_fare"])
        df['hour'] = pd.to_datetime(df['hour'])
        
        return df

    def get_ml_hourly_actuals(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        City-level hourly actuals used by ML endpoints (trip_count + revenue).

        This reads from a pre-aggregated table `ml_hourly_actuals` if present.
        """
        if not self.client:
            raise Exception("ClickHouse not available")

        sd = start_date.strftime("%Y-%m-%d %H:%M:%S")
        ed = end_date.strftime("%Y-%m-%d %H:%M:%S")
        query = f"""
            SELECT
              hour,
              trip_count,
              total_revenue
            FROM ml_hourly_actuals
            WHERE hour >= toStartOfHour(toDateTime('{sd}'))
              AND hour <= toStartOfHour(toDateTime('{ed}'))
            ORDER BY hour
        """
        result = self.client.execute(query)
        df = pd.DataFrame(result, columns=["hour", "trip_count", "total_revenue"])
        if not df.empty:
            df["hour"] = pd.to_datetime(df["hour"])
        return df

    def get_ml_weather_hourly(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        City-level hourly weather features used by ML endpoints.

        Reads from `ml_weather_hourly` if present.
        """
        if not self.client:
            raise Exception("ClickHouse not available")

        sd = start_date.strftime("%Y-%m-%d %H:%M:%S")
        ed = end_date.strftime("%Y-%m-%d %H:%M:%S")
        query = f"""
            SELECT
              hour,
              temperature_celsius,
              humidity_percent,
              weather_condition
            FROM ml_weather_hourly
            WHERE hour >= toStartOfHour(toDateTime('{sd}'))
              AND hour <= toStartOfHour(toDateTime('{ed}'))
            ORDER BY hour
        """
        result = self.client.execute(query)
        df = pd.DataFrame(result, columns=["hour", "temperature_celsius", "humidity_percent", "weather_condition"])
        if not df.empty:
            df["hour"] = pd.to_datetime(df["hour"])
        return df

    def get_time_series_agg(
        self,
        metric: str,
        granularity: str,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Aggregated time-series using ClickHouse aggregate tables."""
        if not self.client:
            raise Exception("ClickHouse not available")

        borough_filter = ""
        if boroughs:
            borough_ids = self._get_zone_ids_by_boroughs(boroughs)
            if borough_ids:
                borough_filter = f"AND zone_id IN ({','.join(map(str, borough_ids))})"

        # Determine base table and bucket expression
        if granularity == "month":
            # Use monthly_zone_metrics (pre-aggregated)
            sd = start_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()
            ed = end_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()
            query = f"""
                SELECT
                    hour,
                    trip_count,
                    total_revenue,
                    if(trip_count = 0, 0, sum_fare / trip_count) AS avg_fare
                FROM
                (
                    SELECT
                        month AS hour,
                        sum(trip_count) AS trip_count,
                        sum(total_revenue) AS total_revenue,
                        sum(sum_fare) AS sum_fare
                    FROM monthly_zone_metrics
                    WHERE month >= toDate('{sd}') AND month <= toDate('{ed}')
                      {borough_filter}
                    GROUP BY month
                )
                ORDER BY hour
            """
        elif granularity in ("day", "week"):
            # Use daily_zone_metrics (backfilled from Postgres for fast historical daily/weekly)
            sd = start_date.date().isoformat()
            ed = end_date.date().isoformat()
            bucket_expr = "day" if granularity == "day" else "toStartOfWeek(day, 1)"
            query = f"""
                SELECT
                    hour,
                    trip_count,
                    total_revenue,
                    if(trip_count = 0, 0, sum_fare / trip_count) AS avg_fare
                FROM
                (
                    SELECT
                        {bucket_expr} AS hour,
                        sum(trip_count) AS trip_count,
                        sum(total_revenue) AS total_revenue,
                        sum(sum_fare) AS sum_fare
                    FROM daily_zone_metrics
                    WHERE day >= toDate('{sd}') AND day <= toDate('{ed}')
                      {borough_filter}
                    GROUP BY hour
                )
                ORDER BY hour
            """
        else:
            # Use hourly_trip_aggregations and roll up
            sd = start_date.strftime("%Y-%m-%d %H:%M:%S")
            ed = end_date.strftime("%Y-%m-%d %H:%M:%S")
            if granularity == "hour":
                bucket_expr = "hour"
            elif granularity == "day":
                bucket_expr = "toDate(hour)"
            elif granularity == "week":
                bucket_expr = "toStartOfWeek(toDate(hour), 1)"
            else:
                raise ValueError("Invalid granularity")

            query = f"""
                SELECT
                    hour,
                    trip_count,
                    total_revenue,
                    if(trip_count = 0, 0, total_revenue / trip_count) AS avg_fare
                FROM
                (
                    SELECT
                        {bucket_expr} AS hour,
                        sum(trip_count) AS trip_count,
                        sum(total_revenue) AS total_revenue
                    FROM hourly_trip_aggregations
                    WHERE hour >= toStartOfHour(toDateTime('{sd}'))
                      AND hour <= toStartOfHour(toDateTime('{ed}'))
                      {borough_filter}
                    GROUP BY hour
                )
                ORDER BY hour
            """

        result = self.client.execute(query)
        df = pd.DataFrame(result, columns=["hour", "trip_count", "total_revenue", "avg_fare"])
        df["hour"] = pd.to_datetime(df["hour"])
        return df
    
    def get_zone_metrics(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get zone performance metrics from ClickHouse.

        Prefer monthly aggregate table for speed and long historical ranges.
        """
        if not self.client:
            raise Exception("ClickHouse not available")

        borough_filter = ""
        if boroughs:
            borough_ids = self._get_zone_ids_by_boroughs(boroughs)
            if borough_ids:
                borough_filter = f"AND m.zone_id IN ({','.join(map(str, borough_ids))})"

        start_month = start_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()
        end_month = end_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()

        query = f"""
            SELECT 
                m.zone_id as zone_id,
                ifNull(z.Zone, 'Unknown Zone') as zone_name,
                ifNull(z.Borough, 'Unknown') as borough,
                sum(m.trip_count) as total_trips,
                sum(m.total_revenue) as total_revenue,
                if(sum(m.trip_count)=0, 0, sum(m.sum_fare) / sum(m.trip_count)) as avg_fare,
                if(sum(m.trip_count)=0, 0, sum(m.sum_distance) / sum(m.trip_count)) as avg_distance,
                0.0 as avg_passengers
            FROM monthly_zone_metrics m
            LEFT JOIN taxi_zones z ON z.LocationID = m.zone_id
            WHERE m.month >= toDate('{start_month}')
              AND m.month <= toDate('{end_month}')
              {borough_filter}
            GROUP BY m.zone_id, z.Zone, z.Borough
            ORDER BY total_revenue DESC
        """
        
        result = self.client.execute(query)
        
        return pd.DataFrame(result, columns=[
            'zone_id', 'zone_name', 'borough', 'total_trips',
            'total_revenue', 'avg_fare', 'avg_distance', 'avg_passengers'
        ])
    
    def get_real_time_activity(self, minutes_back: int = 60) -> pd.DataFrame:
        """
        Get real-time activity from ClickHouse.
        Uses the realtime_activity table for fast queries.
        """
        if not self.client:
            raise Exception("ClickHouse not available")
        
        # `realtime_activity` stores snapshots/events. Aggregate inside the requested window.
        query = f"""
            SELECT
                zone_id,
                anyHeavy(zone_name) AS zone_name,
                anyHeavy(borough) AS borough,
                sum(trip_count) AS trip_count,
                sum(total_revenue) AS total_revenue,
                if(sum(trip_count) = 0, 0, sum(total_revenue) / sum(trip_count)) AS avg_fare
            FROM realtime_activity
            WHERE last_update >= now() - INTERVAL {minutes_back} MINUTE
            GROUP BY zone_id
            ORDER BY trip_count DESC
            LIMIT 100
        """
        
        result = self.client.execute(query)
        
        return pd.DataFrame(result, columns=[
            'zone_id', 'zone_name', 'borough', 'trip_count',
            'total_revenue', 'avg_fare'
        ])
    
    def get_weather_impact(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Get weather impact analysis from ClickHouse"""
        if not self.client:
            raise Exception("ClickHouse not available")

        # If ClickHouse has no weather rows in range, DO NOT return 0/blank weather —
        # let the API fallback to PostgreSQL so the dashboard doesn't show misleading weather.
        try:
            sd0 = start_date.strftime("%Y-%m-%d %H:%M:%S")
            ed0 = end_date.strftime("%Y-%m-%d %H:%M:%S")
            n_weather = self.client.execute(
                f"""
                SELECT count()
                FROM weather
                WHERE toDate(date) >= toDate(toDateTime('{sd0}'))
                  AND toDate(date) <= toDate(toDateTime('{ed0}'))
                """
            )[0][0]
            if int(n_weather) == 0:
                return pd.DataFrame()
        except Exception:
            # If weather table query fails, fallback upstream.
            return pd.DataFrame()

        borough_filter = ""
        if boroughs:
            borough_ids = self._get_zone_ids_by_boroughs(boroughs)
            if borough_ids:
                borough_filter = f"AND t.pu_location_id IN ({','.join(map(str, borough_ids))})"

        # IMPORTANT:
        # - This project primarily backfills historical aggregates into ClickHouse tables
        #   like `hourly_trip_aggregations` (not necessarily raw `trips`).
        # - Weather table may have multiple rows per day.
        # So we aggregate BOTH sides to daily grain, then join daily-to-daily.
        sd = start_date.strftime("%Y-%m-%d %H:%M:%S")
        ed = end_date.strftime("%Y-%m-%d %H:%M:%S")

        query = f"""
            WITH
            trips_d AS (
                SELECT
                    toDate(hour) AS date,
                    sum(trip_count) AS total_trips,
                    sum(total_revenue) AS total_revenue
                FROM hourly_trip_aggregations t
                WHERE hour >= toStartOfHour(toDateTime('{sd}'))
                  AND hour <= toStartOfHour(toDateTime('{ed}'))
                  {borough_filter.replace('t.pu_location_id', 't.zone_id')}
                GROUP BY date
            ),
            weather_d AS (
                SELECT
                    toDate(date) AS date,
                    -- Use Nullable outputs so LEFT JOIN missing weather doesn't become 0/""
                    -- (ClickHouse fills defaults for non-nullable columns on missing join rows).
                    toNullable(avg(temperature_celsius)) AS temperature_celsius,
                    toNullable(avg(humidity_percent)) AS humidity_percent,
                    toNullable(anyHeavy(weather_condition)) AS weather_condition
                FROM weather
                WHERE toDate(date) >= toDate(toDateTime('{sd}'))
                  AND toDate(date) <= toDate(toDateTime('{ed}'))
                GROUP BY date
            )
            SELECT
                t.date AS date,
                w.weather_condition AS weather_condition,
                w.temperature_celsius AS temperature_celsius,
                w.humidity_percent AS humidity_percent,
                t.total_trips AS total_trips,
                if(t.total_trips = 0, 0, t.total_revenue / t.total_trips) AS avg_fare_amount
            FROM trips_d t
            LEFT JOIN weather_d w ON w.date = t.date
            ORDER BY date
        """
        
        result = self.client.execute(query)
        
        return pd.DataFrame(result, columns=[
            'date', 'weather_condition', 'temperature_celsius',
            'humidity_percent', 'total_trips', 'avg_fare_amount'
        ])

    def get_zone_flows(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Pickup/Dropoff trip counts by zone from ClickHouse (monthly aggregates)."""
        if not self.client:
            raise Exception("ClickHouse not available")

        pu_filter = ""
        do_filter = ""
        if boroughs:
            borough_ids = self._get_zone_ids_by_boroughs(boroughs)
            if borough_ids:
                ids = ",".join(map(str, borough_ids))
                pu_filter = f"AND pu_location_id IN ({ids})"
                do_filter = f"AND do_location_id IN ({ids})"

        start_month = start_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()
        end_month = end_date.replace(day=1, hour=0, minute=0, second=0, microsecond=0).date().isoformat()

        query = f"""
            WITH pickups AS (
                SELECT
                    zone_id,
                    sum(pickup_trips) AS pickup_trips
                FROM monthly_pickups
                WHERE month >= toDate('{start_month}')
                  AND month <= toDate('{end_month}')
                  {pu_filter.replace('pu_location_id', 'zone_id')}
                GROUP BY zone_id
            ),
            dropoffs AS (
                SELECT
                    zone_id,
                    sum(dropoff_trips) AS dropoff_trips
                FROM monthly_dropoffs
                WHERE month >= toDate('{start_month}')
                  AND month <= toDate('{end_month}')
                  {do_filter.replace('do_location_id', 'zone_id')}
                GROUP BY zone_id
            )
            SELECT
                coalesce(p.zone_id, d.zone_id) AS zone_id,
                ifNull(z.Zone, 'Unknown Zone') AS zone_name,
                ifNull(z.Borough, 'Unknown') AS borough,
                ifNull(p.pickup_trips, 0) AS pickup_trips,
                ifNull(d.dropoff_trips, 0) AS dropoff_trips
            FROM pickups p
            FULL OUTER JOIN dropoffs d ON d.zone_id = p.zone_id
            LEFT JOIN taxi_zones z ON z.LocationID = coalesce(p.zone_id, d.zone_id)
            ORDER BY pickup_trips DESC
        """

        result = self.client.execute(query)
        return pd.DataFrame(result, columns=["zone_id", "zone_name", "borough", "pickup_trips", "dropoff_trips"])
    
    def _get_zone_ids_by_boroughs(self, boroughs: List[str]) -> List[int]:
        """Get zone IDs for given boroughs"""
        if not self.client:
            return []
        
        borough_list = "','".join(boroughs)
        query = f"""
            SELECT DISTINCT LocationID
            FROM taxi_zones
            WHERE Borough IN ('{borough_list}')
        """
        
        result = self.client.execute(query)
        return [row[0] for row in result]


# Singleton instance
_clickhouse_service = None


def get_clickhouse_service() -> Optional[ClickHouseService]:
    """Get ClickHouse service singleton"""
    global _clickhouse_service
    if _clickhouse_service is None:
        _clickhouse_service = ClickHouseService()
    return _clickhouse_service if _clickhouse_service.is_available() else None
