import asyncio
import os
import pandas as pd
import json
import glob
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection
from sqlalchemy.orm import sessionmaker
import logging
import requests

logger = logging.getLogger(__name__)

class DatabaseService:
    def __init__(self, database_url: str):
        self.engine = create_engine(database_url, pool_pre_ping=True, pool_recycle=300)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def execute_query(self, query: str, params: Dict[str, Any] = None) -> pd.DataFrame:
        """Execute a SQL query and return results as pandas DataFrame"""
        try:
            with self.engine.connect() as connection:
                # Use text() wrapper to ensure proper SQL handling
                sql_text = text(query)
                if params:
                    result = pd.read_sql(sql_text, connection, params=params)
                else:
                    result = pd.read_sql(sql_text, connection)
                return result
        except Exception as e:
            logger.error(f"Database query failed: {e}")
            raise
    
    def get_recent_trips(self, limit: int = 100, hours_back: int = 24, simulated: bool = False) -> pd.DataFrame:
        """Get recent trips from the database.

        - simulated=False: taxi.trips_v2 (real ingested historical)
        - simulated=True:  taxi.trips_simulated (realtime generator table for Dashboard)
        
        Chỉ lấy trips có pickup_datetime <= NOW() để loại bỏ dữ liệu giả lập batch
        (simulate_trips_gap) có pickup 'trong tương lai' – nhờ đó chuyến realtime
        (pickup ~ bây giờ) hiển thị đúng phía trên.
        """
        if simulated:
            query = """
            SELECT
                id as trip_id,
                vendor_id,
                pickup_datetime,
                dropoff_datetime,
                passenger_count,
                trip_distance,
                pu_location_id as pickup_location_id,
                do_location_id as dropoff_location_id,
                fare_amount,
                0::numeric as tip_amount,
                total_amount,
                payment_type
            FROM taxi.trips_simulated
            WHERE pickup_datetime >= NOW() - INTERVAL '{hours} hours'
              AND pickup_datetime <= NOW()
            ORDER BY pickup_datetime DESC
            LIMIT {limit}
            """.format(hours=hours_back, limit=limit)
            return self.execute_query(query)

        query = """
            SELECT 
                id as trip_id,
                vendor_id,
                pickup_datetime,
                dropoff_datetime,
                passenger_count,
                trip_distance,
                pu_location_id as pickup_location_id,
                do_location_id as dropoff_location_id,
                fare_amount,
                tip_amount,
                total_amount,
                payment_type
            FROM taxi.trips_v2 
            WHERE pickup_datetime >= NOW() - INTERVAL '{hours} hours'
              AND pickup_datetime <= NOW()
            ORDER BY pickup_datetime DESC 
            LIMIT {limit}
        """.format(hours=hours_back, limit=limit)
        
        return self.execute_query(query)
    
    def get_zone_metrics(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get aggregated metrics by zone (pickup TLC location).

        Uses taxi.trips_v2 joined with taxi.taxi_zones to obtain official
        borough + zone names from the TLC lookup table.
        """
        boroughs_param = None
        if boroughs:
            boroughs_param = [b for b in boroughs if b != "All City"]
            if not boroughs_param:
                boroughs_param = None

        # Use SQLAlchemy-style named parameters (:start_date, :end_date)
        borough_filter = ""
        params: Dict[str, Any] = {
            "start_date": start_date,
            "end_date": end_date,
        }
        if boroughs_param:
            borough_placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
            borough_filter = f"AND COALESCE(z.Borough, 'Unknown') IN ({borough_placeholders})"
            for i, b in enumerate(boroughs_param):
                params[f"borough_{i}"] = b

        query = """
            WITH zone_stats AS (
                SELECT 
                    t.pu_location_id AS zone_id,
                    COUNT(*) AS total_trips,
                    AVG(t.fare_amount) AS avg_fare,
                    SUM(t.total_amount) AS total_revenue,
                    AVG(t.trip_distance) AS avg_distance,
                    COUNT(
                        CASE 
                            WHEN EXTRACT(hour FROM t.pickup_datetime) BETWEEN 17 AND 19 
                            THEN 1 
                        END
                    ) AS peak_trips
                FROM taxi.trips_v2 t
                WHERE t.pickup_datetime >= :start_date 
                    AND t.pickup_datetime <= :end_date
                    AND t.fare_amount > 0
                    AND t.pu_location_id IS NOT NULL
                GROUP BY t.pu_location_id
            )
            SELECT 
                zs.zone_id,
                COALESCE(z.Borough, 'Unknown') AS borough,
                COALESCE(z.Zone, 'Unknown Zone') AS zone_name,
                zs.total_trips,
                ROUND(zs.avg_fare::numeric, 2) AS avg_fare,
                ROUND(zs.total_revenue::numeric, 2) AS total_revenue,
                ROUND(zs.avg_distance::numeric, 2) AS avg_distance,
                ROUND(
                    (zs.peak_trips::float / NULLIF(zs.total_trips, 0) * 100)::numeric,
                    2
                ) AS peak_hour_factor
            FROM zone_stats zs
            LEFT JOIN taxi.taxi_zones z
                ON z.LocationID = zs.zone_id
            WHERE 1=1
                {borough_filter}
            ORDER BY total_revenue DESC
        """
        
        return self.execute_query(query.format(borough_filter=borough_filter), params)
    
    def get_hourly_trip_counts(
        self,
        days_back: int = None,
        start_date: datetime = None,
        end_date: datetime = None,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Get hourly trip counts for time series analysis (backed by taxi.trips_v2).

        For explicit date ranges, we generate a full hourly series between start/end
        and LEFT JOIN the aggregated trips so that hours with no trips appear as 0.
        This makes the dashboard time-series smoother, with no gaps.
        """
        boroughs_param = None
        if boroughs:
            # Normalize and drop special 'All City' if passed
            boroughs_param = [b for b in boroughs if b != "All City"]
            if not boroughs_param:
                boroughs_param = None

        if start_date and end_date:
            # Build borough filter conditionally
            borough_filter = ""
            params = {
                'start_date': start_date,
                'end_date': end_date,
            }
            if boroughs_param:
                # Create placeholders for each borough
                borough_placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
                borough_filter = f"AND COALESCE(z.Borough, 'Unknown') IN ({borough_placeholders})"
                for i, borough in enumerate(boroughs_param):
                    params[f'borough_{i}'] = borough
            
            query = f"""
                WITH hours AS (
                    SELECT generate_series(
                        DATE_TRUNC('hour', :start_date),
                        DATE_TRUNC('hour', :end_date),
                        INTERVAL '1 hour'
                    ) AS hour
                ),
                agg AS (
                    SELECT 
                        DATE_TRUNC('hour', pickup_datetime) AS hour,
                        COUNT(*) AS trip_count,
                        AVG(fare_amount) AS avg_fare,
                        SUM(total_amount) AS total_revenue
                    FROM taxi.trips_v2 t
                    LEFT JOIN taxi.taxi_zones z
                        ON z.LocationID = t.pu_location_id
                    WHERE t.pickup_datetime >= :start_date 
                        AND t.pickup_datetime <= :end_date
                        AND t.fare_amount > 0
                        {borough_filter}
                    GROUP BY DATE_TRUNC('hour', t.pickup_datetime)
                )
                SELECT 
                    h.hour,
                    COALESCE(a.trip_count, 0) AS trip_count,
                    COALESCE(a.avg_fare, 0) AS avg_fare,
                    COALESCE(a.total_revenue, 0) AS total_revenue
                FROM hours h
                LEFT JOIN agg a ON h.hour = a.hour
                ORDER BY h.hour
            """
            return self.execute_query(query, params)
        else:
            # Use days_back (default behavior) with direct aggregation over trips_v2
            days = days_back if days_back else 7
            # Build borough filter conditionally
            borough_filter = ""
            params = {}
            if boroughs_param:
                # Create placeholders for each borough
                borough_placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
                borough_filter = f"AND COALESCE(z.Borough, 'Unknown') IN ({borough_placeholders})"
                for i, borough in enumerate(boroughs_param):
                    params[f'borough_{i}'] = borough
            
            query = f"""
                SELECT 
                    DATE_TRUNC('hour', pickup_datetime) as hour,
                    COUNT(*) as trip_count,
                    AVG(fare_amount) as avg_fare,
                    SUM(total_amount) as total_revenue
                FROM taxi.trips_v2 t
                LEFT JOIN taxi.taxi_zones z
                    ON z.LocationID = t.pu_location_id
                WHERE t.pickup_datetime >= NOW() - INTERVAL '{days} days'
                    AND t.fare_amount > 0
                    {borough_filter}
                GROUP BY DATE_TRUNC('hour', t.pickup_datetime)
                ORDER BY hour
            """
            return self.execute_query(query, params)

    def get_time_series_agg(
        self,
        metric: str,
        granularity: str,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Aggregated time-series for analytics. Much faster than hourly generate_series for long ranges.

        granularity: hour|day|week|month
        metric: trip_count|revenue|avg_fare
        """
        bucket_expr = {
            "hour": "DATE_TRUNC('hour', t.pickup_datetime)",
            "day": "DATE_TRUNC('day', t.pickup_datetime)",
            "week": "DATE_TRUNC('week', t.pickup_datetime)",
            "month": "DATE_TRUNC('month', t.pickup_datetime)",
        }.get(granularity)
        if not bucket_expr:
            raise ValueError("Invalid granularity")

        boroughs_param = None
        if boroughs:
            boroughs_param = [b for b in boroughs if b != "All City"]
            if not boroughs_param:
                boroughs_param = None

        borough_filter = ""
        params: Dict[str, Any] = {"start_date": start_date, "end_date": end_date}
        if boroughs_param:
            borough_placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
            borough_filter = f"AND COALESCE(z.Borough, 'Unknown') IN ({borough_placeholders})"
            for i, b in enumerate(boroughs_param):
                params[f"borough_{i}"] = b

        query = f"""
            SELECT
                {bucket_expr} AS bucket,
                COUNT(*)::bigint AS trip_count,
                SUM(t.total_amount)::double precision AS total_revenue,
                AVG(t.fare_amount)::double precision AS avg_fare
            FROM taxi.trips_v2 t
            LEFT JOIN taxi.taxi_zones z
                ON z.LocationID = t.pu_location_id
            WHERE t.pickup_datetime >= :start_date
              AND t.pickup_datetime <= :end_date
              AND t.fare_amount > 0
              {borough_filter}
            GROUP BY 1
            ORDER BY 1
        """
        df = self.execute_query(query, params)
        # Normalize output columns to match API code
        df = df.rename(columns={"bucket": "hour"})
        return df
    
    def _load_real_weather_data(self, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
        """Load real weather data.

        Priority:
        1) PostgreSQL table `taxi.weather_historical` (fast + consistent, if present)
        2) JSON files under data/weather/ (legacy / optional)
        3) None -> caller will fall back to synthetic weather
        """
        try:
            # 1) Prefer PostgreSQL weather_historical table if it exists and has rows
            try:
                q = """
                    SELECT
                        DATE("timestamp") AS date,
                        AVG(temperature_celsius)::float AS temperature_celsius,
                        AVG(humidity_percent)::float AS humidity_percent,
                        COALESCE(NULLIF(MIN(weather_condition), ''), 'unknown') AS weather_condition
                    FROM taxi.weather_historical
                    WHERE "timestamp" >= :start_date
                      AND "timestamp" <= :end_date
                    GROUP BY DATE("timestamp")
                    ORDER BY DATE("timestamp")
                """
                dfw = self.execute_query(q, {"start_date": start_date, "end_date": end_date})
                if not dfw.empty:
                    dfw["date"] = pd.to_datetime(dfw["date"], errors="coerce")
                    dfw = dfw.dropna(subset=["date"]).copy()
                    if not dfw.empty:
                        dfw["data_source"] = "postgres_weather_historical"
                        return dfw
            except Exception as e:
                # Table may not exist in some setups; fall back to JSON loader.
                logger.info(f"weather_historical not available, fallback to JSON: {e}")

            # Try multiple possible paths (local dev vs docker)
            weather_dirs = [
                "./data/raw/weather",
                "/app/data/raw/weather",
                "/opt/airflow/data/raw/weather",
                "./data/weather",
                "/app/data/weather",
                "/opt/airflow/data/weather",
                "/opt/data/weather",
            ]
            
            weather_files = []
            for weather_dir in weather_dirs:
                if os.path.exists(weather_dir):
                    # Match both regular weather files and backfill files
                    pattern1 = os.path.join(weather_dir, "weather_data_*.json")
                    pattern2 = os.path.join(weather_dir, "weather_backfill_*.json")
                    weather_files.extend(glob.glob(pattern1))
                    weather_files.extend(glob.glob(pattern2))
                    if weather_files:
                        break
            
            if not weather_files:
                logger.warning("No weather JSON files found, will use synthetic data")
                return None
            
            # Load all weather records
            all_weather = []
            for file_path in weather_files:
                try:
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            all_weather.extend(data)
                        else:
                            all_weather.append(data)
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
                    continue
            
            if not all_weather:
                return None
            
            # Convert to DataFrame
            df_weather = pd.DataFrame(all_weather)
            # Parse timestamp with flexible format (handles microseconds, timezone, etc.)
            df_weather['timestamp'] = pd.to_datetime(df_weather['timestamp'], errors='coerce', utc=True)
            # Drop rows with invalid timestamps
            df_weather = df_weather.dropna(subset=['timestamp'])
            df_weather['date'] = df_weather['timestamp'].dt.date
            
            # Filter by date range
            start_date_only = start_date.date() if isinstance(start_date, datetime) else start_date
            end_date_only = end_date.date() if isinstance(end_date, datetime) else end_date
            df_weather = df_weather[
                (df_weather['date'] >= start_date_only) & 
                (df_weather['date'] <= end_date_only)
            ]
            
            if df_weather.empty:
                logger.info(f"No weather data in range {start_date_only} to {end_date_only}")
                return None
            
            # Aggregate by date (take average for daily stats)
            daily_weather = df_weather.groupby('date').agg({
                'temperature_celsius': 'mean',
                'humidity_percent': 'mean',
                'weather_condition': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown',  # Most common condition
                'data_source': lambda x: 'history_api' if any('history' in str(s).lower() for s in x) else 'forecast_api'  # Track data source
            }).reset_index()
            daily_weather['date'] = pd.to_datetime(daily_weather['date'])
            
            # Log data source info
            real_data_count = len(daily_weather[daily_weather['data_source'].str.contains('history', case=False, na=False)])
            logger.info(f"Loaded {len(daily_weather)} days of weather data ({real_data_count} days from History API, {len(daily_weather)-real_data_count} from Forecast API)")
            return daily_weather
            
        except Exception as e:
            logger.warning(f"Error loading real weather data: {e}, falling back to synthetic")
            return None
    
    def get_weather_impact(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Get weather impact on trip patterns.
        
        Tries to use real weather data from JSON files first.
        Falls back to synthetic data if real data is unavailable.
        """
        # Try to load real weather data
        real_weather = self._load_real_weather_data(start_date, end_date)
        
        # Get trip statistics
        boroughs_param = None
        if boroughs:
            boroughs_param = [b for b in boroughs if b != "All City"]
            if not boroughs_param:
                boroughs_param = None

        borough_filter = ""
        params: Dict[str, Any] = {"start_date": start_date, "end_date": end_date}
        if boroughs_param:
            borough_placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
            borough_filter = f"AND COALESCE(z.Borough, 'Unknown') IN ({borough_placeholders})"
            for i, b in enumerate(boroughs_param):
                params[f"borough_{i}"] = b

        query_trips = f"""
        SELECT 
            DATE(pickup_datetime) as trip_date,
            COUNT(*) as total_trips,
            AVG(fare_amount) as avg_fare
        FROM taxi.trips_v2
        LEFT JOIN taxi.taxi_zones z
            ON z.LocationID = pu_location_id
        WHERE pickup_datetime >= :start_date 
            AND pickup_datetime <= :end_date
            AND fare_amount > 0
            {borough_filter}
        GROUP BY DATE(pickup_datetime)
        ORDER BY trip_date DESC
        """
        trip_stats = self.execute_query(query_trips, params)
        
        if trip_stats.empty:
            return pd.DataFrame()
        
        trip_stats['trip_date'] = pd.to_datetime(trip_stats['trip_date'])
        
        # If we have real weather data, join it with trip stats
        if real_weather is not None and not real_weather.empty:
            # Join on date
            result = trip_stats.merge(
                real_weather,
                left_on='trip_date',
                right_on='date',
                how='left'
            )
            
            # Fill missing weather with synthetic (for dates without weather data)
            missing_mask = result['weather_condition'].isna()
            if missing_mask.any():
                logger.info(f"Filling {missing_mask.sum()} missing weather days with synthetic data")
                # Generate synthetic for missing dates
                for idx in result[missing_mask].index:
                    date_hash = int(result.loc[idx, 'trip_date'].timestamp()) % 7
                    result.loc[idx, 'weather_condition'] = (
                        'Rainy' if date_hash < 2 else
                        'Snowy' if date_hash < 3 else
                        'Cloudy' if date_hash < 6 else 'Clear'
                    )
                    result.loc[idx, 'temperature_celsius'] = 20 + (date_hash % 15)
                    result.loc[idx, 'humidity_percent'] = 40 + (date_hash % 40)
            
            # Calculate weather impact score
            def calc_impact_score(row):
                condition = str(row['weather_condition']).lower()
                trips = row['total_trips']
                if 'rain' in condition or 'snow' in condition:
                    return min(trips * 1.3, 100)
                elif 'cloud' in condition:
                    return min(trips * 1.1, 100)
                else:
                    return trips
            
            result['weather_impact_score'] = result.apply(calc_impact_score, axis=1)
            result['avg_fare_amount'] = result['avg_fare']
            
            # Select and rename columns
            result = result[[
                'trip_date', 'weather_condition', 'temperature_celsius', 
                'humidity_percent', 'total_trips', 'avg_fare_amount', 'weather_impact_score'
            ]].rename(columns={'trip_date': 'date'})
            
            return result
        
        # Fallback: synthetic weather data (original behavior)
        logger.info("Using synthetic weather data (no real weather files found)")
        query = f"""
        WITH daily_stats AS (
            SELECT 
                DATE(pickup_datetime) as trip_date,
                COUNT(*) as total_trips,
                AVG(fare_amount) as avg_fare,
                EXTRACT(dow FROM DATE(pickup_datetime)) as day_of_week,
                MOD(EXTRACT(epoch FROM DATE(pickup_datetime))::bigint, 7) as date_hash
            FROM taxi.trips_v2
            LEFT JOIN taxi.taxi_zones z
                ON z.LocationID = pu_location_id
            WHERE pickup_datetime >= :start_date 
                AND pickup_datetime <= :end_date
                AND fare_amount > 0
                {borough_filter}
            GROUP BY DATE(pickup_datetime)
        )
        SELECT 
            trip_date as date,
            CASE 
                WHEN MOD(date_hash::bigint, 10) < 2 THEN 'Rainy'
                WHEN MOD(date_hash::bigint, 10) < 3 THEN 'Snowy'
                WHEN MOD(date_hash::bigint, 10) < 6 THEN 'Cloudy'
                ELSE 'Clear'
            END as weather_condition,
            (20 + MOD(date_hash::bigint, 15))::float as temperature_celsius,
            (40 + MOD(date_hash::bigint, 40))::float as humidity_percent,
            total_trips,
            ROUND(avg_fare::numeric, 2) as avg_fare_amount,
            CASE 
                WHEN MOD(date_hash::bigint, 10) < 2 THEN LEAST(total_trips * 1.3, 100)
                WHEN MOD(date_hash::bigint, 10) < 3 THEN LEAST(total_trips * 1.5, 100)
                WHEN MOD(date_hash::bigint, 10) < 6 THEN LEAST(total_trips * 1.1, 100)
                ELSE total_trips
            END as weather_impact_score
        FROM daily_stats
        ORDER BY trip_date DESC
        """
        
        return self.execute_query(query, params)

    def get_zone_flows(
        self,
        start_date: datetime,
        end_date: datetime,
        boroughs: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Pickup/Dropoff trip counts by zone for the requested range.

        If boroughs are provided, pickup counts are filtered by pickup borough
        and dropoff counts are filtered by dropoff borough (each side independently).
        """
        boroughs_param = None
        if boroughs:
            boroughs_param = [b for b in boroughs if b != "All City"]
            if not boroughs_param:
                boroughs_param = None

        pu_filter = ""
        do_filter = ""
        params: Dict[str, Any] = {"start_date": start_date, "end_date": end_date}
        if boroughs_param:
            placeholders = ", ".join([f":borough_{i}" for i in range(len(boroughs_param))])
            pu_filter = f"AND COALESCE(zpu.Borough, 'Unknown') IN ({placeholders})"
            do_filter = f"AND COALESCE(zdo.Borough, 'Unknown') IN ({placeholders})"
            for i, b in enumerate(boroughs_param):
                params[f"borough_{i}"] = b

        query = f"""
            WITH pickups AS (
                SELECT
                    t.pu_location_id AS zone_id,
                    COUNT(*)::bigint AS pickup_trips
                FROM taxi.trips_v2 t
                LEFT JOIN taxi.taxi_zones zpu
                    ON zpu.LocationID = t.pu_location_id
                WHERE t.pickup_datetime >= :start_date
                  AND t.pickup_datetime <= :end_date
                  AND t.fare_amount > 0
                  AND t.pu_location_id IS NOT NULL
                  {pu_filter}
                GROUP BY t.pu_location_id
            ),
            dropoffs AS (
                SELECT
                    t.do_location_id AS zone_id,
                    COUNT(*)::bigint AS dropoff_trips
                FROM taxi.trips_v2 t
                LEFT JOIN taxi.taxi_zones zdo
                    ON zdo.LocationID = t.do_location_id
                WHERE t.pickup_datetime >= :start_date
                  AND t.pickup_datetime <= :end_date
                  AND t.fare_amount > 0
                  AND t.do_location_id IS NOT NULL
                  {do_filter}
                GROUP BY t.do_location_id
            )
            SELECT
                COALESCE(p.zone_id, d.zone_id) AS zone_id,
                COALESCE(z.Zone, 'Unknown Zone') AS zone_name,
                COALESCE(z.Borough, 'Unknown') AS borough,
                COALESCE(p.pickup_trips, 0) AS pickup_trips,
                COALESCE(d.dropoff_trips, 0) AS dropoff_trips
            FROM pickups p
            FULL OUTER JOIN dropoffs d
                ON d.zone_id = p.zone_id
            LEFT JOIN taxi.taxi_zones z
                ON z.LocationID = COALESCE(p.zone_id, d.zone_id)
            ORDER BY pickup_trips DESC;
        """

        return self.execute_query(query, params)
    
    def get_demand_prediction(self, hours_ahead: int = 24) -> pd.DataFrame:
        """Generate demand predictions based on real zone data and historical patterns"""
        query = """
        WITH top_zones AS (
            -- Get top zones by recent activity
            SELECT 
                pu_location_id as zone_id,
                COUNT(*) as trip_count_30d
            FROM taxi.trips_v2
            WHERE pickup_datetime >= NOW() - INTERVAL '30 days'
              AND fare_amount > 0
              AND pu_location_id IS NOT NULL
            GROUP BY pu_location_id
            ORDER BY trip_count_30d DESC
            LIMIT 20
        ),
        zone_baselines AS (
            -- Calculate baseline patterns for each zone
            SELECT
                tz.zone_id,
                COALESCE(z.Zone, 'Unknown Zone') as zone_name,
                COUNT(*) as historical_count_30d,
                -- Approximate hourly baseline over the last 30 days
                GREATEST(COUNT(*)::float / (30.0 * 24.0), 1.0) AS baseline_per_hour
            FROM top_zones tz
            JOIN taxi.trips_v2 t ON t.pu_location_id = tz.zone_id
            LEFT JOIN taxi.taxi_zones z ON z.LocationID = tz.zone_id
            WHERE t.pickup_datetime >= NOW() - INTERVAL '30 days'
              AND t.fare_amount > 0
            GROUP BY tz.zone_id, z.Zone
        ),
        hour_series AS (
            -- Generate series of hours for predictions
            SELECT generate_series(1, {hours_ahead}) as hour_offset
        ),
        predictions AS (
            SELECT
                zb.zone_id as location_id,
                zb.zone_name,
                NOW() + (hs.hour_offset || ' hours')::interval as prediction_hour,
                -- Forecast based on baseline with day-of-week and hour patterns
                (zb.baseline_per_hour * 
                 CASE EXTRACT(dow FROM NOW() + (hs.hour_offset || ' hours')::interval)
                     WHEN 0 THEN 0.8  -- Sunday
                     WHEN 6 THEN 0.9  -- Saturday
                     ELSE 1.0         -- Weekdays
                 END *
                 CASE EXTRACT(hour FROM NOW() + (hs.hour_offset || ' hours')::interval)
                     WHEN 0 THEN 0.3  -- Midnight
                     WHEN 1 THEN 0.2
                     WHEN 2 THEN 0.15
                     WHEN 3 THEN 0.1
                     WHEN 4 THEN 0.15
                     WHEN 5 THEN 0.3
                     WHEN 6 THEN 0.6
                     WHEN 7 THEN 1.2  -- Morning rush
                     WHEN 8 THEN 1.5
                     WHEN 9 THEN 1.3
                     WHEN 10 THEN 1.1
                     WHEN 11 THEN 1.0
                     WHEN 12 THEN 1.1
                     WHEN 13 THEN 1.0
                     WHEN 14 THEN 1.0
                     WHEN 15 THEN 1.1
                     WHEN 16 THEN 1.2
                     WHEN 17 THEN 1.5  -- Evening rush
                     WHEN 18 THEN 1.4
                     WHEN 19 THEN 1.2
                     WHEN 20 THEN 1.0
                     WHEN 21 THEN 0.9
                     WHEN 22 THEN 0.8
                     WHEN 23 THEN 0.6
                     ELSE 1.0
                 END)::float as predicted_demand,
                -- Confidence based on historical data volume
                LEAST(0.95, GREATEST(0.6, 0.6 + (zb.historical_count_30d / 10000.0) * 0.35))::float as confidence_score,
                1.0::float as weather_impact_factor,
                zb.baseline_per_hour::float as historical_avg
            FROM zone_baselines zb
            CROSS JOIN hour_series hs
        )
        SELECT
            location_id,
            zone_name,
            prediction_hour,
            ROUND(predicted_demand::numeric, 1) as predicted_demand,
            ROUND(confidence_score::numeric, 3) as confidence_score,
            ROUND(weather_impact_factor::numeric, 2) as weather_impact_factor,
            ROUND(historical_avg::numeric, 1) as historical_avg
        FROM predictions
        ORDER BY prediction_hour, location_id
        LIMIT 500
        """
        
        query = query.format(hours_ahead=hours_ahead)
        return self.execute_query(query)
    
    def get_real_time_activity(self, minutes_back: int = 60, simulated: bool = False) -> pd.DataFrame:
        """Get real-time activity by zone using real location data or simulated generator table."""
        table = "taxi.trips_simulated" if simulated else "taxi.trips_v2"
        pu_col = "pu_location_id" if simulated else "pu_location_id"
        do_col = "dropoff_datetime"
        fare_col = "fare_amount"
        total_col = "total_amount"
        pickup_col = "pickup_datetime"

        query = f"""
        WITH recent_activity AS (
            SELECT 
                t.{pu_col} as zone_id,
                COUNT(*) as pickup_count,
                SUM(t.{total_col}) as revenue_last_hour,
                AVG(EXTRACT(epoch FROM (t.{do_col} - t.{pickup_col}))/60) as avg_trip_duration
            FROM {table} t
            WHERE t.{pickup_col} >= NOW() - INTERVAL '{minutes_back} minutes'
                AND t.{do_col} IS NOT NULL
                AND t.{fare_col} > 0
                AND t.{pu_col} IS NOT NULL
            GROUP BY t.{pu_col}
        )
        SELECT 
            ra.zone_id,
            COALESCE(z.Zone, 'Unknown Zone') as zone_name,
            COALESCE(z.Borough, 'Unknown') as borough,
            NOW() as activity_timestamp,
            -- Activity score based on trips and revenue
            LEAST((ra.pickup_count * 10 + ra.revenue_last_hour / 10)::numeric, 100) as activity_score,
            ra.pickup_count,
            ROUND(ra.revenue_last_hour::numeric, 2) as revenue_last_hour,
            ROUND(ra.avg_trip_duration::numeric, 1) as avg_wait_time,
            -- Deterministic pseudo-random coordinates per zone_id, spread within a borough-specific
            -- bounding box. This avoids "striped" patterns from simple modulo offsets.
            (
              (CASE COALESCE(z.Borough, 'Unknown')
                WHEN 'Manhattan' THEN 40.7000
                WHEN 'Brooklyn'  THEN 40.5700
                WHEN 'Queens'    THEN 40.5400
                WHEN 'Bronx'     THEN 40.7800
                WHEN 'Staten Island' THEN 40.4950
                ELSE 40.5200
              END)
              +
              (
                (CASE COALESCE(z.Borough, 'Unknown')
                  WHEN 'Manhattan' THEN 0.1400
                  WHEN 'Brooklyn'  THEN 0.1500
                  WHEN 'Queens'    THEN 0.1700
                  WHEN 'Bronx'     THEN 0.1200
                  WHEN 'Staten Island' THEN 0.0900
                  ELSE 0.3976
                END)
                *
                (ABS(hashtext(ra.zone_id::text)) % 10000) / 10000.0
              )
            ) as lat,
            (
              (CASE COALESCE(z.Borough, 'Unknown')
                WHEN 'Manhattan' THEN -74.0200
                WHEN 'Brooklyn'  THEN -74.0500
                WHEN 'Queens'    THEN -73.9600
                WHEN 'Bronx'     THEN -73.9400
                WHEN 'Staten Island' THEN -74.2200
                ELSE -74.2591
              END)
              +
              (
                (CASE COALESCE(z.Borough, 'Unknown')
                  WHEN 'Manhattan' THEN 0.0700
                  WHEN 'Brooklyn'  THEN 0.1200
                  WHEN 'Queens'    THEN 0.1800
                  WHEN 'Bronx'     THEN 0.0900
                  WHEN 'Staten Island' THEN 0.1400
                  ELSE 0.5587
                END)
                *
                (ABS(hashtext(ra.zone_id::text || ':lon')) % 10000) / 10000.0
              )
            ) as lon
        FROM recent_activity ra
        LEFT JOIN taxi.taxi_zones z ON z.LocationID = ra.zone_id
        WHERE ra.pickup_count > 0
        ORDER BY activity_score DESC
        LIMIT 50
        """
        
        return self.execute_query(query)
    
    def get_dashboard_stats(self, simulated: bool = False) -> Dict[str, Any]:
        """Get key statistics for dashboard.

        simulated=True uses taxi.trips_simulated (separate from real historical trips_v2).
        """
        base_table = "taxi.trips_simulated" if simulated else "taxi.trips_v2"
        # Today's stats
        today_query = f"""
            SELECT 
                COUNT(*) as total_trips,
                COALESCE(SUM(total_amount), 0) as total_revenue,
                COALESCE(AVG(fare_amount), 0) as avg_fare,
                COUNT(DISTINCT pu_location_id) as active_zones
            FROM {base_table}
            WHERE pickup_datetime >= CURRENT_DATE
              AND pickup_datetime < CURRENT_DATE + INTERVAL '1 day'
              AND fare_amount > 0
        """
        
        today_stats = self.execute_query(today_query).iloc[0].to_dict()
        today_trips = int(today_stats["total_trips"])
        today_revenue = float(today_stats["total_revenue"])
        today_avg_fare = float(today_stats["avg_fare"])
        today_zones = int(today_stats["active_zones"])
        
        # Yesterday's stats for deltas
        yesterday_query = f"""
            SELECT 
                COUNT(*) as total_trips,
                COALESCE(SUM(total_amount), 0) as total_revenue,
                COALESCE(AVG(fare_amount), 0) as avg_fare,
                COUNT(DISTINCT pu_location_id) as active_zones
            FROM {base_table}
            WHERE pickup_datetime >= CURRENT_DATE - INTERVAL '1 day'
              AND pickup_datetime < CURRENT_DATE
              AND fare_amount > 0
        """
        yesterday_df = self.execute_query(yesterday_query)
        if not yesterday_df.empty:
            y_stats = yesterday_df.iloc[0].to_dict()
            y_trips = int(y_stats["total_trips"])
            y_revenue = float(y_stats["total_revenue"])
            y_avg_fare = float(y_stats["avg_fare"])
            y_zones = int(y_stats["active_zones"])
        else:
            y_trips = y_revenue = y_avg_fare = y_zones = 0

        def pct_delta(current: float, previous: float) -> Optional[str]:
            if previous and previous != 0:
                delta = (current - previous) / previous * 100.0
                return f"{delta:+.1f}%"
            return None

        trips_delta = pct_delta(today_trips, y_trips)
        revenue_delta = pct_delta(today_revenue, y_revenue)
        fare_delta = pct_delta(today_avg_fare, y_avg_fare)
        # For zones, use absolute difference
        zones_delta = None
        if y_zones:
            diff = today_zones - y_zones
            if diff != 0:
                zones_delta = f"{diff:+d}"
        
        # Peak hour
        peak_query = f"""
            SELECT 
                EXTRACT(hour FROM pickup_datetime) as hour,
                COUNT(*) as trip_count
            FROM {base_table}
            WHERE pickup_datetime >= CURRENT_DATE
              AND pickup_datetime < CURRENT_DATE + INTERVAL '1 day'
            GROUP BY EXTRACT(hour FROM pickup_datetime)
            ORDER BY trip_count DESC
            LIMIT 1
        """
        
        peak_result = self.execute_query(peak_query)
        peak_hour = f"{int(peak_result.iloc[0]['hour'])}:00" if not peak_result.empty else "N/A"
        
        # Top zones
        top_zones_query = f"""
        SELECT 
            COALESCE(z.LocationID, 0) AS zone_id,
            COALESCE(z.Zone, 'Unknown Zone') AS zone_name,
            COALESCE(z.Borough, 'Unknown') AS borough,
            COUNT(*) AS trips,
            SUM(t.total_amount) AS revenue
        FROM {base_table} t
        LEFT JOIN taxi.taxi_zones z
            ON z.LocationID = t.pu_location_id
        WHERE t.pickup_datetime >= CURRENT_DATE
          AND t.pickup_datetime < CURRENT_DATE + INTERVAL '1 day'
          AND t.fare_amount > 0
        GROUP BY COALESCE(z.LocationID, 0), COALESCE(z.Zone, 'Unknown Zone'), COALESCE(z.Borough, 'Unknown')
        ORDER BY revenue DESC
        LIMIT 5
        """
        
        top_zones = self.execute_query(top_zones_query).to_dict('records')

        # Current weather from OpenWeather API (if configured)
        weather_condition = "N/A"
        temperature = None
        humidity = None
        api_key = os.getenv("OPENWEATHER_API_KEY")
        if api_key:
            try:
                lat, lon = 40.7128, -74.0060  # NYC
                url = (
                    "https://api.openweathermap.org/data/2.5/weather"
                    f"?lat={lat}&lon={lon}&appid={api_key}&units=metric"
                )
                resp = requests.get(url, timeout=5)
                resp.raise_for_status()
                payload = resp.json()
                main = payload.get("main", {})
                weather_list = payload.get("weather", [])
                if weather_list:
                    weather_condition = weather_list[0].get("main", "N/A")
                temperature = float(main.get("temp")) if main.get("temp") is not None else None
                humidity = float(main.get("humidity")) if main.get("humidity") is not None else None
            except Exception as e:
                logger.warning(f"Failed to fetch OpenWeather data: {e}")

        return {
            "total_trips_today": today_trips,
            "total_revenue_today": today_revenue,
            "avg_fare_today": today_avg_fare,
            "active_zones": today_zones,
            "peak_hour": peak_hour,
            "weather_condition": weather_condition,
            "top_zones": top_zones,
            "trips_delta": trips_delta,
            "revenue_delta": revenue_delta,
            "fare_delta": fare_delta,
            "zones_delta": zones_delta,
            "temperature": temperature,
            "humidity": humidity,
        }
    
    def predict_revenue_from_weather_forecast(self, forecast_days: int = 5) -> pd.DataFrame:
        """
        Predict revenue based on weather forecast.
        
        Uses historical correlation between weather and revenue to predict future revenue.
        Returns predictions for the next N days based on weather forecast.
        
        First tries to load forecast from saved files, then falls back to API if needed.
        """
        import requests
        import os
        
        forecast_data = []
        today = datetime.now().date()
        
        # Try to load forecast from saved files first
        try:
            weather_dirs = [
                "./data/weather",
                "/app/data/weather",
                "/opt/airflow/data/weather",
                "/opt/data/weather",
            ]
            
            weather_files = []
            for weather_dir in weather_dirs:
                if os.path.exists(weather_dir):
                    pattern = os.path.join(weather_dir, "weather_data_*.json")
                    weather_files.extend(glob.glob(pattern))
                    if weather_files:
                        break
            
            # Load most recent forecast file
            if weather_files:
                # Sort by filename (newest first)
                weather_files.sort(reverse=True)
                for file_path in weather_files[:3]:  # Check last 3 files
                    try:
                        with open(file_path, 'r') as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                for record in data:
                                    ts_str = record.get('timestamp', '')
                                    if ts_str:
                                        ts = pd.to_datetime(ts_str)
                                        record_date = ts.date()
                                        # Only future dates
                                        if record_date > today:
                                            source = record.get('data_source', '')
                                            if 'forecast' in source.lower():
                                                forecast_data.append({
                                                    'date': record_date,
                                                    'temperature_celsius': record.get('temperature_celsius', 0),
                                                    'humidity_percent': record.get('humidity_percent', 0),
                                                    'weather_condition': record.get('weather_condition', 'unknown'),
                                                    'timestamp': ts
                                                })
                    except Exception as e:
                        logger.debug(f"Failed to load forecast from {file_path}: {e}")
                        continue
        except Exception as e:
            logger.debug(f"Failed to load forecast from files: {e}")
        
        # If no forecast data from files, fetch from API
        if not forecast_data:
            api_key = os.getenv("OPENWEATHER_API_KEY")
            if api_key:
                try:
                    lat, lon = 40.7128, -74.0060  # NYC
                    url = (
                        "https://api.openweathermap.org/data/2.5/forecast"
                        f"?lat={lat}&lon={lon}&appid={api_key}&units=metric"
                    )
                    resp = requests.get(url, timeout=10)
                    resp.raise_for_status()
                    payload = resp.json()
                    
                    for item in payload.get("list", []):
                        ts = datetime.fromtimestamp(item["dt"])
                        if ts.date() > today:  # Only future dates
                            main = item.get("main", {})
                            weather_list = item.get("weather", [])
                            condition = weather_list[0]["main"].lower() if weather_list else "unknown"
                            
                            forecast_data.append({
                                'date': ts.date(),
                                'temperature_celsius': round(main.get("temp", 0.0), 2),
                                'humidity_percent': float(main.get("humidity", 0.0)),
                                'weather_condition': condition,
                                'timestamp': ts
                            })
                except Exception as e:
                    logger.warning(f"Failed to fetch weather forecast from API: {e}")
        
        if not forecast_data:
            logger.warning("No forecast data available (neither from files nor API)")
            return pd.DataFrame()
        
        # Get historical correlation: weather vs revenue
        # Calculate average revenue by weather condition and day of week
        historical_query = """
        WITH daily_revenue AS (
            SELECT 
                DATE(pickup_datetime) as trip_date,
                EXTRACT(dow FROM DATE(pickup_datetime)) as day_of_week,
                SUM(total_amount) as daily_revenue,
                COUNT(*) as daily_trips
            FROM taxi.trips_v2
            WHERE pickup_datetime >= '2025-06-01'
                AND pickup_datetime < '2025-12-01'
                AND fare_amount > 0
            GROUP BY DATE(pickup_datetime), EXTRACT(dow FROM DATE(pickup_datetime))
        )
        SELECT 
            day_of_week,
            AVG(daily_revenue) as avg_revenue,
            AVG(daily_trips) as avg_trips,
            STDDEV(daily_revenue) as std_revenue
        FROM daily_revenue
        GROUP BY day_of_week
        ORDER BY day_of_week
        """
        
        historical_stats = self.execute_query(historical_query)
        
        if historical_stats.empty:
            return pd.DataFrame()
        
        # Create baseline predictions
        predictions = []
        for forecast in forecast_data[:forecast_days * 8]:  # Limit to forecast_days (8 forecasts per day)
            date_obj = forecast['date']
            day_of_week = date_obj.weekday()
            
            # Get historical average for this day of week
            hist_row = historical_stats[historical_stats['day_of_week'] == day_of_week]
            if hist_row.empty:
                continue
            
            base_revenue = float(hist_row.iloc[0]['avg_revenue'])
            base_trips = float(hist_row.iloc[0]['avg_trips'])
            std_revenue = float(hist_row.iloc[0]['std_revenue']) if hist_row.iloc[0]['std_revenue'] else base_revenue * 0.2
            
            # Weather impact factors (based on historical patterns)
            condition = forecast['weather_condition']
            temp = forecast['temperature_celsius']
            humidity = forecast['humidity_percent']
            
            # Simple weather impact model
            weather_factor = 1.0
            if 'rain' in condition or 'drizzle' in condition:
                weather_factor = 1.15  # Rain increases demand
            elif 'snow' in condition:
                weather_factor = 1.25  # Snow increases demand more
            elif 'clear' in condition or 'sun' in condition:
                weather_factor = 0.95  # Clear weather slightly decreases vs rainy
            elif 'cloud' in condition:
                weather_factor = 1.0  # Neutral
            
            # Temperature impact (optimal around 15-25°C)
            if temp < 0:
                weather_factor *= 1.1  # Very cold increases demand
            elif temp > 30:
                weather_factor *= 0.9  # Very hot decreases demand
            
            # Humidity impact (high humidity can reduce demand)
            if humidity > 80:
                weather_factor *= 0.95
            
            predicted_revenue = base_revenue * weather_factor
            predicted_trips = base_trips * weather_factor
            
            # Confidence based on historical variance
            confidence = max(0.5, min(0.95, 1.0 - (std_revenue / base_revenue) if base_revenue > 0 else 0.5))
            
            predictions.append({
                'date': date_obj.isoformat(),
                'day_of_week': day_of_week,
                'day_name': date_obj.strftime('%A'),
                'predicted_revenue': round(predicted_revenue, 2),
                'predicted_trips': round(predicted_trips, 0),
                'weather_condition': condition,
                'temperature_celsius': temp,
                'humidity_percent': humidity,
                'weather_impact_factor': round(weather_factor, 3),
                'confidence_score': round(confidence, 3),
                'baseline_revenue': round(base_revenue, 2),
                'baseline_trips': round(base_trips, 0)
            })
        
        # Aggregate by date (take average for each day)
        if predictions:
            df = pd.DataFrame(predictions)
            df['date'] = pd.to_datetime(df['date'])
            daily_predictions = df.groupby('date').agg({
                'predicted_revenue': 'mean',
                'predicted_trips': 'mean',
                'weather_condition': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown',
                'temperature_celsius': 'mean',
                'humidity_percent': 'mean',
                'weather_impact_factor': 'mean',
                'confidence_score': 'mean',
                'baseline_revenue': 'mean',
                'baseline_trips': 'mean',
                'day_of_week': 'first',
                'day_name': 'first'
            }).reset_index()
            
            return daily_predictions
        
        return pd.DataFrame()
