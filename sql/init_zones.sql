-- Initialize TLC taxi zones lookup + geojson in PostgreSQL
-- Runs automatically via docker-entrypoint-initdb.d on first DB init.

CREATE SCHEMA IF NOT EXISTS taxi;

-- TLC official taxi zone lookup table
CREATE TABLE IF NOT EXISTS taxi.taxi_zones (
    LocationID INTEGER PRIMARY KEY,
    Borough TEXT,
    Zone TEXT,
    service_zone TEXT
);

-- Load lookup CSV if it's mounted (see docker-compose.yml).
-- Idempotent: if rerun, it will upsert on primary key.
CREATE TEMP TABLE IF NOT EXISTS taxi_zones_staging (
    LocationID INTEGER,
    Borough TEXT,
    Zone TEXT,
    service_zone TEXT
);

TRUNCATE taxi_zones_staging;

COPY taxi_zones_staging (LocationID, Borough, Zone, service_zone)
FROM '/docker-entrypoint-initdb.d/taxi_zone_lookup.csv'
WITH (FORMAT csv, HEADER true);

INSERT INTO taxi.taxi_zones (LocationID, Borough, Zone, service_zone)
SELECT LocationID, Borough, Zone, service_zone
FROM taxi_zones_staging
ON CONFLICT (LocationID) DO UPDATE
SET Borough = EXCLUDED.Borough,
    Zone = EXCLUDED.Zone,
    service_zone = EXCLUDED.service_zone;

DROP TABLE IF EXISTS taxi_zones_staging;

-- Store the full zones geojson for debugging / inspection in SQL.
-- (The app still renders maps from the repo file; this is for "I want to see it in Postgres".)
CREATE TABLE IF NOT EXISTS taxi.taxi_zones_geojson (
    id INTEGER PRIMARY KEY DEFAULT 1,
    geojson JSONB NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- COPY raw geojson text into a temp table, then cast to jsonb.
CREATE TEMP TABLE IF NOT EXISTS taxi_geojson_staging (geojson_text TEXT);
TRUNCATE taxi_geojson_staging;

COPY taxi_geojson_staging (geojson_text)
FROM '/docker-entrypoint-initdb.d/taxi_zones.geojson';

INSERT INTO taxi.taxi_zones_geojson (id, geojson)
SELECT 1, geojson_text::jsonb
FROM taxi_geojson_staging
ON CONFLICT (id) DO UPDATE
SET geojson = EXCLUDED.geojson,
    loaded_at = NOW();

DROP TABLE IF EXISTS taxi_geojson_staging;

