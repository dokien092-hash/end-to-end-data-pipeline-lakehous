#!/usr/bin/env bash
set -euo pipefail

# Load demo (pre-aggregated) ClickHouse data so analytics pages work
# without downloading raw TLC files.
#
# Expects files under demo/clickhouse/:
#   - schema.sql
#   - *.csv.gz for each table (CSVWithNames)
#
# Usage:
#   ./scripts/load_demo_clickhouse_aggregates.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEMO_DIR="${ROOT_DIR}/demo/clickhouse"

require_file() {
  local f="$1"
  if [[ ! -f "${f}" ]]; then
    echo "Missing file: ${f}" >&2
    exit 1
  fi
}

require_file "${DEMO_DIR}/schema.sql"

echo "Creating tables (schema.sql)..."
docker exec -i clickhouse bash -lc 'clickhouse-client --multiquery' < "${DEMO_DIR}/schema.sql"

load_table() {
  local table="$1"
  local file="${DEMO_DIR}/${table}.csv.gz"
  require_file "${file}"

  echo "Loading ${table}..."
  docker exec clickhouse bash -lc "clickhouse-client -q 'TRUNCATE TABLE IF EXISTS taxi_db.${table}'"
  gunzip -c "${file}" | docker exec -i clickhouse bash -lc "clickhouse-client -q 'INSERT INTO taxi_db.${table} FORMAT CSVWithNames'"
}

tables=(
  hourly_trip_aggregations
  weather
  monthly_zone_metrics
  daily_zone_metrics
  monthly_pickups
  monthly_dropoffs
  taxi_zones
  realtime_activity
)

for t in "${tables[@]}"; do
  if [[ -f "${DEMO_DIR}/${t}.csv.gz" ]]; then
    load_table "${t}"
  else
    echo "Skipping ${t} (no demo file found)"
  fi
done

echo "Done. You can now open Streamlit Analytics/Forecast."

