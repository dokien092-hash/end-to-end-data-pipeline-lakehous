# NYC Taxi Lakehouse Analytics (Iceberg → ClickHouse) — No‑ML Dashboard

Dự án minh hoạ pipeline **Raw → Iceberg (MinIO) → ClickHouse (OLAP) → FastAPI + Streamlit** cho phân tích taxi NYC.
Hệ thống **không dùng ML prediction**; Forecast/Analytics dựa trên thống kê và rule-based.


## Kiến trúc (tóm tắt)
- **Iceberg-first**: Spark ETL ghi vào Iceberg (warehouse trên MinIO)
- **Sync OLAP**: Spark job đồng bộ từ Iceberg sang ClickHouse
- **Serving layer**:
  - **FastAPI**: cung cấp API analytics + forecast (rule-based)
  - **Streamlit**: UI Dashboard/Forecast/Analytics gọi API
- **Realtime demo**: generator bơm dữ liệu giả lập trực tiếp vào ClickHouse để UI có “live data”

## Kiến trúc (high-level)

![High-level Lakehouse Analytics Architecture](docs/images/graph.png)

## Chạy nhanh (Docker Compose)
Yêu cầu: Docker Desktop.

```bash
docker compose up --build
```

## URLs quan trọng
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI docs**: `http://localhost:8000/docs`
- **FastAPI health**: `http://localhost:8000/health`
- **Airflow UI** (nếu bật): `http://localhost:8080`

## Cấu hình môi trường
Tạo file `.env` (không commit) dựa trên mẫu dưới đây.

### Biến quan trọng
- **API auth**
  - `API_KEY`: key để gọi FastAPI (header `X-API-Key`)
- **OpenWeather**
  - `OPENWEATHER_API_KEY`: để Forecast/Dashboard lấy thời tiết thật
- **ClickHouse**
  - `CLICKHOUSE_HOST`, `CLICKHOUSE_PORT`, `CLICKHOUSE_USER`, `CLICKHOUSE_PASSWORD`, `CLICKHOUSE_DB`
- **Postgres** (tuỳ chọn / fallback)
  - `DATABASE_URL`

### .env.example (mẫu ngắn)
```dotenv
# FastAPI
API_KEY=demo-api-key-2024

# OpenWeather (optional but recommended)
OPENWEATHER_API_KEY=

# ClickHouse
CLICKHOUSE_HOST=clickhouse
CLICKHOUSE_PORT=9000
CLICKHOUSE_USER=default
CLICKHOUSE_PASSWORD=
CLICKHOUSE_DB=taxi_db

# Postgres (optional fallback for some analytics endpoints)
DATABASE_URL=postgresql://postgres:postgres@postgres:5432/postgres
```

## Dataset / Demo data
Repo ưu tiên **dữ liệu aggregate** để người clone không phải tải raw dataset lớn.

- ClickHouse có thể được nạp data aggregate demo từ `demo/clickhouse/` + scripts trong `scripts/`.
- Realtime generator sẽ tạo thêm dữ liệu “live” để Dashboard có hoạt động ngay cả khi chưa ETL raw.

## Pipeline (Airflow + Spark)
Các Spark jobs chính nằm ở:
- `airflow/dags/spark_jobs/nyc_taxi_to_iceberg.py`
- `airflow/dags/spark_jobs/weather_to_iceberg.py`
- `airflow/dags/spark_jobs/location_to_iceberg.py`
- `airflow/dags/spark_jobs/iceberg_to_clickhouse.py`

## API overview (ngắn)
- `GET /api/v1/dashboard/stats`: KPI + delta (today vs yesterday)
- `GET /api/v1/realtime/activity`: realtime zone activity (ClickHouse)
- `GET /api/v1/trips/recent`: recent trips (ClickHouse realtime stream)
- `GET /api/v1/analytics/*`: zone metrics, time-series, weather impact, multipliers, …
- `GET /api/v1/weather/forecast`: thời tiết thật từ OpenWeather (cache)



## Demo screenshots

<details>
  <summary><b>Analytics</b> (3 screenshots)</summary>

![Analytics demo 1](docs/images/analytic1.png)
![Analytics demo 2](docs/images/analytic2.png)
![Analytics demo 3](docs/images/analytic3.png)

</details>

<details>
  <summary><b>Dashboard</b> (3 screenshots)</summary>

![Dashboard demo 1](docs/images/dashboard1.png)
![Dashboard demo 2](docs/images/dashboard2.png)
![Dashboard demo 3](docs/images/dashboard3.png)

</details>

<details>
  <summary><b>Forecast</b> (2 screenshots)</summary>

![Forecast demo 1](docs/images/forecast1.png)
![Forecast demo 2](docs/images/forecast2.png)

</details>

