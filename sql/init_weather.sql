-- Tách bảng: dự đoán vs dữ liệu thật
-- Chạy: psql -U postgres -d taxi_db -f sql/init_weather.sql

CREATE SCHEMA IF NOT EXISTS taxi;

-- Dữ liệu dự đoán (Forecast API)
CREATE TABLE IF NOT EXISTS taxi.weather_forecast (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    location VARCHAR(100) DEFAULT 'NYC',
    latitude DECIMAL(10,6),
    longitude DECIMAL(10,6),
    temperature_celsius DECIMAL(5,2),
    temperature_fahrenheit DECIMAL(5,2),
    humidity_percent DECIMAL(5,2),
    pressure_hpa DECIMAL(8,2),
    wind_speed_kmh DECIMAL(6,2),
    weather_condition VARCHAR(50),
    visibility_km DECIMAL(6,2),
    uv_index INTEGER DEFAULT 0,
    hour INTEGER,
    day_of_week INTEGER,
    is_weekend BOOLEAN,
    data_source VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(timestamp, location)
);
CREATE INDEX IF NOT EXISTS idx_weather_forecast_timestamp ON taxi.weather_forecast(timestamp);

-- Dữ liệu thật / lịch sử (History API)
CREATE TABLE IF NOT EXISTS taxi.weather_historical (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    location VARCHAR(100) DEFAULT 'NYC',
    latitude DECIMAL(10,6),
    longitude DECIMAL(10,6),
    temperature_celsius DECIMAL(5,2),
    temperature_fahrenheit DECIMAL(5,2),
    humidity_percent DECIMAL(5,2),
    pressure_hpa DECIMAL(8,2),
    wind_speed_kmh DECIMAL(6,2),
    weather_condition VARCHAR(50),
    visibility_km DECIMAL(6,2),
    uv_index INTEGER DEFAULT 0,
    hour INTEGER,
    day_of_week INTEGER,
    is_weekend BOOLEAN,
    data_source VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(timestamp, location)
);
CREATE INDEX IF NOT EXISTS idx_weather_historical_timestamp ON taxi.weather_historical(timestamp);
