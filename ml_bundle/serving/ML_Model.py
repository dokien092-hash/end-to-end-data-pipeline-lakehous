import json
from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


st.set_page_config(page_title="ML Model", page_icon="ML", layout="wide")

st.title("Dự báo nhu cầu & doanh thu theo giờ")

repo_root = Path(__file__).resolve().parents[1]  # /app (entrypoint working dir)
artifacts_dir = repo_root / "data" / "models" / "pytorch_hourly"
metrics_path = artifacts_dir / "metrics.json"
sample_path = artifacts_dir / "pred_sample.csv"

# API configuration (inside Docker network: analytics-api)
API_BASE_URL = "http://analytics-api:8000/api/v1"
API_KEY = "demo-api-key-2024"

# Baseline compare: fixed calendar window (no date pickers) for reproducible reporting.
# API loads hourly actuals via the same ML hourly pipeline (ClickHouse when enabled); ts_hour is UTC.
BASELINE_COMPARE_START_DATE = "2025-12-01"
BASELINE_COMPARE_END_DATE = "2025-12-07"
BASELINE_OOS_START_DATE = "2025-12-01"
BASELINE_OOS_END_DATE = "2025-12-03"


def _get_api_headers():
    return {"X-API-Key": API_KEY}


@st.cache_data(show_spinner=False, ttl=60)
def fetch_hourly_ml_predictions(start_date: str, end_date: str):
    url = f"{API_BASE_URL}/predictions/ml/hourly"
    resp = requests.get(
        url,
        headers=_get_api_headers(),
        params={"start_date": start_date, "end_date": end_date},
        timeout=60,
    )
    if resp.status_code != 200:
        return None

    payload = resp.json()
    if not payload.get("success"):
        return None
    return payload.get("data", [])


@st.cache_data(show_spinner=False, ttl=300)
def fetch_permutation_importance(start_date: str, end_date: str, n_repeats: int = 3):
    url = f"{API_BASE_URL}/predictions/ml/permutation-importance"
    resp = requests.get(
        url,
        headers=_get_api_headers(),
        params={"start_date": start_date, "end_date": end_date, "n_repeats": int(n_repeats)},
        timeout=120,
    )
    if resp.status_code != 200:
        return None
    payload = resp.json()
    if not payload.get("success"):
        return None
    return payload.get("data", [])


@st.cache_data(show_spinner=False, ttl=300)
def fetch_baseline_compare(
    start_date: str,
    end_date: str,
    oos_start: Optional[str] = None,
    oos_end: Optional[str] = None,
):
    url = f"{API_BASE_URL}/predictions/ml/baseline-compare"
    params: dict = {"start_date": start_date, "end_date": end_date}
    if oos_start and oos_end:
        params["oos_start"] = oos_start
        params["oos_end"] = oos_end
    resp = requests.get(
        url,
        headers=_get_api_headers(),
        params=params,
        timeout=120,
    )
    if resp.status_code != 200:
        return None
    payload = resp.json()
    if not payload.get("success"):
        return None
    return payload.get("data")


if not metrics_path.exists():
    st.warning("No hourly ML metrics found yet. Train the model first (scripts/train_pytorch_hourly.py).")
    st.stop()

with open(metrics_path, "r") as f:
    metrics = json.load(f)

cfg = metrics.get("config") or {}

_lags = [x.strip() for x in str(cfg.get("lag_hours_csv", "")).split(",") if x.strip()]
_roll_h = int(cfg.get("rolling_window_hours") or 0)
_lag_md = "".join(f"  - `trip_count_lag_{h}h`, `revenue_lag_{h}h`\n" for h in _lags) or "  - *(không cấu hình lag)*\n"
_roll_md = ""
if _roll_h > 1:
    _roll_md = (
        f"  - `trip_count_roll_{_roll_h}h`, `revenue_roll_{_roll_h}h` "
        f"(trung bình **{_roll_h}** giờ trước, `shift(1)` — đúng theo code train)\n"
    )

with st.expander("Danh sách feature (dùng cho mô hình)", expanded=False):
    st.markdown(
        f"""
**A) Cột số (numeric), đưa vào `StandardScaler` cùng nhau**

- **Thời tiết (2 số)**: `temperature_celsius`, `humidity_percent` (thiếu giờ đầu chuỗi thì đã ffill trong pandas).
- **Lịch**: `hour`, `day_of_week`, `is_weekend`, `is_holiday`, `is_day_before_holiday`, `is_day_after_holiday`, `is_business_day`.
- **Giờ cao điểm**: `is_peak_commute` — `hour` ∈ {{7,8,9,16,17,18,19}} (đúng code).
- **Biến dạng chu kỳ**: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`.
- **Lag / autoregressive** (theo config `lag_hours_csv` = `{cfg.get("lag_hours_csv", "?")}`):

{_lag_md}{_roll_md if _roll_md else ''}
**B) One-hot từ `weather_condition`**

- `pd.get_dummies(..., prefix="cond")` → các cột `cond_*` (danh sách **cố định theo tập train**, lưu trong `preprocess.pkl` → `meta["onehot_columns"]`).
"""
    )
st.caption(
    f"Mô hình PyTorch MLP dự báo theo giờ (trip_count, revenue). "
    f"Train từ **{cfg.get('start_date', '?')}** đến trước **{cfg.get('test_start_date', '?')}**; "
    f"tập **đánh giá (test)** **{cfg.get('test_start_date', '?')}**–**{cfg.get('test_end_date', '?')}**. "
    "Dữ liệu: trips + weather + lịch + peak + lag/rolling."
)

st.subheader("Metrics (test window)")
rows = metrics.get("rows", {})

m1, m2, m3, m4 = st.columns(4)
m1.metric("Test rows", rows.get("test_rows", "N/A"))
m2.metric("MAE trip_count", f"{metrics.get('mae_trip_count', 0):,.0f}")
m3.metric("MAPE trip_count", f"{metrics.get('mape_trip_count_pct', 0):.2f}%")
m4.metric("MAPE revenue", f"{metrics.get('mape_revenue_pct', 0):.2f}%")
st.metric("MAE revenue", f"{metrics.get('mae_revenue', 0):,.0f}")

with st.expander("Xem chi tiết metrics.json (phục vụ báo cáo)", expanded=False):
    st.json(metrics)

st.subheader("Mức độ ảnh hưởng đến sai số khi thiếu tính năng (Permutation Importance)")
st.caption(
    "Cách đo: giữ nguyên model, shuffle (xáo trộn) 1 nhóm feature trên cùng tập giờ → dự đoán lại → "
    "xem MAE tăng bao nhiêu so với baseline. MAE tăng càng nhiều → nhóm đó càng quan trọng."
)
pi_col1, pi_col2, pi_col3 = st.columns([1.1, 1.1, 1.2])
with pi_col1:
    pi_start = st.date_input("PI start date", value=pd.to_datetime("2025-12-01").date(), key="pi_start")
with pi_col2:
    pi_end = st.date_input("PI end date", value=pd.to_datetime("2025-12-03").date(), key="pi_end")
with pi_col3:
    pi_repeats = st.slider("Shuffle repeats", min_value=1, max_value=7, value=3, step=1, key="pi_repeats")

pi_data = fetch_permutation_importance(str(pi_start), str(pi_end), n_repeats=int(pi_repeats))
if pi_data:
    pi_df = pd.DataFrame(pi_data)
    # Use trip_count MAE increase (%) as default ordering (more intuitive).
    pi_df = pi_df.sort_values("mae_increase_trip_count_pct", ascending=True).copy()

    height_pi = min(140 + 34 * len(pi_df), 560)
    fig_pi = go.Figure()
    fig_pi.add_trace(
        go.Bar(
            x=pi_df["mae_increase_trip_count_pct"],
            y=pi_df["group"],
            orientation="h",
            marker=dict(
                color=pi_df["mae_increase_trip_count_pct"],
                colorscale="Reds",
                line=dict(color="rgba(0,0,0,0.18)", width=1),
            ),
            text=pi_df["mae_increase_trip_count_pct"].map(lambda v: f"+{float(v):.1f}%"),
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Trip_count MAE increase: %{x:.2f}%<br>"
                "<extra></extra>"
            ),
            name="MAE increase %",
        )
    )
    fig_pi.update_layout(
        template="plotly_white",
        height=height_pi,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(
            title="Trip_count MAE increase (%) when shuffled",
            ticksuffix="%",
            rangemode="tozero",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.06)",
        ),
        yaxis=dict(title="", automargin=True),
    )
    st.plotly_chart(fig_pi, use_container_width=True)

    with st.expander("Xem bảng chi tiết (trip_count + revenue)", expanded=False):
        show_cols = [
            "group",
            "baseline_mae_trip_count",
            "mae_trip_count_shuffled",
            "mae_increase_trip_count",
            "mae_increase_trip_count_pct",
            "baseline_mae_revenue",
            "mae_revenue_shuffled",
            "mae_increase_revenue",
            "mae_increase_revenue_pct",
            "n_rows",
            "n_repeats",
        ]
        st.dataframe(pi_df[show_cols], use_container_width=True)
else:
    st.info("Permutation Importance chưa chạy được (API chưa sẵn hoặc range không đủ dữ liệu).")

st.subheader("So sánh với baseline (lag-24h / rolling-24h)")
st.caption(
    "Baseline giúp chứng minh model ML có lợi hơn các phương pháp đơn giản. "
    "Lag-24h: dự đoán bằng giá trị của đúng giờ ngày hôm trước. "
    "Rolling-24h: dự đoán bằng trung bình 24 giờ trước đó."
)
st.info(
    f"""
**Bảng dưới đây luôn dùng cùng một khoảng ngày** (cố định) để kết quả khớp báo cáo.

1. **Ngày tính MAE / MAPE:** từ **{BASELINE_COMPARE_START_DATE}** đến **{BASELINE_COMPARE_END_DATE}** — **cả hai ngày này đều được tính** (không bỏ ngày cuối). Trong mỗi ngày có **24 giờ** liên tiếp.
2. **Mỗi giờ là một mốc `ts_hour` theo UTC** (giờ chuẩn quốc tế). Số liệu **cùng nguồn** với phần dự báo ML theo giờ; khi hệ thống bật **ClickHouse** thì đọc từ đó.
3. **Khoảng minh họa thêm** gửi kèm API (ví dụ ngoài tập huấn luyện): **{BASELINE_OOS_START_DATE}** → **{BASELINE_OOS_END_DATE}**.
""".strip()
)
bc = fetch_baseline_compare(
    BASELINE_COMPARE_START_DATE,
    BASELINE_COMPARE_END_DATE,
    BASELINE_OOS_START_DATE,
    BASELINE_OOS_END_DATE,
)
if bc and isinstance(bc, dict) and "comparison" in bc:
    comp = bc["comparison"]
    rows_out = []
    for name, label in [
        ("ml", "ML (PyTorch MLP)"),
        ("baseline_lag_24h", "Baseline: lag-24h"),
        ("baseline_roll_24h", "Baseline: rolling mean 24h"),
    ]:
        m = comp.get(name, {})
        rows_out.append(
            {
                "Model": label,
                "MAE trip_count": m.get("mae_trip_count"),
                "MAPE trip_count (%)": m.get("mape_trip_count_pct"),
                "MAE revenue": m.get("mae_revenue"),
                "MAPE revenue (%)": m.get("mape_revenue_pct"),
            }
        )
    st.dataframe(pd.DataFrame(rows_out), use_container_width=True)
    w = comp.get("window", {})
    st.caption(f"Window: `{w.get('start_date')}` → `{w.get('end_date')}` | rows used: **{w.get('rows')}** (cần >= 48 giờ để baseline 24h hoạt động ổn).")
else:
    st.info("Chưa tính được baseline compare (API chưa sẵn hoặc range chưa đủ >= 48 giờ).")

st.subheader("Thực tế vs dự đoán (theo giờ)")

MAX_ML_HOURLY_DAYS = 31

pred_col1, pred_col2 = st.columns(2)
with pred_col1:
    default_start = st.date_input(
        "Từ ngày",
        value=pd.to_datetime("2025-12-01").date(),
        key="hourly_chart_start",
    )
with pred_col2:
    default_end = st.date_input(
        "Đến ngày",
        value=pd.to_datetime("2025-12-31").date(),
        key="hourly_chart_end",
    )
st.caption(
    f"API ML hourly chỉ nhận tối đa **{MAX_ML_HOURLY_DAYS}** ngày (tính cả hai đầu); "
    "nếu chọn dài hơn, hệ thống tự rút gọn phần gọi API."
)

if default_end < default_start:
    st.error("Đến ngày phải >= Từ ngày.")
    st.stop()

end_for_api = default_end
if (default_end - default_start).days > MAX_ML_HOURLY_DAYS:
    end_for_api = default_start + timedelta(days=MAX_ML_HOURLY_DAYS)
    st.warning(
        f"Khoảng bạn chọn dài hơn {MAX_ML_HOURLY_DAYS} ngày. "
        f"Mình sẽ rút gọn để gọi API: {default_start}..{end_for_api}."
    )

start_str = str(default_start)
end_str = str(end_for_api)

pred_data = fetch_hourly_ml_predictions(start_str, end_str)
if pred_data:
    df = pd.DataFrame(pred_data)
    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)

    # Aggregate to daily to avoid overly dense hourly charts (December test month).
    df["date"] = df["ts_hour"].dt.date
    daily = (
        df.groupby("date", as_index=False)[
            ["trip_count", "revenue", "pred_trip_count", "pred_revenue"]
        ]
        .sum()
        .sort_values("date")
        .copy()
    )

    st.dataframe(daily.head(31), use_container_width=True)

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["trip_count"],
            mode="lines+markers",
            name="Actual trip_count (daily sum)",
            line=dict(width=3, color="rgba(31,119,180,0.95)"),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["pred_trip_count"],
            mode="lines+markers",
            name="Pred trip_count (daily sum)",
            line=dict(width=2, dash="dash", color="rgba(255,127,14,0.95)"),
            opacity=0.9,
        )
    )
    fig1.update_layout(
        title=f"Trip_count (daily): Thực tế vs dự đoán ({start_str}..{end_str})",
        height=360,
        hovermode="x unified",
    )
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["revenue"],
            mode="lines+markers",
            name="Actual revenue (daily sum)",
            line=dict(width=3, color="rgba(44,160,44,0.95)"),
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["pred_revenue"],
            mode="lines+markers",
            name="Pred revenue (daily sum)",
            line=dict(width=2, dash="dash", color="rgba(214,39,40,0.95)"),
            opacity=0.9,
        )
    )
    fig2.update_layout(
        title=f"Revenue (daily): Thực tế vs dự đoán ({start_str}..{end_str})",
        height=360,
        hovermode="x unified",
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.warning(
        f"Chưa lấy được dự đoán ML theo giờ cho khoảng {start_str}..{end_str}. "
        "Mình sẽ hiển thị `pred_sample.csv` (mẫu) nếu có."
    )
    if not sample_path.exists():
        st.info("`pred_sample.csv` not found yet. Re-run training to generate it.")
        st.stop()

    df = pd.read_csv(sample_path)
    df["ts_hour"] = pd.to_datetime(df["ts_hour"], utc=True)

    df["date"] = df["ts_hour"].dt.date
    daily = (
        df.groupby("date", as_index=False)[
            ["trip_count", "revenue", "pred_trip_count", "pred_revenue"]
        ]
        .sum()
        .sort_values("date")
        .copy()
    )

    st.dataframe(daily.head(31), use_container_width=True)

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["trip_count"],
            mode="lines+markers",
            name="Actual trip_count (daily sum)",
            line=dict(width=3, color="rgba(31,119,180,0.95)"),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["pred_trip_count"],
            mode="lines+markers",
            name="Pred trip_count (daily sum)",
            line=dict(width=2, dash="dash", color="rgba(255,127,14,0.95)"),
            opacity=0.9,
        )
    )
    fig1.update_layout(title="Trip_count (daily): Actual vs Predicted", height=360, hovermode="x unified")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["revenue"],
            mode="lines+markers",
            name="Actual revenue (daily sum)",
            line=dict(width=3, color="rgba(44,160,44,0.95)"),
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["pred_revenue"],
            mode="lines+markers",
            name="Pred revenue (daily sum)",
            line=dict(width=2, dash="dash", color="rgba(214,39,40,0.95)"),
            opacity=0.9,
        )
    )
    fig2.update_layout(title="Revenue (daily): Actual vs Predicted", height=360, hovermode="x unified")
    st.plotly_chart(fig2, use_container_width=True)

