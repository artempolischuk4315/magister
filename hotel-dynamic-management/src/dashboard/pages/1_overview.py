"""
Сторінка 1: Огляд KPI.

Показує ключові метрики готельного бізнесу:
- Occupancy Rate (рівень завантаженості)
- ADR (Average Daily Rate -- середня ціна за ніч)
- RevPAR (Revenue Per Available Room -- дохід на доступний номер)
- Total Revenue
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="KPI Overview", page_icon="\U0001f4ca", layout="wide")
st.title("Огляд ключових показників (KPI)")

# Завантаження даних
DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "processed"

try:
    daily = pd.read_parquet(DATA_DIR / "time_series_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
except FileNotFoundError:
    st.error("Дані не знайдено. Спочатку запустіть pipeline: `make train`")
    st.stop()

# --- Фільтри ---
col_f1, col_f2 = st.columns(2)
with col_f1:
    date_range = st.date_input(
        "Діапазон дат",
        value=(daily["date"].min(), daily["date"].max()),
        min_value=daily["date"].min(),
        max_value=daily["date"].max(),
    )
with col_f2:
    total_rooms = st.number_input(
        "Загальна кількість номерів у готелі",
        min_value=10, max_value=1000, value=200,
    )

# Фільтрація
if len(date_range) == 2:
    mask = (daily["date"] >= pd.Timestamp(date_range[0])) & (
        daily["date"] <= pd.Timestamp(date_range[1])
    )
    filtered = daily[mask].copy()
else:
    filtered = daily.copy()

# --- Розрахунок KPI ---
if len(filtered) > 0:
    avg_demand = filtered["demand"].mean()
    occupancy_rate = (avg_demand / total_rooms) * 100
    avg_adr = filtered["avg_adr"].mean()
    revpar = avg_adr * (occupancy_rate / 100)
    total_revenue = filtered["total_revenue"].sum()

    # KPI картки
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Occupancy Rate", f"{occupancy_rate:.1f}%")
    col2.metric("ADR", f"${avg_adr:.2f}")
    col3.metric("RevPAR", f"${revpar:.2f}")
    col4.metric("Total Revenue", f"${total_revenue:,.0f}")

    st.markdown("---")

    # --- Графіки ---
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("Попит за днями")
        fig_demand = px.line(
            filtered, x="date", y="demand",
            title="Щоденний попит (не скасовані бронювання)",
            labels={"date": "Дата", "demand": "Попит"},
        )
        st.plotly_chart(fig_demand, use_container_width=True)

    with col_g2:
        st.subheader("Середній ADR за днями")
        fig_adr = px.line(
            filtered, x="date", y="avg_adr",
            title="Середній ADR (Average Daily Rate)",
            labels={"date": "Дата", "avg_adr": "ADR ($)"},
        )
        st.plotly_chart(fig_adr, use_container_width=True)

    # Місячна агрегація
    st.subheader("Місячна динаміка")
    monthly = filtered.copy()
    monthly["year_month"] = monthly["date"].dt.to_period("M").astype(str)
    monthly_agg = monthly.groupby("year_month").agg(
        avg_demand=("demand", "mean"),
        avg_adr=("avg_adr", "mean"),
        total_revenue=("total_revenue", "sum"),
        cancellation_rate=("cancellation_rate", "mean"),
    ).reset_index()

    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Bar(
        x=monthly_agg["year_month"], y=monthly_agg["avg_demand"],
        name="Середній попит", marker_color="steelblue",
    ))
    fig_monthly.add_trace(go.Scatter(
        x=monthly_agg["year_month"], y=monthly_agg["avg_adr"],
        name="ADR ($)", yaxis="y2", mode="lines+markers",
        marker_color="coral",
    ))
    fig_monthly.update_layout(
        title="Попит та ADR за місяцями",
        yaxis=dict(title="Попит"),
        yaxis2=dict(title="ADR ($)", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99),
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

    # Сезонність (день тижня)
    st.subheader("Сезонність за днями тижня")
    dow_names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
    dow_agg = filtered.groupby("day_of_week").agg(
        avg_demand=("demand", "mean"),
    ).reset_index()
    dow_agg["day_name"] = dow_agg["day_of_week"].map(lambda x: dow_names[x])

    fig_dow = px.bar(
        dow_agg, x="day_name", y="avg_demand",
        title="Середній попит за днем тижня",
        labels={"day_name": "День тижня", "avg_demand": "Середній попит"},
    )
    st.plotly_chart(fig_dow, use_container_width=True)
else:
    st.warning("Немає даних для обраного діапазону.")
