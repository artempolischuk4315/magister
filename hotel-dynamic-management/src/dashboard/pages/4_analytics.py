"""
Сторінка 4: Аналітика.

Глибокий аналіз даних бронювань:
- Сегментація ринку
- Канали розподілу
- Географія бронювань
- Сезонність (heatmap)
- Аналіз скасувань
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Analytics", page_icon="\U0001f50d", layout="wide")
st.title("Аналітика бронювань")

DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "processed"

try:
    df = pd.read_parquet(DATA_DIR / "cleaned_bookings.parquet")
    df["arrival_date"] = pd.to_datetime(df["arrival_date"])
except FileNotFoundError:
    st.error("Дані не знайдено. Спочатку запустіть pipeline: `make train`")
    st.stop()

# --- Фільтри ---
hotels = df["hotel"].unique().tolist() if "hotel" in df.columns else []
if hotels and isinstance(hotels[0], str):
    selected_hotel = st.sidebar.selectbox("Готель", ["Всі"] + hotels)
    if selected_hotel != "Всі":
        df = df[df["hotel"] == selected_hotel]

st.markdown(f"**Всього бронювань:** {len(df):,}")

# --- Ринкові сегменти ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Ринкові сегменти")
    if "market_segment" in df.columns:
        segment_counts = df["market_segment"].value_counts()
        fig_seg = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            title="Розподіл бронювань за сегментами",
        )
        st.plotly_chart(fig_seg, use_container_width=True)

with col2:
    st.subheader("Канали розподілу")
    if "distribution_channel" in df.columns:
        channel_counts = df["distribution_channel"].value_counts()
        fig_ch = px.pie(
            values=channel_counts.values,
            names=channel_counts.index,
            title="Канали бронювання",
        )
        st.plotly_chart(fig_ch, use_container_width=True)

# --- Географія ---
st.subheader("Топ-15 країн за кількістю бронювань")
if "country" in df.columns:
    country_counts = df["country"].value_counts().head(15)
    fig_country = px.bar(
        x=country_counts.index,
        y=country_counts.values,
        labels={"x": "Країна", "y": "Кількість бронювань"},
        title="Географія бронювань",
    )
    st.plotly_chart(fig_country, use_container_width=True)

# --- Lead Time ---
st.subheader("Розподіл Lead Time (за скільки днів бронюють)")
if "lead_time" in df.columns:
    fig_lt = px.histogram(
        df, x="lead_time", nbins=50,
        title="Розподіл часу між бронюванням та заселенням",
        labels={"lead_time": "Lead Time (днів)", "count": "Кількість"},
    )
    st.plotly_chart(fig_lt, use_container_width=True)

# --- Скасування ---
st.subheader("Аналіз скасувань")
col_c1, col_c2 = st.columns(2)

with col_c1:
    cancel_rate = df["is_canceled"].mean() * 100
    st.metric("Загальний рівень скасувань", f"{cancel_rate:.1f}%")

with col_c2:
    if "deposit_type" in df.columns:
        cancel_by_deposit = df.groupby("deposit_type")["is_canceled"].mean() * 100
        fig_cd = px.bar(
            x=cancel_by_deposit.index,
            y=cancel_by_deposit.values,
            labels={"x": "Тип депозиту", "y": "% скасувань"},
            title="Скасування за типом депозиту",
        )
        st.plotly_chart(fig_cd, use_container_width=True)

# --- Heatmap сезонності ---
st.subheader("Heatmap сезонності: попит за місяцями та днями тижня")
daily_path = DATA_DIR / "time_series_daily.parquet"
try:
    daily = pd.read_parquet(daily_path)
    daily["date"] = pd.to_datetime(daily["date"])

    heatmap_data = daily.pivot_table(
        values="demand", index="month", columns="day_of_week", aggfunc="mean"
    )
    dow_names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
    month_names = ["Січ", "Лют", "Бер", "Кві", "Тра", "Чер",
                   "Лип", "Сер", "Вер", "Жов", "Лис", "Гру"]

    fig_hm = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=dow_names,
        y=[month_names[int(m) - 1] for m in heatmap_data.index if m > 0],
        colorscale="YlOrRd",
        colorbar_title="Попит",
    ))
    fig_hm.update_layout(
        title="Середній попит: місяць x день тижня",
        xaxis_title="День тижня",
        yaxis_title="Місяць",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

except FileNotFoundError:
    st.info("Часовий ряд недоступний.")
